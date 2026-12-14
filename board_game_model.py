from typing import List, Callable
from tinygrad import Tensor, TinyJit, nn, GlobalCounters, Context
from tqdm import trange
from tinygrad.nn.state import safe_save, safe_load, get_state_dict, load_state_dict

import math, os, gzip, tarfile, pickle, sys
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import fetch

from connect4 import Connect4

CONNECT4_MODEL_PATH = "connect4.model.safetensors"


class _MCTSNode:
  __slots__ = ("parent", "move", "player_just_moved", "visits", "value_sum", "children", "untried_moves", "terminal_winner", "is_terminal", "proven")
  def __init__(self, parent, move, player_just_moved, valid_moves=None, terminal_winner=0, is_terminal=False):
    self.parent = parent
    self.move = move
    self.player_just_moved = player_just_moved
    self.visits = 0
    self.value_sum = 0.0
    self.children = {}
    self.untried_moves = list(valid_moves) if valid_moves is not None else []
    self.terminal_winner = terminal_winner
    self.is_terminal = is_terminal
    if is_terminal:
      self.proven = 1 if terminal_winner == player_just_moved else (-1 if terminal_winner == -player_just_moved else 0)
    else:
      self.proven = None

  def mean_value(self) -> float:
    if self.proven is not None:
      return float(self.proven)
    return self.value_sum / self.visits if self.visits > 0 else 0.0

  def ucb_score(self, c_puct: float = 1.4) -> float:
    return self.mean_value() + c_puct * math.sqrt(math.log(max(1, self.parent.visits)) / max(1, self.visits))


def _update_proven(node: _MCTSNode):
  """Propagates exact win/loss bounds up the MCTS tree:
  - A node's value is from `node.player_just_moved`'s perspective.
  - Its children are the opponent's replies (`ch.player_just_moved = -node.player_just_moved`).
  - So if ANY child is a proven win (`+1`) for the opponent, `node` is a proven loss (`-1`)!
  - If all valid replies are expanded and ALL are proven losses (`-1`) for the opponent, `node` is a proven win (`+1`)!"""
  cur = node
  while cur is not None and not cur.is_terminal:
    if any(ch.proven == 1 for ch in cur.children.values()):
      cur.proven = -1
    elif not cur.untried_moves and cur.children and all(ch.proven == -1 for ch in cur.children.values()):
      cur.proven = 1
    else:
      break
    cur = cur.parent


def _dfs_tactical_solve(game, depth: int = 2) -> int | None:
  """Bounded minimax DFS from `game`'s current state (for `game.turn`) using
  only the generic `Game` interface (`valid_moves`, `make_move`, `unwind_move`,
  `check_win`).
  Returns `+1` if `game.turn` has a forced win within `depth` plies, `-1` if
  all moves lose within `depth` plies, or `None` if non-terminal/unproven."""
  moves = game.valid_moves()
  if not moves:
    return 0
  mover = game.turn
  for m in moves:
    game.make_move(m)
    w = game.check_win()
    game.unwind_move()
    if w == mover:
      return 1
  if depth <= 1:
    return None
  all_lose = True
  for m in moves:
    game.make_move(m)
    opp_res = _dfs_tactical_solve(game, depth - 1)
    game.unwind_move()
    if opp_res == -1:
      return 1
    if opp_res != 1:
      all_lose = False
  return -1 if all_lose else None


def _expand_node_with_dfs(game, node: _MCTSNode, evaluator, dfs_threshold: float = 0.65):
  """Expands all children of `node` in one batched neural-net evaluation, and
  whenever a child is close to terminal (immediate opponent win check or
  `end_closeness >= dfs_threshold`), switches to a shallow full-width DFS check
  to prove exact win/loss (`+1` / `-1`)."""
  batch_boards = []
  eval_children = []
  for m in list(node.untried_moves):
    node.untried_moves.remove(m)
    mover = game.turn
    game.make_move(m)
    w = game.check_win()
    sub_moves = [] if w else game.valid_moves()
    is_term = bool(w) or not sub_moves
    ch = _MCTSNode(node, m, mover, valid_moves=sub_moves, terminal_winner=w, is_terminal=is_term)
    node.children[m] = ch
    if not is_term:
      opp_wins = _dfs_tactical_solve(game, depth=1)
      if opp_wins == 1:
        ch.proven = -1
        ch.visits += 1
        ch.value_sum -= 1.0
      else:
        batch_boards.append((game.normalized_board(), m))
        eval_children.append(ch)
    else:
      v = 1.0 if w == mover else (-1.0 if w == -mover else 0.0)
      ch.visits += 1
      ch.value_sum += v
    game.unwind_move()

  if batch_boards:
    boards_only = [b for b, _ in batch_boards]
    if hasattr(evaluator, "eval_with_end"):
      vals, ends = evaluator.eval_with_end(game, boards_only)
    else:
      vals = evaluator(game, boards_only)
      ends = np.abs(vals)
    for ch, (norm_b, m), val, end_c in zip(eval_children, batch_boards, vals, ends):
      v = float(np.clip(val, -1.0, 1.0))
      if float(end_c) >= dfs_threshold or abs(v) >= 0.45:
        game.make_move(m)
        dfs_res = _dfs_tactical_solve(game, depth=2)
        game.unwind_move()
        if dfs_res == 1:
          ch.proven = -1
          v = -1.0
        elif dfs_res == -1:
          ch.proven = 1
          v = 1.0
      ch.visits += 1
      ch.value_sum += v
  _update_proven(node)


def mcts_evaluate_moves(game, evaluator=None, n_simulations: int = 64, c_puct: float = 1.4):
  """Runs `n_simulations` MCTS simulations from `game`'s current state using
  only the generic `Game` interface (`valid_moves`, `make_move`, `unwind_move`,
  `check_win`).

  Leaf nodes are evaluated using `evaluator(game, [norm_board])` if provided,
  otherwise a short 1-ply-winning random rollout. Returns a list of mean action
  values `Q(root, m)` in `[-1, 1]` corresponding to `game.valid_moves()`."""
  root_moves = game.valid_moves()
  if not root_moves:
    return []
  root = _MCTSNode(None, None, -game.turn, valid_moves=root_moves)

  # Ensure all root children are evaluated at least once first, in a single batch if evaluator is given
  if evaluator is not None and n_simulations >= len(root_moves):
    _expand_node_with_dfs(game, root, evaluator)
    for ch in root.children.values():
      root.visits += 1
      root.value_sum -= ch.mean_value()
    if hasattr(game, "tactical_samples"):
      for m, ch in root.children.items():
        if ch.proven in (1, -1):
          game.make_move(m)
          game.tactical_samples.append((game.normalized_board(), float(ch.proven)))
          game.unwind_move()
    remaining_sims = max(0, n_simulations - len(root_moves))
  else:
    remaining_sims = n_simulations

  eval_budget = max(0, n_simulations - len(root_moves)) if evaluator is not None else n_simulations
  for _ in range(remaining_sims):
    if root.proven is not None or eval_budget <= 0:
      break
    node = root
    depth = 0
    # 1. Selection
    while not node.is_terminal and not node.untried_moves and node.children:
      unproven = [ch for ch in node.children.values() if ch.proven is None]
      pool = unproven if unproven else list(node.children.values())
      node = max(pool, key=lambda ch: ch.ucb_score(c_puct))
      game.make_move(node.move)
      depth += 1

    # 2. Expansion (with DFS tactical verification near terminal states)
    if not node.is_terminal and node.untried_moves:
      if evaluator is not None:
        _expand_node_with_dfs(game, node, evaluator)
        eval_budget -= len(node.children)
        best_ch = max(node.children.values(), key=lambda ch: ch.mean_value())
        v = -best_ch.mean_value()  # value for `node.player_just_moved`
      else:
        m = node.untried_moves.pop(np.random.randint(len(node.untried_moves)))
        mover = game.turn
        game.make_move(m)
        depth += 1
        w = game.check_win()
        sub_moves = [] if w else game.valid_moves()
        is_term = bool(w) or not sub_moves
        node = _MCTSNode(node, m, mover, valid_moves=sub_moves, terminal_winner=w, is_terminal=is_term)
        node.parent.children[m] = node
        _update_proven(node.parent)
        if is_term:
          v = 1.0 if w == mover else (-1.0 if w == -mover else 0.0)
        else:
          r_depth = 0
          w_roll = 0
          while r_moves := game.valid_moves():
            m_roll = r_moves[np.random.randint(len(r_moves))]
            game.make_move(m_roll)
            r_depth += 1
            if w_roll := game.check_win():
              break
          for _ in range(r_depth):
            game.unwind_move()
          v = 1.0 if w_roll == mover else (-1.0 if w_roll == -mover else 0.0)
    else:
      v = node.mean_value()

    # 3. Backpropagation
    cur = node
    cur_v = v
    while cur is not None:
      cur.visits += 1
      cur.value_sum += cur_v
      cur_v = -cur_v
      cur = cur.parent

    for _ in range(depth):
      game.unwind_move()

  return [
    np.float32(root.children[m].mean_value()) if m in root.children else np.float32(0.0)
    for m in root_moves
  ]


def simulate_game(games_cls, evaluator=None, ask_for_input=False, mcts_simulations: int = 0, temperature: float = 0.0):
  game = games_cls()
  while moves := game.valid_moves():
    if evaluator is None and mcts_simulations <= 0:
      if ask_for_input and game.turn == 1:
        print(game)
        move = int(input("Enter move: "))
      else:
        win = None
        for move in moves:
          game.make_move(move)
          if game.check_win():
            if win is None:
              win = move
            game.tactical_samples.append((game.normalized_board(), 1.0))
          elif _dfs_tactical_solve(game, depth=1) == 1:
            game.tactical_samples.append((game.normalized_board(), -1.0))
          game.unwind_move()
        move = np.random.choice(moves) if win is None else win
    else:
      if mcts_simulations > 0:
        results = mcts_evaluate_moves(game, evaluator=evaluator, n_simulations=mcts_simulations)
      else:
        t = []
        for move in moves:
          game.make_move(move)
          t.append(game.normalized_board())
          game.unwind_move()
        results = evaluator(game, t)
      if ask_for_input and game.turn == 1:
        print(game)
        if evaluator is not None:
          print(evaluator(game, [game.board]))
          print(evaluator(game, [-game.board]))
        for x in zip(results, moves):
          print(x)
        move = int(input("Enter move: "))
      else:
        if not ask_for_input and temperature > 0:
          decay_move = getattr(game, "TEMP_DECAY_MOVE", 8)
          eff_temp = temperature if len(game.moves) < decay_move else temperature * 0.35
          logits = np.array(results, dtype=np.float64) / eff_temp
          logits -= np.max(logits)
          probs = np.exp(logits)
          probs /= probs.sum()
          move = moves[int(np.random.choice(len(moves), p=probs))]
        else:
          move = moves[int(np.argmax(results))]

        if ask_for_input:
          for x in zip(results, moves):
            print(x)
          print(f"AI moves: {move}")

    game.make_move(move)
    if game.check_win():
      return game
  return game

class Connect4Model:
  def __init__(self, c1=24, c2=48, c3=48, h=48, pool=False, h_relu=True, out_dim=2):
    self.out_dim = out_dim
    self.layers: List[Callable[[Tensor], Tensor]] = [
      nn.Conv2d(1, c1, 2), Tensor.relu,
      nn.Conv2d(c1, c2, 2), Tensor.relu,
      nn.Conv2d(c2, c3, 2), Tensor.relu,
      nn.BatchNorm2d(c3),
      *([Tensor.max_pool2d] if pool else []),
      lambda x: x.flatten(1),
      nn.Linear(c3 * (1 * 2 if pool else 3 * 4), h),
      *([Tensor.relu] if h_relu else []),
      nn.Linear(h, out_dim),
      ]

  def __call__(self, x:Tensor) -> Tensor: return x.sequential(self.layers)

  def print_layer_shapes(self, x:Tensor):
    for i in range(len(self.layers)):
      print(x.sequential(self.layers[:i+1]).shape)

def load_model(path: str) -> Connect4Model:
  if not os.path.exists(path) and os.path.exists(f"{path}.model.safetensors"):
    path = f"{path}.model.safetensors"
  elif not os.path.exists(path) and os.path.exists(f"{path}.safetensors"):
    path = f"{path}.safetensors"
  state_dict = safe_load(path)
  c1 = state_dict["layers.0.weight"].shape[0]
  c2 = state_dict["layers.2.weight"].shape[0]
  c3 = state_dict["layers.4.weight"].shape[0]
  pool = "layers.8.weight" not in state_dict
  lin1_key = "layers.9.weight" if pool else "layers.8.weight"
  h = state_dict[lin1_key].shape[0]
  h_relu = "layers.10.weight" in state_dict and not pool
  last_key = "layers.10.weight" if ("layers.10.weight" in state_dict) else "layers.9.weight"
  out_dim = state_dict[last_key].shape[0]
  model = Connect4Model(c1=c1, c2=c2, c3=c3, h=h, pool=pool, h_relu=h_relu, out_dim=out_dim)
  load_state_dict(model, state_dict)
  return model

def _raw_evaluate_boards(model, game, boards):
  n = len(boards)
  if n <= 7:
    if not hasattr(model, "_jit_eval"):
      def _eval_fn(x: Tensor) -> Tensor:
        with Context(TRAINING=0):
          return model(x)
      model._jit_eval = TinyJit(_eval_fn)
    padded = np.zeros((7, 1, game.HEIGHT, game.WIDTH), dtype=np.float32)
    padded[:n, 0] = boards
    out = np.array(model._jit_eval(Tensor(padded)).data()).reshape(7, -1)[:n]
  else:
    with Context(TRAINING=0):
      t = Tensor(np.array(boards).reshape(-1, 1, game.HEIGHT, game.WIDTH).astype(np.float32))
      out = np.array(model(t).data()).reshape(n, -1)
  return out

def evaluate_boards(model, game, boards):
  out = _raw_evaluate_boards(model, game, boards)
  return out[:, 0].reshape(-1)

def make_evaluator(model):
  """Returns an evaluator callable `ev(game, boards) -> values` that also
  exposes `ev.eval_with_end(game, boards) -> (values, end_closeness)` using
  the model's 2nd output logit when `out_dim >= 2`."""
  def ev(game, boards):
    return evaluate_boards(model, game, boards)
  def eval_with_end(game, boards):
    out = _raw_evaluate_boards(model, game, boards)
    vals = out[:, 0].reshape(-1)
    ends = out[:, 1].reshape(-1) if out.shape[1] >= 2 else np.abs(vals)
    return vals, ends
  ev.eval_with_end = eval_with_end
  return ev

def train(game_cls=Connect4):
  model = Connect4Model(out_dim=2)
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, game_cls.HEIGHT, game_cls.WIDTH))))
  opt = nn.optim.Adam(nn.state.get_parameters(model), lr=0.001)
  ev = make_evaluator(model)

  @TinyJit
  def _jit_step(X_t: Tensor, Y_t: Tensor) -> Tensor:
    with Context(TRAINING=1):
      opt.zero_grad()
      diff = model(X_t) - Y_t
      loss = (diff[:, 0].square().mean() + 0.25 * diff[:, 1].square().mean()).backward()
      opt.step()
      return loss

  train_mcts_sims = int(os.environ.get("C4_TRAIN_MCTS_SIMS", str(game_cls.TRAIN_MCTS_SIMS)))
  train_temp = float(os.environ.get("C4_TRAIN_TEMP", str(game_cls.TRAIN_TEMPERATURE)))
  buffer_cap = int(os.environ.get("C4_BUFFER_CAP", str(game_cls.TRAIN_BUFFER_CAP)))
  updates_per_step = int(os.environ.get("C4_UPDATES_PER_STEP", str(game_cls.TRAIN_UPDATES_PER_STEP)))
  prewarm_games = int(os.environ.get("C4_PREWARM_GAMES", str(game_cls.TRAIN_PREWARM_GAMES)))

  X_buf = np.zeros((buffer_cap, 1, game_cls.HEIGHT, game_cls.WIDTH), dtype=np.float32)
  Y_buf = np.zeros((buffer_cap, 2), dtype=np.float32)
  buf_state = [0, 0]  # [write_ptr, current_size]

  def _append_game(game):
    xs, ys = [], []
    for x in game.unwind_normalized():
      winner, total_moves, move_idx, move, board = x
      if move_idx > 0:
        closeness = move_idx / total_moves
        y_value = winner * closeness
        target = (y_value, closeness)
        repeat = 5 if total_moves - move_idx <= 1 else 1
        for _ in range(repeat):
          for sym_b in game.symmetries(board):
            xs.append(sym_b)
            ys.append(target)
    for t_board, t_y in getattr(game, "tactical_samples", ()):
      for sym_b in game.symmetries(t_board):
        xs.append(sym_b)
        ys.append((t_y, 1.0))
    if not xs:
      return
    x_arr = np.array(xs, dtype=np.float32).reshape(-1, 1, game_cls.HEIGHT, game_cls.WIDTH)
    y_arr = np.array(ys, dtype=np.float32).reshape(-1, 2)
    n = len(x_arr)
    w_ptr, sz = buf_state
    if w_ptr + n <= buffer_cap:
      X_buf[w_ptr:w_ptr + n] = x_arr
      Y_buf[w_ptr:w_ptr + n] = y_arr
    else:
      first = buffer_cap - w_ptr
      X_buf[w_ptr:] = x_arr[:first]
      Y_buf[w_ptr:] = y_arr[:first]
      X_buf[:n - first] = x_arr[first:]
      Y_buf[:n - first] = y_arr[first:]
    buf_state[0] = (w_ptr + n) % buffer_cap
    buf_state[1] = min(buffer_cap, sz + n)

  for _ in range(prewarm_games):
    _append_game(simulate_game(game_cls))

  def train_step() -> Tensor:
    _append_game(simulate_game(
      game_cls,
      evaluator=ev,
      mcts_simulations=train_mcts_sims,
      temperature=train_temp,
    ))
    for _ in range(2):
      _append_game(simulate_game(game_cls))

    sz = buf_state[1]
    loss = None
    for _ in range(updates_per_step):
      idx = np.random.randint(0, sz, size=256)
      loss = _jit_step(Tensor(X_buf[idx]), Tensor(Y_buf[idx]))
    return loss

  train_steps = int(os.environ.get("C4_TRAIN_STEPS", str(game_cls.TRAIN_STEPS)))
  for i in (t:=trange(train_steps)):
    GlobalCounters.reset()   # NOTE: this makes it nice for DEBUG=2 timing
    loss = train_step()
    print(loss.item())
    t.set_description(f"loss: {loss.item():6.2f}")

  safe_save(get_state_dict(model), CONNECT4_MODEL_PATH)

def play_models(model1_path: str, model2_path: str, n_games: int = 100, eps: float = 0.1, seed: int = 0):
  """Loads two models and plays `n_games` games of Connect4 between them,
  alternating which model plays first (Player +1) and which plays second
  (Player -1).

  Either model argument may optionally include a `:mcts` or `:mcts=<N>` suffix
  (e.g. `orig_orig_fixed:mcts=40` vs `both_fixed`) to evaluate that model with
  MCTS instead of 1-ply greedy evaluation. Returns `(m1_wins, m2_wins, draws)`."""
  def _parse_spec(spec: str):
    if ":mcts" in spec:
      base, _, rest = spec.partition(":mcts")
      sims = int(rest.lstrip("=")) if rest.lstrip("=") else int(os.environ.get("C4_MCTS_SIMS", str(Connect4.PLAY_MCTS_SIMS)))
      return spec, load_model(base), sims
    return spec, load_model(spec), 0

  name1, m1, sims1 = _parse_spec(model1_path)
  name2, m2, sims2 = _parse_spec(model2_path)
  rng = np.random.default_rng(seed)
  m1_wins, m2_wins, draws = 0, 0, 0
  m1_as_p1_wins, m1_as_p2_wins = 0, 0
  m2_as_p1_wins, m2_as_p2_wins = 0, 0

  for g_idx in range(n_games):
    m1_is_p1 = (g_idx % 2 == 0)
    models = {
      1: (name1, m1, sims1) if m1_is_p1 else (name2, m2, sims2),
      -1: (name2, m2, sims2) if m1_is_p1 else (name1, m1, sims1),
    }
    game = Connect4()
    if n_games > 1 and eps > 0:
      for _ in range(2):
        if m0 := game.valid_moves():
          game.make_move(int(rng.choice(m0)))
    while moves := game.valid_moves():
      name, model, sims = models[game.turn]
      if sims > 0:
        results = mcts_evaluate_moves(
          game,
          evaluator=make_evaluator(model),
          n_simulations=sims,
        )
      else:
        t = []
        for move in moves:
          game.make_move(move)
          t.append(game.normalized_board())
          game.unwind_move()
        results = evaluate_boards(model, game, t)
      if n_games > 1 and len(game.moves) < 6 and rng.random() < eps:
        move = int(rng.choice(moves))
      else:
        max_val = np.max(results)
        best = [moves[i] for i, r in enumerate(results) if np.isclose(r, max_val, atol=1e-6)]
        move = best[0] if n_games == 1 else int(rng.choice(best))
      if n_games == 1:
        scores_str = ", ".join(f"{m}:{r:+.3f}" for r, m in zip(results, moves))
        print(f"Player {game.turn:+d} ({name}) -> col {move}  [{scores_str}]")
      game.make_move(move)
      if winner := game.check_win():
        if n_games == 1:
          print(game)
          print(f"Winner: Player {winner:+d} ({models[winner][0]}) in {len(game.moves)} moves")
        if (winner == 1 and m1_is_p1) or (winner == -1 and not m1_is_p1):
          m1_wins += 1
          if m1_is_p1: m1_as_p1_wins += 1
          else: m1_as_p2_wins += 1
        else:
          m2_wins += 1
          if not m1_is_p1: m2_as_p1_wins += 1
          else: m2_as_p2_wins += 1
        break
    else:
      draws += 1
      if n_games == 1:
        print(game)
        print(f"Draw in {len(game.moves)} moves")

  print(
    f"Matchup ({n_games} games, eps={eps if n_games > 1 else 0.0}): "
    f"{name1} wins {m1_wins}/{n_games} ({100*m1_wins/n_games:.1f}% "
    f"[P1:{m1_as_p1_wins}, P2:{m1_as_p2_wins}]), "
    f"{name2} wins {m2_wins}/{n_games} ({100*m2_wins/n_games:.1f}% "
    f"[P1:{m2_as_p1_wins}, P2:{m2_as_p2_wins}]), "
    f"draws {draws}/{n_games} ({100*draws/n_games:.1f}%)"
  )
  return m1_wins, m2_wins, draws

def run(model_path: str = CONNECT4_MODEL_PATH):
  mcts_sims = int(os.environ.get("C4_MCTS_SIMS", str(Connect4.PLAY_MCTS_SIMS)))
  if ":mcts" in model_path:
    model_path, _, rest = model_path.partition(":mcts")
    mcts_sims = int(rest.lstrip("=")) if rest.lstrip("=") else Connect4.PLAY_MCTS_SIMS
  elif ":greedy" in model_path:
    model_path, _, _ = model_path.partition(":greedy")
    mcts_sims = 0
  model = load_model(model_path)
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, Connect4.HEIGHT, Connect4.WIDTH))))
  if sys.stdin.isatty():
    game = Connect4()
    game = simulate_game(
      Connect4,
      evaluator=make_evaluator(model),
      ask_for_input=True,
      mcts_simulations=mcts_sims,
    )

    print(game)
    print(game.check_win())
    print(game.valid_moves())
    print(evaluate_boards(model, game, [game.board]))
  else:
    for _ in range(100):
      game = simulate_game(Connect4)
      for x in game.unwind_normalized():
        winner, total_moves, move_idx, move, board = x
        if move_idx > 0:
          print(board)
          print(winner, total_moves, move_idx, move)
          results = model(Tensor(board.astype(np.float32).reshape(1, 1, game.HEIGHT, game.WIDTH)))
          y_value = winner*(move_idx/total_moves)
          print(np.array(results.data()).reshape(-1), y_value)
          print("----------------")



def main():
  if len(sys.argv) >= 3 and sys.argv[1] != "train":
    n_games = int(sys.argv[3]) if len(sys.argv) >= 4 else 100
    play_models(sys.argv[1], sys.argv[2], n_games=n_games)
    return
  if not os.path.exists(CONNECT4_MODEL_PATH):
    train()
  if len(sys.argv) > 1 and sys.argv[1] == "train":
    out_path = sys.argv[2] if len(sys.argv) > 2 else CONNECT4_MODEL_PATH
    train()
    if out_path != CONNECT4_MODEL_PATH:
      import shutil
      shutil.copyfile(CONNECT4_MODEL_PATH, out_path)
    return
  model_arg = sys.argv[1] if len(sys.argv) == 2 else CONNECT4_MODEL_PATH
  run(model_arg)

if __name__ == "__main__":
  main()
