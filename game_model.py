from typing import List, Callable
from tinygrad import Tensor, TinyJit, nn, GlobalCounters, Context
from tqdm import trange
from tinygrad.nn.state import safe_save, safe_load, get_state_dict, load_state_dict

import math, os, gzip, tarfile, pickle, sys
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import fetch

from connect4 import Connect4, Connect4Model
from big2 import Big2, format_move

CONNECT4_MODEL_PATH = "connect4.model.safetensors"
GAMES = {
  "connect4": Connect4,
  "big2": Big2,
}


# ---------------------------------------------------------------------------
# Search & Simulation Scaffolding (MCTS + Tactical DFS + Self-Play)
# ---------------------------------------------------------------------------
# Perspective convention used throughout this file and `game.py`:
#   Every board passed to the neural network is "normalized" (`game.normalized_board()`)
#   so that `+1` is the player who JUST made a move, and `-1` is the opponent
#   whose turn is next. Consequently, the model's value output in [-1, +1]
#   always answers: "How good is this board for the player who just moved?"
#   Both Player +1 and Player -1 therefore maximize (`argmax`) the model's score
#   over their candidate moves.

class _MCTSNode:
  """One node in the Monte Carlo Tree Search (MCTS) lookahead tree.
  All values (`value_sum`, `mean_value`, `proven`) are stored from the
  perspective of `self.player_just_moved` (the player who played `self.move`
  to reach this node)."""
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
    # `proven` tracks exact minimax outcomes (+1 forced win, -1 forced loss,
    # 0 draw, or None if not yet proven) so MCTS never wastes simulations or
    # blunders into a line whose exact outcome is already known.
    if is_terminal:
      self.proven = 1 if terminal_winner == player_just_moved else (-1 if terminal_winner == -player_just_moved else 0)
    else:
      self.proven = None

  def mean_value(self) -> float:
    if self.proven is not None:
      return float(self.proven)
    return self.value_sum / self.visits if self.visits > 0 else 0.0

  def ucb_score(self, c_puct: float = 1.4) -> float:
    # Upper Confidence Bound (UCB1): balances exploitation (high `mean_value()`,
    # i.e. moves that look strong so far) against exploration (moves with few
    # `visits` relative to `parent.visits`).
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
  to prove exact win/loss (`+1` / `-1`).

  Why combine MCTS with shallow DFS at the leaves?
  A neural value network evaluated only 1 ply ahead can easily miss that a
  non-terminal move leaves the opponent an immediate winning reply on the next
  turn (a 2-ply event). Checking 1-ply opponent wins upfront (`depth=1`) and
  triggering a 2-ply minimax check (`depth=2`) when the network predicts the
  game is near its end (`end_closeness >= dfs_threshold` or `|value| >= 0.45`)
  gives MCTS exact tactical sharpness at the leaves without needing a deep tree."""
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
      # Before querying the neural net, check if the opponent now has an
      # immediate 1-move win. If so, playing `m` is a proven blunder (`-1`).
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
      # Trigger 2-ply full-width DFS if either the dedicated `end_closeness`
      # logit (`end_c`) or the value magnitude (`|v|`) says the game is near
      # completion. Using a separate `end_c` logit catches sharp/critical
      # positions even when the net is unsure who is winning (`v ~ 0`).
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
    # Save any root candidate moves proven to be forced wins (+1) or losses (-1)
    # onto `game.tactical_samples`. During training, `unwind_normalized()` only
    # sees the single move actually played; recording proven counterfactuals
    # at the root teaches the neural net about the unplayed losing/winning
    # branches too (so it also becomes a stronger 1-ply greedy player).
    if hasattr(game, "tactical_samples"):
      for m, ch in root.children.items():
        if ch.proven in (1, -1):
          game.make_move(m)
          game.tactical_samples.append((game.normalized_board(), float(ch.proven)))
          game.unwind_move()
    remaining_sims = max(0, n_simulations - len(root_moves))
  else:
    remaining_sims = n_simulations

  # `_expand_node_with_dfs` evaluates all children of a node at once in a single
  # batched GPU call, so `eval_budget` counts total leaf evaluations rather than
  # outer loop iterations.
  eval_budget = max(0, n_simulations - len(root_moves)) if evaluator is not None else n_simulations
  for _ in range(remaining_sims):
    if root.proven is not None or eval_budget <= 0:
      break
    node = root
    depth = 0
    # 1. Selection: walk down the tree choosing the child with highest UCB score.
    #    Skip children whose exact outcome (`proven`) is already known unless all
    #    children are proven.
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
        v = -best_ch.mean_value()  # negate because child value is from opponent's perspective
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

    # 3. Backpropagation: walk back up to the root, flipping the sign of `cur_v`
    #    at every level because turns alternate between the two players.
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


def _select_playout_move(game, moves, evaluator=None, mcts_simulations: int = 0, temperature: float = 0.0, record_tactical: bool = True):
  """Selects one move from `moves` on `game` using the active playout strategy
  (non-model random/tactical playout if `evaluator is None and mcts_simulations <= 0`,
  else MCTS or 1-ply greedy with optional softmax `temperature`)."""
  if evaluator is None and mcts_simulations <= 0:
    if len(game.PLAYERS) > 2:
      non_pass = [m for m in moves if m]
      if non_pass:
        weights = np.array([len(m[0]) ** 1.5 for m in non_pass], dtype=np.float64)
        weights /= weights.sum()
        move = non_pass[int(np.random.choice(len(non_pass), p=weights))]
      else:
        move = moves[0]
      cur_p = game.turn
      for m in moves:
        if m and len(m[0]) == len(game.hands[cur_p]):
          move = m
          if record_tactical:
            game.make_move(m)
            win_sc = game.final_scores()[cur_p]
            game.tactical_samples.append((game.observe(player=cur_p), win_sc))
            game.unwind_move()
          break
      return move
    else:
      win = None
      safe_moves = []
      for move in moves:
        game.make_move(move)
        if game.check_win():
          if win is None:
            win = move
          if record_tactical:
            game.tactical_samples.append((game.normalized_board(), 1.0))
        elif _dfs_tactical_solve(game, depth=1) == 1:
          if record_tactical:
            game.tactical_samples.append((game.normalized_board(), -1.0))
        else:
          safe_moves.append(move)
        game.unwind_move()
      if win is not None:
        return win
      if safe_moves and np.random.rand() < 0.7:
        return np.random.choice(safe_moves)
      return np.random.choice(moves)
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
    if temperature > 0:
      decay_move = getattr(game, "TEMP_DECAY_MOVE", 8)
      eff_temp = temperature if len(game.moves) < decay_move else temperature * 0.35
      logits = np.array(results, dtype=np.float64) / eff_temp
      logits -= np.max(logits)
      probs = np.exp(logits)
      probs /= probs.sum()
      return moves[int(np.random.choice(len(moves), p=probs))]
    return moves[int(np.argmax(results))]


def _record_current_endgame_branch(game, branch_depth: int, out_samples: list):
  """Records `(obs_from_mover_pov, y_value, closeness)` ONLY for the branch
  decision move (`depth 1`, at the top of the branch) after the branch has
  finished to game end, so long non-winning rollouts don't flood the buffer."""
  total_moves = len(game.moves)
  if hasattr(game, "final_scores"):
    scores = game.final_scores()
    replayed = [game.unwind_move() for _ in range(branch_depth - 1)]
    move_idx = len(game.moves)
    mover = (game.turn - 1) % len(game.PLAYERS)
    obs = game.observe(player=mover)
    closeness = move_idx / total_moves
    discount = game.closeness_factor(move_idx, total_moves)
    out_samples.append((obs, scores[mover] * discount, closeness))
    for mv in reversed(replayed):
      game.make_move(mv)
  else:
    winner = game.check_win()
    replayed = [game.unwind_move() for _ in range(branch_depth - 1)]
    move_idx = len(game.moves)
    obs = game.normalized_board()
    norm_w = winner if move_idx % 2 == 1 else -winner
    closeness = move_idx / total_moves
    discount = game.closeness_factor(move_idx, total_moves)
    out_samples.append((obs, norm_w * discount, closeness))
    for mv in reversed(replayed):
      game.make_move(mv)


def _explore_endgame_branches(game, k_remaining: int, branch_depth: int, evaluator, mcts_simulations: int, temperature: float, out_samples: list):
  """Exhaustively branches over all legal moves for `k_remaining` plies from
  the rewound pre-terminal state `S_{T-1-K}`.

  Why do we need Endgame Rewind & K-Ply Branching?
  In normal trajectory training (`unwind_normalized()`), the replay buffer only
  ever sees the SINGLE move that was actually played at each turn.
  Consider the classic Big 2 endgame scenario we observed in the UI:
  - The next player (`Next`) is down to 1 card (say `2D`), and the current
    player (`Me`) holds both a low single (`6S`) and a high single (`2C`) or a
    Pair (`8D 8H`).
  - Throughout 95% of the game (midgame), playing low garbage (`6S`) and keeping
    high cards (`2C`) in `My Hand (ch 0)` is the right strategy, so the neural
    network strongly learns: "keeping high cards in `ch 0` = good".
  - When `Me` plays `6S` at turn `T-1` and `Next` immediately wins at turn `T`,
    a single linear unwind only records that `(played 6S -> lost with -0.20)`.
    It NEVER shows the network what would have happened on that exact same board
    if `Me` had played `2C` or `8D 8H` instead (where `Next` is forced to pass,
    the game continues, and `Me` sheds several more cards for `+0.05`!).
  - Without seeing those counterfactual siblings side-by-side from the same
    board, the network cannot easily learn the endgame exception ("when `Next`
    has 1 card left, sacrifice your high card / play a multi-card combo to stop
    them from going out").

  How it works (100% game-agnostic, using only the `Game` interface):
  1. Once a game ends at move `T`, `simulate_game` rewinds `K + 1` moves (undoing
     the winning move at `T` plus `K` prior moves) back to `S_{T-1-K}`.
  2. From `S_{T-1-K}`, `_explore_endgame_branches` tries EVERY legal move for
     `K` plies (`k_remaining = K -> 0`).
  3. If a branch ends the game at depth <= K, its outcome is recorded immediately.
  4. If a branch reaches depth K (`k_remaining == 0`) and the game is still not
     over, we STOP branching and simply roll out ONE single game to completion
     from that state using the exact same playout strategy (`_select_playout_move`),
     without triggering another K-ply rewind."""
  if game.is_over():
    _record_current_endgame_branch(game, branch_depth, out_samples)
    return
  if k_remaining <= 0:
    # Stop branching: play out this single branch to game end using the same strategy
    rollout_len = 0
    while r_moves := game.valid_moves():
      mv = _select_playout_move(
        game, r_moves, evaluator=evaluator, mcts_simulations=mcts_simulations,
        temperature=temperature, record_tactical=False
      )
      game.make_move(mv)
      rollout_len += 1
      if game.is_over():
        break
    _record_current_endgame_branch(game, branch_depth + rollout_len, out_samples)
    for _ in range(rollout_len):
      game.unwind_move()
    return

  for m in game.valid_moves():
    game.make_move(m)
    _explore_endgame_branches(
      game, k_remaining - 1, branch_depth + 1,
      evaluator, mcts_simulations, temperature, out_samples
    )
    game.unwind_move()


def simulate_game(games_cls, evaluator=None, ask_for_input=False, mcts_simulations: int = 0, temperature: float = 0.0, endgame_rewind_depth: int = 0):
  game = games_cls()
  game.endgame_samples = []
  human_player = 0 if len(game.PLAYERS) > 2 else 1
  while moves := game.valid_moves():
    if ask_for_input and game.turn == human_player:
      print(game)
      if evaluator is None and mcts_simulations <= 0:
        if len(game.PLAYERS) > 2:
          for idx_m, m in enumerate(moves):
            print(f"  [{idx_m}] {format_move(m)}")
          move = moves[int(input("Enter move index: "))]
        else:
          move = int(input("Enter move: "))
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
        if evaluator is not None and len(game.PLAYERS) == 2:
          print(evaluator(game, [game.board]))
          print(evaluator(game, [-game.board]))
        if len(game.PLAYERS) > 2:
          for idx_m, (r, m) in enumerate(zip(results, moves)):
            print(f"  [{idx_m:2d}] {r:+.4f}  {format_move(m)}")
          move = moves[int(input("Enter move index: "))]
        else:
          for x in zip(results, moves):
            print(x)
          move = int(input("Enter move: "))
    else:
      if ask_for_input:
        if mcts_simulations > 0:
          results = mcts_evaluate_moves(game, evaluator=evaluator, n_simulations=mcts_simulations)
        else:
          t = []
          for move in moves:
            game.make_move(move)
            t.append(game.normalized_board())
            game.unwind_move()
          results = evaluator(game, t)
        move = moves[int(np.argmax(results))]
        if len(game.PLAYERS) > 2:
          print(f"P{game.turn} AI plays: {format_move(move)} (score {np.max(results):+.4f})")
        else:
          for x in zip(results, moves):
            print(x)
          print(f"AI moves: {move}")
      else:
        move = _select_playout_move(
          game, moves, evaluator=evaluator, mcts_simulations=mcts_simulations,
          temperature=temperature, record_tactical=True
        )

    game.make_move(move)
    if game.is_over():
      break

  # Once the main game finishes (and only at the top-level `simulate_game`,
  # never recursively inside `_explore_endgame_branches`), rewind `K + 1` plies
  # (undoing the winning move plus `K` prior moves) and exhaustively branch `K`
  # plies deep so the model sees all counterfactual choices at the critical
  # pre-terminal turns!
  if not ask_for_input and endgame_rewind_depth > 0 and game.is_over() and len(game.moves) > endgame_rewind_depth:
    rewind_count = endgame_rewind_depth + 1
    saved_tail = [game.unwind_move() for _ in range(rewind_count)]
    _explore_endgame_branches(
      game,
      k_remaining=endgame_rewind_depth,
      branch_depth=0,
      evaluator=evaluator,
      mcts_simulations=mcts_simulations,
      temperature=temperature,
      out_samples=game.endgame_samples,
    )
    # Restore the original main game's final moves so `game.unwind_normalized()`
    # still unwinds the original completed game as usual
    for mv in reversed(saved_tail):
      game.make_move(mv)

  return game


def simulate_games_batched_1ply(games_cls, n_games: int, model, temperature: float = 0.0, endgame_rewind_depth: int = 0):
  """Simulates `n_games` 1-ply self-play games in lockstep, batching candidate
  board evaluations across all active games into fixed-size (`128`) `@TinyJit`
  GPU calls (~7x faster than simulating 1 game at a time)."""
  if n_games <= 1:
    return [simulate_game(games_cls, evaluator=make_evaluator(model), mcts_simulations=0, temperature=temperature, endgame_rewind_depth=endgame_rewind_depth)]
  game_in_ch = getattr(games_cls, "IN_CHANNELS", 1)
  in_ch = getattr(model, "in_channels", game_in_ch)
  batch_cap = 128
  if not hasattr(model, "_jit_eval_128"):
    def _eval_128(x: Tensor) -> Tensor:
      with Context(TRAINING=0):
        return model(x)
    model._jit_eval_128 = TinyJit(_eval_128)

  games = [games_cls() for _ in range(n_games)]
  for g in games:
    g.endgame_samples = []
  active = list(games)
  buf = np.zeros((batch_cap, in_ch, games_cls.HEIGHT, games_cls.WIDTH), dtype=np.float32)
  ev = make_evaluator(model)

  while active:
    pending = []
    for g in list(active):
      moves = g.valid_moves()
      if not moves:
        active.remove(g)
      else:
        pending.append((g, moves))

    idx = 0
    while idx < len(pending):
      count = 0
      slices = []
      while idx < len(pending) and count + len(pending[idx][1]) <= batch_cap:
        g, moves = pending[idx]
        start = count
        for mv in moves:
          g.make_move(mv)
          obs = g.normalized_board()
          buf[count] = obs[:in_ch] if in_ch < game_in_ch else obs
          g.unwind_move()
          count += 1
        slices.append((g, moves, start, count))
        idx += 1

      if not slices:
        g, moves = pending[idx]
        idx += 1
        move = _select_playout_move(g, moves, evaluator=ev, mcts_simulations=0, temperature=temperature, record_tactical=False)
        g.make_move(move)
        if g.is_over():
          active.remove(g)
        continue

      scores_all = np.array(model._jit_eval_128(Tensor(buf)).data()).reshape(batch_cap, -1)[:, 0]
      for g, moves, s, e in slices:
        res = scores_all[s:e]
        if temperature > 0:
          decay_move = getattr(g, "TEMP_DECAY_MOVE", 8)
          eff_temp = temperature if len(g.moves) < decay_move else temperature * 0.35
          logits = np.array(res, dtype=np.float64) / eff_temp
          logits -= np.max(logits)
          probs = np.exp(logits)
          probs /= probs.sum()
          move = moves[int(np.random.choice(len(moves), p=probs))]
        else:
          move = moves[int(np.argmax(res))]
        g.make_move(move)
        if g.is_over():
          active.remove(g)

  if endgame_rewind_depth > 0:
    for g in games:
      if g.is_over() and len(g.moves) > endgame_rewind_depth:
        rewind_count = endgame_rewind_depth + 1
        saved_tail = [g.unwind_move() for _ in range(rewind_count)]
        _explore_endgame_branches(
          g, k_remaining=endgame_rewind_depth, branch_depth=0,
          evaluator=None, mcts_simulations=0, temperature=temperature,
          out_samples=g.endgame_samples,
        )
        for mv in reversed(saved_tail):
          g.make_move(mv)
  return games

class BoardGameModel:
  """Default generic 2D convolutional model for grid games that have not yet
  defined their own custom model class."""
  def __init__(self, height=4, width=13, in_channels=1, c1=24, c2=48, c3=48, h=48, out_dim=2, flat_dim=None):
    self.in_channels = in_channels
    self.out_dim = out_dim
    if flat_dim is None:
      fh, fw = max(1, height - 3), max(1, width - 3)
      flat_dim = c3 * fh * fw
    self.layers: List[Callable[[Tensor], Tensor]] = [
      nn.Conv2d(in_channels, c1, 2), Tensor.relu,
      nn.Conv2d(c1, c2, 2), Tensor.relu,
      nn.Conv2d(c2, c3, 2), Tensor.relu,
      nn.BatchNorm2d(c3),
      lambda x: x.flatten(1),
      nn.Linear(flat_dim, h),
      Tensor.relu,
      nn.Linear(h, out_dim),
      ]

  def __call__(self, x:Tensor) -> Tensor: return x.sequential(self.layers)

  def print_layer_shapes(self, x:Tensor):
    for i in range(len(self.layers)):
      print(x.sequential(self.layers[:i+1]).shape)


def load_model(path: str, game_cls=Connect4):
  if not os.path.exists(path) and os.path.exists(f"{path}.model.safetensors"):
    path = f"{path}.model.safetensors"
  elif not os.path.exists(path) and os.path.exists(f"{path}.safetensors"):
    path = f"{path}.safetensors"
  state_dict = safe_load(path)
  if hasattr(game_cls, "load_model_from_state_dict"):
    return game_cls.load_model_from_state_dict(state_dict)
  # Backward-compatibility shim for `out_dim` (introduced in commit 42c65ff when
  # adding the 2nd `end_closeness` output logit alongside `value`).
  out_dim = state_dict["layers.10.weight"].shape[0]
  in_ch = getattr(game_cls, "IN_CHANNELS", 1)
  model = BoardGameModel(height=game_cls.HEIGHT, width=game_cls.WIDTH, in_channels=in_ch, out_dim=out_dim)
  load_state_dict(model, state_dict)
  return model

def _raw_evaluate_boards(model, game, boards):
  # `@TinyJit` compiles the forward pass into a reusable Metal/CPU kernel, but
  # requires a fixed input tensor shape. Since a game turn has at most
  # `max_moves` valid moves (`7` in Connect 4), we pad small batches to
  # `(max_moves, C, H, W)` so all single-node evaluations share one compiled JIT
  # kernel (~45x faster than un-JITted calls).
  # `Context(TRAINING=0)` ensures `BatchNorm2d` uses running statistics rather
  # than normalizing across the padded batch during self-play inside `train()`.
  n = len(boards)
  game_in_ch = getattr(game, "IN_CHANNELS", 1)
  in_ch = getattr(model, "in_channels", game_in_ch)
  max_moves = getattr(game, "MAX_MOVES", game.HEIGHT * game.WIDTH)
  arr = np.asarray(boards, dtype=np.float32).reshape(n, game_in_ch, game.HEIGHT, game.WIDTH)
  if in_ch < game_in_ch:
    arr = arr[:, :in_ch, :, :]
  if n <= max_moves:
    if not hasattr(model, "_jit_eval"):
      def _eval_fn(x: Tensor) -> Tensor:
        with Context(TRAINING=0):
          return model(x)
      model._jit_eval = TinyJit(_eval_fn)
    padded = np.zeros((max_moves, in_ch, game.HEIGHT, game.WIDTH), dtype=np.float32)
    padded[:n] = arr
    out = np.array(model._jit_eval(Tensor(padded)).data()).reshape(max_moves, -1)[:n]
  else:
    with Context(TRAINING=0):
      t = Tensor(arr)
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

def train(game_cls=Connect4, out_path: str = None, resume_from: str = None):
  game_in_ch = getattr(game_cls, "IN_CHANNELS", 1)
  in_ch = int(os.environ.get("GMAI_IN_CHANNELS", str(game_in_ch)))
  if hasattr(game_cls, "make_model"):
    try:
      model = game_cls.make_model(in_channels=in_ch)
    except TypeError:
      model = game_cls.make_model()
  else:
    model = BoardGameModel(height=game_cls.HEIGHT, width=game_cls.WIDTH, in_channels=in_ch, out_dim=2)

  model_path = out_path if out_path is not None else getattr(game_cls, "MODEL_PATH", CONNECT4_MODEL_PATH)
  resume_spec = resume_from or os.environ.get("GMAI_RESUME", "")
  if resume_spec:
    res_path = model_path if resume_spec.lower() in ("1", "true", "yes") else resume_spec
    if not os.path.exists(res_path) and os.path.exists(f"{res_path}.model.safetensors"):
      res_path = f"{res_path}.model.safetensors"
    elif not os.path.exists(res_path) and os.path.exists(f"{res_path}.safetensors"):
      res_path = f"{res_path}.safetensors"
    sd = safe_load(res_path)
    ckpt_in_ch = sd["layers.0.weight"].shape[1]
    if ckpt_in_ch != in_ch and ckpt_in_ch < in_ch:
      w0_old = sd["layers.0.weight"].numpy()
      w0_new = np.zeros((w0_old.shape[0], in_ch, w0_old.shape[2], w0_old.shape[3]), dtype=np.float32)
      w0_new[:, :ckpt_in_ch] = w0_old
      sd["layers.0.weight"] = Tensor(w0_new)
    load_state_dict(model, sd)
    print(f"Resumed weights from {res_path} (checkpoint in_channels={ckpt_in_ch} -> model in_channels={in_ch})")

  model.print_layer_shapes(Tensor(np.zeros((1, in_ch, game_cls.HEIGHT, game_cls.WIDTH))))
  opt = nn.optim.Adam(nn.state.get_parameters(model), lr=2e-3)
  ev = make_evaluator(model)

  @TinyJit
  def _jit_step(X_t: Tensor, Y_t: Tensor) -> Tensor:
    with Context(TRAINING=1):
      opt.zero_grad()
      diff = model(X_t) - Y_t
      loss = (diff[:, 0].square().mean() + 0.25 * diff[:, 1].square().mean()).backward()
      opt.step()
      return loss

  train_mcts_sims = int(os.environ.get("GMAI_TRAIN_MCTS_SIMS", str(game_cls.TRAIN_MCTS_SIMS)))
  train_temp = float(os.environ.get("GMAI_TRAIN_TEMP", str(game_cls.TRAIN_TEMPERATURE)))
  buffer_cap = int(os.environ.get("GMAI_BUFFER_CAP", str(game_cls.TRAIN_BUFFER_CAP)))
  updates_per_step = int(os.environ.get("GMAI_UPDATES_PER_STEP", str(game_cls.TRAIN_UPDATES_PER_STEP)))
  batch_size = int(os.environ.get("GMAI_BATCH_SIZE", str(getattr(game_cls, "TRAIN_BATCH_SIZE", 512))))
  parallel_selfplay = int(os.environ.get("GMAI_PARALLEL_SELFPLAY", str(getattr(game_cls, "TRAIN_PARALLEL_SELFPLAY", 4))))
  prewarm_games = int(os.environ.get("GMAI_PREWARM_GAMES", str(game_cls.TRAIN_PREWARM_GAMES)))
  rewind_depth = int(os.environ.get("GMAI_ENDGAME_REWIND", str(getattr(game_cls, "ENDGAME_REWIND_DEPTH", 1))))

  # Rolling Replay Buffer (`X_buf`, `Y_buf`):
  # Why use a replay buffer instead of training only on the games just played in
  # the current `train_step()`?
  # 1. Prevents "catastrophic forgetting": positions from a single game are
  #    heavily correlated (e.g. if a game stays in columns 2..4, training only on
  #    that game overwrites weights needed to block threats in column 0 or 6).
  #    Sampling mini-batches uniformly from a large buffer of past games keeps
  #    every gradient step balanced across the whole board.
  # 2. GPU utilization & sample efficiency: simulating an MCTS game on the CPU
  #    takes ~100x longer than one GPU gradient step (`_jit_step`). Retaining
  #    boards in a buffer lets us run multiple fast GPU updates (`updates_per_step`)
  #    per simulated game instead of throwing each game away after one update.
  X_buf = np.zeros((buffer_cap, in_ch, game_cls.HEIGHT, game_cls.WIDTH), dtype=np.float32)
  Y_buf = np.zeros((buffer_cap, 2), dtype=np.float32)
  buf_state = [0, 0]  # [write_ptr, current_size]

  def _append_game(game):
    xs, ys = [], []
    # `unwind_normalized()` walks backward from the final move (`move_idx == total_moves`)
    # to the first move (`move_idx == 1`), normalizing each board so the player
    # who just moved is +1.
    # Discounting the label by `closeness = move_idx / total_moves` assigns
    # strong +/-1 targets to the decisive moves at the end of the game and softer
    # targets near 0 to early opening moves whose connection to the final outcome
    # is noisy.
    # Note: we augment boards via `game.symmetries(board)` (left-right reflection
    # in Connect 4), NOT by negating the board (`-board`). Negating a normalized
    # board swaps +1 and -1, which violates turn parity and, on terminal boards,
    # creates impossible states where -1 already has 4-in-a-row after +1 moved.
    for x in game.unwind_normalized():
      winner, total_moves, move_idx, move, board = x
      if move_idx > 0:
        closeness = move_idx / total_moves
        discount = game.closeness_factor(move_idx, total_moves)
        y_value = winner * discount
        target = (y_value, closeness)
        # Oversample the last 2 plies (`total_moves - move_idx <= 1`):
        # - `move_idx == total_moves` is the winning move (+1.0).
        # - `move_idx == total_moves - 1` is the opponent's prior move that
        #   failed to block the threat (labeled near -1.0).
        # Emphasizing these two plies teaches the net to both take wins and
        # penalize leaving an unblocked threat.
        repeat = 5 if total_moves - move_idx <= 1 else 1
        for _ in range(repeat):
          for sym_b in game.symmetries(board):
            xs.append(sym_b)
            ys.append(target)
    for t_board, t_y in getattr(game, "tactical_samples", ()):
      for sym_b in game.symmetries(t_board):
        xs.append(sym_b)
        ys.append((t_y, 1.0))
    for e_board, e_y, e_close in getattr(game, "endgame_samples", ()):
      for sym_b in game.symmetries(e_board):
        xs.append(sym_b)
        ys.append((e_y, e_close))
    if not xs:
      return
    x_arr = np.array(xs, dtype=np.float32).reshape(-1, game_in_ch, game_cls.HEIGHT, game_cls.WIDTH)
    if in_ch < game_in_ch:
      x_arr = x_arr[:, :in_ch, :, :]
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

  # Pre-warm the replay buffer before step 0 so early mini-batches are drawn
  # from a diverse pool of thousands of boards rather than overfitting to the
  # first 1-2 games. When resuming from a checkpoint (`resume_spec`), mix
  # model self-play into the prewarm pool so the resumed weights aren't
  # initially trained on 100% random playouts.
  if resume_spec and train_mcts_sims <= 0 and parallel_selfplay > 1:
    n_batches = max(1, prewarm_games // (2 * parallel_selfplay))
    for _ in range(n_batches):
      for g in simulate_games_batched_1ply(
        game_cls, parallel_selfplay, model,
        temperature=train_temp, endgame_rewind_depth=rewind_depth,
      ):
        _append_game(g)
      for _ in range(parallel_selfplay):
        _append_game(simulate_game(game_cls, endgame_rewind_depth=rewind_depth))
  else:
    for _ in range(prewarm_games):
      _append_game(simulate_game(game_cls, endgame_rewind_depth=rewind_depth))

  def train_step() -> Tensor:
    # Mix online self-play (batched across `parallel_selfplay` games when
    # `train_mcts_sims == 0` so candidate evaluations fill a 128-board GPU batch)
    # with fast non-model playouts (which maintain broad random/endgame coverage).
    if train_mcts_sims <= 0 and parallel_selfplay > 1:
      for g in simulate_games_batched_1ply(
        game_cls, parallel_selfplay, model,
        temperature=train_temp, endgame_rewind_depth=rewind_depth,
      ):
        _append_game(g)
      for _ in range(parallel_selfplay):
        _append_game(simulate_game(game_cls, endgame_rewind_depth=rewind_depth))
    else:
      _append_game(simulate_game(
        game_cls,
        evaluator=ev,
        mcts_simulations=train_mcts_sims,
        temperature=train_temp,
        endgame_rewind_depth=0,
      ))
      for _ in range(2):
        _append_game(simulate_game(game_cls, endgame_rewind_depth=rewind_depth))

    sz = buf_state[1]
    loss = None
    for _ in range(updates_per_step):
      idx = np.random.randint(0, sz, size=batch_size)
      loss = _jit_step(Tensor(X_buf[idx]), Tensor(Y_buf[idx]))
    return loss

  train_steps = int(os.environ.get("GMAI_TRAIN_STEPS", str(game_cls.TRAIN_STEPS)))
  for i in (t:=trange(train_steps)):
    GlobalCounters.reset()   # NOTE: this makes it nice for DEBUG=2 timing
    loss = train_step()
    print(loss.item())
    t.set_description(f"loss: {loss.item():6.2f}")
    if (i + 1) % 500 == 0:
      safe_save(get_state_dict(model), model_path)

  safe_save(get_state_dict(model), model_path)

def play_models(model1_path: str, model2_path: str, n_games: int = 100, eps: float = 0.1, seed: int = 0, game_cls=Connect4):
  """Loads two models and plays `n_games` games of `game_cls` between them,
  alternating which model plays first (Player +1) and which plays second
  (Player -1).

  Either model argument may optionally include a `:mcts` or `:mcts=<N>` suffix
  (e.g. `orig_orig_fixed:mcts=40` vs `both_fixed`) to evaluate that model with
  MCTS instead of 1-ply greedy evaluation. Returns `(m1_wins, m2_wins, draws)`."""
  def _parse_spec(spec: str):
    if ":mcts" in spec:
      base, _, rest = spec.partition(":mcts")
      sims = int(rest.lstrip("=")) if rest.lstrip("=") else int(os.environ.get("GMAI_MCTS_SIMS", str(game_cls.PLAY_MCTS_SIMS)))
      return spec, load_model(base, game_cls=game_cls), sims
    return spec, load_model(spec, game_cls=game_cls), 0

  name1, m1, sims1 = _parse_spec(model1_path)
  name2, m2, sims2 = _parse_spec(model2_path)
  rng = np.random.default_rng(seed)
  m1_wins, m2_wins, draws = 0, 0, 0
  m1_as_p1_wins, m1_as_p2_wins = 0, 0
  m2_as_p1_wins, m2_as_p2_wins = 0, 0

  if len(game_cls.PLAYERS) > 2:
    # Multi-player arena (e.g. 4-player Big 2): 2 seats use `model1_path` and
    # 2 seats use `model2_path`, rotating seats across `n_games` so seat/deal
    # advantage cancels out. Tracks true zero-sum net `$:` (`+$total_pen` for
    # the winner, `-$pen[p]` for each loser, so `m1_dollars + m2_dollars == 0`).
    m1_dollars, m2_dollars = 0, 0
    m1_score_sum, m2_score_sum = 0.0, 0.0
    for g_idx in range(n_games):
      m1_seats = {0, 2} if (g_idx % 2 == 0) else {1, 3}
      game = game_cls()
      while moves := game.valid_moves():
        is_m1 = (game.turn in m1_seats)
        name, model, sims = (name1, m1, sims1) if is_m1 else (name2, m2, sims2)
        t = []
        for move in moves:
          game.make_move(move)
          t.append(game.normalized_board())
          game.unwind_move()
        results = evaluate_boards(model, game, t)
        if n_games > 1 and len(game.moves) < 4 and rng.random() < eps:
          move = moves[int(rng.integers(0, len(moves)))]
        else:
          max_val = np.max(results)
          best = [moves[i] for i, r in enumerate(results) if np.isclose(r, max_val, atol=1e-6)]
          move = best[0] if n_games == 1 else best[int(rng.integers(0, len(best)))]
        if n_games == 1:
          print(f"P{game.turn} ({name}) -> {format_move(move)} (score {np.max(results):+.3f})")
        game.make_move(move)
        if game.is_over():
          w = game.check_win()
          scores = game.final_scores()
          pens = game.raw_penalties() if hasattr(game, "raw_penalties") else {p: 0 for p in game.PLAYERS}
          total_pen = sum(pens.values())
          for p in game.PLAYERS:
            delta = total_pen if p == w else -pens[p]
            if p in m1_seats:
              m1_dollars += delta
              m1_score_sum += scores[p]
            else:
              m2_dollars += delta
              m2_score_sum += scores[p]
          if w in m1_seats:
            m1_wins += 1
          else:
            m2_wins += 1
          if n_games == 1:
            print(game)
            print(f"Winner: P{w} ({name1 if w in m1_seats else name2}) | Penalties: {pens}")
          break
    m1_avg_d = m1_dollars / (2 * n_games)
    m2_avg_d = m2_dollars / (2 * n_games)
    print(
      f"Matchup ({n_games} games, 2v2 seats): "
      f"{name1} $: {m1_dollars:+d} ({m1_avg_d:+.2f}/seat, wins={m1_wins}/{n_games}), "
      f"{name2} $: {m2_dollars:+d} ({m2_avg_d:+.2f}/seat, wins={m2_wins}/{n_games})"
    )
    return m1_dollars, m2_dollars, draws

  for g_idx in range(n_games):
    m1_is_p1 = (g_idx % 2 == 0)
    models = {
      1: (name1, m1, sims1) if m1_is_p1 else (name2, m2, sims2),
      -1: (name2, m2, sims2) if m1_is_p1 else (name1, m1, sims1),
    }
    game = game_cls()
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

def run(model_path: str = None, game_cls=Connect4):
  if model_path is None:
    model_path = getattr(game_cls, "MODEL_PATH", CONNECT4_MODEL_PATH)
  mcts_sims = int(os.environ.get("GMAI_MCTS_SIMS", str(game_cls.PLAY_MCTS_SIMS)))
  if ":mcts" in model_path:
    model_path, _, rest = model_path.partition(":mcts")
    mcts_sims = int(rest.lstrip("=")) if rest.lstrip("=") else game_cls.PLAY_MCTS_SIMS
  elif ":greedy" in model_path:
    model_path, _, _ = model_path.partition(":greedy")
    mcts_sims = 0
  model = load_model(model_path, game_cls=game_cls)
  game_in_ch = getattr(game_cls, "IN_CHANNELS", 1)
  in_ch = getattr(model, "in_channels", game_in_ch)
  model.print_layer_shapes(Tensor(np.zeros((1, in_ch, game_cls.HEIGHT, game_cls.WIDTH))))
  if sys.stdin.isatty():
    game = simulate_game(
      game_cls,
      evaluator=make_evaluator(model),
      ask_for_input=True,
      mcts_simulations=mcts_sims,
    )

    print(game)
    print(f"Winner: {game.check_win()}")
    if hasattr(game, "final_scores"):
      print(f"Final scores: {game.final_scores()}")
  else:
    for _ in range(20):
      game = simulate_game(game_cls)
      for x in game.unwind_normalized():
        winner, total_moves, move_idx, move, board = x
        if move_idx > 0:
          b_slice = board[:in_ch] if in_ch < game_in_ch else board
          results = model(Tensor(b_slice.astype(np.float32).reshape(1, in_ch, game.HEIGHT, game.WIDTH)))
          discount = game.closeness_factor(move_idx, total_moves)
          y_value = winner * discount
          print(np.array(results.data()).reshape(-1), y_value)
          print("----------------")


def main():
  args = sys.argv[1:]
  game_cls = Connect4
  if args and args[0].lower() in GAMES:
    game_cls = GAMES[args[0].lower()]
    args = args[1:]

  default_model_path = getattr(game_cls, "MODEL_PATH", CONNECT4_MODEL_PATH)

  if len(args) >= 2 and args[0] != "train":
    n_games = int(args[2]) if len(args) >= 3 else 100
    play_models(args[0], args[1], n_games=n_games, game_cls=game_cls)
    return
  if not os.path.exists(default_model_path) and not args:
    train(game_cls=game_cls, out_path=default_model_path)
  if len(args) >= 1 and args[0] == "train":
    out_path = args[1] if len(args) >= 2 else default_model_path
    resume_arg = args[2] if len(args) >= 3 else None
    train(game_cls=game_cls, out_path=out_path, resume_from=resume_arg)
    return
  model_arg = args[0] if len(args) == 1 else default_model_path
  run(model_arg, game_cls=game_cls)

if __name__ == "__main__":
  main()
