from typing import List, Callable
from tinygrad import Tensor, TinyJit, nn, GlobalCounters, Context
from tqdm import trange
from tinygrad.nn.state import safe_save, safe_load, get_state_dict, load_state_dict

import os, gzip, tarfile, pickle, sys
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import fetch

from connect4 import Connect4, simulate_game

CONNECT4_MODEL_PATH = "connect4.model.safetensors"

class MNistModel:
  def __init__(self):
    self.layers: List[Callable[[Tensor], Tensor]] = [
      nn.Conv2d(1, 32, 5), Tensor.relu,
      nn.Conv2d(32, 32, 5), Tensor.relu,
      nn.BatchNorm2d(32), Tensor.max_pool2d,
      nn.Conv2d(32, 64, 3), Tensor.relu,
      nn.Conv2d(64, 64, 3), Tensor.relu,
      nn.BatchNorm2d(64), Tensor.max_pool2d,
      lambda x: x.flatten(1), nn.Linear(576, 10)]

  def __call__(self, x:Tensor) -> Tensor: return x.sequential(self.layers)

class Connect4Model:
  def __init__(self, c1=24, c2=48, c3=48, h=48, pool=False, h_relu=True):
    self.layers: List[Callable[[Tensor], Tensor]] = [
      nn.Conv2d(1, c1, 2), Tensor.relu,
      nn.Conv2d(c1, c2, 2), Tensor.relu,
      nn.Conv2d(c2, c3, 2), Tensor.relu,
      nn.BatchNorm2d(c3),
      *([Tensor.max_pool2d] if pool else []),
      lambda x: x.flatten(1),
      nn.Linear(c3 * (1 * 2 if pool else 3 * 4), h),
      *([Tensor.relu] if h_relu else []),
      nn.Linear(h, 1),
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
  # With max_pool2d, the first Linear is at layers.9; without max_pool2d, it is at layers.8
  pool = "layers.8.weight" not in state_dict
  lin1_key = "layers.9.weight" if pool else "layers.8.weight"
  h = state_dict[lin1_key].shape[0]
  h_relu = "layers.10.weight" in state_dict and not pool
  model = Connect4Model(c1=c1, c2=c2, c3=c3, h=h, pool=pool, h_relu=h_relu)
  load_state_dict(model, state_dict)
  return model

def evaluate_boards(model, game, boards):
  t = Tensor(np.array(boards).reshape(-1, 1, game.HEIGHT, game.WIDTH).astype(np.float32))
  return np.array(model(t).data()).reshape(-1)

def _win_at(board, r, c):
  """Would the stone just placed at (r, c) complete a four? Same rules as
  Connect4.check_win (horizontal/vertical/both diagonals through the last
  played cell), but O(1) per move instead of a full-board rescan."""
  v = board[r, c]
  for di, dj in ((0, 1), (1, 0), (1, 1), (1, -1)):
    cnt, i, j = 1, r + di, c + dj
    while 0 <= i < 6 and 0 <= j < 7 and board[i, j] == v:
      cnt += 1; i += di; j += dj
    i, j = r - di, c - dj
    while 0 <= i < 6 and 0 <= j < 7 and board[i, j] == v:
      cnt += 1; i -= di; j -= dj
    if cnt >= 4:
      return True
  return False

def _fast_playout(rng):
  """One random game to completion with numpy, replicating Connect4 rules.
  Returns (final board, winner, move list). ~40x faster than simulate_game
  because draws are rare (~9% of games) and thousands of playouts are
  needed; the move list exists so the consistency check below can replay the
  exact game through Connect4 (stone colors depend on move order)."""
  board = np.zeros((6, 7)); player = 1; winner = 0; moves = []
  while (board[0] == 0).any():
    col = int(rng.integers(0, 7))
    if board[0, col] != 0:
      continue
    r = 5
    while board[r, col] != 0:
      r -= 1
    board[r, col] = player
    moves.append(col)
    if _win_at(board, r, col):
      winner = player
      break
    player = -player
  return board, winner, moves

# one-time consistency check: the fast playouter must agree with Connect4
_b, _w, _moves = _fast_playout(np.random.default_rng(0))
_g = Connect4()
for _c in _moves:
  _g.make_move(_c)
assert (_g.board == _b).all() and _g.check_win() == _w, \
  "_fast_playout diverged from Connect4 rules"

def _has_immediate_win(board, player):
  """Returns a column index that immediately completes a 4-in-a-row for
  `player`, or None if no such move exists."""
  for col in range(7):
    if board[0, col] != 0:
      continue
    r = 5
    while board[r, col] != 0:
      r -= 1
    board[r, col] = player
    won = _win_at(board, r, col)
    board[r, col] = 0
    if won:
      return col
  return None

def generate_training_data(n_games=2500, seed=0):
  """Generates normalized board positions and value targets from fast playouts.
  All boards are normalized so the player who just moved is +1 and the player
  to move next is -1 (matching `unwind_normalized` and `simulate_game`).

  In addition to full game trajectories labeled with `winner * (move_idx / total_moves)`,
  candidate moves at each step that immediately win (+1) or leave the opponent
  an unblocked 1-ply win (-1) are explicitly recorded so the greedy evaluator
  learns both to take winning moves and to block opponent 3-in-a-row threats."""
  rng = np.random.default_rng(seed)
  X_all, Y_all = [], []
  for _ in range(n_games):
    board = np.zeros((6, 7))
    player = 1
    winner = 0
    history = []
    while (board[0] == 0).any():
      valid = [c for c in range(7) if board[0, c] == 0]
      for c in valid:
        r = 5
        while board[r, c] != 0:
          r -= 1
        board[r, c] = player
        norm_b = board.copy() if player == 1 else -board.copy()
        if _win_at(board, r, c):
          X_all.append(norm_b); Y_all.append(1.0)
          X_all.append(norm_b[:, ::-1]); Y_all.append(1.0)
        elif _has_immediate_win(board, -player) is not None:
          X_all.append(norm_b); Y_all.append(-1.0)
          X_all.append(norm_b[:, ::-1]); Y_all.append(-1.0)
        board[r, c] = 0

      win_col = _has_immediate_win(board, player)
      if win_col is not None:
        col = win_col
      else:
        block_col = _has_immediate_win(board, -player)
        if block_col is not None and rng.random() < 0.7:
          col = block_col
        else:
          col = valid[int(rng.integers(0, len(valid)))]
      r = 5
      while board[r, col] != 0:
        r -= 1
      board[r, col] = player
      history.append(board.copy())
      if _win_at(board, r, col):
        winner = player
        break
      player = -player

    total_moves = len(history)
    for move_idx, b in enumerate(history, 1):
      norm_board = b if move_idx % 2 == 1 else -b
      norm_winner = winner if move_idx % 2 == 1 else -winner
      y_value = norm_winner * (move_idx / total_moves)
      X_all.append(norm_board); Y_all.append(y_value)
      X_all.append(norm_board[:, ::-1]); Y_all.append(y_value)

  X_arr = np.array(X_all, dtype=np.float32).reshape(-1, 1, Connect4.HEIGHT, Connect4.WIDTH)
  Y_arr = np.array(Y_all, dtype=np.float32).reshape(-1, 1)
  return X_arr, Y_arr

def train():
  model = Connect4Model()
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, Connect4.HEIGHT, Connect4.WIDTH))))
  opt = nn.optim.Adam(nn.state.get_parameters(model), lr=2e-3)

  X_pool, Y_pool = generate_training_data(2500)
  print(f"training position pool: {len(X_pool)} samples")

  @TinyJit
  def train_step(X_train: Tensor, Y_train: Tensor) -> Tensor:
    with Context(TRAINING=1):
      opt.zero_grad()
      loss = (model(X_train) - Y_train).square().mean().backward()
      opt.step()
      return loss

  rng = np.random.default_rng(0)
  train_steps = int(os.environ.get("C4_TRAIN_STEPS", "2000"))
  for i in (t:=trange(train_steps)):
    GlobalCounters.reset()   # NOTE: this makes it nice for DEBUG=2 timing
    idx = rng.integers(0, len(X_pool), size=256)
    loss = train_step(Tensor(X_pool[idx]), Tensor(Y_pool[idx]))
    t.set_description(f"loss: {loss.item():6.4f}")

  safe_save(get_state_dict(model), CONNECT4_MODEL_PATH)

def play_models(model1_path: str, model2_path: str, n_games: int = 100, eps: float = 0.1, seed: int = 0):
  """Loads two models and plays `n_games` games of Connect4 between them,
  alternating which model plays first (Player +1) and which plays second
  (Player -1).

  Since greedy `argmax` model evaluation is deterministic, for multi-game
  series (`n_games > 1`) exact ties are broken randomly and a small epsilon
  exploration (`eps`, default 0.1) is used so different trajectories are
  sampled. Returns `(m1_wins, m2_wins, draws)`."""
  m1 = load_model(model1_path)
  m2 = load_model(model2_path)
  rng = np.random.default_rng(seed)
  m1_wins, m2_wins, draws = 0, 0, 0
  m1_as_p1_wins, m1_as_p2_wins = 0, 0
  m2_as_p1_wins, m2_as_p2_wins = 0, 0

  for g_idx in range(n_games):
    m1_is_p1 = (g_idx % 2 == 0)
    models = {
      1: (model1_path, m1) if m1_is_p1 else (model2_path, m2),
      -1: (model2_path, m2) if m1_is_p1 else (model1_path, m1),
    }
    game = Connect4()
    while moves := game.valid_moves():
      name, model = models[game.turn]
      t = []
      for move in moves:
        game.make_move(move)
        if game.turn == -1:
          t.append(game.board.copy())
        else:
          t.append((-game.board).copy())
        game.unwind_move()
      results = evaluate_boards(model, game, t)
      if n_games > 1 and rng.random() < eps:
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
    f"{model1_path} wins {m1_wins}/{n_games} ({100*m1_wins/n_games:.1f}% "
    f"[P1:{m1_as_p1_wins}, P2:{m1_as_p2_wins}]), "
    f"{model2_path} wins {m2_wins}/{n_games} ({100*m2_wins/n_games:.1f}% "
    f"[P1:{m2_as_p1_wins}, P2:{m2_as_p2_wins}]), "
    f"draws {draws}/{n_games} ({100*draws/n_games:.1f}%)"
  )
  return m1_wins, m2_wins, draws

def run(model_path: str = CONNECT4_MODEL_PATH):
  model = load_model(model_path)
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, Connect4.HEIGHT, Connect4.WIDTH))))
  if sys.stdin.isatty():
    game = Connect4()
    game = simulate_game(Connect4, evaluator=lambda game, boards: evaluate_boards(model, game, boards), ask_for_input=True)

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
