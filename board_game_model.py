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
  def __init__(self):
    self.layers: List[Callable[[Tensor], Tensor]] = [
      nn.Conv2d(1, 6, 2), Tensor.relu,
      nn.Conv2d(6, 12, 2), Tensor.relu,
      nn.Conv2d(12, 12, 2), Tensor.relu,
      nn.BatchNorm2d(12), Tensor.max_pool2d,
      lambda x: x.flatten(1),
      nn.Linear(24, 8),
      nn.Linear(8, 1),
      ]

  def __call__(self, x:Tensor) -> Tensor: return x.sequential(self.layers)

  def print_layer_shapes(self, x:Tensor):
    for i in range(len(self.layers)):
      print(x.sequential(self.layers[:i+1]).shape)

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

def terminal_positions(n_wins, n_draws, seed=0):
  """Final positions of random games, labeled exactly like the old per-step
  loop did: unwind_normalized + y = winner*(move_idx/total_moves), which for
  terminal positions is y=+1 (won game; the normalized last mover +1 has the
  four) or y=0 (draw). Mirrored copies (board, -y) are added when sampling
  batches, as before.

  Random playouts only: for terminal positions the evaluator-guided games add
  no label signal (the outcome is the outcome) while costing a model forward
  per move - and with the argmin bug (fixed in connect4.py) they actively
  skewed the data toward player 1 throwing-free wins.
  """
  rng = np.random.default_rng(seed)
  wins, draws = [], []
  while len(wins) < n_wins or len(draws) < n_draws:
    board, winner, _ = _fast_playout(rng)
    total_moves = int(np.abs(board).sum())
    n_norm = total_moves
    norm_board = board if n_norm % 2 == 1 else -board  # unwind_normalized
    y_value = winner * (n_norm / n_norm)               # move_idx == total_moves
    if y_value > 0 and len(wins) < n_wins:
      wins.append((norm_board, y_value))
    elif y_value == 0 and len(draws) < n_draws:
      draws.append((norm_board, y_value))
  return wins, draws

def train():
  model = Connect4Model()
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, Connect4.HEIGHT, Connect4.WIDTH))))
  # lr 1e-4 was ~20x too small for this net/task: with the loss-shape bug
  # fixed, 100-step probes at 1e-4 barely move (loss 0.60 -> 0.53, still
  # chance accuracy), while 2e-3 learns visibly (acc 0.50 -> 0.70 in 250
  # steps and climbing).
  opt = nn.optim.Adam(nn.state.get_parameters(model), lr=2e-3)

  wins, draws = terminal_positions(600, 600)
  print(f"terminal position pool: {len(wins)} wins, {len(draws)} draws")

  def train_step() -> Tensor:
    X_train = []
    Y_train = []
    for _ in range(64):
      board, y_value = wins[np.random.randint(len(wins))]
      X_train += [board, -board]
      Y_train += [y_value, -y_value]
      board, y_value = draws[np.random.randint(len(draws))]
      X_train += [board, -board]
      Y_train += [y_value, -y_value]
    with Context(TRAINING=1):
      opt.zero_grad()

      # Reshap X_train to (N, 1, 6, 7)
      X_train = np.array(X_train).reshape(-1, 1, Connect4.HEIGHT, Connect4.WIDTH)

      X_train = Tensor(X_train.astype(np.float32))
      Y_train = Tensor(np.array(Y_train).astype(np.float32))

      # Y_train must be (N,1) to match model output (N,1): with 1-D Y the
      # subtraction broadcasts (N,1)-(N,) -> (N,N) and the loss becomes the
      # mean over ALL pairs (pred_i - y_j)^2, whose optimum is predicting
      # mean(y)=0 everywhere (mirror augmentation centers y at 0).
      loss = (model(X_train) - Y_train.reshape(-1, 1)).square().mean().backward()
      opt.step()
      return loss

  # The old loop spent ~30-60s PER STEP generating 100 games (half with the
  # model in the loop) and still yielded only ~200 terminal samples per step,
  # so a '1000-step' run took many hours - the net was starved of updates.
  # With the pre-generated pool a step is ~40ms: 1500 steps ~ 1 minute.
  train_steps = int(os.environ.get("C4_TRAIN_STEPS", "1500"))
  for i in (t:=trange(train_steps)):
    GlobalCounters.reset()   # NOTE: this makes it nice for DEBUG=2 timing
    loss = train_step()
    print(loss.item())
    t.set_description(f"loss: {loss.item():6.2f}")

  safe_save(get_state_dict(model), CONNECT4_MODEL_PATH)

def run():
  model = Connect4Model()
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, Connect4.HEIGHT, Connect4.WIDTH))))
  state_dict = safe_load(CONNECT4_MODEL_PATH)
  load_state_dict(model, state_dict)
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
  if not os.path.exists(CONNECT4_MODEL_PATH):
    train()
  if len(sys.argv) > 1 and sys.argv[1] == "train":
    train()
  run()

if __name__ == "__main__":
  main()
