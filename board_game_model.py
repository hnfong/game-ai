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
      nn.Conv2d(1, 24, 2), Tensor.relu,
      nn.Conv2d(24, 48, 2), Tensor.relu,
      nn.Conv2d(48, 48, 2), Tensor.relu,
      nn.BatchNorm2d(48),
      lambda x: x.flatten(1),
      nn.Linear(48 * 3 * 4, 48), Tensor.relu,
      nn.Linear(48, 1),
      ]

  def __call__(self, x:Tensor) -> Tensor: return x.sequential(self.layers)

  def print_layer_shapes(self, x:Tensor):
    for i in range(len(self.layers)):
      print(x.sequential(self.layers[:i+1]).shape)

def evaluate_boards(model, game, boards):
  if not hasattr(model, "_jit_eval"):
    model._jit_eval = TinyJit(lambda x: model(x))
  n = len(boards)
  if n <= 7:
    padded = np.zeros((7, 1, game.HEIGHT, game.WIDTH), dtype=np.float32)
    padded[:n, 0] = boards
    return np.array(model._jit_eval(Tensor(padded)).data()).reshape(-1)[:n]
  t = Tensor(np.array(boards).reshape(-1, 1, game.HEIGHT, game.WIDTH).astype(np.float32))
  return np.array(model(t).data()).reshape(-1)

def train():
  model = Connect4Model()
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, Connect4.HEIGHT, Connect4.WIDTH))))
  opt = nn.optim.Adam(nn.state.get_parameters(model), lr=0.001)

  @TinyJit
  def _jit_step(X_t: Tensor, Y_t: Tensor) -> Tensor:
    with Context(TRAINING=1):
      opt.zero_grad()
      loss = (model(X_t) - Y_t.reshape(-1, 1)).square().mean().backward()
      opt.step()
      return loss

  def train_step() -> Tensor:
    X_train = []
    Y_train = []
    for _ in range(10):
      if np.random.rand() < 0.5:
        game = simulate_game(Connect4, evaluator=lambda game, boards: evaluate_boards(model, game, boards))
      else:
        game = simulate_game(Connect4)

      for x in game.unwind_normalized():
        winner, total_moves, move_idx, move, board = x
        # if total_moves - move_idx <= 2:
        if move_idx > 0:
          X_train.append(board)
          y_value = winner*(move_idx/total_moves)
          Y_train.append(y_value)
          # print(total_moves, move_idx, y_value)
          X_train.append(board[:, ::-1])
          Y_train.append(y_value)
          if total_moves - move_idx <= 1:
            for _ in range(4):
              X_train.append(board); Y_train.append(y_value)
              X_train.append(board[:, ::-1]); Y_train.append(y_value)
    idx = np.random.randint(0, len(X_train), size=256)
    X_batch = np.array([X_train[j] for j in idx], dtype=np.float32).reshape(-1, 1, Connect4.HEIGHT, Connect4.WIDTH)
    Y_batch = np.array([Y_train[j] for j in idx], dtype=np.float32)
    return _jit_step(Tensor(X_batch), Tensor(Y_batch))

  train_steps = int(os.environ.get("C4_TRAIN_STEPS", "2000"))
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
