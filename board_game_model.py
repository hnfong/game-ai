from typing import List, Callable
from tinygrad import Tensor, TinyJit, nn, GlobalCounters, Context
from tqdm import trange
from tinygrad.nn.state import safe_save, safe_load, get_state_dict, load_state_dict

import os, gzip, tarfile, pickle, sys
import numpy as np
from tinygrad import Tensor, dtypes
from tinygrad.helpers import fetch

from connect4 import Connect4, simulate_game, mcts_evaluate_moves

CONNECT4_MODEL_PATH = "connect4.model.safetensors"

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
  pool = "layers.8.weight" not in state_dict
  lin1_key = "layers.9.weight" if pool else "layers.8.weight"
  h = state_dict[lin1_key].shape[0]
  h_relu = "layers.10.weight" in state_dict and not pool
  model = Connect4Model(c1=c1, c2=c2, c3=c3, h=h, pool=pool, h_relu=h_relu)
  load_state_dict(model, state_dict)
  return model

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

  train_mcts_sims = int(os.environ.get("C4_TRAIN_MCTS_SIMS", "16"))
  train_temp = float(os.environ.get("C4_TRAIN_TEMP", "0.25"))

  def train_step() -> Tensor:
    X_train = []
    Y_train = []
    for _ in range(10):
      if np.random.rand() < 0.5:
        game = simulate_game(
          Connect4,
          evaluator=lambda game, boards: evaluate_boards(model, game, boards),
          mcts_simulations=train_mcts_sims,
          temperature=train_temp,
        )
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
      for t_board, t_y in getattr(game, "tactical_samples", ()):
        X_train.append(t_board); Y_train.append(t_y)
        X_train.append(t_board[:, ::-1]); Y_train.append(t_y)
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
      sims = int(rest.lstrip("=")) if rest.lstrip("=") else int(os.environ.get("C4_MCTS_SIMS", "48"))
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
          evaluator=lambda g, b, _m=model: evaluate_boards(_m, g, b),
          n_simulations=sims,
        )
      else:
        t = []
        for move in moves:
          game.make_move(move)
          if game.turn == -1:
            t.append(game.board.copy())
          else:
            t.append((-game.board).copy())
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
  mcts_sims = int(os.environ.get("C4_MCTS_SIMS", "48"))
  if ":mcts" in model_path:
    model_path, _, rest = model_path.partition(":mcts")
    mcts_sims = int(rest.lstrip("=")) if rest.lstrip("=") else 48
  elif ":greedy" in model_path:
    model_path, _, _ = model_path.partition(":greedy")
    mcts_sims = 0
  model = load_model(model_path)
  Connect4Model.print_layer_shapes(model, Tensor(np.zeros((1, 1, Connect4.HEIGHT, Connect4.WIDTH))))
  if sys.stdin.isatty():
    game = Connect4()
    game = simulate_game(
      Connect4,
      evaluator=lambda game, boards: evaluate_boards(model, game, boards),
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
