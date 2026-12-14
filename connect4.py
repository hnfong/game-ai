from typing import List, Callable
import numpy as np
from tinygrad import Tensor, nn
from tinygrad.nn.state import load_state_dict

from game import Game


class Connect4Model:
  """Small convolutional value network for 6x7 Connect 4 boards.

  Architectural note (why `max_pool2d` is NOT used):
  Three 2x2 convolutions with stride 1 reduce a (6, 7) board through
  (6, 7) -> (5, 6) -> (4, 5) -> (3, 4), where each cell of the (3, 4) feature
  map has a 4x4 receptive field (matching Connect 4's 4-in-a-row streak length).
  Applying a 2x2 stride-2 `max_pool2d` to a (3, 4) map would round `3 // 2 = 1`
  and discard row index 2 of the feature map — which is the ONLY row that sees
  row 5 (the bottom row) of the 6x7 board! Flattening the full 3x4 map directly
  preserves all 6x7 board cells.

  Output logits (`out_dim=2`):
  - Logit 0 (`value` in [-1, 1]): expected game outcome from the mover's perspective.
  - Logit 1 (`end_closeness` in [0, 1]): how close the game is to ending
    (`move_idx / total_moves`), used by MCTS (`_expand_node_with_dfs`) to trigger
    tactical DFS even when `value` is near 0."""
  def __init__(self, out_dim=2):
    self.out_dim = out_dim
    self.layers: List[Callable[[Tensor], Tensor]] = [
      nn.Conv2d(1, 24, 2), Tensor.relu,
      nn.Conv2d(24, 48, 2), Tensor.relu,
      nn.Conv2d(48, 48, 2), Tensor.relu,
      nn.BatchNorm2d(48),
      lambda x: x.flatten(1),
      nn.Linear(48 * 3 * 4, 48), Tensor.relu,
      nn.Linear(48, out_dim),
      ]

  def __call__(self, x: Tensor) -> Tensor: return x.sequential(self.layers)

  def print_layer_shapes(self, x: Tensor):
    for i in range(len(self.layers)):
      print(x.sequential(self.layers[:i+1]).shape)


class Connect4(Game):
  WIDTH = 7
  HEIGHT = 6
  STREAK = 4
  MAX_MOVES = WIDTH
  MODEL_PATH = "connect4.model.safetensors"

  # Connect 4 has branching factor <= 7 and games of length 7..42 (avg ~20 moves,
  # yielding ~80-100 board samples per game including horizontal symmetries and
  # 1-ply tactical counterfactuals).
  # - Small games (e.g. Tic-Tac-Toe, branching <= 9, length <= 9, <5k states):
  #   use smaller buffer (~10k), fewer prewarm games (~200), and fewer steps (~200).
  # - Medium games like Connect 4 (branching 7, length <= 42):
  #   1500 prewarm games (~120k samples) + 600 steps * 3 games/step (~150k samples)
  #   fits comfortably in a 180k rolling buffer (~30 MB RAM), with 6 GPU updates
  #   per step (3600 total gradient updates).
  # - Larger board games (higher branching factor B or longer games L):
  #   increase TRAIN_MCTS_SIMS / PLAY_MCTS_SIMS proportionally to B, increase
  #   TEMP_DECAY_MOVE to ~0.2 * L, and scale TRAIN_BUFFER_CAP with L * |symmetries|.
  TRAIN_PREWARM_GAMES = 1500
  TRAIN_BUFFER_CAP = 180000
  TRAIN_STEPS = 600
  TRAIN_UPDATES_PER_STEP = 10
  TRAIN_MCTS_SIMS = 16
  PLAY_MCTS_SIMS = 48
  TRAIN_TEMPERATURE = 0.25
  TEMP_DECAY_MOVE = 8

  DIRS8 = [tuple(x) for x in np.transpose([np.tile([-1,0,1], 3), np.repeat([-1,0,1], 3)]) if tuple(x) != (0, 0)]
  DIRS4 = (0, 1), (1, 0), (1, 1), (1, -1)

  def __init__(self):
    super().__init__()
    self.board = np.zeros((self.HEIGHT, self.WIDTH))
    self._heights = [self.HEIGHT] * self.WIDTH

  def valid_moves(self):
    return [i for i in range(self.WIDTH) if self._heights[i] > 0]

  def make_move(self, move):
    self.moves.append(move)
    r = self._heights[move] - 1
    self._heights[move] = r
    self.board[r, move] = self.turn
    self.turn = -self.turn

  def check_win(self):
    if not self.moves:
      return 0
    c = self.moves[-1]
    r = self._heights[c]
    v = int(self.board[r, c])
    b = self.board
    for di, dj in self.DIRS4:
      cnt = 1
      i, j = r + di, c + dj
      while 0 <= i < self.HEIGHT and 0 <= j < self.WIDTH and b[i, j] == v:
        cnt += 1
        i += di
        j += dj
      i, j = r - di, c - dj
      while 0 <= i < self.HEIGHT and 0 <= j < self.WIDTH and b[i, j] == v:
        cnt += 1
        i -= di
        j -= dj
      if cnt >= self.STREAK:
        return v
    return 0

  def unwind_move(self):
    move = self.moves.pop()
    r = self._heights[move]
    assert r < self.HEIGHT, f"Tried to unwind move from an empty column {move}"
    self.board[r, move] = 0
    self._heights[move] = r + 1
    self.turn = -self.turn
    return move

  def symmetries(self, board):
    return [board, board[:, ::-1]]

  @classmethod
  def make_model(cls, out_dim=2):
    return Connect4Model(out_dim=out_dim)

  @classmethod
  def load_model_from_state_dict(cls, state_dict):
    # Backward-compatibility shim for `out_dim`:
    # Commit 42c65ff ("Add close-to-ending 2nd output logit to Connect4Model
    # and train mcts_dfs_imp") changed the final linear layer (`layers.10`) from
    # `out_dim=1` (`[value]`) to `out_dim=2` (`[value, end_closeness]`).
    # Reading `out_dim` from `state_dict["layers.10.weight"].shape[0]` allows
    # earlier 1-output models (`both_fixed`, `orig_orig_fixed`, `orig_mcts_trained`,
    # `orig_mcts_dfs`) to load alongside newer 2-output models (`mcts_dfs_imp`).
    out_dim = state_dict["layers.10.weight"].shape[0]
    model = cls.make_model(out_dim=out_dim)
    load_state_dict(model, state_dict)
    return model
