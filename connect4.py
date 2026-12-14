import numpy as np

from game import Game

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
