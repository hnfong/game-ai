import numpy as np

from game import Game

class Connect4(Game):
  WIDTH = 7
  HEIGHT = 6
  STREAK = 4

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
