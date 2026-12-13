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

  def valid_moves(self):
    return [i for i in range(self.WIDTH) if self.board[0][i] == 0]

  def make_move(self, move):
    self.moves.append(move)
    for i in reversed(range(self.HEIGHT)):
      if self.board[i][move] == 0:
        self.board[i][move] = self.turn
        break
    self.turn = -self.turn

  def check_win(self):
    for i in range(self.HEIGHT):
      for j in range(self.WIDTH):
        for di, dj in self.DIRS4:
          winner = self.check_direction(i, j, di, dj)
          if winner:
            return winner
    return 0

  def check_direction(self, i, j, di, dj):
    "Returns the winning player if there is one, otherwise 0"

    if self.board[i][j] == 0:
      return 0

    max_delta = self.STREAK - 1 # -1 for the original square
    if not ((i + max_delta*di) in range(self.HEIGHT)):
      return 0
    if not ((j + max_delta*dj) in range(self.WIDTH)):
      return 0

    for k in range(1, self.STREAK):
      if self.board[i + k*di][j + k*dj] != self.board[i][j]:
        return 0

    return int(self.board[i][j]) # Convert numpy float to int

  def unwind_move(self):
    move = self.moves[-1]
    for i in range(self.HEIGHT):
      if self.board[i][move] != 0:
        self.board[i][move] = 0
        break
    else:
      assert False, f"Tried to unwind move from an empty column {move}"
    self.turn = -self.turn
    return self.moves.pop()

  def symmetries(self, board):
    return [board, board[:, ::-1]]
