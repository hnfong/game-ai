import numpy as np

class Game:
  PLAYERS = [-1, 1]

  def __init__(self):
    self.board = np.zeros((0, 0))
    self.turn = 1
    self.moves = []
    self.tactical_samples = []

  def valid_moves(self):
    raise NotImplementedError

  def make_move(self, move):
    raise NotImplementedError

  def unwind_move(self):
    raise NotImplementedError

  def check_win(self) -> int:
    raise NotImplementedError

  def normalized_board(self):
    """Returns a copy of `self.board` normalized so that the player who just
    moved (`-self.turn`) is `+1` and the player to move next (`self.turn`) is `-1`."""
    return self.board.copy() if self.turn == -1 else (-self.board).copy()

  def symmetries(self, board):
    """Returns symmetry-equivalent board states with the same value label.
    Subclasses may override (defaults to `[board]`)."""
    return [board]

  def unwind(self):
    winner = self.check_win()
    total_moves = len(self.moves)
    result = []
    while self.moves:
      result.append((winner, total_moves, len(self.moves), self.moves[-1], self.board.copy()))
      self.unwind_move()
    return result

  def unwind_normalized(self):
    """Returns a 'normalized' version of the game, where the player to move is
    always player -1.

    The idea is that we want to make it convenient to have player 1 evaluate
    the board position after player 1 has made a move.

    The normalization is done by flipping the board (multiplying by -1) if the
    first player to move is player 1.
    """
    result = []
    for winner, total_moves, move_idx, move, board in self.unwind():
      if move_idx % 2 == 1:
        result.append((winner, total_moves, move_idx, move, board))
      else:
        result.append((-winner, total_moves, move_idx, move, -board))
    return result

  def show(self):
    print(self.board)

  def __str__(self):
    return str(self.board)



