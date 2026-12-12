import numpy as np

class Game:
  pass

class Connect4(Game):
  PLAYERS = [-1, 1]

  WIDTH = 7
  HEIGHT = 6
  STREAK = 4

  DIRS8 = [tuple(x) for x in np.transpose([np.tile([-1,0,1], 3), np.repeat([-1,0,1], 3)]) if tuple(x) != (0, 0)]
  DIRS4 = (0, 1), (1, 0), (1, 1), (1, -1)

  def __init__(self):
    self.board = np.zeros((self.HEIGHT, self.WIDTH))
    self.turn = 1
    self.moves = []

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

  def unwind(self):
    winner = self.check_win()
    total_moves = len(self.moves)
    result = []
    while self.moves:
      # Copy the board because we are going to modify it
      result.append((winner, total_moves, len(self.moves), self.moves[-1], self.board.copy()))
      move = self.unwind_move()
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

def simulate_game(games_cls, evaluator=None, ask_for_input=False):
  game = games_cls()
  while moves := game.valid_moves():
    if evaluator is None:
      if ask_for_input and game.turn == 1:
        print(game)
        move = int(input("Enter move: "))
      else:
        win = None
        for move in moves:
          game.make_move(move)
          if game.check_win():
            win = move
            game.unwind_move()
            # print(f"Winning move: {move}")
            # print(game)
            break
          game.unwind_move()
        move = np.random.choice(moves) if win is None else win
    else:
      from tinygrad import Tensor, dtypes
      t = []
      for move in moves:
        game.make_move(move)
        if game.turn == -1:
          t.append(game.board.copy())
        else:
          t.append((-game.board).copy())
        game.unwind_move()
      results = evaluator(game, t)
      if ask_for_input and game.turn == 1:
        print(game)
        print(evaluator(game, [game.board]))
        print(evaluator(game, [-game.board]))
        for x in zip(results, moves):
          print(x)
        move = int(input("Enter move: "))
      else:
        # The model predicts the value for the player who JUST MOVED: the
        # training boards are normalized so the last mover is +1 (see
        # unwind_normalized), and results[i] evaluates the board after
        # candidate move i, where the mover is the +1 in that frame. So the
        # value is from the mover's perspective regardless of who is moving,
        # and both players must take the argmax.
        # (This used to be argmin when player -1 was to move, i.e. player 2
        # deliberately picked its own worst move, both when playing and when
        # generating its own training data.)
        move = moves[int(np.argmax(results))]
        if ask_for_input:
          for x in zip(results, moves):
            print(x)
          print(f"AI moves: {move}")

    game.make_move(move)
    if game.check_win():
      return game
  return game

def main():
  g = simulate_game(Connect4)
  print(g)
  print("------------------------")

  for board in g.unwind_normalized():
    print(board)
    print()


if __name__ == "__main__":
  main()

