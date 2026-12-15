import numpy as np

class Game:
  PLAYERS = [-1, 1]

  # Default training/search hyperparameters (override in Game subclasses based
  # on branching factor, average game length, and state-space complexity):
  # - TRAIN_PREWARM_GAMES: number of fast 1-ply tactical/random games generated
  #   before training starts to seed the replay buffer with broad state coverage.
  # - TRAIN_BUFFER_CAP: maximum number of board samples retained in the rolling
  #   replay buffer. Should be large enough to hold both the prewarm games and
  #   the online self-play games (~(prewarm_games + train_steps * games_per_step)
  #   * avg_samples_per_game) so early tactical coverage isn't overwritten.
  # - TRAIN_STEPS: number of outer self-play + gradient update iterations.
  # - TRAIN_UPDATES_PER_STEP: number of mini-batch gradient steps run on the GPU
  #   per outer step (higher values increase GPU utilization when CPU simulation
  #   is expensive, but shouldn't be so high that the net overfits the buffer).
  # - TRAIN_MCTS_SIMS: leaf evaluation budget per move during training self-play
  #   (scale roughly with average branching factor, e.g. ~2x branching factor).
  # - PLAY_MCTS_SIMS: default leaf evaluation budget per move during evaluation
  #   or interactive play (e.g. ~6-8x branching factor).
  # - TRAIN_TEMPERATURE: softmax temperature for move selection during training
  #   self-play to encourage opening/midgame diversity.
  # - TEMP_DECAY_MOVE: move index after which training temperature is reduced
  #   so late-game play remains sharp (~20% of max game length).
  TRAIN_PREWARM_GAMES = 500
  TRAIN_BUFFER_CAP = 50000
  TRAIN_STEPS = 600
  TRAIN_UPDATES_PER_STEP = 4
  TRAIN_MCTS_SIMS = 16
  PLAY_MCTS_SIMS = 48
  TRAIN_TEMPERATURE = 0.25
  TEMP_DECAY_MOVE = 6
  MAX_MOVES = 9
  ENDGAME_REWIND_DEPTH = 1  # K plies to rewind & exhaustively branch at game end during training
  TRAIN_BATCH_SIZE = 512
  TRAIN_PARALLEL_SELFPLAY = 4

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

  def is_over(self) -> bool:
    return bool(self.check_win())

  def normalized_board(self):
    """Returns a copy of `self.board` normalized so that the player who just
    moved (`-self.turn`) is `+1` and the player to move next (`self.turn`) is `-1`."""
    return self.board.copy() if self.turn == -1 else (-self.board).copy()

  def observe(self, player=None):
    """Returns the observable state tensor/array from `player`'s perspective
    (defaults to the player who just moved, matching `normalized_board()`).
    Games with >2 players or imperfect information (e.g. hidden cards) can
    override this without changing the search/training scaffolding."""
    if player is None or player == -self.turn:
      return self.normalized_board()
    return self.board.copy() if player == 1 else (-self.board).copy()

  def symmetries(self, board):
    """Returns symmetry-equivalent board states with the same value label.
    Subclasses may override (defaults to `[board]`)."""
    return [board]

  def closeness_factor(self, idx: int, total_moves: int) -> float:
    """Discount factor applied to trajectory value targets (`winner * factor`)
    at move `idx` (`1..total_moves`). Defaults to `idx / total_moves`."""
    return idx / total_moves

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



