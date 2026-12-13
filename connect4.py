import math
import numpy as np

class Game:
  PLAYERS = [-1, 1]

  def __init__(self):
    self.board = None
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


class _MCTSNode:
  __slots__ = ("parent", "move", "player_just_moved", "visits", "value_sum", "children", "untried_moves", "terminal_winner", "is_terminal", "proven")
  def __init__(self, parent, move, player_just_moved, valid_moves=None, terminal_winner=0, is_terminal=False):
    self.parent = parent
    self.move = move
    self.player_just_moved = player_just_moved
    self.visits = 0
    self.value_sum = 0.0
    self.children = {}
    self.untried_moves = list(valid_moves) if valid_moves is not None else []
    self.terminal_winner = terminal_winner
    self.is_terminal = is_terminal
    if is_terminal:
      self.proven = 1 if terminal_winner == player_just_moved else (-1 if terminal_winner == -player_just_moved else 0)
    else:
      self.proven = None

  def mean_value(self) -> float:
    if self.proven is not None:
      return float(self.proven)
    return self.value_sum / self.visits if self.visits > 0 else 0.0

  def ucb_score(self, c_puct: float = 1.4) -> float:
    return self.mean_value() + c_puct * math.sqrt(math.log(max(1, self.parent.visits)) / max(1, self.visits))


def _update_proven(node: _MCTSNode):
  """Propagates exact win/loss bounds up the MCTS tree:
  - A node's value is from `node.player_just_moved`'s perspective.
  - Its children are the opponent's replies (`ch.player_just_moved = -node.player_just_moved`).
  - So if ANY child is a proven win (`+1`) for the opponent, `node` is a proven loss (`-1`)!
  - If all valid replies are expanded and ALL are proven losses (`-1`) for the opponent, `node` is a proven win (`+1`)!"""
  cur = node
  while cur is not None and not cur.is_terminal:
    if any(ch.proven == 1 for ch in cur.children.values()):
      cur.proven = -1
    elif not cur.untried_moves and cur.children and all(ch.proven == -1 for ch in cur.children.values()):
      cur.proven = 1
    else:
      break
    cur = cur.parent


def _dfs_tactical_solve(game, depth: int = 2) -> int | None:
  """Bounded minimax DFS from `game`'s current state (for `game.turn`) using
  only the generic `Game` interface (`valid_moves`, `make_move`, `unwind_move`,
  `check_win`).
  Returns `+1` if `game.turn` has a forced win within `depth` plies, `-1` if
  all moves lose within `depth` plies, or `None` if non-terminal/unproven."""
  moves = game.valid_moves()
  if not moves:
    return 0
  mover = game.turn
  for m in moves:
    game.make_move(m)
    w = game.check_win()
    game.unwind_move()
    if w == mover:
      return 1
  if depth <= 1:
    return None
  all_lose = True
  for m in moves:
    game.make_move(m)
    opp_res = _dfs_tactical_solve(game, depth - 1)
    game.unwind_move()
    if opp_res == -1:
      return 1
    if opp_res != 1:
      all_lose = False
  return -1 if all_lose else None


def _expand_node_with_dfs(game, node: _MCTSNode, evaluator, dfs_threshold: float = 0.45):
  """Expands all children of `node` in one batched neural-net evaluation, and
  whenever a child is close to terminal (immediate opponent win check or
  `|eval| >= dfs_threshold`), switches to a shallow full-width DFS check to
  prove exact win/loss (`+1` / `-1`)."""
  batch_boards = []
  eval_children = []
  for m in list(node.untried_moves):
    node.untried_moves.remove(m)
    mover = game.turn
    game.make_move(m)
    w = game.check_win()
    sub_moves = [] if w else game.valid_moves()
    is_term = bool(w) or not sub_moves
    ch = _MCTSNode(node, m, mover, valid_moves=sub_moves, terminal_winner=w, is_terminal=is_term)
    node.children[m] = ch
    if not is_term:
      opp_wins = _dfs_tactical_solve(game, depth=1)
      if opp_wins == 1:
        ch.proven = -1
        ch.visits += 1
        ch.value_sum -= 1.0
      else:
        batch_boards.append((game.normalized_board(), m))
        eval_children.append(ch)
    else:
      v = 1.0 if w == mover else (-1.0 if w == -mover else 0.0)
      ch.visits += 1
      ch.value_sum += v
    game.unwind_move()

  if batch_boards:
    vals = evaluator(game, [b for b, _ in batch_boards])
    for ch, (norm_b, m), val in zip(eval_children, batch_boards, vals):
      v = float(np.clip(val, -1.0, 1.0))
      if abs(v) >= dfs_threshold:
        game.make_move(m)
        dfs_res = _dfs_tactical_solve(game, depth=2)
        game.unwind_move()
        if dfs_res == 1:
          ch.proven = -1
          v = -1.0
        elif dfs_res == -1:
          ch.proven = 1
          v = 1.0
      ch.visits += 1
      ch.value_sum += v
  _update_proven(node)


def mcts_evaluate_moves(game, evaluator=None, n_simulations: int = 64, c_puct: float = 1.4):
  """Runs `n_simulations` MCTS simulations from `game`'s current state using
   only the generic `Game` interface (`valid_moves`, `make_move`, `unwind_move`,
  `check_win`).

  Leaf nodes are evaluated using `evaluator(game, [norm_board])` if provided,
  otherwise a short 1-ply-winning random rollout. Returns a list of mean action
  values `Q(root, m)` in `[-1, 1]` corresponding to `game.valid_moves()`."""
  root_moves = game.valid_moves()
  if not root_moves:
    return []
  root = _MCTSNode(None, None, -game.turn, valid_moves=root_moves)

  # Ensure all root children are evaluated at least once first, in a single batch if evaluator is given
  if evaluator is not None and n_simulations >= len(root_moves):
    _expand_node_with_dfs(game, root, evaluator)
    for ch in root.children.values():
      root.visits += 1
      root.value_sum -= ch.mean_value()
    if hasattr(game, "tactical_samples"):
      for m, ch in root.children.items():
        if ch.proven in (1, -1):
          game.make_move(m)
          game.tactical_samples.append((game.normalized_board(), float(ch.proven)))
          game.unwind_move()
    remaining_sims = max(0, n_simulations - len(root_moves))
  else:
    remaining_sims = n_simulations

  for _ in range(remaining_sims):
    if root.proven is not None:
      break
    node = root
    depth = 0
    # 1. Selection
    while not node.is_terminal and not node.untried_moves and node.children:
      unproven = [ch for ch in node.children.values() if ch.proven is None]
      pool = unproven if unproven else list(node.children.values())
      node = max(pool, key=lambda ch: ch.ucb_score(c_puct))
      game.make_move(node.move)
      depth += 1

    # 2. Expansion (with DFS tactical verification near terminal states)
    if not node.is_terminal and node.untried_moves:
      if evaluator is not None:
        _expand_node_with_dfs(game, node, evaluator)
        best_ch = max(node.children.values(), key=lambda ch: ch.mean_value())
        v = -best_ch.mean_value()  # value for `node.player_just_moved`
      else:
        m = node.untried_moves.pop(np.random.randint(len(node.untried_moves)))
        mover = game.turn
        game.make_move(m)
        depth += 1
        w = game.check_win()
        sub_moves = [] if w else game.valid_moves()
        is_term = bool(w) or not sub_moves
        node = _MCTSNode(node, m, mover, valid_moves=sub_moves, terminal_winner=w, is_terminal=is_term)
        node.parent.children[m] = node
        _update_proven(node.parent)
        if is_term:
          v = 1.0 if w == mover else (-1.0 if w == -mover else 0.0)
        else:
          r_depth = 0
          w_roll = 0
          while r_moves := game.valid_moves():
            m_roll = r_moves[np.random.randint(len(r_moves))]
            game.make_move(m_roll)
            r_depth += 1
            if w_roll := game.check_win():
              break
          for _ in range(r_depth):
            game.unwind_move()
          v = 1.0 if w_roll == mover else (-1.0 if w_roll == -mover else 0.0)
    else:
      v = node.mean_value()

    # 3. Backpropagation
    cur = node
    cur_v = v
    while cur is not None:
      cur.visits += 1
      cur.value_sum += cur_v
      cur_v = -cur_v
      cur = cur.parent

    for _ in range(depth):
      game.unwind_move()

  return [
    np.float32(root.children[m].mean_value()) if m in root.children else np.float32(0.0)
    for m in root_moves
  ]

def simulate_game(games_cls, evaluator=None, ask_for_input=False, mcts_simulations: int = 0, temperature: float = 0.0):
  game = games_cls()
  while moves := game.valid_moves():
    if evaluator is None and mcts_simulations <= 0:
      if ask_for_input and game.turn == 1:
        print(game)
        move = int(input("Enter move: "))
      else:
        win = None
        for move in moves:
          game.make_move(move)
          if game.check_win():
            win = move
            game.tactical_samples.append((game.normalized_board(), 1.0))
            game.unwind_move()
            break
          elif _dfs_tactical_solve(game, depth=1) == 1:
            game.tactical_samples.append((game.normalized_board(), -1.0))
          game.unwind_move()
        move = np.random.choice(moves) if win is None else win
    else:
      if mcts_simulations > 0:
        results = mcts_evaluate_moves(game, evaluator=evaluator, n_simulations=mcts_simulations)
      else:
        from tinygrad import Tensor, dtypes
        t = []
        for move in moves:
          game.make_move(move)
          t.append(game.normalized_board())
          game.unwind_move()
        results = evaluator(game, t)
      if ask_for_input and game.turn == 1:
        print(game)
        if evaluator is not None:
          print(evaluator(game, [game.board]))
          print(evaluator(game, [-game.board]))
        for x in zip(results, moves):
          print(x)
        move = int(input("Enter move: "))
      else:
        if not ask_for_input and temperature > 0:
          # Softmax sampling over candidate scores, decaying temperature after opening
          eff_temp = temperature if len(game.moves) < 8 else temperature * 0.35
          logits = np.array(results, dtype=np.float64) / eff_temp
          logits -= np.max(logits)
          probs = np.exp(logits)
          probs /= probs.sum()
          move = moves[int(np.random.choice(len(moves), p=probs))]
        else:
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
  """
  game = Connect4()
  for x in (0, 1, 1, 2, 3, 2, 2, 3, 4):
    game.make_move(x)
  game.show()
  while True:

    move = int(input())
    game.make_move(move)
    game.show()
    print(game.check_win())
    # print(game.valid_moves())
    """
  g = simulate_game(Connect4)
  print(g)
  print("------------------------")

  for board in g.unwind_normalized():
    print(board)
    print()


if __name__ == "__main__":
  main()

