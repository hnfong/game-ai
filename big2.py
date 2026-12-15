from itertools import combinations
from typing import List, Callable
import numpy as np
from tinygrad import Tensor, nn
from tinygrad.nn.state import load_state_dict

from game import Game

RANKS = ("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2")
SUITS = ("D", "C", "H", "S")  # Diamonds < Clubs < Hearts < Spades

# 5-card hand categories in ascending strength:
# 1: Straight, 2: Flush, 3: Full House, 4: Four-of-a-Kind (+1 kicker), 5: Straight Flush
FIVE_CARD_NAMES = {
  1: "Straight",
  2: "Flush",
  3: "FullHouse",
  4: "FourOfAKind",
  5: "StraightFlush",
}


def card_str(c: int) -> str:
  return f"{RANKS[c // 4]}{SUITS[c % 4]}"


def format_move(move) -> str:
  if not move:
    return "PASS"
  cards, ctype, key = move
  cards_s = " ".join(card_str(c) for c in cards)
  if ctype == 5:
    return f"{cards_s} ({FIVE_CARD_NAMES[key[0]]})"
  return cards_s


class Big2Model:
  """Convolutional value network tailored to Big 2's `(215, 4, 13)`
  (`Channels x 4 Suits x 13 Ranks`) observation tensor.

  Why these kernel shapes instead of generic `2x2` or `(4, 1)` convolutions?
  - In Big 2, suits (`0..3`) are not spatial neighbors: a pair of 8D (row 0) and
    8S (row 3) spans rows 0 and 3. Using height 4 in Layer 1 (`kernel_size=(4, 2)`)
    spans all 4 suits at once (`height: 4 -> 1`), so Layer 1 immediately detects
    Pairs, Triples, and Four-of-a-Kind in any suit combination, while individual
    filters among the 48 output channels can also specialize in single suits
    (preserving flush and suit-tiebreaker info in the channel dimension).
  - Why width 2 (`(4, 2)`) instead of `(4, 1)` in Layer 1?
    In our 200-game ablation (`ec33a1a`..`981f616`), `(4, 2) -> (1, 3) -> (1, 2)`
    beat `(4, 1) -> (1, 3) -> (1, 3)` 55.5% to 44.5%: a `(4, 2)` filter is a
    strict superset of `(4, 1)` (it can set its 2nd column of weights to 0 to
    act as a pure single-rank filter, while also being able to compare 2
    adjacent ranks or detect the `1 -> 0` step edge in the thermometer
    hand-count channels right in Layer 1).
  - Layers 2 and 3 (`kernel_size=(1, 3)` then `(1, 2)`) slide along the rank
    axis (`12 -> 10 -> 9`), giving each of the 9 output positions a receptive
    field of `4 suits x 5 consecutive ranks` (a full 5-card Straight / Straight
    Flush)."""
  def __init__(self, in_channels=215, out_dim=2):
    self.in_channels = in_channels
    self.out_dim = out_dim
    self.layers: List[Callable[[Tensor], Tensor]] = [
      nn.Conv2d(in_channels, 48, (4, 2)), Tensor.relu,
      nn.Conv2d(48, 64, (1, 3)), Tensor.relu,
      nn.Conv2d(64, 64, (1, 2)), Tensor.relu,
      nn.BatchNorm2d(64),
      lambda x: x.flatten(1),
      nn.Linear(64 * 1 * 9, 64), Tensor.relu,
      nn.Linear(64, out_dim),
    ]

  def __call__(self, x: Tensor) -> Tensor: return x.sequential(self.layers)

  def print_layer_shapes(self, x: Tensor):
    for i in range(len(self.layers)):
      print(x.sequential(self.layers[:i+1]).shape)


class Big2(Game):
  """4-player Big 2 (Dai Di) card game implementation.

  Cards are integers `0..51` where `rank = card // 4` (`0..12` for `3..2`) and
  `suit = card % 4` (`0..3` for `D, C, H, S`). Consequently, integer comparison
  `c1 < c2` directly matches standard Big 2 single-card ordering!

  A move is either `()` (Pass) or a 3-tuple `(cards_tuple, combo_type, strength_key)`:
  - `cards_tuple`: sorted tuple of 1, 2, 3, or 5 card ints (`0..51`).
  - `combo_type`: `1` (Single), `2` (Pair), `3` (Triple), or `5` (5-card hand).
  - `strength_key`: tuple compared lexicographically against plays of the same
    `combo_type`."""

  PLAYERS = [0, 1, 2, 3]
  HEIGHT = 4
  WIDTH = 13
  HIST_TURNS = 52 * 4  # 208 turn-history channels (strict mathematical worst case)
  LEGACY_IN_CHANNELS = 7 + HIST_TURNS  # 215 channels (ch 0..214, backward-compatible prefix)
  IN_CHANNELS = LEGACY_IN_CHANNELS + 5  # 220 channels (adds ch 215..219 tactical summary planes)
  MAX_MOVES = 32
  MODEL_PATH = "big2.model.safetensors"

  TRAIN_PREWARM_GAMES = 400
  TRAIN_BUFFER_CAP = 120000
  TRAIN_STEPS = 400
  TRAIN_UPDATES_PER_STEP = 12
  TRAIN_BATCH_SIZE = 1024
  TRAIN_PARALLEL_SELFPLAY = 8
  TRAIN_MCTS_SIMS = 0   # 1-ply greedy (multi-player MCTS is in TODO.md)
  PLAY_MCTS_SIMS = 0    # 1-ply greedy
  TRAIN_TEMPERATURE = 0.20
  TEMP_DECAY_MOVE = 16
  ENDGAME_REWIND_DEPTH = 1

  def __init__(self, seed=None):
    super().__init__()
    rng = np.random.default_rng(seed)
    deck = np.arange(52, dtype=np.int32)
    rng.shuffle(deck)
    self.hands = [sorted(deck[i * 13:(i + 1) * 13].tolist()) for i in range(4)]
    # Player holding 3 of Diamonds (card 0) starts the game
    self.turn = next(p for p in range(4) if 0 in self.hands[p])
    # `_state_stack` stores `(prev_turn, prev_last_play, prev_last_player, prev_passes)` for unwind_move
    self._state_stack = []
    self.last_play = None      # `(cards_tuple, combo_type, strength_key)` currently on table, or None
    self.last_player = None
    self.passes_in_row = 0
    self.played_mask = np.zeros((4, 13), dtype=np.float32)
    self._hist_planes = []     # list of `(4, 13)` float32 arrays (or None for PASS), one per move

  @staticmethod
  def _five_card_Order(cards):
    """Returns `(category, tiebreak_rank, tiebreak_suit)` if `cards` (sorted
    5-tuple of card ints) forms a valid 5-card poker hand, else `None`."""
    r0, r1, r2, r3, r4 = (c // 4 for c in cards)
    s0, s1, s2, s3, s4 = (c % 4 for c in cards)
    is_flush = (s0 == s1 == s2 == s3 == s4)

    # Check 5 consecutive ranks (standard consecutive ranks in 0..12, plus A-2-3-4-5 / 2-3-4-5-6)
    ranks = (r0, r1, r2, r3, r4)
    is_straight = False
    top_card = cards[4]
    if r4 - r0 == 4 and len(set(ranks)) == 5:
      is_straight = True
      top_card = cards[4]
    elif ranks == (0, 1, 2, 11, 12):  # 3-4-5-A-2 (A-2-3-4-5 straight, top rank 5 -> cards[2])
      is_straight = True
      top_card = cards[2]
    elif ranks == (0, 1, 2, 3, 12):   # 3-4-5-6-2 (2-3-4-5-6 straight, top rank 6 -> cards[3])
      is_straight = True
      top_card = cards[3]

    if is_straight and is_flush:
      return (5, top_card // 4, top_card % 4)

    # Check Four-of-a-Kind (4 + 1) or Full House (3 + 2)
    if r0 == r3:
      return (4, r0, 0)
    if r1 == r4:
      return (4, r1, 0)
    if r0 == r2 and r3 == r4:
      return (3, r0, 0)
    if r0 == r1 and r2 == r4:
      return (3, r2, 0)

    if is_flush:
      return (2, r4, s4)
    if is_straight:
      return (1, top_card // 4, top_card % 4)
    return None

  @classmethod
  def _generate_combos(cls, hand: list[int], target_type: int | None = None, min_key=None, must_include_0: bool = False):
    """Generates all legal non-pass moves `(cards_tuple, combo_type, key)` from
    `hand` matching `target_type` (or all types 1, 2, 3, 5 if `target_type` is
    None) with `key > min_key`."""
    moves = []
    n = len(hand)

    # Group cards by rank (`0..12`) for fast pair/triple/full-house/quads lookup
    by_rank = {}
    for c in hand:
      by_rank.setdefault(c // 4, []).append(c)

    # 1. Singles
    if target_type in (None, 1):
      for c in hand:
        if must_include_0 and c != 0:
          continue
        key = (c,)
        if min_key is None or key > min_key:
          moves.append(((c,), 1, key))

    # 2. Pairs
    if target_type in (None, 2) and n >= 2:
      for r, cs in by_rank.items():
        if len(cs) >= 2:
          for pair in combinations(cs, 2):
            if must_include_0 and 0 not in pair:
              continue
            key = (r, pair[1] % 4)
            if min_key is None or key > min_key:
              moves.append((pair, 2, key))

    # 3. Triples
    if target_type in (None, 3) and n >= 3:
      for r, cs in by_rank.items():
        if len(cs) >= 3:
          for trip in combinations(cs, 3):
            if must_include_0 and 0 not in trip:
              continue
            key = (r, trip[2] % 4)
            if min_key is None or key > min_key:
              moves.append((trip, 3, key))

    # 4. 5-card hands (Straights, Flushes, Full Houses, Quads, Straight Flushes)
    if target_type in (None, 5) and n >= 5:
      seen_5 = set()

      # 4a. Full Houses (3 of rank A + 2 of rank B)
      triples_list = [(r, trip) for r, cs in by_rank.items() if len(cs) >= 3 for trip in combinations(cs, 3)]
      pairs_list = [(r, pair) for r, cs in by_rank.items() if len(cs) >= 2 for pair in combinations(cs, 2)]
      for r3, trip in triples_list:
        for r2, pair in pairs_list:
          if r3 == r2:
            continue
          cards = tuple(sorted(trip + pair))
          if must_include_0 and 0 not in cards:
            continue
          key = (3, r3, 0)
          if min_key is None or key > min_key:
            seen_5.add(cards)
            moves.append((cards, 5, key))

      # 4b. Four-of-a-Kind + 1 kicker
      for r4, cs in by_rank.items():
        if len(cs) == 4:
          quad = tuple(cs)
          for kicker in hand:
            if kicker // 4 == r4:
              continue
            cards = tuple(sorted(quad + (kicker,)))
            if must_include_0 and 0 not in cards:
              continue
            key = (4, r4, 0)
            if (min_key is None or key > min_key) and cards not in seen_5:
              seen_5.add(cards)
              moves.append((cards, 5, key))

      # 4c. Flushes (5 cards of the same suit)
      by_suit = {}
      for c in hand:
        by_suit.setdefault(c % 4, []).append(c)
      for s, cs in by_suit.items():
        if len(cs) >= 5:
          for fl in combinations(cs, 5):
            if must_include_0 and 0 not in fl:
              continue
            if fl in seen_5:
              continue
            key = cls._five_card_Order(fl)
            if min_key is None or key > min_key:
              seen_5.add(fl)
              moves.append((fl, 5, key))

      # 4d. Straights (5 consecutive ranks)
      straight_patterns = [tuple(range(start, start + 5)) for start in range(9)] + [
        (0, 1, 2, 11, 12),
        (0, 1, 2, 3, 12),
      ]
      for pat in straight_patterns:
        if all(r in by_rank for r in pat):
          for c0 in by_rank[pat[0]]:
            for c1 in by_rank[pat[1]]:
              for c2 in by_rank[pat[2]]:
                for c3 in by_rank[pat[3]]:
                  for c4 in by_rank[pat[4]]:
                    st = tuple(sorted((c0, c1, c2, c3, c4)))
                    if must_include_0 and 0 not in st:
                      continue
                    if st in seen_5:
                      continue
                    key = cls._five_card_Order(st)
                    if min_key is None or key > min_key:
                      seen_5.add(st)
                      moves.append((st, 5, key))

    return moves

  def valid_moves(self):
    if self.check_win() != -1:
      return []
    hand = self.hands[self.turn]
    is_opening = (len(self.moves) == 0)
    if self.last_play is None:
      return self._generate_combos(hand, target_type=None, min_key=None, must_include_0=is_opening)
    _, target_type, min_key = self.last_play
    plays = self._generate_combos(hand, target_type=target_type, min_key=min_key, must_include_0=False)
    # Player can always choose to PASS (`()`) when following an existing play on the table
    plays.append(())
    return plays

  def make_move(self, move):
    self._state_stack.append((self.turn, self.last_play, self.last_player, self.passes_in_row))
    self.moves.append(move)
    if not move:
      # PASS
      self._hist_planes.append(None)
      self.passes_in_row += 1
      if self.passes_in_row >= 3:
        # All 3 opponents passed -> trick clears and next player (who made `last_play`) gets free lead
        self.last_play = None
        self.passes_in_row = 0
    else:
      cards, _, _ = move
      plane = np.zeros((4, 13), dtype=np.float32)
      h = self.hands[self.turn]
      for c in cards:
        h.remove(c)
        s, r = c % 4, c // 4
        plane[s, r] = 1.0
        self.played_mask[s, r] = 1.0
      self._hist_planes.append(plane)
      self.last_play = move
      self.last_player = self.turn
      self.passes_in_row = 0
    self.turn = (self.turn + 1) % 4

  def unwind_move(self):
    move = self.moves.pop()
    prev_turn, prev_last_play, prev_last_player, prev_passes = self._state_stack.pop()
    self._hist_planes.pop()
    self.turn = prev_turn
    self.last_play = prev_last_play
    self.last_player = prev_last_player
    self.passes_in_row = prev_passes
    if move:
      cards, _, _ = move
      h = self.hands[self.turn]
      for c in cards:
        h.append(c)
        self.played_mask[c % 4, c // 4] = 0.0
      h.sort()
    return move

  def check_win(self) -> int:
    """Returns winning player index `0..3` if a player has 0 cards left, else `-1`."""
    for p in range(4):
      if len(self.hands[p]) == 0:
        return p
    return -1

  def is_over(self) -> bool:
    return self.check_win() != -1

  def raw_penalties(self) -> dict[int, int]:
    """Returns each player's raw penalty points at game end (`0` for winner,
    `cards_left` for `<10` cards, `2 * cards_left` for `10..12`, `39` for `13`)."""
    penalties = {}
    for p in range(4):
      n = len(self.hands[p])
      penalties[p] = 0 if n == 0 else (39 if n == 13 else (2 * n if n >= 10 else n))
    return penalties

  def final_scores(self) -> dict[int, float]:
    """Returns each player's true zero-sum Big 2 score (scaled by `/ 39.0`):
    - Each of the 3 losers gets `-penalties[p] / 39.0` (strictly negative).
    - The winner (`0` cards left) collects the sum of all 3 losers' penalties:
      `+sum(penalties.values()) / 39.0` (strictly positive).
    - The 4 players' scores sum to `0.0`, and ONLY winning the hand yields a
      positive reward."""
    penalties = self.raw_penalties()
    total_pen = float(sum(penalties.values()))
    return {
      p: (total_pen / 39.0 if penalties[p] == 0 else -float(penalties[p]) / 39.0)
      for p in range(4)
    }

  def observe(self, player=None) -> np.ndarray:
    """Constructs the `(220, 4, 13)` observation tensor from `player`'s POV
    (defaults to `(self.turn - 1) % 4`, the player who just made a move).
    The first 215 channels (`ch 0..214`) match the original 215-channel layout
    so older 215-channel checkpoints can be evaluated by slicing `obs[:215]`:
    - `ch 0`: `Me`'s remaining hand (`1.0` at `(suit, rank)` held).
    - `ch 1`: Unseen cards (`1.0` for cards held by the 3 opponents).
    - `ch 2`: Current combination on the table to beat (`1.0` for active cards;
      all `0.0`s if trick cleared).
    - `ch 3..6`: Hand-count planes for `Me`, `Next`, `Across`, `Prev`, broadcast
      across ALL 13 columns so every local rank convolution (`cols 0..12`) can
      directly see opponent card counts at the same column as high cards (`J..2`).
    - `ch 7..214` (`208` channels = `52 * 4` turns in reverse chronological order):
      `hist[0]` is `Me`'s move just made, `hist[1]` is `Prev`, `hist[2]` is `Across`,
      `hist[3]` is `Next`, etc.
    - `ch 215`: Largest card yet to be played (`my_hand U unseen`) — single `1.0`.
    - `ch 216`: Largest unseen card held by opponents (`unseen`) — single `1.0`.
    - `ch 217`: All cards already played (`self.played_mask`).
    - `ch 218`: Which relative player (`Row 0=Me, 1=Next, 2=Across, 3=Prev`)
      played the active `last_play` on the table, broadcast across all 13 columns.
    - `ch 219`: Determining cards of `last_play` (excludes the non-determining
      pair/single kicker in Full House / Four-of-a-Kind so local rank convs do
      not mistake a high kicker for a high Pair/Single play)."""
    if player is None:
      player = (self.turn - 1) % 4
    obs = np.zeros((self.IN_CHANNELS, 4, 13), dtype=np.float32)

    # ch 0: My remaining hand
    for c in self.hands[player]:
      obs[0, c % 4, c // 4] = 1.0

    # ch 1: Unseen cards (in opponents' hands = 1 - my_hand - played_mask)
    obs[1] = 1.0 - obs[0] - self.played_mask
    np.clip(obs[1], 0.0, 1.0, out=obs[1])

    # ch 2: Current combination on the table to beat
    if self.last_play is not None:
      for c in self.last_play[0]:
        obs[2, c % 4, c // 4] = 1.0

    # ch 3..6: Hand counts for Me, Next, Across, Prev.
    # Why broadcast across ALL 13 columns instead of a left-to-right thermometer
    # (`cols 0..cnt-1`)?
    # - Earlier we tried a thermometer along columns `0..12`, where `cnt == 1`
    #   only lit up column 0 (Rank 3) and left columns 1..12 all zero.
    # - However, our 3 Conv2d layers only have a 5-column horizontal receptive
    #   field! So the conv filters inspecting high cards (`J, Q, K, A, 2` at
    #   columns 8..12) could NOT see column 0 (`cnt == 1`) at all, and kept
    #   applying the default midgame rule ("play low cards like 6s first, save
    #   high cards like Aces in hand") even when an opponent had 1 card left!
    # - By broadcasting across all 13 columns and using the 4 rows (which Layer 1's
    #   `(4, 2)` kernel reads all at once at every column):
    #     Row 0: `cnt / 13.0` (continuous normalized hand size)
    #     Row 1: `1.0` if `cnt == 1` else `0.0` (1-card emergency alarm)
    #     Row 2: `1.0` if `cnt == 2` else `0.0` (2-card pair alarm)
    #     Row 3: `1.0` if `cnt <= 5` else `0.0` (5-card / endgame alarm)
    #   every conv filter at every rank (including `J..2` at cols 8..12) sees
    #   both the continuous count and exact tactical alarms right in Layer 1.
    for offset in range(4):
      seat = (player + offset) % 4
      cnt = len(self.hands[seat])
      ch = 3 + offset
      obs[ch, 0, :] = cnt / 13.0
      if cnt == 1:
        obs[ch, 1, :] = 1.0
      if cnt == 2:
        obs[ch, 2, :] = 1.0
      if 0 < cnt <= 5:
        obs[ch, 3, :] = 1.0

    # ch 7..214: Turn-by-turn history in reverse chronological order (most recent first)
    n_hist = len(self._hist_planes)
    max_k = min(n_hist, self.HIST_TURNS)
    for k in range(max_k):
      plane = self._hist_planes[n_hist - 1 - k]
      if plane is not None:
        obs[7 + k] = plane

    # ch 215 (largest card yet to be played) & ch 216 (largest unseen opponent card)
    pm = self.played_mask
    unseen = obs[1]
    top_unplayed = -1
    for c in range(51, -1, -1):
      if pm[c % 4, c // 4] == 0.0:
        obs[215, c % 4, c // 4] = 1.0
        top_unplayed = c
        break
    if top_unplayed >= 0:
      for c in range(top_unplayed, -1, -1):
        if unseen[c % 4, c // 4] > 0.0:
          obs[216, c % 4, c // 4] = 1.0
          break

    # ch 217: All cards already played
    obs[217] = pm

    # ch 218 (who played last_play) & ch 219 (determining cards of last_play)
    if self.last_play is not None:
      owner_offset = (self.last_player - player) % 4
      obs[218, owner_offset, :] = 1.0
      cards, ctype, key = self.last_play
      if ctype == 5 and key[0] in (3, 4):
        main_rank = key[1]
        for c in cards:
          if c // 4 == main_rank:
            obs[219, c % 4, c // 4] = 1.0
      else:
        obs[219] = obs[2]

    return obs

  def closeness_factor(self, idx: int, total_moves: int) -> float:
    """Why `0.25 + 0.75 * (idx / total_moves)` instead of `idx / total_moves`
    (Connect 4 default) or `1.0` (no discount)?
    - In Big 2, `total_moves` includes every PASS (`~55` moves/game), while 5-card
      hands and combo-breaking choices happen in the first `~15` moves (when
      players still hold 7..13 cards).
    - With pure `idx / total_moves` (`big2_10m_new`), Move 1 gets scaled by
      `1/55 ≈ 0.018`, squashing all early-turn outputs to `~0.008` so the model
      barely differentiates `4-4-4 + 4-4` from `8-8-8 + K-K` (only 40.3% smaller
      pair selection in Full Houses).
    - With flat `1.0` (`big2_10m_noclose`), early moves learn strong combo
      preferences (81.8% smaller-pair selection in Full Houses and more wins),
      but giving Move 1's high-variance rollout outcome the same `1.0` weight as
      Move 50 adds noise that hurts late-game penalty damage control (`-305` $
      against `big2_10m_new`).
    - Using a `0.25` floor (`0.25 + 0.75 * (idx / total_moves)`, `big2_10m_midclose`)
      gives Move 1 enough signal to learn opening/combo play (81.8% smaller-pair
      selection) while still weighting low-variance late-game moves 4x higher,
      beating all 10-minute baselines in 500-game 2v2 arena matchups:
        * vs `big2_10m_base` (215ch, `idx/total_moves`): `$: +1505` (`+1.50/seat`, 307/500 wins)
        * vs `big2_10m_noclose` (220ch, `1.0`):          `$: +802`  (`+0.80/seat`, 292/500 wins)
        * vs `big2_10m_new` (220ch, `idx/total_moves`):  `$: +372`  (`+0.37/seat`, 273/500 wins)"""
    return 0.25 + 0.75 * (idx / total_moves)

  def normalized_board(self):
    return self.observe(player=(self.turn - 1) % 4)

  def unwind_normalized(self):
    """Unwinds the completed game from final move to first move, returning
    `(mover_final_score, total_moves, move_idx, move, obs_from_mover_pov)`
    for each move."""
    scores = self.final_scores()
    total_moves = len(self.moves)
    result = []
    while self.moves:
      move_idx = len(self.moves)
      mover = (self.turn - 1) % 4
      obs = self.observe(player=mover)
      move = self.unwind_move()
      result.append((scores[mover], total_moves, move_idx, move, obs))
    return result

  def show(self):
    print(str(self))

  def __str__(self):
    last_s = format_move(self.last_play) if self.last_play else "None (Free Lead)"
    counts = [f"P{p}:{len(self.hands[p])}" for p in range(4)]
    p0_hand = " ".join(card_str(c) for c in self.hands[0])
    return (
      f"Turn: P{self.turn} | Counts: {' '.join(counts)} | "
      f"Table: {last_s} (by P{self.last_player}, passes={self.passes_in_row})\n"
      f"P0 Hand: [{p0_hand}]"
    )

  @classmethod
  def make_model(cls, in_channels=None, out_dim=2):
    if in_channels is None:
      in_channels = cls.IN_CHANNELS
    return Big2Model(in_channels=in_channels, out_dim=out_dim)

  @classmethod
  def load_model_from_state_dict(cls, state_dict):
    # Backward-compatibility shim for `in_channels` and `out_dim`:
    # Reads `in_channels` from `layers.0.weight` (e.g. 215 for earlier checkpoints
    # vs 220 with the tactical summary planes) so older and newer models can be
    # loaded and pitted against each other in `play_models`.
    in_channels = state_dict["layers.0.weight"].shape[1]
    out_dim = state_dict["layers.10.weight"].shape[0]
    model = cls.make_model(in_channels=in_channels, out_dim=out_dim)
    load_state_dict(model, state_dict)
    return model
