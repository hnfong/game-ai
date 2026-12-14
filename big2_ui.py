import os
import sys

# Avoid macOS Objective-C autorelease pool collision between Tk 9.0's mainloop
# and tinygrad's Metal Objective-C bridge (`objc_autoreleasePoolPop` crash).
os.environ.setdefault("DEV", "CPU")

import tkinter as tk
from tkinter import scrolledtext
import numpy as np

from big2 import Big2, RANKS, FIVE_CARD_NAMES
from game_model import load_model, evaluate_boards

SUIT_SYMBOLS = ("♦", "♣", "♥", "♠")
SUIT_COLORS = ("#d60000", "#111111", "#d60000", "#111111")
PLAYER_NAMES = ("You (P0)", "Computer A (P1)", "Computer B (P2)", "Computer C (P3)")


def card_unicode(c: int) -> str:
  return f"{RANKS[c // 4]}{SUIT_SYMBOLS[c % 4]}"


def move_unicode(move) -> str:
  if not move:
    return "PASS"
  cards, ctype, key = move
  s = " ".join(card_unicode(c) for c in cards)
  if ctype == 5:
    return f"{s} ({FIVE_CARD_NAMES[key[0]]})"
  return s


class NetBig2UI:
  def __init__(self, root: tk.Tk, model_path: str = "big2.model.safetensors"):
    self.root = root
    if not os.path.exists(model_path) and os.path.exists(f"{model_path}.model.safetensors"):
      model_path = f"{model_path}.model.safetensors"
    elif not os.path.exists(model_path) and os.path.exists(f"{model_path}.safetensors"):
      model_path = f"{model_path}.safetensors"
    self.model_path = model_path
    print(f"Loading Big2 model from: {os.path.abspath(self.model_path)}")
    self.root.title(f"Net Big2 — Model: {self.model_path}")
    self.root.geometry("820x560")
    self.root.configure(bg="#008800")

    self.model = load_model(self.model_path, game_cls=Big2)
    self.round_num = 0
    self.wins = [0, 0, 0, 0]
    self.dollars = [0, 0, 0, 0]

    self.game: Big2 = None
    self.selected_cards: set[int] = set()
    self.last_action_per_seat = [None, None, None, None]  # Move or "PASS" or None
    self.reveal_ai_hands = False
    self._ai_after_id = None

    self._build_layout()
    self.start_new_round()

  def _build_layout(self):
    # Full-window green felt canvas so all 3 AI hands fit across the top (like Net Big2)
    self.canvas = tk.Canvas(self.root, width=820, height=532, bg="#008800", highlightthickness=0)
    self.canvas.place(x=0, y=0)
    self.canvas.bind("<Button-1>", self._on_canvas_click)

    # Right-side control & log panel (matching Net Big2 layout)
    self.round_label = tk.Label(
      self.root, text="Current Round: 1", bg="#008800", fg="white", font=("Helvetica", 12, "bold")
    )
    self.round_label.place(x=575, y=245)

    self.btn_hint = tk.Button(
      self.root, text="AI Hint", width=6, command=self._on_ai_hint
    )
    self.btn_hint.place(x=505, y=272)

    self.btn_next_round = tk.Button(
      self.root, text="Next\nRound", width=6, height=2, command=self.start_new_round, state=tk.DISABLED
    )
    self.btn_next_round.place(x=505, y=305)

    self.btn_reveal = tk.Button(
      self.root, text="Reveal\nAI", width=6, height=2, command=self._toggle_reveal_ai
    )
    self.btn_reveal.place(x=505, y=360)

    self.btn_clear_log = tk.Button(
      self.root, text="Empty log box", width=14, command=self._clear_log
    )
    self.btn_clear_log.place(x=680, y=272)

    self.btn_send = tk.Button(
      self.root, text="Send\nCard", width=6, height=2, command=self._on_send_card
    )
    self.btn_send.place(x=505, y=420)

    self.btn_pass = tk.Button(
      self.root, text="Pass", width=6, height=1, command=self._on_pass
    )
    self.btn_pass.place(x=505, y=485)

    self.log_box = scrolledtext.ScrolledText(
      self.root, width=33, height=13, font=("Menlo", 10), state=tk.DISABLED
    )
    self.log_box.place(x=580, y=305)

    # Bottom status bar
    self.status_var = tk.StringVar(value="Game started")
    self.status_bar = tk.Label(
      self.root, textvariable=self.status_var, bd=1, relief=tk.SUNKEN, anchor=tk.W, padx=6
    )
    self.status_bar.place(x=0, y=532, width=820, height=28)

  def _log(self, msg: str):
    self.log_box.configure(state=tk.NORMAL)
    self.log_box.insert(tk.END, msg + "\n")
    self.log_box.see(tk.END)
    self.log_box.configure(state=tk.DISABLED)

  def _clear_log(self):
    self.log_box.configure(state=tk.NORMAL)
    self.log_box.delete("1.0", tk.END)
    self.log_box.configure(state=tk.DISABLED)

  def _toggle_reveal_ai(self):
    self.reveal_ai_hands = not self.reveal_ai_hands
    self.btn_reveal.configure(text="Hide\nAI" if self.reveal_ai_hands else "Reveal\nAI")
    self._redraw()

  def start_new_round(self):
    if self._ai_after_id is not None:
      self.root.after_cancel(self._ai_after_id)
      self._ai_after_id = None

    self.round_num += 1
    self.round_label.configure(text=f"Current Round: {self.round_num}")
    self.game = Big2()
    self.selected_cards.clear()
    self.last_action_per_seat = [None, None, None, None]
    self.btn_next_round.configure(state=tk.DISABLED)

    starter = self.game.turn
    if self.round_num == 1:
      self._log(f"Loaded model: {self.model_path}")
    self._log(f"=== Round {self.round_num} (Starter: {PLAYER_NAMES[starter]}) ===")
    self.status_var.set(f"[{self.model_path}] Round {self.round_num} — {PLAYER_NAMES[starter]} holds 3♦")
    self._redraw()
    self._schedule_turn()

  def _schedule_turn(self):
    if self.game.is_over():
      self._on_game_over()
      return
    if self.game.turn == 0:
      # Human turn
      self.btn_send.configure(state=tk.NORMAL)
      can_pass = (self.game.last_play is not None)
      self.btn_pass.configure(state=tk.NORMAL if can_pass else tk.DISABLED)
      self.btn_hint.configure(state=tk.NORMAL)
      self._redraw()
    else:
      # AI turn
      self.btn_send.configure(state=tk.DISABLED)
      self.btn_pass.configure(state=tk.DISABLED)
      self.btn_hint.configure(state=tk.DISABLED)
      self._redraw()
      self._ai_after_id = self.root.after(450, self._run_ai_turn)

  def _run_ai_turn(self):
    self._ai_after_id = None
    if self.game.is_over() or self.game.turn == 0:
      return
    seat = self.game.turn
    moves = self.game.valid_moves()
    t = []
    for mv in moves:
      self.game.make_move(mv)
      t.append(self.game.normalized_board())
      self.game.unwind_move()
    results = evaluate_boards(self.model, self.game, t)
    best_idx = int(np.argmax(results))
    chosen = moves[best_idx]
    score = float(results[best_idx])

    self.last_action_per_seat[seat] = chosen
    if chosen and self.game.passes_in_row == 0 and self.game.last_play is None:
      # Starting a fresh trick: clear other seats' old trick badges
      for s in range(4):
        if s != seat:
          self.last_action_per_seat[s] = None

    self.game.make_move(chosen)
    self._log(f"P{seat} ({PLAYER_NAMES[seat].split()[1]}): {move_unicode(chosen)}  [{score:+.3f}]")
    if self.game.last_play is None:
      self._log(f"  -> All passed! Trick won by {PLAYER_NAMES[self.game.turn]}")
      self.last_action_per_seat = [None, None, None, None]

    self._redraw()
    self._schedule_turn()

  def _on_ai_hint(self):
    if self.game.is_over() or self.game.turn != 0:
      return
    moves = self.game.valid_moves()
    t = []
    for mv in moves:
      self.game.make_move(mv)
      t.append(self.game.normalized_board())
      self.game.unwind_move()
    results = evaluate_boards(self.model, self.game, t)
    order = np.argsort(results)[::-1]
    top_lines = []
    for idx in order[:4]:
      mv = moves[int(idx)]
      top_lines.append(f"{move_unicode(mv)}: {results[int(idx)]:+.3f}")
    self._log("AI Hint -> " + " | ".join(top_lines))
    best_mv = moves[int(order[0])]
    self.selected_cards = set(best_mv[0]) if best_mv else set()
    self._redraw()

  def _on_send_card(self):
    if self.game.is_over() or self.game.turn != 0:
      return
    if not self.selected_cards:
      self.status_var.set("Select cards from your hand first (click cards to toggle)!")
      return
    chosen_tuple = tuple(sorted(self.selected_cards))
    moves = self.game.valid_moves()
    matched = next((mv for mv in moves if mv and mv[0] == chosen_tuple), None)
    if matched is None:
      if len(self.game.moves) == 0 and 0 not in chosen_tuple:
        self.status_var.set("Invalid play: opening move of the game must include 3♦!")
      elif self.game.last_play is not None:
        self.status_var.set(f"Invalid play: must beat {move_unicode(self.game.last_play)} with same number of cards!")
      else:
        self.status_var.set("Invalid card combination!")
      return

    # Evaluate human move with model just to show score in log
    self.game.make_move(matched)
    sc = float(evaluate_boards(self.model, self.game, [self.game.normalized_board()])[0])
    self.game.unwind_move()

    if self.game.last_play is None:
      self.last_action_per_seat = [None, None, None, None]
    self.last_action_per_seat[0] = matched
    self.selected_cards.clear()
    self.game.make_move(matched)
    self._log(f"You (P0): {move_unicode(matched)}  [{sc:+.3f}]")
    if self.game.last_play is None:
      self._log(f"  -> All passed! Trick won by {PLAYER_NAMES[self.game.turn]}")
      self.last_action_per_seat = [None, None, None, None]
    self.status_var.set(f"You played {move_unicode(matched)}")
    self._redraw()
    self._schedule_turn()

  def _on_pass(self):
    if self.game.is_over() or self.game.turn != 0:
      return
    if self.game.last_play is None:
      self.status_var.set("Cannot Pass on a free lead — you must play a card/combination!")
      return
    self.selected_cards.clear()
    self.last_action_per_seat[0] = ()
    self.game.make_move(())
    self._log("You (P0): PASS")
    if self.game.last_play is None:
      self._log(f"  -> All passed! Trick won by {PLAYER_NAMES[self.game.turn]}")
      self.last_action_per_seat = [None, None, None, None]
    self.status_var.set("You passed")
    self._redraw()
    self._schedule_turn()

  def _on_game_over(self):
    self.btn_send.configure(state=tk.DISABLED)
    self.btn_pass.configure(state=tk.DISABLED)
    self.btn_hint.configure(state=tk.DISABLED)
    self.btn_next_round.configure(state=tk.NORMAL)

    w = self.game.check_win()
    self.wins[w] += 1

    # Compute traditional penalty points for each player
    penalties = []
    for p in range(4):
      n = len(self.game.hands[p])
      pen = 0 if n == 0 else (39 if n == 13 else (2 * n if n >= 10 else n))
      penalties.append(pen)
    total_pen = sum(penalties)
    for p in range(4):
      if p == w:
        self.dollars[p] += total_pen
      else:
        self.dollars[p] -= penalties[p]

    pen_str = ", ".join(f"P{p}:-{penalties[p]} ({len(self.game.hands[p])} left)" for p in range(4) if p != w)
    self._log(f"*** Round {self.round_num} Winner: {PLAYER_NAMES[w]}! Penalties: {pen_str} ***")
    self.status_var.set(f"Round {self.round_num} over — Winner: {PLAYER_NAMES[w]}! Click 'Next Round' to play again.")
    self._redraw()

  def _on_canvas_click(self, event):
    if self.game is None or self.game.is_over() or self.game.turn != 0:
      return
    hand = self.game.hands[0]
    if not hand:
      return
    # Check human cards from rightmost (top) to leftmost so overlapping cards click cleanly
    x0_base = 20
    step = 28
    card_w, card_h = 54, 86
    for i in reversed(range(len(hand))):
      c = hand[i]
      is_sel = (c in self.selected_cards)
      cx = x0_base + i * step
      cy = 395 - (16 if is_sel else 0)
      if cx <= event.x <= cx + card_w and cy <= event.y <= cy + card_h:
        if is_sel:
          self.selected_cards.remove(c)
        else:
          self.selected_cards.add(c)
        self._redraw()
        break

  def _draw_card(self, x: int, y: int, c: int, w: int = 54, h: int = 86, highlight: bool = False):
    bg = "#ffffcc" if highlight else "white"
    self.canvas.create_rectangle(x, y, x + w, y + h, fill=bg, outline="#111111", width=1.5)
    r_str = RANKS[c // 4]
    s_str = SUIT_SYMBOLS[c % 4]
    col = SUIT_COLORS[c % 4]
    self.canvas.create_text(x + 6, y + 6, text=r_str, fill=col, font=("Helvetica", 13, "bold"), anchor=tk.NW)
    self.canvas.create_text(x + 6, y + 23, text=s_str, fill=col, font=("Helvetica", 13), anchor=tk.NW)
    self.canvas.create_text(x + w // 2, y + h // 2 + 8, text=s_str, fill=col, font=("Helvetica", 22))

  def _draw_card_back(self, x: int, y: int, w: int = 32, h: int = 56):
    self.canvas.create_rectangle(x, y, x + w, y + h, fill="#334488", outline="white", width=1)
    self.canvas.create_rectangle(x + 3, y + 3, x + w - 3, y + h - 3, fill="#4455aa", outline="#99aadd", width=1)

  def _redraw(self):
    self.canvas.delete("all")
    if self.game is None:
      return

    # 1. Draw the 3 AI players across the top (Computer A = P1, Computer B = P2, Computer C = P3)
    ai_x_positions = {1: 15, 2: 285, 3: 555}
    for seat, x_pos in ai_x_positions.items():
      is_turn = (self.game.turn == seat and not self.game.is_over())
      name_col = "#ffff00" if is_turn else "white"
      title = f"▶ Computer {'ABC'[seat-1]} (P{seat})" if is_turn else f"Computer {'ABC'[seat-1]} (P{seat})"
      self.canvas.create_text(x_pos + 115, 16, text=title, fill=name_col, font=("Helvetica", 11, "bold"))
      self.canvas.create_text(
        x_pos, 42, text=f"W: {self.wins[seat]}\n$: {self.dollars[seat]}\nCards: {len(self.game.hands[seat])}",
        fill="white", font=("Helvetica", 10), anchor=tk.NW
      )
      # Draw face-down card backs (or reveal if game over or `reveal_ai_hands` is toggled)
      hand = self.game.hands[seat]
      bx0 = x_pos + 58
      for idx, c in enumerate(hand):
        if self.game.is_over() or self.reveal_ai_hands:
          self._draw_card(bx0 + idx * 16, 32, c, w=38, h=58)
        else:
          self._draw_card_back(bx0 + idx * 12, 32, w=30, h=54)

      # Show what this AI seat played/passed most recently in the current trick
      act = self.last_action_per_seat[seat]
      if act == ():
        self.canvas.create_text(bx0 + 60, 110, text="PASS", fill="#ffdddd", font=("Helvetica", 12, "bold"))
      elif act:
        for idx, c in enumerate(act[0]):
          self._draw_card(bx0 + idx * 24, 98, c, w=46, h=70)

    # 2. Draw center table active combination to beat
    self.canvas.create_rectangle(20, 185, 480, 335, outline="#00aa00", width=1.5)
    if self.game.last_play is not None:
      cards, ctype, key = self.game.last_play
      label = f"Table to beat (by {PLAYER_NAMES[self.game.last_player]}): {move_unicode(self.game.last_play)}"
      self.canvas.create_text(250, 200, text=label, fill="#ffffaa", font=("Helvetica", 11, "bold"))
      start_x = 250 - (len(cards) * 32) // 2
      for idx, c in enumerate(cards):
        self._draw_card(start_x + idx * 32, 218, c, w=54, h=86, highlight=True)
    else:
      self.canvas.create_text(
        250, 255, text="Free Lead (Table Cleared)", fill="#aaffaa", font=("Helvetica", 13, "bold")
      )

    # 3. Draw human player's turn indicator & stats
    if self.game.turn == 0 and not self.game.is_over():
      self.canvas.create_text(110, 358, text="▼ Your turn (click cards to select)", fill="#ffff00", font=("Helvetica", 12, "bold"))
    elif self.last_action_per_seat[0] == ():
      self.canvas.create_text(110, 358, text="You passed", fill="#ffdddd", font=("Helvetica", 11, "bold"))

    self.canvas.create_text(
      435, 445, text=f"W: {self.wins[0]}\n$: {self.dollars[0]}", fill="white", font=("Helvetica", 11, "bold"), anchor=tk.NW
    )

    # 4. Draw human player's hand at bottom left
    hand0 = self.game.hands[0]
    x0_base = 20
    step = 28
    for i, c in enumerate(hand0):
      is_sel = (c in self.selected_cards)
      cx = x0_base + i * step
      cy = 395 - (16 if is_sel else 0)
      self._draw_card(cx, cy, c, w=54, h=86, highlight=is_sel)


def main():
  model_path = sys.argv[1] if len(sys.argv) > 1 else "big2.model.safetensors"
  root = tk.Tk()
  NetBig2UI(root, model_path=model_path)
  root.mainloop()


if __name__ == "__main__":
  main()
