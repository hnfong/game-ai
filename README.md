# game-ai

## Human comment

This is another mostly vibe-coded thing.

Mainly for me to explore and try out MCTS/CNN game AIs.

I do not assume moral responsibility for anything in this repo.

Big2 on web can be found here: https://hnfong.github.io/game-ai/webbig2.html

## Below are AI generated.

A lightweight, hackable game-AI framework built with [tinygrad](https://github.com/tinygrad/tinygrad/) and NumPy.

The core design goal is **strict separation between game rules and AI scaffolding**:
- Adding or tweaking a game only requires implementing a `Game` subclass (and its neural network model class).
- All self-play simulation, Monte Carlo Tree Search (MCTS), leaf tactical DFS, endgame rewind/branching, rolling replay-buffer training, and model-vs-model arena evaluation live in `game_model.py`.

Currently implemented games:
1. **Connect 4 (`connect4.py`)** — 2-player perfect-information grid game (supports 1-ply greedy and MCTS + tactical DFS).
2. **Big 2 / Dai Di (`big2.py`)** — 4-player imperfect-information climbing card game, including a desktop Tkinter GUI (`big2_ui.py`) and a zero-dependency WebAssembly browser UI (`webbig2` in `web/`).

---

## Repository Layout

| File / Directory | Description |
| :--- | :--- |
| `game.py` | Base `Game` class defining the generic game interface (`valid_moves`, `make_move`, `unwind_move`, `check_win`, `observe`, `symmetries`, `closeness_factor`, `unwind_normalized`) and default training/search hyperparameters. |
| `connect4.py` | `Connect4(Game)` implementation with $O(1)$ height/win checking and `Connect4Model` (`6×7` conv net with 2 output logits: `[value, end_closeness]`). |
| `big2.py` | 4-player `Big2(Game)` implementation (`(220, 4, 13)` `Channels × Suits × Ranks` observation tensor, true zero-sum penalty scoring) and `Big2Model` (`(4,2) -> (1,3) -> (1,2)` conv net). |
| `game_model.py` | Game-agnostic search (MCTS + minimax bound propagation + 1/2-ply leaf DFS), batched 1-ply self-play, $K$-ply endgame rewind, replay-buffer training loop, CLI interactive play, and model-vs-model arena. |
| `big2_ui.py` | Standalone Python `tkinter` desktop GUI for playing Big 2 against 3 AI players (`Reveal AI`, `AI Hint`, score & trick log). |
| `export_big2_wasm.py` | Compiles `Big2Model` + `.safetensors` weights into a standalone WebAssembly module (`web/big2_ai.wasm`) using Tinygrad's `CPU` (`ClangRenderer`) C codegen + `clang --target=wasm32`. |
| `Makefile` | `make web` target to re-export `web/big2_ai.wasm` from the latest model checkpoint; `make pages` syncs `web/` into `docs/`. |
| `web/` | **`webbig2`** (`web/index.html` + `web/big2_ai.wasm`) — browser UI running AI inference locally in WebAssembly with zero external JS/npm dependencies. |
| `docs/` | Copy of `web/` served by GitHub Pages at <https://hnfong.github.io/game-ai/> (regenerate with `make pages`). |

---

## Usage Guide

All Python commands below are run from `./game-ai/` using `uv run python ...`.

### 1. Play Interactively in the Terminal

```bash
# Play Connect 4 (defaults to connect4.model.safetensors with default MCTS sims)
uv run python game_model.py
uv run python game_model.py connect4 connect4.model.safetensors

# Force 1-ply greedy or a custom MCTS leaf-evaluation budget via suffix:
uv run python game_model.py connect4 connect4.model.safetensors:greedy
uv run python game_model.py connect4 connect4.model.safetensors:mcts=64

# Play Big 2 in the terminal (You = P0 vs 3 AI opponents P1..P3):
uv run python game_model.py big2
uv run python game_model.py big2 big2.model.safetensors
```

### 2. Play Big 2 in the Desktop GUI (`big2_ui.py`)

```bash
# Uses big2.model.safetensors by default, or pass any checkpoint path:
uv run python big2_ui.py
uv run python big2_ui.py big2_10m_midclose.model.safetensors
```
*(Note: `big2_ui.py` automatically sets `DEV=CPU` before importing `tkinter` to avoid a macOS Tk 9.0 / Metal Objective-C autorelease pool collision.)*

### 3. Play Big 2 in the Browser (`webbig2`)

```bash
# 1. Export the model weights + Tinygrad C kernels to web/big2_ai.wasm:
make web
# Or export a specific checkpoint:
uv run python export_big2_wasm.py big2_10m_midclose.model.safetensors

# 2. Serve ./web over HTTP and open http://localhost:8000 in your browser:
cd web && python3 -m http.server 8000
```

---

### 4. Pit Two Models Against Each Other (Arena Mode)

Pass two model specs and an optional number of games (`default = 100`):

```bash
uv run python game_model.py [connect4|big2] <model1[:mcts=N|:greedy]> <model2[:mcts=N|:greedy]> [n_games]
```

#### Connect 4 Arena Examples
Alternates which model plays first (`Player +1`) and second (`Player -1`), with small opening exploration (`eps=0.1`) so deterministic models explore diverse game lines:
```bash
# Compare two checkpoints (1-ply greedy by default in arena unless :mcts is passed)
uv run python game_model.py connect4 connect4_rewind both_fixed 100

# Compare MCTS vs 1-ply greedy on the same checkpoint
uv run python game_model.py connect4 mcts_dfs_imp:mcts=48 mcts_dfs_imp 100

# Compare two models both using 48-leaf MCTS
uv run python game_model.py connect4 connect4_rewind:mcts=48 mcts_dfs_imp:mcts=48 100

# Pass n_games=1 to print a single deterministic game move-by-move
uv run python game_model.py connect4 connect4_rewind:mcts=48 both_fixed 1
```

#### Big 2 Arena Examples (2v2 Alternating Seats, True Zero-Sum `$:`)
In 4-player Big 2, `play_models` assigns 2 seats (`{0, 2}` on even games, `{1, 3}` on odd games) to `model1` and the other 2 seats to `model2` so deal and seat-order luck cancel out.
It reports **true zero-sum net `$:` winnings** (winner collects `+sum(penalties)` from the 3 losers, so `model1_$ + model2_$ == 0`) as well as total hands won:
```bash
# Compare two Big 2 models over 500 games (older 215-ch and newer 220-ch models are cross-compatible)
uv run python game_model.py big2 big2_10m_midclose.model.safetensors big2_10m_base.model.safetensors 500

# Watch a single game move-by-move with model evaluation scores
uv run python game_model.py big2 big2_10m_midclose.model.safetensors big2_1hr.model.safetensors 1
```

---

### 5. Training & Resuming Models

#### Train from Scratch
```bash
# Train Connect 4 (saves to connect4.model.safetensors by default, or pass a custom path)
uv run python game_model.py connect4 train
uv run python game_model.py connect4 train my_c4.model.safetensors

# Train Big 2 with default hyperparameters in Big2 class
uv run python game_model.py big2 train big2.model.safetensors
```

#### High-Throughput GPU-Saturated Big 2 Training (~1 Hour Run)
On Apple Silicon macOS, set `AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1` to prevent Metal command-buffer timeouts during long runs:
```bash
AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 \
GMAI_TRAIN_STEPS=10000 \
GMAI_UPDATES_PER_STEP=20 \
GMAI_BATCH_SIZE=1024 \
GMAI_PARALLEL_SELFPLAY=8 \
GMAI_BUFFER_CAP=250000 \
uv run python game_model.py big2 train big2.model.safetensors
```
*(Checkpoints are automatically saved to the target file every 500 outer steps and upon completion.)*

#### Resume Training from an Existing Snapshot
You can continue training from any existing checkpoint either in-place (`GMAI_RESUME=1`) or from a specific source checkpoint (`GMAI_RESUME=<path>` or a 3rd CLI argument after `train`):
```bash
# 1. Resume in-place (loads big2.model.safetensors and continues saving to it):
AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 \
GMAI_RESUME=1 \
GMAI_TRAIN_STEPS=10000 \
GMAI_UPDATES_PER_STEP=20 \
GMAI_BATCH_SIZE=1024 \
GMAI_PARALLEL_SELFPLAY=8 \
GMAI_BUFFER_CAP=250000 \
uv run python game_model.py big2 train big2.model.safetensors

# 2. Resume from big2_10k.model.safetensors and save into big2_20k.model.safetensors:
AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 \
GMAI_TRAIN_STEPS=10000 \
GMAI_UPDATES_PER_STEP=20 \
GMAI_BATCH_SIZE=1024 \
GMAI_PARALLEL_SELFPLAY=8 \
GMAI_BUFFER_CAP=250000 \
uv run python game_model.py big2 train big2_20k.model.safetensors big2_10k.model.safetensors
```
*(Note: When resuming, replay buffer pre-warming automatically mixes 50% batched model self-play and 50% random playouts so the resumed weights are not shocked by 100% random-play gradients. Resuming also supports warm-starting a `220`-channel model from an older `215`-channel checkpoint by zero-padding the 5 new input channels in Layer 1.)*

#### Environment Variables Reference (`GMAI_*`)

| Environment Variable | Description | Default (`Connect4` / `Big2`) |
| :--- | :--- | :--- |
| `GMAI_TRAIN_STEPS` | Outer training steps (`1667` $\approx$ 10m, `10000` $\approx$ 1h for Big 2) | `600` / `400` |
| `GMAI_UPDATES_PER_STEP` | Mini-batch GPU gradient updates per outer step | `10` / `12` (`20` for 1h run) |
| `GMAI_BATCH_SIZE` | Training mini-batch size sampled from replay buffer | `512` / `1024` |
| `GMAI_PARALLEL_SELFPLAY` | Number of 1-ply self-play games run in lockstep on GPU | `4` / `8` |
| `GMAI_BUFFER_CAP` | Rolling circular replay buffer capacity (in board states) | `180000` / `120000` (`250000` for 1h+) |
| `GMAI_PREWARM_GAMES` | Number of games simulated before step 0 to seed the buffer | `1500` / `400` |
| `GMAI_ENDGAME_REWIND` | Plies $K$ to rewind & exhaustively branch at game end | `1` / `1` |
| `GMAI_TRAIN_MCTS_SIMS` | MCTS leaf evaluation budget during training self-play (`0` = 1-ply) | `16` / `0` |
| `GMAI_MCTS_SIMS` | Default MCTS leaf evaluation budget during play/arena | `48` / `0` |
| `GMAI_TRAIN_TEMP` | Softmax exploration temperature during training self-play | `0.25` / `0.20` |
| `GMAI_IN_CHANNELS` | Override model input channels (e.g. `215` for legacy Big 2 baseline) | `1` / `220` |
| `GMAI_RESUME` | Resume training from checkpoint (`1` for in-place, or path) | unset |

---

## Architectural Highlights & Design Notes

### 1. After-State ("Mover's POV") Value Convention
Every board/observation passed to a model is constructed **after** a candidate move is made, normalized to the **mover's (`Me`) own perspective**:
- In 2-player Connect 4, the mover's stones are `+1` and the next player's stones are `-1`.
- In 4-player Big 2, seats are rotated relative to the mover `p` (`Me = p`, `Next = (p+1)%4`, `Across = (p+2)%4`, `Prev = (p+3)%4`), and `ch 0` only contains `Me`'s own hand (no peeking at opponents' hidden cards).
- Consequently, every player selects moves via `argmax` over candidate after-states.

### 2. Two-Logit Output (`[value, end_closeness]`) & MCTS + Leaf Tactical DFS
Models output 2 logits:
- **Logit 0 (`value`):** Expected game outcome from the mover's POV (`winner * game.closeness_factor(idx, total_moves)`).
- **Logit 1 (`end_closeness` $\in [0, 1]$):** `idx / total_moves` (weighted by `0.25` in the MSE loss), estimating how close the game is to finishing even when `value` is near `0` in a sharp, balanced position.
- During MCTS (`_expand_node_with_dfs`), leaf expansion checks for immediate 1-ply opponent wins upfront (`_dfs_tactical_solve(depth=1)`) and triggers a 2-ply full-width minimax verification (`depth=2`) whenever `end_closeness >= 0.65` or `|value| >= 0.45`, propagating exact proven win/loss bounds (`proven = +1 / -1`) up the MCTS tree via `_update_proven`.

### 3. Endgame Rewind & $K$-Ply Exhaustive Branching (`ENDGAME_REWIND_DEPTH = 1`)
Standard trajectory training (`unwind_normalized`) only records the single move actually played at each turn. When a training game ends at move $T$, `simulate_game` rewinds $K + 1$ plies to the pre-terminal state $S_{T-1-K}$, exhaustively tries **all** legal moves for $K$ plies, rolls out non-terminal depth-$K$ leaves once using the active playout strategy, and records all counterfactual branch-root outcomes into `game.endgame_samples`. This teaches the network side-by-side counterfactuals at critical endgame turns (e.g., sacrificing a high card or playing a pair in Big 2 when the next player is down to 1 card).

### 4. `Game.closeness_factor(idx, total_moves)`
- **Connect 4 (`idx / total_moves`):** Move 1 starts from an identical empty board, so early moves are discounted strongly toward `0`.
- **Big 2 (`0.25 + 0.75 * (idx / total_moves)`):** In Big 2, `total_moves` (~55) includes every `PASS`, while 5-card combinations and combo-breaking choices occur in the first ~15 moves when players still hold 7–13 cards. Using a `0.25` floor prevents Move 1 targets from being squashed by `1/55` (improving Full House smaller-pair selection from `40.3%` to `81.8%`) while still weighting low-variance late-game moves up to $4\times$ higher.

### 5. Big 2 `(220, 4, 13)` Observation Tensor (`Channels × 4 Suits × 13 Ranks`)
The first 215 channels (`ch 0..214`) form a backward-compatible prefix so older 215-channel checkpoints and newer 220-channel checkpoints can play directly against each other:
- `ch 0`: `Me`'s remaining hand.
- `ch 1`: Unseen cards (held by the 3 opponents).
- `ch 2`: Current combination on the table to beat (`last_play`).
- `ch 3..6`: Hand counts + tactical alarms (`cnt/13`, `cnt==1`, `cnt==2`, `cnt<=5`) for `Me`, `Next`, `Across`, `Prev`, broadcast across all 13 rank columns so every local conv filter sees opponent card counts alongside high cards (`J..2`).
- `ch 7..214`: 208 turn-history planes (`52 × 4` strict upper bound) in reverse chronological order.
- `ch 215`: Single `1.0` at the largest card yet to be played (`my_hand ∪ unseen`).
- `ch 216`: Single `1.0` at the largest unseen card held by opponents (`unseen`).
- `ch 217`: All cards already played (`played_mask`).
- `ch 218`: Relative player (`Me / Next / Across / Prev`) who played `last_play`, broadcast across all 13 columns.
- `ch 219`: Determining cards of `last_play` (excludes the non-determining pair/single kicker in Full House and Four-of-a-Kind so local conv filters do not mistake throwing away a high kicker for playing a high Pair/Single).
