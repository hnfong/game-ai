WEB_MODEL ?= big2.model.safetensors

.PHONY: web pages
web:
	uv run python export_big2_wasm.py $(WEB_MODEL)
	rm -f web/big2_ai_generated.c

# Sync web/ into docs/ (served at https://hnfong.github.io/game-ai/).
# NOTE: the directory name "docs" is a hardcoded GitHub Pages convention —
# the Pages settings only offer "branch root" or "/docs" as source folders,
# so don't rename it. GitHub Pages must be enabled in repo settings
# (Settings -> Pages -> Deploy from a branch -> main -> /docs).
pages:
	cp web/index.html web/webbig2.html web/big2_ai.wasm docs/

connect4.model.safetensors:
	uv run python train connect4

big2.model.safetensors: *.py
	AGX_RELAX_CDM_CTXSTORE_TIMEOUT=1 GMAI_TRAIN_STEPS=10000 GMAI_UPDATES_PER_STEP=20 GMAI_BATCH_SIZE=1024 GMAI_PARALLEL_SELFPLAY=8 GMAI_BUFFER_CAP=250000 uv run python game_model.py big2 train $@
