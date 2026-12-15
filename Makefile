WEB_MODEL ?= big2.model.safetensors

.PHONY: web
web:
	uv run python export_big2_wasm.py $(WEB_MODEL)
	rm -f web/big2_ai_generated.c

connect4.model.safetensors:
	uv run python train connect4

big2.model.safetensors:
	uv run python train big2
