RUN = HF_HUB_OFFLINE=1 uv run --locked --offline python -u
.PHONY: setup doctor fixtures test baseline train-smoke train evaluate export verify-release screen bench

setup:
	uv sync --locked
	HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 uv run --locked python fetch.py q25
doctor:
	$(RUN) -c 'import mlx.core as m; assert m.metal.is_available(); print(m.default_device())'
	$(RUN) schema/check.py
fixtures:
	$(RUN) corpus.py
test: doctor fixtures
	$(RUN) -m unittest
baseline:
	$(RUN) lab.py evaluate --run q25
train-smoke:
	$(RUN) lab.py train --run smoke --tiny 1 --steps 8 --accum 1
train:
	$(RUN) lab.py train
evaluate:
	$(RUN) lab.py evaluate
export:
	$(RUN) lab.py export
verify-release:
	$(RUN) lab.py verify
screen:
	@for name in q25 q3 q35 refiner; do $(RUN) lab.py evaluate --run $$name --screen || exit 1; done
bench:
	@test -n "$(FROZEN)" || (echo "Set FROZEN to the frozen adapter SHA-256"; exit 1)
	$(RUN) lab.py verify --bench "$(FROZEN)"
