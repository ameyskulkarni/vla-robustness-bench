# Short, documented aliases for the commands used in every phase.
# Run `make` or `make help` to list them. Recipes must be indented with a tab.

.DEFAULT_GOAL := help
.PHONY: help lint format test check-env smoke-eval smoke-train train-dry train

# Which run `make train` launches: `make train RUN=a`
RUN ?= a
RUN_CONFIG = $(wildcard configs/runs/run_$(RUN)_*.yaml)
RENAME_MAP = {"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}

help:  ## List the available targets
	@grep -E '^[a-zA-Z_-]+:.*## ' $(MAKEFILE_LIST) | awk -F ':.*## ' '{printf "  %-12s %s\n", $$1, $$2}'

lint:  ## Check formatting, lint rules and types (changes nothing)
	ruff format --check .
	ruff check .
	mypy

format:  ## Rewrite files: apply ruff formatting and safe lint fixes
	ruff format .
	ruff check --fix .

test:  ## Run the fast unit tests (no GPU or simulator needed)
	pytest

check-env:  ## Verify Python, GPU, LeRobot, MUJOCO_GL and libero
	python scripts/check_env.py

smoke-eval:  ## Phase 1: 5 episodes of one clean task with the public checkpoint (~1 min)
	lerobot-eval --policy.path=lerobot/smolvla_libero --policy.n_action_steps=10 \
	  --policy.device=cuda --env.type=libero --env.task=libero_spatial --env.task_ids='[0]' \
	  --rename_map='$(RENAME_MAP)' --eval.n_episodes=5 --eval.batch_size=1 --seed=1000 \
	  --output_dir=outputs/smoke/eval_public

smoke-train:  ## Phase 1: 200 training steps to measure speed (~4 min)
	lerobot-train --policy.path=lerobot/smolvla_base --policy.push_to_hub=false \
	  --dataset.repo_id=lerobot/libero --rename_map='$(RENAME_MAP)' \
	  --batch_size=32 --steps=200 --log_freq=20 --accelerator.mixed_precision=bf16 \
	  --trackio.enable=false --output_dir=outputs/smoke/train_speed

train-dry:  ## Print the lerobot-train command of a run without training (RUN=a)
	python scripts/train.py --run $(RUN_CONFIG) --dry-run

train:  ## Start a training run in the background, log in outputs/logs/ (RUN=a)
	@test -n "$(RUN_CONFIG)" || { echo "no configs/runs/run_$(RUN)_*.yaml"; exit 1; }
	@mkdir -p outputs/logs
	nohup python scripts/train.py --run $(RUN_CONFIG) > outputs/logs/run_$(RUN).log 2>&1 &
	@echo "Started. Follow it with: tail -f outputs/logs/run_$(RUN).log"
