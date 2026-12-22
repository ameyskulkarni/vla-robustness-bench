# Short, documented aliases for the commands used in every phase.
# Run `make` or `make help` to list them. Recipes must be indented with a tab.

.DEFAULT_GOAL := help
.PHONY: help lint format test check-env smoke-eval smoke-train preview train-dry train resume train-ab \
	eval-dry eval-smoke eval-all results probe-figure occlusion-report failures count-labels gif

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

preview:  ## Draw original vs augmented training images (results/figures/augment_grid.png)
	python scripts/preview_augment.py --run configs/runs/run_b_augment.yaml --n 32

train-dry:  ## Print the lerobot-train command of a run without training (RUN=a or b)
	python scripts/train.py --run $(RUN_CONFIG) --dry-run

# Logs are appended (>>), so starting a finished run again by mistake can't erase its log.
train:  ## Start one training run in the background (RUN=a or b)
	@test -n "$(RUN_CONFIG)" || { echo "no configs/runs/run_$(RUN)_*.yaml"; exit 1; }
	@mkdir -p outputs/logs
	nohup python scripts/train.py --run $(RUN_CONFIG) >> outputs/logs/run_$(RUN).log 2>&1 &
	@echo "Started. Follow it with: tail -f outputs/logs/run_$(RUN).log"

resume:  ## Continue a crashed run from its last checkpoint (RUN=a or b)
	@test -n "$(RUN_CONFIG)" || { echo "no configs/runs/run_$(RUN)_*.yaml"; exit 1; }
	@mkdir -p outputs/logs
	nohup python scripts/train.py --run $(RUN_CONFIG) --resume >> outputs/logs/run_$(RUN).log 2>&1 &
	@echo "Resumed. Follow it with: tail -f outputs/logs/run_$(RUN).log"

# One nohup shell runs both in order. `;` and not `&&`: if Run A fails, Run B still trains.
train-ab:  ## Train Run A, then Run B, unattended overnight (~9-10 h)
	@mkdir -p outputs/logs
	nohup sh -c 'python scripts/train.py --run configs/runs/run_a_baseline.yaml >> outputs/logs/run_a.log 2>&1; \
	  python scripts/train.py --run configs/runs/run_b_augment.yaml >> outputs/logs/run_b.log 2>&1' \
	  > /dev/null 2>&1 &
	@echo "Started Run A; Run B follows. Logs: outputs/logs/run_a.log and run_b.log"

eval-dry:  ## Show which evaluations are done and which would run
	bash scripts/eval_all.sh --dry-run

eval-smoke:  ## Test all 6 evaluations on 1 task each (~8 min, outputs/smoke/eval_all)
	bash scripts/eval_all.sh --limit 1

eval-all:  ## Evaluate public, Run A and Run B on clean and camera in the background (~3-4 h)
	@mkdir -p outputs/logs
	nohup bash scripts/eval_all.sh >> outputs/logs/eval_all.log 2>&1 &
	@echo "Started. Follow it with: tail -f outputs/logs/eval_all.log"

TITLE ?= Success on clean and camera-shifted LIBERO-Spatial
results:  ## Table, paired test and figure from the evaluations (TITLE="your finding")
	python scripts/summarize.py --runs public run_a run_b --out results/summary.csv \
	  --headline results/headline.md --compare run_a run_b
	python scripts/plot_results.py --summary results/summary.csv \
	  --out results/figures/camera_success.png --title "$(TITLE)"

probe-figure:  ## Figure of the follow-up tests, with Run C once it has results
	python scripts/plot_probes.py --out results/figures/probe_success.png

occlusion-report:  ## Occlusion test table and figure (results/occlusion.md), from what has finished
	python -m vla_robust.analysis.occlusion report

failures:  ## Pick 15 random failures per run to label (results/failure_labels.csv)
	python scripts/sample_failures.py --runs run_a run_b --n 15 --seed 0 \
	  --out results/failure_labels.csv

count-labels:  ## Count your failure labels per run
	python scripts/summarize.py --failures results/failure_labels.csv

gif:  ## Side-by-side GIF, Run A vs Run B (TASK=<id>; without TASK, list candidates)
	python scripts/make_gif.py --left outputs/eval/run_a/camera --right outputs/eval/run_b/camera \
	  $(if $(TASK),--task-id $(TASK) --out results/figures/a_vs_b.gif)
