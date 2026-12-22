#!/usr/bin/env bash
# The single evaluation entry point: every model in this project is scored through this script.
#
# Usage:
#   bash scripts/eval.sh --policy PATH --bench clean|camera --out DIR [--limit N] [--occlusion C]
#                        [--dry-run]
#
#   --policy   Hugging Face repo id or local checkpoint folder (.../pretrained_model)
#   --bench    clean:  LIBERO-Spatial, all 10 tasks x 20 episodes.               Run in env `vla`.
#              camera: LIBERO-Plus Spatial camera variants listed in
#                      configs/eval/camera_subset.json, 1 episode each.          Run in env `vla-plus`.
#   --out      New output folder; the script refuses to reuse one so results never mix.
#   --limit    Only the first N tasks (clean) or variants (camera). For smoke tests.
#   --occlusion  Clean only: a square hides part of a camera image, condition C of
#              src/vla_robust/eval/occlusion.py (e.g. target_medium). Same episodes as clean.
#   --dry-run  Print the lerobot-eval command and exit without running it.
#
# Everything below that affects scores is fixed here, so two runs differ only by --policy.
# Change a setting here (and re-evaluate every model), never per run.
#
# Instructions: LIBERO-Plus puts the perturbation code into a camera variant's instruction (e.g.
# "... on the plate view 0 0 100 2 352 initstate 0"). --bench camera removes it, so that the score
# measures the camera shift alone. See src/vla_robust/eval/instructions.py.

set -euo pipefail

# ---------- fixed evaluation settings ----------
readonly N_ACTION_STEPS=10   # execute 10 of each 50-action chunk, then re-plan (closed loop)
readonly SEED=1000
readonly BATCH_SIZE=1        # one simulator at a time: simple, and matches Phase 1's timing
readonly OBS_SIZE=360        # LeRobot's LIBERO render size (Phase 1 used it); SmolVLA resizes to 512
readonly CLEAN_EPISODES=20
readonly CAMERA_EPISODES=1   # many distinct variants once each, not one variant many times
readonly CLEAN_TASKS=10      # LIBERO-Spatial has 10 tasks, ids 0-9
readonly RENAME_MAP='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}'

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
readonly REPO_ROOT
readonly SUBSET_FILE="${REPO_ROOT}/configs/eval/camera_subset.json"

usage() { sed -n '2,16p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
die() { echo "eval.sh: error: $*" >&2; exit 1; }

# ---------- arguments ----------
policy="" bench="" out="" limit="" occlusion="" dry_run=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --policy) policy="${2:-}"; shift 2 ;;
    --bench) bench="${2:-}"; shift 2 ;;
    --out) out="${2:-}"; shift 2 ;;
    --limit) limit="${2:-}"; shift 2 ;;
    --occlusion) occlusion="${2:-}"; shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    -h | --help) usage; exit 0 ;;
    *) usage >&2; die "unknown argument: $1" ;;
  esac
done
[[ -n "${policy}" ]] || die "--policy is required"
[[ -n "${out}" ]] || die "--out is required"
[[ "${bench}" == "clean" || "${bench}" == "camera" ]] || die "--bench must be 'clean' or 'camera'"
if [[ -n "${limit}" && ! "${limit}" =~ ^[1-9][0-9]*$ ]]; then
  die "--limit must be a positive integer, got '${limit}'"
fi
if [[ -n "${occlusion}" && "${bench}" != "clean" ]]; then
  die "--occlusion works only with --bench clean"
fi
if [[ -e "${out}" && -n "$(ls -A "${out}" 2>/dev/null)" ]]; then
  die "${out} already exists and is not empty; choose a new --out"
fi

# ---------- which LIBERO is importable here? ----------
# Decided by the package itself, not only the env name: the fork ships task_classification.json.
# find_spec searches without importing, so LIBERO's first-run questions never appear.
read -r libero_kind libero_root < <(python - <<'EOF'
import importlib.util
from pathlib import Path
spec = importlib.util.find_spec("libero")
locations = [Path(p) for p in (spec.submodule_search_locations or [])] if spec else []
plus = [p for p in locations if (p / "libero/benchmark/task_classification.json").is_file()]
if plus:
    print("plus", plus[0].parent)
elif locations:
    print("original", locations[0])
else:
    print("none", "-")
EOF
)
env_name="${CONDA_DEFAULT_ENV:-none}"

# ---------- build the benchmark-specific arguments ----------
if [[ "${bench}" == "clean" ]]; then
  [[ "${libero_kind}" == "original" ]] ||
    die "--bench clean needs the original LIBERO (env 'vla'); here libero is '${libero_kind}' in env '${env_name}'"
  n_tasks="${limit:-${CLEAN_TASKS}}"
  (( n_tasks <= CLEAN_TASKS )) || die "--limit ${n_tasks} exceeds the ${CLEAN_TASKS} clean tasks"
  task_ids="[$(seq -s, 0 $((n_tasks - 1)))]"
  eval_program=(lerobot-eval)
  if [[ -n "${occlusion}" ]]; then
    # Our wrapper of lerobot-eval; it checks the condition name itself.
    eval_program=(python "${REPO_ROOT}/scripts/lerobot_eval_clean_text.py" "--occlusion=${occlusion}")
  fi
  env_args=(--env.type=libero --env.task=libero_spatial)
  n_episodes="${CLEAN_EPISODES}"
  libero_plus_commit="n/a"
else
  [[ "${env_name}" == "vla-plus" && "${libero_kind}" == "plus" ]] ||
    die "--bench camera must run in env 'vla-plus' with LIBERO-Plus importable; here env is '${env_name}' and libero is '${libero_kind}'"
  [[ -f "${SUBSET_FILE}" ]] || die "${SUBSET_FILE} not found; run scripts/make_camera_subset.py first"
  [[ -d "${libero_root}/libero/libero/assets" ]] ||
    die "LIBERO-Plus assets missing at ${libero_root}/libero/libero/assets; unzip assets.zip there first"
  libero_plus_commit="$(git -C "${libero_root}" rev-parse HEAD)"
  # The subset must come from the same LIBERO-Plus commit, or the ids may name different tasks.
  task_ids="$(python - "${SUBSET_FILE}" "${libero_plus_commit}" "${limit}" <<'EOF'
import json, sys
path, commit, limit = sys.argv[1], sys.argv[2], sys.argv[3]
record = json.load(open(path, encoding="utf-8"))
if record["suite"] != "libero_spatial" or record["category"] != "Camera Viewpoints":
    sys.exit(f"{path}: expected libero_spatial / Camera Viewpoints, got {record['suite']} / {record['category']}")
if record["source"]["libero_plus_commit"] != commit:
    sys.exit(f"{path} was built from LIBERO-Plus {record['source']['libero_plus_commit']}, "
             f"but {commit} is installed; regenerate the subset")
ids = record["lerobot_task_ids"]
if limit:
    if int(limit) > len(ids):
        sys.exit(f"--limit {limit} exceeds the {len(ids)} variants in {path}")
    ids = ids[: int(limit)]
print("[" + ",".join(map(str, ids)) + "]")
EOF
)" || die "camera subset check failed (see message above)"
  eval_program=(python "${REPO_ROOT}/scripts/lerobot_eval_clean_text.py")
  env_args=(--env.type=libero_plus --env.task=libero_spatial)
  n_episodes="${CAMERA_EPISODES}"
fi

cmd=(
  "${eval_program[@]}"
  --policy.path="${policy}"
  --policy.n_action_steps="${N_ACTION_STEPS}"
  --policy.device=cuda
  "${env_args[@]}"
  --env.task_ids="${task_ids}"
  --env.init_states=true
  --env.observation_height="${OBS_SIZE}"
  --env.observation_width="${OBS_SIZE}"
  --env.max_parallel_tasks=1
  --rename_map="${RENAME_MAP}"
  --eval.n_episodes="${n_episodes}"
  --eval.batch_size="${BATCH_SIZE}"
  --seed="${SEED}"
  --output_dir="${out}"
)

if [[ "${dry_run}" == true ]]; then
  printf '%q ' "${cmd[@]}"
  echo
  exit 0
fi

# ---------- run, keeping a record of exactly what ran ----------
mkdir -p "${out}"
{
  echo "date: $(date --iso-8601=seconds)"
  echo "bench: ${bench}"
  echo "occlusion: ${occlusion:-none}"
  echo "conda_env: ${env_name}"
  echo "repo_commit: $(git -C "${REPO_ROOT}" rev-parse HEAD)$(git -C "${REPO_ROOT}" diff --quiet HEAD || echo ' (uncommitted changes)')"
  echo "lerobot_commit: $(git -C "$(python -c 'import lerobot, pathlib; print(pathlib.Path(lerobot.__file__).parent)')" rev-parse HEAD)"
  echo "libero_plus_commit: ${libero_plus_commit}"
  printf 'command: '
  printf '%q ' "${cmd[@]}"
  echo
} > "${out}/eval_run.txt"

# lerobot-eval prints its log only to the terminal; tee keeps a copy next to the results.
"${cmd[@]}" 2>&1 | tee "${out}/eval.log"
