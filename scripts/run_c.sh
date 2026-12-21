#!/usr/bin/env bash
# Run C from start to finish: train it, then run every test Run A and Run B had.
#   1. Train Run C (configs/runs/run_c_both_dropout.yaml), about 4.5 h.
#   2. Clean and camera tests, as for Run A and B (outputs/eval/run_c/).
#   3. The probe tests: camera test with one camera black, then light, textures, robot start
#      position and object layout (outputs/probe/run_c/).
# All of it takes about 9 h, or about 7 h with --parallel.
#
# Usage (any conda env, any folder; the script picks the right env itself):
#   bash scripts/run_c.sh start              # everything, in the background
#   bash scripts/run_c.sh start --parallel   # tests two at a time (needs 12 GB of free RAM)
#   bash scripts/run_c.sh status             # what is done, what is running
#   bash scripts/run_c.sh results            # Run C next to Run A and B, as far as finished
#   bash scripts/run_c.sh stop               # stop; `start` later continues where it stopped
#
# Add --quick to try the whole pipeline in about 10 min: 20 training steps and 1 scene per test,
# in outputs/smoke/run_c/. Its scores mean nothing; it only shows that every step works.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
die() { echo "run_c.sh: $*" >&2; exit 1; }

action="${1:-help}"; shift || true
quick=false parallel=false
for arg in "$@"; do
  case "${arg}" in
    --parallel) parallel=true ;;
    --quick) quick=true ;;
    *) die "unknown argument: ${arg}" ;;
  esac
done

config=configs/runs/run_c_both_dropout.yaml
limit=()  # --limit 1 for the clean and camera tests in --quick mode
if [[ "${quick}" == true ]]; then
  root=outputs/smoke/run_c
  limit=(--limit 1)
  train_dir="${root}/train/run_c" eval_dir="${root}/eval" probe_dir="${root}/probe"
else
  root=outputs/logs/run_c
  train_dir=outputs/train/run_c eval_dir=outputs/eval/run_c probe_dir=outputs/probe/run_c
fi
conda="${CONDA_EXE:-${HOME}/miniconda3/bin/conda}"
logs="${root}/logs"
log="${logs}/overview.log"
pid_file="${logs}/pid"
checkpoint="${train_dir}/checkpoints/last/pretrained_model"
is_running() { [[ -f "${pid_file}" ]] && pgrep -g "$(cat "${pid_file}")" -f run_c.sh > /dev/null; }
now() { date '+%F %T'; }

# ---------- 1. training ----------

last_step() {  # step of the last checkpoint, or 0
  local last="${train_dir}/checkpoints/last"
  if [[ -L "${last}" ]]; then echo $((10#$(basename "$(readlink "${last}")"))); else echo 0; fi
}

train() {
  local run_config="${config}" steps flags=()
  if [[ "${quick}" == true ]]; then
    # Same config, but 20 steps and its own output folder.
    run_config="${logs}/run_c_quick.yaml"
    "${conda}" run -n vla python -c '
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg.update(steps=20, save_freq=20, log_freq=5, output_root=sys.argv[3])
yaml.safe_dump(cfg, open(sys.argv[2], "w"), sort_keys=False)' "${config}" "${run_config}" "${root}/train"
  fi
  steps="$("${conda}" run -n vla python -c '
import sys; from pathlib import Path; from vla_robust.config import load_run_config
print(load_run_config(Path(sys.argv[1])).steps)' "${run_config}")"

  if (( $(last_step) == steps )); then echo "skip   training (done)"; return; fi
  if (( $(last_step) > 0 )); then
    flags=(--resume)  # continue from the last checkpoint, with the augmentation
  elif [[ -d "${train_dir}" ]]; then
    # Stopped before the first checkpoint: nothing to resume, start over.
    mv "${train_dir}" "${train_dir}_interrupted_$(date +%Y%m%d_%H%M%S)"
  fi
  echo "start  training ${flags[*]:-}  $(now)"
  "${conda}" run -n vla --no-capture-output python scripts/train.py --run "${run_config}" \
    "${flags[@]}" >> "${logs}/train.log" 2>&1 || true
  if (( $(last_step) != steps )); then
    echo "FAILED training stopped at step $(last_step) of ${steps}: see ${logs}/train.log"
    return 1
  fi
  echo "done   training  $(now)"
}

# ---------- 2. and 3. tests ----------

eval_standard() {  # clean|camera: the same command as for Run A and B
  local bench="$1" out="${eval_dir}/$1" env=vla
  [[ "${bench}" == clean ]] || env=vla-plus
  if [[ -f "${out}/eval_info.json" ]]; then echo "skip   ${bench} (done)"; return; fi
  [[ ! -d "${out}" ]] || mv "${out}" "${out}_interrupted_$(date +%Y%m%d_%H%M%S)"
  echo "start  ${bench}  $(now)"
  mkdir -p "${eval_dir}"
  if "${conda}" run -n "${env}" --no-capture-output bash scripts/eval.sh --policy "${checkpoint}" \
      --bench "${bench}" --out "${out}" "${limit[@]}" \
      < /dev/null > "${logs}/${bench}.log" 2>&1; then
    echo "done   ${bench}  $(now)"
  else
    echo "FAILED ${bench}: see ${logs}/${bench}.log"
  fi
}

eval_probe() {  # NAME FIRST_ID LAST_ID [extra flag]: the same command as scripts/probe.sh
  local name="$1" first="$2" last="$3" out="${probe_dir}/$1"
  if [[ -f "${out}/eval_info.json" ]]; then echo "skip   ${name} (done)"; return; fi
  [[ ! -d "${out}" ]] || mv "${out}" "${out}_interrupted_$(date +%Y%m%d_%H%M%S)"
  [[ "${quick}" == false ]] || first="${last}"
  echo "start  ${name}  $(now)"
  if "${conda}" run -n vla-plus --no-capture-output python scripts/lerobot_eval_clean_text.py \
      --policy.path="${checkpoint}" \
      --policy.n_action_steps=10 \
      --policy.device=cuda \
      --env.type=libero_plus \
      --env.task=libero_spatial \
      --env.task_ids="[$(seq -s, "${first}" "${last}")]" \
      --env.init_states=true \
      --env.observation_height=360 \
      --env.observation_width=360 \
      --env.max_parallel_tasks=1 \
      --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
      --eval.n_episodes=1 \
      --eval.batch_size=1 \
      --seed=1000 \
      --output_dir="${out}" \
      "${@:4}" < /dev/null > "${logs}/${name}.log" 2>&1; then
    echo "done   ${name}  $(now)"
  else
    echo "FAILED ${name}: see ${logs}/${name}.log"
  fi
}

# Two lanes of about the same length (2 and 2.5 h). Without --parallel they run one after the other.
lane_1() {
  eval_standard clean
  eval_standard camera
  eval_probe black_agentview 608 983 --blackout=agentview
  eval_probe black_wrist 608 983 --blackout=wrist
}
lane_2() {
  eval_probe light 2110 2401
  eval_probe textures 0 257
  eval_probe robot_start 258 607
  eval_probe layout 1725 2109
}

run_all() {
  train || { echo "Tests not started, because training did not finish."; return 1; }
  local two_at_once="${parallel}" free_gb
  if [[ "${parallel}" == true ]]; then
    # Checked again now, hours after `start`: a browser opened in between would leave too little.
    free_gb="$(free -g | awk '/^Mem:/ {print $7}')"
    if (( free_gb < ${MIN_RAM_GB:-12} )); then
      echo "note   only ${free_gb} GB of RAM free, so the tests run one at a time"
      two_at_once=false
    fi
  fi
  if [[ "${two_at_once}" == true ]]; then
    lane_1 &
    lane_2 &
    wait
  else
    lane_1
    lane_2
  fi
  echo "FINISHED $(now). Next: bash scripts/run_c.sh results"
}

# ---------- results ----------

show_results() {
  local name dirs=()
  echo "Success rate of each run (scenes solved). Pairs are compared below."
  for name in clean camera black_agentview black_wrist light textures robot_start layout; do
    case "${name}" in
      clean | camera) dirs+=("${name}" outputs/eval/run_a/"${name}" outputs/eval/run_b/"${name}" "${eval_dir}/${name}") ;;
      *) dirs+=("${name}" outputs/probe/run_a/"${name}" outputs/probe/run_b/"${name}" "${probe_dir}/${name}") ;;
    esac
  done
  # python -c and not a heredoc: conda run doesn't pass stdin on to python.
  "${conda}" run -n vla python -c '
import sys
from pathlib import Path
from vla_robust.analysis.results import load_eval

def cell(folder):
    if not (Path(folder) / "eval_info.json").is_file():
        return "-"
    table = load_eval(Path(folder))
    return f"{100 * table.success.mean():.1f}% ({len(table)})"

args = sys.argv[1:]
print("test".ljust(16) + "".join(run.rjust(14) for run in ("Run A", "Run B", "Run C")))
for i in range(0, len(args), 4):
    print(args[i].ljust(16) + "".join(cell(folder).rjust(14) for folder in args[i + 1 : i + 4]))
' "${dirs[@]}"

  [[ "${quick}" == false ]] || { echo; echo "(--quick: 1 scene per test, nothing to pair.)"; return; }
  compare() {  # TITLE FIRST_DIR SECOND_DIR
    echo; echo "== $1"
    if [[ -f "$2/eval_info.json" && -f "$3/eval_info.json" ]]; then
      "${conda}" run -n vla python scripts/compare_evals.py "$2" "$3" || true
    else
      echo "not finished yet"
    fi
  }
  for name in clean camera; do
    compare "${name}: run_b vs run_c" "outputs/eval/run_b/${name}" "${eval_dir}/${name}"
  done
  for name in black_agentview black_wrist; do
    compare "run_c: normal vs ${name#black_} black" "${eval_dir}/camera" "${probe_dir}/${name}"
  done
  for name in black_agentview black_wrist light textures robot_start layout; do
    compare "${name}: run_b vs run_c" "outputs/probe/run_b/${name}" "${probe_dir}/${name}"
  done
}

# ---------- commands ----------

case "${action}" in
  start)
    ! is_running || die "already running; see: bash scripts/run_c.sh status"
    [[ -f "${config}" ]] || die "${config} not found"
    if [[ "${quick}" == false ]]; then
      free_disk="$(df -BG --output=avail outputs | tail -1 | tr -dc 0-9)"
      (( free_disk >= 15 )) || die "only ${free_disk} GB of disk free; the checkpoints need about 8 GB"
    fi
    mkdir -p "${logs}"
    # setsid: a process group of its own, so it survives the terminal and `stop` ends all of it
    setsid nohup bash scripts/run_c.sh _run "$@" >> "${log}" 2>&1 < /dev/null &
    echo "Started in the background; you can close this terminal."
    echo "Progress: bash scripts/run_c.sh status $*"
    ;;
  _run) echo "$$" > "${pid_file}"; run_all ;;
  status)
    [[ -f "${log}" ]] || die "not started yet"
    cat "${log}"
    if [[ -f "${logs}/train.log" ]] && ! grep -q "done   training" "${log}"; then
      # LeRobot's progress bar: the last "12345/30000 [...]" in the log.
      bar="$(tail -c 2000 "${logs}/train.log" | tr '\r' '\n' | grep -o '[0-9]*/[0-9]* \[[^]]*\]' | tail -1 || true)"
      [[ -z "${bar}" ]] || echo "training step ${bar}"
    fi
    if is_running; then echo "-> running"; else echo "-> not running"; fi
    ;;
  stop)
    is_running || die "not running"
    kill -- "-$(cat "${pid_file}")"
    echo "Stopped. Start again later to continue: training resumes from its last checkpoint."
    ;;
  results) show_results ;;
  *) sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
esac
