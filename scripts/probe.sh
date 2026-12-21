#!/usr/bin/env bash
# Two follow-up tests of Run A and Run B. No training; about 7-9 h in total.
#   Step 1: the camera test again with one camera black. Which camera does each model rely on?
#   Step 2: other kinds of change: light, textures, robot start position, object layout.
#
# Usage (any conda env, any folder; the script picks the right env itself):
#   bash scripts/probe.sh start      # run both steps in the background
#   bash scripts/probe.sh start 1    # only step 1 (or 2)
#   bash scripts/probe.sh status     # what is done, what is running
#   bash scripts/probe.sh results    # compare what is finished so far
#   bash scripts/probe.sh stop       # stop; `start` later skips finished evaluations
#
# Add --quick at the end to try it with 1 scene per evaluation (about 5 min, separate folder).

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
die() { echo "probe.sh: $*" >&2; exit 1; }

action="${1:-help}"; shift || true
step=all root=outputs/probe quick=false
for arg in "$@"; do
  case "${arg}" in
    1 | 2) step="${arg}" ;;
    --quick) quick=true; root=outputs/smoke/probe ;;
    *) die "unknown argument: ${arg}" ;;
  esac
done
conda="${CONDA_EXE:-${HOME}/miniconda3/bin/conda}"
log="${root}/logs/overview.log"
pid_file="${root}/logs/pid"
is_running() { [[ -f "${pid_file}" ]] && pgrep -g "$(cat "${pid_file}")" -f probe.sh > /dev/null; }

evaluate() {  # RUN NAME FIRST_ID LAST_ID [extra flag]
  local run="$1" name="$2" first="$3" last="$4" out="${root}/$1/$2"
  if [[ -f "${out}/eval_info.json" ]]; then echo "skip   ${run} ${name} (done)"; return; fi
  # An interrupted evaluation has no eval_info.json. Don't mix its files with new ones.
  [[ ! -d "${out}" ]] || mv "${out}" "${out}_interrupted_$(date +%Y%m%d_%H%M%S)"
  [[ "${quick}" == false ]] || first="${last}"
  echo "start  ${run} ${name}  $(date '+%F %T')"
  # Same settings as scripts/eval.sh, so the scores can be compared.
  if "${conda}" run -n vla-plus --no-capture-output python scripts/lerobot_eval_clean_text.py \
      --policy.path="outputs/train/${run}/checkpoints/last/pretrained_model" \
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
      "${@:5}" > "${root}/logs/${run}_${name}.log" 2>&1; then
    echo "done   ${run} ${name}  $(date '+%F %T')"
  else
    echo "FAILED ${run} ${name}: see ${root}/logs/${run}_${name}.log"
  fi
}

run_all() {
  local run
  if [[ "${step}" != 2 ]]; then
    for run in run_a run_b; do
      evaluate "${run}" black_agentview 608 983 --blackout=agentview
      evaluate "${run}" black_wrist 608 983 --blackout=wrist
    done
  fi
  if [[ "${step}" != 1 ]]; then
    for run in run_a run_b; do
      evaluate "${run}" light 2110 2401
      evaluate "${run}" textures 0 257
      evaluate "${run}" robot_start 258 607
      evaluate "${run}" layout 1725 2109
    done
  fi
  echo "FINISHED $(date '+%F %T'). Next: bash scripts/probe.sh results"
}

compare() {  # TITLE FIRST_DIR SECOND_DIR
  echo; echo "== $1"
  if [[ -f "$2/eval_info.json" && -f "$3/eval_info.json" ]]; then
    "${conda}" run -n vla python scripts/compare_evals.py "$2" "$3" || true
  else
    echo "not finished yet"
  fi
}

show_results() {
  local run camera name
  # Quick runs have 1 scene, the normal camera test 376: those can't be paired.
  if [[ "${quick}" == false ]]; then
    for run in run_a run_b; do
      for camera in agentview wrist; do
        compare "Step 1, ${run}: normal vs ${camera} black" \
          "outputs/eval/${run}/camera" "${root}/${run}/black_${camera}"
      done
    done
  fi
  for name in black_agentview black_wrist light textures robot_start layout; do
    compare "${name}: run_a vs run_b" "${root}/run_a/${name}" "${root}/run_b/${name}"
  done
}

case "${action}" in
  start)
    ! is_running || die "already running; see: bash scripts/probe.sh status"
    for run in run_a run_b; do
      [[ -d "outputs/train/${run}/checkpoints/last/pretrained_model" ]] || die "no checkpoint of ${run}"
    done
    mkdir -p "${root}/logs"
    # setsid: a process group of its own, so it survives the terminal and `stop` ends all of it
    setsid nohup bash scripts/probe.sh _run "$@" >> "${log}" 2>&1 < /dev/null &
    echo "Started in the background; you can close this terminal."
    echo "Progress: bash scripts/probe.sh status"
    ;;
  _run) echo "$$" > "${pid_file}"; run_all ;;
  status)
    [[ -f "${log}" ]] || die "not started yet"
    cat "${log}"
    if is_running; then echo "-> running"; else echo "-> not running"; fi
    ;;
  stop)
    is_running || die "not running"
    kill -- "-$(cat "${pid_file}")"
    echo "Stopped."
    ;;
  results) show_results ;;
  *) sed -n '2,14p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
esac
