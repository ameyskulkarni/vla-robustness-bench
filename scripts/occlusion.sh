#!/usr/bin/env bash
# The occlusion experiment from start to finish (docs/VLA Occlusion Experiment Plan.md):
#   1. Occlusion test of Runs A, B and C: 6 conditions x 200 clean episodes each
#      (outputs/occlusion/<run>/<condition>/). Needs no training.
#   2. Train Run D (configs/runs/run_d_occlusion.yaml), about 4.5 h, at the same time as step 1.
#   3. Run D: clean test, the 6 occlusion conditions, the camera test and both camera blackouts.
#   4. Table and figure: results/occlusion.md and results/figures/occlusion_success.png.
# All of it takes about 10 to 12 h.
#
# Usage (any conda env, any folder; the script picks the right env itself):
#   bash scripts/occlusion.sh start      # everything, in the background
#   bash scripts/occlusion.sh status     # what is done, what is running
#   bash scripts/occlusion.sh results    # table and figure, as far as finished
#   bash scripts/occlusion.sh stop       # stop; `start` later continues where it stopped
#
# Two lanes share the work. Lane 1 trains Run D, then tests; lane 2 tests from the start. A lane
# starts a test only while at least MIN_RAM_GB (default 6) of RAM is free, otherwise it waits; so
# with a browser open it may run one thing at a time, and it never starves the training of memory.
#
# Add --quick to try the whole pipeline: 20 training steps, one task (20 episodes) per test, in
# outputs/smoke/occlusion/; about 2 min per test. Its scores mean nothing; it only shows that every
# step works.

set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
die() { echo "occlusion.sh: $*" >&2; exit 1; }

action="${1:-help}"; shift || true
quick=false
for arg in "$@"; do
  case "${arg}" in
    --quick) quick=true ;;
    *) die "unknown argument: ${arg}" ;;
  esac
done

# The conditions, most important first; defined in src/vla_robust/eval/occlusion.py.
CONDITIONS=(target_medium target_small target_large random_medium mosaic_medium wrist_medium)
config=configs/runs/run_d_occlusion.yaml
conda="${CONDA_EXE:-${HOME}/miniconda3/bin/conda}"
if [[ "${quick}" == true ]]; then
  root=outputs/smoke/occlusion
  limit=(--limit 1)
  train_root="${root}/train" eval_root="${root}/eval" probe_root="${root}/probe"
  occlusion_root="${root}/occlusion"
else
  root=outputs/logs/occlusion
  limit=()
  train_root=outputs/train eval_root=outputs/eval probe_root=outputs/probe
  occlusion_root=outputs/occlusion
fi
logs="${root}/logs"
log="${logs}/overview.log"
pid_file="${logs}/pid"
claims="${logs}/claims"         # one folder per test a lane has taken, so no test runs twice
starting="${logs}/starting"     # exists while a lane is starting a test (see run_test)
train_state="${logs}/train_state"  # running | done | failed
is_running() { [[ -f "${pid_file}" ]] && pgrep -g "$(cat "${pid_file}")" -f occlusion.sh > /dev/null; }
now() { date '+%F %T'; }
checkpoint() {  # Runs A-C are always the real ones; Run D lives under train_root (a smoke folder in --quick)
  local root=outputs/train
  [[ "$1" != run_d ]] || root="${train_root}"
  echo "${root}/$1/checkpoints/last/pretrained_model"
}

# ---------- training Run D ----------

last_step() {  # step of Run D's last checkpoint, or 0
  local last="${train_root}/run_d/checkpoints/last"
  if [[ -L "${last}" ]]; then echo $((10#$(basename "$(readlink "${last}")"))); else echo 0; fi
}

train() {
  local run_config="${config}" steps flags=()
  echo running > "${train_state}"
  if [[ "${quick}" == true ]]; then
    run_config="${logs}/run_d_quick.yaml"
    "${conda}" run -n vla python -c '
import sys, yaml
cfg = yaml.safe_load(open(sys.argv[1]))
cfg.update(steps=20, save_freq=20, log_freq=5, output_root=sys.argv[3])
yaml.safe_dump(cfg, open(sys.argv[2], "w"), sort_keys=False)' "${config}" "${run_config}" "${train_root}"
  fi
  steps="$("${conda}" run -n vla python -c '
import sys; from pathlib import Path; from vla_robust.config import load_run_config
print(load_run_config(Path(sys.argv[1])).steps)' "${run_config}")" || steps=""
  if [[ ! "${steps}" =~ ^[0-9]+$ ]]; then
    echo "FAILED training: could not read the step count from ${run_config}"
    echo failed > "${train_state}"
    return 1
  fi

  if (( $(last_step) == steps )); then echo "skip   training (done)"; echo done > "${train_state}"; return; fi
  if (( $(last_step) > 0 )); then
    flags=(--resume)
  elif [[ -d "${train_root}/run_d" ]]; then
    # Stopped before the first checkpoint: nothing to resume, start over.
    mv "${train_root}/run_d" "${train_root}/run_d_interrupted_$(date +%Y%m%d_%H%M%S)"
  fi
  echo "start  training run_d ${flags[*]:-}  $(now)"
  "${conda}" run -n vla --no-capture-output python scripts/train.py --run "${run_config}" \
    "${flags[@]}" < /dev/null >> "${logs}/train.log" 2>&1 || true
  if (( $(last_step) != steps )); then
    echo "FAILED training stopped at step $(last_step) of ${steps}: see ${logs}/train.log"
    echo failed > "${train_state}"
    return 1
  fi
  echo "done   training run_d  $(now)"
  echo done > "${train_state}"
}

# ---------- tests ----------
# A test is "RUN KIND NAME": KIND is occlusion (NAME = condition), standard (clean, camera) or
# blackout (NAME = agentview, wrist). Its result folder:
out_dir() {
  case "$2" in
    occlusion) echo "${occlusion_root}/$1/$3" ;;
    standard) echo "${eval_root}/$1/$3" ;;
    blackout) echo "${probe_root}/$1/black_$3" ;;
  esac
}

TESTS=()
for condition in "${CONDITIONS[@]}"; do  # condition by condition, so each finishes for all runs
  for run in run_c run_b run_a; do TESTS+=("${run} occlusion ${condition}"); done
done
TESTS+=("run_d standard clean")
for condition in "${CONDITIONS[@]}"; do TESTS+=("run_d occlusion ${condition}"); done
TESTS+=("run_d standard camera" "run_d blackout wrist" "run_d blackout agentview")

# Measured on this machine (32 GB, with a browser and an IDE open, about 8.4 GB free when idle):
# training takes about 4.6 GB, a clean evaluation about 3.5 GB, and swap is already full. With
# the default 6 GB, nothing starts next to the training or next to another test, so only one
# thing runs at a time; on a machine with more free RAM, two tests run side by side.
wait_for_ram() {
  local free_mb waited=false
  while free_mb="$(free -m | awk '/^Mem:/ {print $7}')" && (( free_mb < ${MIN_RAM_GB:-6} * 1024 )); do
    [[ "${waited}" == true ]] || echo "wait   $1: only $((free_mb / 1024)) GB of RAM free  $(now)"
    waited=true
    sleep 60
  done
}

run_test() {  # RUN KIND NAME
  local run="$1" kind="$2" name="$3" out label="$1/$2/$3" status=0 pid i
  out="$(out_dir "${run}" "${kind}" "${name}")"
  [[ ! -d "${out}" ]] || mv "${out}" "${out}_interrupted_$(date +%Y%m%d_%H%M%S)"
  mkdir -p "$(dirname "${out}")"
  # Only one lane at a time may check the free RAM and start a test. It keeps that turn for
  # SETTLE seconds, until the new test has loaded, so the other lane sees the RAM it really uses.
  until mkdir "${starting}" 2> /dev/null; do sleep 5; done
  wait_for_ram "${label}"
  echo "start  ${label}  $(now)"
  launch_test "${run}" "${kind}" "${name}" "${out}" &
  pid=$!
  for (( i = 0; i < ${SETTLE:-120}; i++ )); do kill -0 "${pid}" 2> /dev/null || break; sleep 1; done
  rmdir "${starting}"
  wait "${pid}" || status=$?
  if (( status != 0 )) || [[ ! -f "${out}/eval_info.json" ]]; then
    echo "FAILED ${label}: see ${logs}/${run}_${kind}_${name}.log"
    return
  fi
  if [[ "${kind}" == occlusion ]] && ! "${conda}" run -n vla python -m vla_robust.analysis.occlusion \
      check "${out}" >> "${logs}/${run}_${kind}_${name}.log" 2>&1; then
    # Renamed, so that a restart doesn't count it as done.
    mv "${out}" "${out}_failed_check_$(date +%Y%m%d_%H%M%S)"
    echo "FAILED ${label}: not every episode had its square; see ${logs}/${run}_${kind}_${name}.log"
    return
  fi
  echo "done   ${label}  $(now)"
}

launch_test() {  # RUN KIND NAME OUT: run one evaluation; its exit status is the test's
  local run="$1" kind="$2" name="$3" out="$4" status=0
  local logfile="${logs}/${run}_${kind}_${name}.log"
  case "${kind}" in
    occlusion)
      "${conda}" run -n vla --no-capture-output bash scripts/eval.sh --policy "$(checkpoint "${run}")" \
        --bench clean --occlusion "${name}" --out "${out}" "${limit[@]}" \
        < /dev/null > "${logfile}" 2>&1 || status=$?
      ;;
    standard)
      local env=vla
      [[ "${name}" == clean ]] || env=vla-plus
      "${conda}" run -n "${env}" --no-capture-output bash scripts/eval.sh --policy "$(checkpoint "${run}")" \
        --bench "${name}" --out "${out}" "${limit[@]}" < /dev/null > "${logfile}" 2>&1 || status=$?
      ;;
    blackout)
      # The same command as scripts/probe.sh and scripts/run_c.sh: camera-shift scenes 608-983.
      local first=608
      [[ "${quick}" == false ]] || first=983
      "${conda}" run -n vla-plus --no-capture-output python scripts/lerobot_eval_clean_text.py \
        --policy.path="$(checkpoint "${run}")" \
        --policy.n_action_steps=10 \
        --policy.device=cuda \
        --env.type=libero_plus \
        --env.task=libero_spatial \
        --env.task_ids="[$(seq -s, "${first}" 983)]" \
        --env.init_states=true \
        --env.observation_height=360 \
        --env.observation_width=360 \
        --env.max_parallel_tasks=1 \
        --rename_map='{"observation.images.image": "observation.images.camera1", "observation.images.image2": "observation.images.camera2"}' \
        --eval.n_episodes=1 \
        --eval.batch_size=1 \
        --seed=1000 \
        --output_dir="${out}" \
        --blackout="${name}" < /dev/null > "${logfile}" 2>&1 || status=$?
      ;;
  esac
  return "${status}"
}

work() {  # LANE: take the next test that is not done and not taken, until none is left
  local lane="$1" test run kind name
  for test in "${TESTS[@]}"; do
    read -r run kind name <<< "${test}"
    [[ ! -f "$(out_dir "${run}" "${kind}" "${name}")/eval_info.json" ]] || continue
    if [[ "${run}" == run_d ]]; then
      # Run D's tests wait for its training; if training failed, they are skipped.
      while [[ "$(cat "${train_state}" 2>/dev/null)" == running ]]; do sleep 60; done
      [[ "$(cat "${train_state}" 2>/dev/null)" == done ]] || continue
    elif [[ ! -d "$(checkpoint "${run}")" ]]; then
      echo "skip   ${test}: no checkpoint at $(checkpoint "${run}")"
      continue
    fi
    mkdir "${claims}/${run}_${kind}_${name}" 2> /dev/null || continue  # the other lane has it
    run_test "${run}" "${kind}" "${name}"
  done
  echo "lane ${lane} finished  $(now)"
}

run_all() {
  rm -rf "${claims}" "${starting}"
  mkdir -p "${claims}"
  echo running > "${train_state}"
  echo "start  $(now); free RAM $(free -g | awk '/^Mem:/ {print $7}') GB"
  # Lane 1 trains first. Lane 2 waits 3 min, so the training's memory use has settled before the
  # first test checks how much is free.
  { train || true; work 1; } &
  { sleep "${LANE_2_DELAY:-180}"; work 2; } &
  wait
  echo "FINISHED $(now)"
  write_results || true
}

# ---------- results ----------

write_results() {
  local args=(--occlusion-root "${occlusion_root}" --eval-root "${eval_root}" --probe-root "${probe_root}")
  if [[ "${quick}" == true ]]; then
    args+=(--markdown "${root}/occlusion.md" --figure "${root}/occlusion_success.png")
  fi
  "${conda}" run -n vla python -m vla_robust.analysis.occlusion report "${args[@]}"
}

# ---------- commands ----------

case "${action}" in
  start)
    ! is_running || die "already running; see: bash scripts/occlusion.sh status"
    [[ -f "${config}" ]] || die "${config} not found"
    if [[ "${quick}" == false ]]; then
      free_disk="$(df -BG --output=avail outputs | tail -1 | tr -dc 0-9)"
      (( free_disk >= 20 )) || die "only ${free_disk} GB of disk free; Run D's checkpoints need about 8 GB"
    fi
    mkdir -p "${logs}"
    # setsid: a process group of its own, so it survives the terminal and `stop` ends all of it
    setsid nohup bash scripts/occlusion.sh _run "$@" >> "${log}" 2>&1 < /dev/null &
    echo "Started in the background; you can close this terminal."
    echo "Progress: bash scripts/occlusion.sh status $*"
    ;;
  _run) echo "$$" > "${pid_file}"; run_all ;;
  status)
    [[ -f "${log}" ]] || die "not started yet"
    cat "${log}"
    if [[ -f "${logs}/train.log" && "$(cat "${train_state}" 2>/dev/null)" == running ]]; then
      bar="$(tail -c 2000 "${logs}/train.log" | tr '\r' '\n' | grep -o '[0-9]*/[0-9]* \[[^]]*\]' | tail -1 || true)"
      [[ -z "${bar}" ]] || echo "training step ${bar}"
    fi
    done_count=0
    for test in "${TESTS[@]}"; do
      read -r run kind name <<< "${test}"
      [[ ! -f "$(out_dir "${run}" "${kind}" "${name}")/eval_info.json" ]] || done_count=$((done_count + 1))
    done
    echo "tests done: ${done_count} of ${#TESTS[@]}"
    if is_running; then echo "-> running"; else echo "-> not running"; fi
    ;;
  stop)
    is_running || die "not running"
    kill -- "-$(cat "${pid_file}")"
    echo "Stopped. Start again later to continue: training resumes from its last checkpoint."
    ;;
  results) write_results ;;
  *) sed -n '2,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' ;;
esac
