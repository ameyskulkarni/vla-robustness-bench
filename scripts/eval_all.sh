#!/usr/bin/env bash
# Run every evaluation the results table needs, one after the other:
#   public checkpoint, Run A, Run B  x  clean (env `vla`), camera (env `vla-plus`)
#
# Usage (with env `vla` active, from anywhere):
#   bash scripts/eval_all.sh             # the real thing, about 3-4 h (or: make eval-all)
#   bash scripts/eval_all.sh --dry-run   # show what would run
#   bash scripts/eval_all.sh --limit 1   # quick test; writes to outputs/smoke/eval_all/ instead
#
# Safe to start again: finished evaluations are skipped. One failed evaluation doesn't stop the
# others; the script lists failures at the end and exits with status 1.
#
# You don't need to switch conda envs. `conda run -n ENV` starts each evaluation in the right one.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
die() { echo "eval_all.sh: error: $*" >&2; exit 1; }

limit="" dry_run=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --limit) limit="${2:-}"; [[ "${limit}" =~ ^[1-9][0-9]*$ ]] || die "--limit needs a number"; shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    -h | --help) sed -n '2,15p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown argument: $1" ;;
  esac
done

train_root="${TRAIN_ROOT:-outputs/train}"   # override only for tests
eval_root="outputs/eval"
# A partial run in outputs/eval would later look finished, so tests go elsewhere.
[[ -z "${limit}" ]] || eval_root="${SMOKE_ROOT:-outputs/smoke/eval_all}"
conda="${CONDA_EXE:-conda}"

# ---------- check the checkpoints before starting hours of work ----------
policy_path() {  # run name -> what eval.sh gets as --policy
  if [[ "$1" == public ]]; then echo "lerobot/smolvla_libero"
  else echo "${train_root}/$1/checkpoints/last/pretrained_model"; fi
}
planned_steps() { python -c "
import sys; from pathlib import Path; from vla_robust.config import load_run_config
print(load_run_config(Path(sys.argv[1])).steps)" "$1"; }

for config in configs/runs/run_a_baseline.yaml configs/runs/run_b_augment.yaml; do
  run="$(basename "${config}" | cut -d_ -f1-2)"
  [[ -d "$(policy_path "${run}")" ]] || die "no checkpoint at $(policy_path "${run}"); train it first"
  last=$((10#$(basename "$(readlink "${train_root}/${run}/checkpoints/last")")))
  steps="$(planned_steps "${config}")"
  if [[ "${last}" -ne "${steps}" ]]; then
    # Comparing a finished run with an unfinished one would not be a fair comparison.
    [[ -n "${limit}" ]] || die "${run} stopped at step ${last} of ${steps}; run: make resume RUN=${run#run_}"
    echo "note: ${run} is at step ${last} of ${steps} (fine for a test)"
  fi
done

# The Phase 3 camera run used instructions that contained LIBERO-Plus's view code (see
# src/vla_robust/eval/instructions.py). Keep it under another name and evaluate again.
old="${eval_root}/public/camera"
if grep -qs "initstate" "${old}/task_descriptions.json"; then
  [[ ! -e "${old}_with_view_code" ]] || die "${old}_with_view_code already exists"
  echo "renaming ${old} -> ${old}_with_view_code"
  [[ "${dry_run}" == true ]] || mv "${old}" "${old}_with_view_code"
fi

# ---------- run ----------
failed=()
for run in public run_a run_b; do
  for bench in clean camera; do
    out="${eval_root}/${run}/${bench}"
    env=vla; [[ "${bench}" == clean ]] || env=vla-plus
    if [[ -f "${out}/eval_info.json" ]] && ! grep -qs "initstate" "${out}/task_descriptions.json"; then
      echo "skip   ${run}/${bench}: already finished"
      continue
    fi
    if [[ "${dry_run}" == true ]]; then
      echo "would run ${run}/${bench} in env ${env}: $(policy_path "${run}")"
      continue
    fi
    if [[ -d "${out}" ]]; then
      # An interrupted evaluation has no eval_info.json. Never mix its files with a new one.
      mv "${out}" "${out}_interrupted_$(date +%Y%m%d_%H%M%S)"
    fi
    echo "start  ${run}/${bench} in env ${env}: $(date '+%F %T')"
    # Details go to ${out}/eval.log; errors before that file exists go to the .err file.
    mkdir -p "${eval_root}/${run}"
    if "${conda}" run -n "${env}" --no-capture-output bash scripts/eval.sh \
        --policy "$(policy_path "${run}")" --bench "${bench}" --out "${out}" \
        ${limit:+--limit "${limit}"} < /dev/null > /dev/null 2> "${eval_root}/${run}/${bench}.err"; then
      echo "done   ${run}/${bench}: $(date '+%F %T')"
    else
      echo "FAILED ${run}/${bench}: see ${out}/eval.log and ${eval_root}/${run}/${bench}.err"
      failed+=("${run}/${bench}")
    fi
  done
done

if (( ${#failed[@]} )); then echo "Failed: ${failed[*]}"; exit 1; fi
[[ "${dry_run}" == true ]] || echo "All evaluations finished. Next: make results"
