#!/usr/bin/env bash
#
# The latency campaign, unattended: how the baseline policy and the base policy
# behave under injected observation delay and host CPU load, and whether a
# residual trained with delay copes with it. Every step records the Pilot timing
# trace. Steps (see container/latency_campaign_plan.py):
#
#   A  a1_baseline              baseline policy, no delay                   (50 trials)
#      a2_base_only             base policy alone, no delay                 (50)
#      a5_cpu_{half,full}       baseline policy, host CPU busy              (30 each)
#   B  b1_all_<ms>              whole observation delayed 33/66/100/133/200 (30 each)
#      b2_cameras_<ms>          both cameras delayed 33/66/133/200
#      b3_wrist1_<ms>           one camera delayed 33/66/133/200
#      b4_robot_<ms>            robot state delayed 10/20/40/66/100
#      b5_base_robot_<ms>       base policy alone, robot state delayed 20/40/66/100
#   C  c1_train_all066          train a residual with all=66 ms             (200 trials)
#      c1_eval_all{000,066,133} its best checkpoint at 0 / 66 / 133 ms      (30 each)
#      c2_train_cameras066, c2_eval_cameras{000,066,133}    the same with cameras=66
#   D  d1_transport_{latest,aligned}_<ms>  cameras arrive 66/133/200 ms late with true
#                               stamps: newest per stream vs capture-time aligned (30 each)
#      d3_infer_{030,060}       every tick 30 / 60 ms slower
#      d3_stall_080[_sad060]    one tick in five 80 ms slower; executed late vs dropped
#      d4_truepose_robot_<ms>   robot state 40/66/100 ms late, command built on the newest pose
#
#   latency_campaign.sh prepare --from-campaign <data/runs/NAME> [--run baseline] [--checkpoint best|last]
#       take the baseline policy, demonstrations, promotion seed lengths and taught
#       reset pose from an earlier training campaign (files are copied in)
#   latency_campaign.sh prepare --policy PKL --reset-pose JSON [--demos PKL] [--seed-lengths JSON]
#       the same from individual files (--demos is only needed for group C)
#   latency_campaign.sh plan                       the steps, their settings and state (no robot)
#   latency_campaign.sh run [--group A,B,C,D] [--only STEP,STEP] [--from STEP] [--force]
#       every selected step, back to back; finished steps are skipped, so after a
#       stop just run the same command again
#   latency_campaign.sh report                     success, cycle time, smoothness and timing per
#                                                  step, and timing vs success over this campaign's
#                                                  recordings only -> data/eval/<campaign>/_report
#   latency_campaign.sh pause | resume | status
#
# Layout (SPARR_CAMPAIGN=latency_dec02 by default):
#   data/eval/<campaign>/<step>/                 recordings + pilot_trace/ + STEP (its settings)
#   data/runs/<campaign>/<train step>/<launch>/  group C training launches
#   data/runs/<campaign>/_policy, _demos, _configs, _logs
#
# Before 'run': the container is up (session.sh start, from this checkout), the
# Pilot library is built (tools/build_pilot.sh), and the robot driver and both
# camera drivers are running (session.sh robot / camera wrist_1 / camera wrist_2).
# Live robot motion needs SPARR_ALLOW_LIVE=<robot serial>.
#
# Settings: SPARR_LAT_REF_TRIALS (50), SPARR_LAT_TRIALS (30), SPARR_TRAIN_TRIALS (200),
# SPARR_EVAL_SEED (1000), SPARR_PILOT (1; 0 runs without the timing trace),
# SPARR_LAT_C_CHECKPOINT (best | last: which checkpoint of a group C run is evaluated).

set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export SPARR_CAMPAIGN=${SPARR_CAMPAIGN:-latency_dec02}
# shellcheck source=campaign.sh
SPARR_CAMPAIGN_LIB=1 source "${HERE}/campaign.sh"

PLAN_PY="${HERE}/container/latency_campaign_plan.py"
POLICY="${RUNS_ROOT}/_policy/actor_params.pkl"
EVAL_P1="${BASE_PHASE1%.yaml}.latency_eval.yaml"
PILOT=${SPARR_PILOT:-1}
C_CHECKPOINT=${SPARR_LAT_C_CHECKPOINT:-best}
REPORT="${EVAL_ROOT}/_report"
# Stops either collector: the Phase 2 one (eval, train) or the Phase 1 one (base).
COLLECTOR_PAT='[s]parr_phase2_residual[.]main --ros-args|[s]parr_phase1_collector'

mapfile -t STEPS < <(python3 "${PLAN_PY}" steps)
step_names() { printf '%s\n' "${STEPS[@]}" | cut -d'|' -f1; }
step_line() { printf '%s\n' "${STEPS[@]}" | grep -m1 "^$1|"; }

# --- host CPU load (A5) -------------------------------------------------------------
STRESS_PIDS=()
stress_start() {
  local level=$1 n cores i
  cores=$(nproc)
  case ${level} in
    half) n=$((cores / 2)) ;;
    full) n=${cores} ;;
    *)    n=${level} ;;
  esac
  say "host CPU load: ${n} busy workers on ${cores} cores"
  for ((i = 0; i < n; i++)); do
    # 'timeout' so a worker can never outlive a killed campaign by more than 2 h.
    timeout 7200 bash -c 'while :; do :; done' &
    STRESS_PIDS+=($!)
  done
}
stress_stop() {
  (( ${#STRESS_PIDS[@]} )) || return 0
  kill "${STRESS_PIDS[@]}" 2>/dev/null || true
  wait "${STRESS_PIDS[@]}" 2>/dev/null || true
  STRESS_PIDS=()
}
trap stress_stop EXIT

# --- selection ----------------------------------------------------------------------
parse_run_opts() {  # sets FROM ONLY GROUPS FORCE
  FROM=""; ONLY=""; GROUPS_SEL=""; FORCE=0
  while (( $# )); do
    case $1 in
      --from)  FROM=$2; shift 2 ;;
      --only)  ONLY=$2; shift 2 ;;
      --group) GROUPS_SEL=${2^^}; shift 2 ;;
      --force) FORCE=1; shift ;;
      *) fail "unknown option: $1" ;;
    esac
  done
  local all n; all=" $(step_names | tr '\n' ' ')"
  [[ -z ${FROM} || ${all} == *" ${FROM} "* ]] || fail "no step named ${FROM}; steps:${all}"
  for n in ${ONLY//,/ }; do [[ ${all} == *" ${n} "* ]] || fail "no step named ${n}; steps:${all}"; done
}

selected_steps() {  # the step lines chosen by --group / --only / --from
  local line name group started=0
  for line in "${STEPS[@]}"; do
    IFS='|' read -r name group _ <<<"${line}"
    [[ -z ${GROUPS_SEL} || ,${GROUPS_SEL}, == *,${group},* ]] || continue
    if [[ -n ${ONLY} ]]; then
      [[ ,${ONLY}, == *,${name},* ]] && echo "${line}"
      continue
    fi
    [[ -z ${FROM} || ${name} == "${FROM}" ]] && started=1
    (( started )) && echo "${line}"
  done
  return 0
}

step_done() {  # name kind
  if [[ $2 == train ]]; then run_done "$1"; else [[ -f ${EVAL_ROOT}/$1/${DONE} ]]; fi
}

# --- prepare ------------------------------------------------------------------------
cmd_lat_prepare() {
  local policy="" demos="" reset="" lengths="" from="" run=baseline ckpt=best
  while (( $# )); do
    case $1 in
      --from-campaign) from=$(abspath "$2"); shift 2 ;;
      --run)           run=$2; shift 2 ;;
      --checkpoint)    ckpt=$2; shift 2 ;;
      --policy)        policy=$(abspath "$2"); shift 2 ;;
      --demos)         demos=$(abspath "$2"); shift 2 ;;
      --reset-pose)    reset=$(abspath "$2"); shift 2 ;;
      --seed-lengths)  lengths=$(abspath "$2"); shift 2 ;;
      *) fail "unknown prepare option: $1 (see ${0##*/} --help)" ;;
    esac
  done
  if [[ -n ${from} ]]; then
    [[ -d ${from} ]] || fail "no such campaign folder: ${from}"
    local launch json best final
    launch=$(readlink -f "${from}/${run}/current") && [[ -d ${launch} ]] ||
      fail "${from}/${run} has no current launch"
    if [[ -z ${policy} ]]; then
      policy="${launch}/actor_params.pkl"
      # The checkpoint that campaign's evals picked as best, when it was exported.
      json="$(dirname "$(dirname "${from}")")/eval/$(basename "${from}")/${run}/CHECKPOINTS.json"
      if [[ ${ckpt} == best && -f ${json} ]]; then
        read -r best final < <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['best_step'], d['final_step'])" "${json}")
        if (( best != final )) && [[ -f ${launch}/actor_params_step${best}.pkl ]]; then
          policy="${launch}/actor_params_step${best}.pkl"
        fi
      fi
    fi
    [[ -n ${demos} ]] || demos="${from}/_demos/demos.pkl"
    [[ -n ${reset} ]] || reset="${from}/_configs/reset_pose.json"
    [[ -n ${lengths} || ! -f ${from}/_demos/promotion_seed_lengths.json ]] ||
      lengths="${from}/_demos/promotion_seed_lengths.json"
  fi
  [[ -f ${policy} ]] || fail "no baseline policy at ${policy:-<--policy or --from-campaign>}"
  [[ -f ${reset} ]] || fail "no reset pose at ${reset:-<--reset-pose or --from-campaign>} (a campaign's _configs/reset_pose.json)"
  docker ps -q --filter "name=^${CONTAINER}$" | grep -q . || fail "container not running: ${SESSION} start"
  docker exec "${CONTAINER}" test -d "${REPO}/docker" ||
    fail "container ${CONTAINER} was started from another checkout and does not see ${REPO}: ${SESSION} stop, then ${SESSION} start"

  mkdir -p "${RUNS_ROOT}/_policy" "${RUNS_ROOT}/_demos" "${CONFIGS}" "${LOGS}" "${EVAL_ROOT}"
  # Copies, not links: the container only sees this checkout.
  cp -fL "${policy}" "${POLICY}"
  echo "${policy}" >"${RUNS_ROOT}/_policy/SOURCE"
  say "baseline policy: ${policy}"
  cp -fL "${reset}" "${RESET_JSON}"
  if [[ -f ${demos} ]]; then
    say "copying demonstrations ($(du -hL "${demos}" | cut -f1)): ${demos}"
    cp -fL "${demos}" "${DEMOS}"
    echo "${demos}" >"${RUNS_ROOT}/_demos/SOURCE"
  else
    say "no demonstrations given: groups A and B can run; group C needs 'prepare ... --demos PKL'"
  fi
  local length_args=()
  if [[ -n ${lengths} ]]; then
    [[ -f ${lengths} ]] || fail "no such seed-lengths file: ${lengths}"
    cp -fL "${lengths}" "${SEED_LENGTHS}"
    length_args=(--seed-lengths "${SEED_LENGTHS}")
  fi

  python3 "${CONFIGS_PY}" phase1 "${BASE_PHASE1}" "${TRAIN_P1}" "${RESET_JSON}" >/dev/null
  python3 "${PLAN_PY}" eval-p1 "${BASE_PHASE1}" "${EVAL_P1}" "${EVAL_SEED}" "${RESET_JSON}" >/dev/null
  python3 "${PLAN_PY}" configs "${BASE_PHASE2}" "${CONFIGS}" "${length_args[@]}" >/dev/null
  say "validating the configs"
  local f
  for f in "${TRAIN_P1}" "${EVAL_P1}"; do
    cexec python3 -c "from sparr_phase1_collection.configuration import CollectionConfig as C; \
c = C.load('${f}'); assert c.trial_control.reset_flange_pose_world_xyzw" || fail "invalid config: ${f}"
  done
  for f in "${CONFIGS}"/*.yaml; do
    cexec python3 -c "from sparr_phase2_residual.config import Phase2Config as C; C.load('${f}')" ||
      fail "invalid config: ${f}"
  done
  if [[ ${PILOT} == 1 && ! -e ${REPO}/.pilot/libpilot.so ]]; then
    say "NOTE: no ${REPO}/.pilot/libpilot.so yet -- build it before 'run': tools/build_pilot.sh <pilot checkout>"
  fi
  say "prepared. Next: ${0##*/} plan, then SPARR_ALLOW_LIVE=$(robot_serial) ${0##*/} run"
}

require_lat_prepared() {
  local f missing=()
  for f in "${POLICY}" "${RESET_JSON}" "${EVAL_P1}" "${TRAIN_P1}" "${CONFIGS}/baseline.yaml"; do
    [[ -f ${f} ]] || missing+=("${f}")
  done
  if (( ${#missing[@]} )); then
    echo "campaign '${CAMPAIGN}' (SPARR_CAMPAIGN) in ${REPO}, Phase 1 config ${BASE_PHASE1} (SPARR_CONFIG)" >&2
    printf '  missing: %s\n' "${missing[@]}" >&2
    fail "not prepared: ${0##*/} prepare --from-campaign <data/runs/NAME>"
  fi
  if [[ ${PILOT} == 1 ]]; then
    [[ -e ${REPO}/.pilot/libpilot.so ]] ||
      fail "no ${REPO}/.pilot/libpilot.so: tools/build_pilot.sh <pilot checkout> (or SPARR_PILOT=0 to run without the timing trace)"
  fi
}

# --- one measurement step: a fixed policy (or the base policy alone) for N trials ----
policy_params() {  # p0 | <train step> -> the params file to evaluate
  local policy=$1 launch sel best final
  if [[ ${policy} == p0 ]]; then echo "${POLICY}"; return 0; fi
  run_done "${policy}" || return 1
  launch=$(readlink -f "${RUNS_ROOT}/${policy}/current")
  if [[ ${C_CHECKPOINT} == last ]]; then echo "${launch}/actor_params.pkl"; return 0; fi
  sel=$(select_checkpoints "${policy}")
  read -r best final <<<"${sel}"
  if (( best == final )); then echo "${launch}/actor_params.pkl"
  else echo "${launch}/actor_params_step${best}.pkl"; fi
}

measure_one() {
  local name=$1 kind=$2 policy=$3 latency=$4 trials=$5 stress=$6
  local out="${EVAL_ROOT}/${name}" params=""
  if [[ ${kind} == eval ]]; then
    params=$(policy_params "${policy}") ||
      { say "${name}: its policy (${policy}) is not trained yet, skipping"; return 0; }
    [[ -f ${params} ]] || fail "${name}: no ${params}"
  fi
  check_disk
  mkdir -p "${out}" "${EVAL_ROOT}/_logs"
  local clog="${EVAL_ROOT}/_logs/${name}.collector.log" tlog="${EVAL_ROOT}/_logs/${name}.trials.log"
  { echo "step ${name}"; echo "kind ${kind}"; echo "policy ${params:-base policy alone}";
    echo "latency ${latency:-none}"; echo "cpu_stress ${stress}"; echo "trials ${trials}";
    echo "pilot ${PILOT}"; echo "eval_seed ${EVAL_SEED}"; echo "started $(date -u +%FT%TZ)"; } >"${out}/STEP"
  ACTIVE="${name}"
  say "=== ${name}: ${kind}, latency '${latency:-none}', cpu load ${stress}, ${trials} trials -> ${out}"
  [[ ${stress} == - ]] || stress_start "${stress}"

  if [[ ${kind} == base ]]; then
    SPARR_CONFIG="${EVAL_P1}" SPARR_LATENCY="${latency}" SPARR_PILOT="${PILOT}" \
      "${SESSION}" base --out "${out}" </dev/null >>"${clog}" 2>&1 &
  else
    SPARR_CONFIG="${EVAL_P1}" SPARR_PHASE2_CONFIG="${CONFIGS}/baseline.yaml" \
      SPARR_LATENCY="${latency}" SPARR_PILOT="${PILOT}" \
      "${SESSION}" eval "${params}" --out "${out}" </dev/null >>"${clog}" 2>&1 &
  fi
  BG_PIDS+=($!)
  wait_for_collector "${BG_PIDS[-1]}" 600 ||
    { close_session; stress_stop; fail "${name}: the collector did not come up (see ${clog})"; }
  local rc=0
  run_trials "${trials}" "${tlog}" || rc=$?
  tail -2 "${tlog}" | sed 's/^/    /'
  close_session
  stress_stop
  (( rc == 0 )) || fail "${name} stopped early (exit ${rc}; see ${tlog}). Rerun: ${0##*/} run --from ${name}"
  { echo "campaign ${CAMPAIGN} step ${name}"; echo "finished $(date -u +%FT%TZ)"; tail -1 "${tlog}"; } >"${out}/${DONE}"
}

train_step() {  # a fresh residual trained with the step's latency
  local name=$1 latency=$2 trials=$3
  [[ -f ${DEMOS} ]] || fail "${name}: no demonstrations at ${DEMOS}: ${0##*/} prepare ... --demos PKL"
  TRAIN_TRIALS=${trials}
  export SPARR_LATENCY="${latency}" SPARR_PILOT="${PILOT}"
  train_one "${name}"
  unset SPARR_LATENCY SPARR_PILOT
  local launch; launch=$(readlink -f "${RUNS_ROOT}/${name}/current")
  echo "latency ${latency}" >>"${launch}/${DONE}"
}

cmd_lat_run() {
  parse_run_opts "$@"; require_lat_prepared; preconditions; clear_stale_pause
  local line name group kind policy latency trials stress
  while IFS='|' read -r name group kind policy latency trials stress; do
    [[ ${latency} == - ]] && latency=""
    if step_done "${name}" "${kind}" && [[ ${FORCE} == 0 ]]; then
      say "${name}: already done, skipping"; continue
    fi
    if [[ ${kind} == train ]]; then train_step "${name}" "${latency}" "${trials}"
    else measure_one "${name}" "${kind}" "${policy}" "${latency}" "${trials}" "${stress}"; fi
  done < <(selected_steps)
  say "latency campaign ${CAMPAIGN}: selected steps finished. Results: ${EVAL_ROOT}   Summary: ${0##*/} report"
}

cmd_lat_plan() {
  parse_run_opts "$@"
  echo "campaign ${CAMPAIGN}   policy ${POLICY} $([[ -f ${POLICY} ]] && echo "(ready: $(cat "${RUNS_ROOT}/_policy/SOURCE" 2>/dev/null))" || echo '(missing: run prepare)')"
  echo "demos ${DEMOS} $([[ -f ${DEMOS} ]] && echo '(ready)' || echo '(missing: needed for group C only)')   Pilot trace: $([[ ${PILOT} == 1 ]] && echo on || echo off)"
  printf '%-28s %-3s %-6s %-20s %-5s %-6s %-5s %s\n' step grp kind policy cpu trials state latency
  local name group kind policy latency trials stress total=0 todo=0 state
  while IFS='|' read -r name group kind policy latency trials stress; do
    state=todo; step_done "${name}" "${kind}" && state=done
    total=$((total + trials)); [[ ${state} == todo ]] && todo=$((todo + trials))
    printf '%-28s %-3s %-6s %-20s %-5s %-6s %-5s %s\n' "${name}" "${group}" "${kind}" "${policy}" "${stress}" "${trials}" "${state}" "${latency}"
  done < <(selected_steps)
  # ~20 s per trial plus ~2 min to start and stop each step's collector.
  echo "selected: ${total} trials, ${todo} still to run (roughly $(( (todo * 20 + 59) / 60 )) min of trials plus ~2 min per step)"
}

cmd_lat_report() {
  docker ps -q --filter "name=^${CONTAINER}$" | grep -q . || fail "container not running: ${SESSION} start"
  mkdir -p "${REPORT}"
  local dirs=() name d
  for name in $(step_names); do
    d="${EVAL_ROOT}/${name}"
    compgen -G "${d}/*.h5" >/dev/null && dirs+=("${d}")
  done
  (( ${#dirs[@]} )) || fail "no recordings under ${EVAL_ROOT} yet"
  say "success, cycle time, smoothness and timing per step"
  cexec python3 -m sparr_phase1_collection.experiment_metrics "${dirs[@]}" --group-by folder \
    --csv "${REPORT}/conditions.csv" --trials-csv "${REPORT}/trials.csv" | tee "${REPORT}/conditions.txt"
  # Timing against success, from this campaign's recordings only: first the steps
  # with no injected delay (timing as the rig produces it), then every step.
  local natural=() line kind latency
  for d in "${dirs[@]}"; do
    line=$(step_line "$(basename "${d}")"); kind=$(cut -d'|' -f3 <<<"${line}"); latency=$(cut -d'|' -f5 <<<"${line}")
    [[ ${kind} == eval && ${latency} == - ]] && natural+=("${d}")
  done
  if (( ${#natural[@]} )); then
    say "timing vs success, steps without injected delay: ${natural[*]##*/}"
    cexec python3 -m sparr_phase1_collection.experiment_metrics "${natural[@]}" --group-by folder \
      --retrospective >"${REPORT}/retrospective_no_injection.txt" || say "retrospective (no injection) failed"
  fi
  cexec python3 -m sparr_phase1_collection.experiment_metrics "${dirs[@]}" --group-by folder \
    --retrospective >"${REPORT}/retrospective_all_steps.txt" || say "retrospective (all steps) failed"
  for d in "${dirs[@]}"; do
    compgen -G "${d}/pilot_trace/*.npz" >/dev/null || continue
    cexec python3 -m sparr_phase1_collection.latency_report "${d}" >"${REPORT}/latency_$(basename "${d}").txt" ||
      say "no latency report for $(basename "${d}")"
  done
  say "report: ${REPORT}  (conditions.txt/.csv, trials.csv, retrospective_*.txt, latency_<step>.txt)"
}

case ${1:-} in
  prepare) shift; cmd_lat_prepare "$@" ;;
  run)     shift; cmd_lat_run "$@" ;;
  plan|status) shift; cmd_lat_plan "$@" ;;
  report)  cmd_lat_report ;;
  pause)   cmd_pause ;;
  resume)  cmd_resume ;;
  ""|-h|--help|help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' ;;
  *) fail "unknown command: $1 (prepare | plan | run | report | pause | resume | status)" ;;
esac
