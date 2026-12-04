#!/usr/bin/env bash
#
# The latency campaign, unattended: how the baseline policy and the base policy
# behave under injected observation delay and host CPU load, and whether a
# residual trained with delay copes with it. Every step records the Pilot timing
# trace. Steps (see container/latency_campaign_plan.py):
#
#   A  a2_base_only             base policy alone, no delay                 (50 trials)
#      a0_phase1                fresh Phase 1 demonstrations: base policy, training
#                               seed, until 30 accepted successes
#      a0_demos                 export them as the campaign's demonstrations
#      a0_train_baseline        train the baseline residual on them         (200 trials)
#      a1_baseline              that residual, no delay                     (50)
#      a5_cpu_{half,full}       baseline residual, host CPU busy            (30 each)
#   B  b1_all_<ms>              whole observation delayed 33/66/100/133/200 (30 each)
#      b2_cameras_<ms>          both cameras delayed 33/66/133/200
#      b3_wrist1_<ms>           one camera delayed 33/66/133/200
#      b4_robot_<ms>            robot state delayed 10/20/40/66/100
#      b5_base_robot_<ms>       base policy alone, robot state delayed 20/40/66/100
#   C  c2_phase1_cameras066     fresh Phase 1 demonstrations with cameras=66 ms (until 30 successes)
#      c2_demos_cameras066      exported
#      c2_train_cameras066      a residual trained on them, with cameras=66 ms  (200 trials)
#      c2_eval_cameras{000,066,133} its best checkpoint at 0 / 66 / 133 ms  (30 each)
#      (c1, the same with all=66, was dropped: training oscillated; see the plan)
#   D  d1_transport_{latest,aligned}_<ms>  cameras arrive 66/133/200 ms late with true
#                               stamps: newest per stream vs capture-time aligned (30 each)
#      d3_infer_{030,060}       every tick 30 / 60 ms slower
#      d3_stall_080[_sad060]    one tick in five 80 ms slower; executed late vs dropped
#      d4_truepose_robot_<ms>   robot state 40/66/100 ms late, command built on the newest pose
#
#   latency_campaign.sh prepare --from-campaign <data/runs/NAME> | --reset-pose JSON
#       the taught reset pose every collector starts with (an earlier campaign's
#       _configs/reset_pose.json), and the configs. Demonstrations and the baseline
#       residual are made fresh by steps a0_*.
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
#   data/runs/<campaign>/_phase1/<step>/         fresh Phase 1 recordings (a0_phase1, c*_phase1_*)
#   data/runs/<campaign>/_demos/<step>/          their exported demonstrations + seed lengths
#   data/runs/<campaign>/<train step>/<launch>/  training launches (a0_train_baseline, group C)
#   data/runs/<campaign>/_configs, _logs
#
# Before 'run': the container is up (session.sh start, from this checkout), the
# Pilot library is built (tools/build_pilot.sh), and the robot driver and both
# camera drivers are running (session.sh robot / camera wrist_1 / camera wrist_2).
# Live robot motion needs SPARR_ALLOW_LIVE=<robot serial>.
#
# Settings: SPARR_LAT_REF_TRIALS (50), SPARR_LAT_TRIALS (30), SPARR_TRAIN_TRIALS (200),
# SPARR_LAT_DEMO_SUCCESSES (30), SPARR_EVAL_SEED (1000), SPARR_PILOT (1; 0 runs
# without the timing trace). SPARR_SOURCE_FRAMES=0|1 on 'run': record the uncropped
# camera frames or not (about 5x the disk of the crops the policy sees); the choice
# is kept in _configs/source_frames for later runs. With 0, the free-disk guard
# defaults to 40 GB instead of 150 (SPARR_MIN_FREE_GB still overrides).
#
# Top-ups: after its steps, 'run' brings every finished eval and base step that
# has fewer than SPARR_LAT_TOPUP_TRIALS (50; 0 turns it off) counted trials up to
# that count. The new session resumes the randomization at the next trial index
# (session.sh --resume), so trials 31..50 get the start offsets and socket noise a
# straight 50-trial run would have; it writes a second file in the same folder.
# For a trained residual's first eval, the picked checkpoint's folder is topped up.
# An interrupted top-up continues from where it stopped on the next 'run'.
#
# Checkpoints: the first eval step of each trained residual (a1_baseline,
# c2_eval_cameras066) evaluates every checkpoint tied for the best
# last-20 training success (the latest in <step>/, the others in <step>_step<N>/)
# and picks the one with the highest eval success (a tie goes to the later
# checkpoint). Every later eval of that residual uses the picked checkpoint; the
# choice is in data/eval/<campaign>/<train step>/SELECTED.json.

set -euo pipefail

HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
export SPARR_CAMPAIGN=${SPARR_CAMPAIGN:-latency_dec02}
# shellcheck source=campaign.sh
SPARR_CAMPAIGN_LIB=1 source "${HERE}/campaign.sh"

PLAN_PY="${HERE}/container/latency_campaign_plan.py"
EVAL_P1="${BASE_PHASE1%.yaml}.latency_eval.yaml"
COLLECT_P1="${BASE_PHASE1%.yaml}.latency_phase1.yaml"
phase1_dir() { echo "${RUNS_ROOT}/_phase1/$1"; }
demos_dir() { echo "${RUNS_ROOT}/_demos/$1"; }
PILOT=${SPARR_PILOT:-1}
TOPUP=${SPARR_LAT_TOPUP_TRIALS:-50}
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

step_done() {  # name kind [policy]
  case $2 in
    train)  run_done "$1" ;;
    phase1) [[ -f $(phase1_dir "$1")/${DONE} ]] ;;
    demos)  [[ -f $(demos_dir "$1")/${DONE} ]] ;;
    eval)   [[ -f ${EVAL_ROOT}/$1/${DONE} ]] || return 1
            # A selection eval is done once every tied checkpoint has run and one is picked.
            [[ $(first_eval_of "${3:-}") != "$1" || -f $(selected_json "$3") ]] ;;
    *)      [[ -f ${EVAL_ROOT}/$1/${DONE} ]] ;;
  esac
}

# --- prepare ------------------------------------------------------------------------
validate_configs() {
  local f
  for f in "${TRAIN_P1}" "${EVAL_P1}" "$@"; do
    cexec python3 -c "from sparr_phase1_collection.configuration import CollectionConfig as C; \
c = C.load('${f}'); assert c.trial_control.reset_flange_pose_world_xyzw" || fail "invalid config: ${f}"
  done
  for f in "${CONFIGS}"/*.yaml; do
    cexec python3 -c "from sparr_phase2_residual.config import Phase2Config as C; C.load('${f}')" ||
      fail "invalid config: ${f}"
  done
}

write_configs() {  # the Phase 1 and Phase 2 configs; each training config gets its demos' seed lengths
  python3 "${CONFIGS_PY}" phase1 "${BASE_PHASE1}" "${TRAIN_P1}" "${RESET_JSON}" >/dev/null
  python3 "${PLAN_PY}" eval-p1 "${BASE_PHASE1}" "${EVAL_P1}" "${EVAL_SEED}" "${RESET_JSON}" >/dev/null
  python3 "${PLAN_PY}" configs "${BASE_PHASE2}" "${CONFIGS}" --demos-root "${RUNS_ROOT}/_demos" >/dev/null
}

cmd_lat_prepare() {
  local reset="" from=""
  while (( $# )); do
    case $1 in
      --from-campaign) from=$(abspath "$2"); shift 2 ;;
      --reset-pose)    reset=$(abspath "$2"); shift 2 ;;
      *) fail "unknown prepare option: $1 (see ${0##*/} --help)" ;;
    esac
  done
  if [[ -n ${from} && -z ${reset} ]]; then
    [[ -d ${from} ]] || fail "no such campaign folder: ${from}"
    reset="${from}/_configs/reset_pose.json"
  fi
  [[ -f ${reset} ]] || fail "no reset pose at ${reset:-<--reset-pose or --from-campaign>} (a campaign's _configs/reset_pose.json)"
  docker ps -q --filter "name=^${CONTAINER}$" | grep -q . || fail "container not running: ${SESSION} start"
  docker exec "${CONTAINER}" test -d "${REPO}/docker" ||
    fail "container ${CONTAINER} was started from another checkout and does not see ${REPO}: ${SESSION} stop, then ${SESSION} start"

  mkdir -p "${CONFIGS}" "${LOGS}" "${EVAL_ROOT}"
  cp -fL "${reset}" "${RESET_JSON}"
  say "reset pose: ${reset}"
  write_configs
  say "validating the configs"
  validate_configs
  if [[ ${PILOT} == 1 && ! -e ${REPO}/.pilot/libpilot.so ]]; then
    say "NOTE: no ${REPO}/.pilot/libpilot.so yet -- build it before 'run': tools/build_pilot.sh <pilot checkout>"
  fi
  say "prepared. Next: ${0##*/} plan, then SPARR_ALLOW_LIVE=$(robot_serial) ${0##*/} run"
}

require_lat_prepared() {
  local f missing=()
  for f in "${RESET_JSON}" "${EVAL_P1}" "${TRAIN_P1}" "${CONFIGS}/baseline.yaml"; do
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

# --- checkpoint choice for a trained residual ------------------------------------------
first_eval_of() {  # train step -> the first eval step that uses it (its selection eval)
  [[ -n $1 ]] || return 0
  printf '%s\n' "${STEPS[@]}" | awk -F'|' -v p="$1" '$3 == "eval" && $4 == p { print $1; exit }'
}

selected_json() { echo "${EVAL_ROOT}/$1/SELECTED.json"; }

tied_steps() {  # train step -> checkpoints tied for the best last-20 rate, latest first
  python3 -c "import json, sys
d = json.load(open(sys.argv[1]))
print(' '.join(str(c['step']) for c in sorted(d['checkpoints'], key=lambda c: -c['step'])
               if c['sr_last20'] is not None and c['sr_last20'] == d['best_sr_last20']))" "$(ckpt_json "$1")"
}

step_params() {  # train step, checkpoint step -> its params file (exported if needed)
  local policy=$1 n=$2 launch final
  launch=$(readlink -f "${RUNS_ROOT}/${policy}/current")
  final=$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['final_step'])" "$(ckpt_json "${policy}")")
  if (( n == final )); then echo "${launch}/actor_params.pkl"; return 0; fi
  if [[ ! -f ${launch}/actor_params_step${n}.pkl ]]; then
    say "${policy}: exporting checkpoint_${n} -> actor_params_step${n}.pkl" >&2
    mkdir -p "${EVAL_ROOT}/_logs"
    SPARR_CONFIG="${TRAIN_P1}" SPARR_PHASE2_CONFIG="${CONFIGS}/baseline.yaml" \
      "${SESSION}" export "${launch}" "${n}" </dev/null >>"${EVAL_ROOT}/_logs/${policy}.export.log" 2>&1 ||
      fail "${policy}: exporting checkpoint ${n} failed (see ${EVAL_ROOT}/_logs/${policy}.export.log)"
    [[ -f ${launch}/actor_params_step${n}.pkl ]] || fail "${policy}: the export wrote no actor_params_step${n}.pkl"
  fi
  echo "${launch}/actor_params_step${n}.pkl"
}

write_selection() {  # selection eval, train step: pick the tied checkpoint with the best eval success
  local name=$1 policy=$2 n args=() first=1
  for n in $(tied_steps "${policy}"); do
    if (( first )); then args+=("${n}:${EVAL_ROOT}/${name}"); first=0
    else args+=("${n}:${EVAL_ROOT}/${name}_step${n}"); fi
  done
  python3 -c "import json, re, sys
out, results = sys.argv[1], []
for arg in sys.argv[2:]:
    step, folder = arg.split(':', 1)
    text = open(folder + '/CAMPAIGN_DONE').read()
    m = re.findall(r'successes (\d+)/(\d+)', text)
    ok, n = map(int, m[-1])
    results.append({'step': int(step), 'eval_successes': ok, 'eval_trials': n, 'folder': folder})
best = max(results, key=lambda r: (r['eval_successes'] / max(r['eval_trials'], 1), r['step']))
json.dump({'selected_step': best['step'], 'by': 'highest eval success among checkpoints tied for the best last-20 training success; tie -> later step',
           'candidates': results}, open(out, 'w'), indent=1)
print(' '.join(f\"step{r['step']}={r['eval_successes']}/{r['eval_trials']}\" for r in results), '-> step', best['step'])" \
    "$(selected_json "${policy}")" "${args[@]}"
}

policy_params() {  # train step -> the params file of its picked checkpoint
  local policy=$1 json
  json=$(selected_json "${policy}")
  [[ -f ${json} ]] || return 1
  step_params "${policy}" "$(python3 -c "import json, sys; print(json.load(open(sys.argv[1]))['selected_step'])" "${json}")"
}

# --- one measurement step: a fixed policy (or the base policy alone) for N trials ----
measure_one() {
  local name=$1 kind=$2 policy=$3 latency=$4 trials=$5 stress=$6
  if [[ ${kind} != eval ]]; then
    measure_dir "${EVAL_ROOT}/${name}" "${kind}" "" "${latency}" "${trials}" "${stress}"
    return 0
  fi
  run_done "${policy}" || { say "${name}: its policy (${policy}) is not trained yet, skipping"; return 0; }
  select_checkpoints "${policy}" >/dev/null
  if [[ $(first_eval_of "${policy}") == "${name}" ]]; then
    local steps n out first=1
    read -ra steps <<<"$(tied_steps "${policy}")"
    say "${name}: ${#steps[@]} checkpoint(s) of ${policy} tied for the best last-20 training success: ${steps[*]}"
    for n in "${steps[@]}"; do
      if (( first )); then out="${EVAL_ROOT}/${name}"; first=0; else out="${EVAL_ROOT}/${name}_step${n}"; fi
      if [[ -f ${out}/${DONE} && ${FORCE} == 0 ]]; then
        say "${name} @ checkpoint ${n}: already evaluated ($(basename "${out}"))"; continue
      fi
      measure_dir "${out}" eval "$(step_params "${policy}" "${n}")" "${latency}" "${trials}" "${stress}"
    done
    say "${name}: picked $(write_selection "${name}" "${policy}")"
    return 0
  fi
  local params
  params=$(policy_params "${policy}") ||
    fail "${name}: no checkpoint of ${policy} picked yet; run its first eval step ($(first_eval_of "${policy}")) first"
  measure_dir "${EVAL_ROOT}/${name}" eval "${params}" "${latency}" "${trials}" "${stress}"
}

measure_dir() {  # out kind params latency trials stress [resume index: a top-up]
  local out=$1 kind=$2 params=$3 latency=$4 trials=$5 stress=$6 resume=${7:-} name
  name=$(basename "${out}")
  [[ ${kind} != eval || -f ${params} ]] || fail "${name}: no ${params}"
  check_disk
  if [[ -n ${resume} ]]; then
    # A top-up keeps the closed recordings; only a crashed session's .partial.h5 goes.
    local partial aside
    for partial in "${out}"/*.partial.h5; do
      [[ -f ${partial} ]] || continue
      aside="${EVAL_ROOT}/_superseded/${name}/topup_partial_$(date -u +%Y%m%dT%H%M%SZ)"
      mkdir -p "${aside}"; mv -t "${aside}" "${partial}"
      say "${name}: moved an unfinished top-up recording to ${aside}"
    done
  # Recordings already here are from an attempt that did not finish (or a --force
  # redo): move them aside so this step's folder holds exactly one complete run.
  elif compgen -G "${out}/*.h5" >/dev/null || [[ -d ${out}/pilot_trace ]]; then
    local aside
    aside="${EVAL_ROOT}/_superseded/${name}/$([[ -f ${out}/${DONE} ]] && echo redone || echo interrupted)_$(date -u +%Y%m%dT%H%M%SZ)"
    mkdir -p "${aside}"
    find "${out}" -mindepth 1 -maxdepth 1 -exec mv -t "${aside}" {} +
    say "${name}: moved the recordings of an earlier, unfinished attempt to ${aside}"
  fi
  mkdir -p "${out}" "${EVAL_ROOT}/_logs"
  local clog="${EVAL_ROOT}/_logs/${name}.collector.log" tlog="${EVAL_ROOT}/_logs/${name}.trials.log"
  if [[ -n ${resume} ]]; then
    echo "==== top-up $(date -u +%FT%TZ): ${trials} more trials from trial index ${resume} ====" >>"${tlog}"
  else
    [[ -s ${tlog} ]] && echo "==== new attempt $(date -u +%FT%TZ) ====" >>"${tlog}"
  fi
  { echo "step ${name}"; echo "kind ${kind}"; echo "policy ${params:-base policy alone}";
    echo "latency ${latency:-none}"; echo "cpu_stress ${stress}"; echo "trials ${trials}";
    [[ -n ${resume} ]] && echo "resume_index ${resume}"
    echo "pilot ${PILOT}"; echo "eval_seed ${EVAL_SEED}"; echo "started $(date -u +%FT%TZ)";
  } >"${out}/$([[ -n ${resume} ]] && echo "STEP.topup_${resume}" || echo STEP)"
  ACTIVE="${name}"
  say "=== ${name}: ${kind}${params:+ ${params##*/}}, latency '${latency:-none}', cpu load ${stress}, ${trials} trials$([[ -n ${resume} ]] && echo " (top-up from trial index ${resume})") -> ${out}"
  [[ ${stress} == - ]] || stress_start "${stress}"

  if [[ ${kind} == base ]]; then
    SPARR_CONFIG="${EVAL_P1}" SPARR_LATENCY="${latency}" SPARR_PILOT="${PILOT}" \
      "${SESSION}" base --out "${out}" ${resume:+--resume "${resume}"} </dev/null >>"${clog}" 2>&1 &
  else
    SPARR_CONFIG="${EVAL_P1}" SPARR_PHASE2_CONFIG="${CONFIGS}/baseline.yaml" \
      SPARR_LATENCY="${latency}" SPARR_PILOT="${PILOT}" \
      "${SESSION}" eval "${params}" --out "${out}" ${resume:+--resume "${resume}"} </dev/null >>"${clog}" 2>&1 &
  fi
  BG_PIDS+=($!)
  wait_for_collector "${BG_PIDS[-1]}" 600 ||
    { close_session; stress_stop; fail "${name}: the collector did not come up (see ${clog})"; }
  local rc=0
  run_trials "${trials}" "${tlog}" || rc=$?
  tail -2 "${tlog}" | sed 's/^/    /'
  close_session
  stress_stop
  if [[ -n ${resume} ]]; then
    (( rc == 0 )) || fail "${name}: top-up stopped early (exit ${rc}; see ${tlog}). '${0##*/} run' continues it"
    local counts
    read -ra counts <<<"$(folder_counts "${out}")"
    # Last line: the combined count, which write_selection would read.
    { echo "campaign ${CAMPAIGN} step ${name}"; echo "finished $(date -u +%FT%TZ) (topped up)";
      echo "successes ${counts[2]}/${counts[0]} over all sessions in this folder"; } >"${out}/${DONE}"
    return 0
  fi
  (( rc == 0 )) || fail "${name} stopped early (exit ${rc}; see ${tlog}). Rerun: ${0##*/} run --from ${name%_step*}"
  { echo "campaign ${CAMPAIGN} step ${name}"; echo "finished $(date -u +%FT%TZ)"; tail -1 "${tlog}"; } >"${out}/${DONE}"
}

folder_counts() {  # dir -> "counted next_trial_index successes" over its closed recordings
  cexec python3 -c "import glob, sys, h5py
counted = successes = 0; top = -1
for path in sorted(glob.glob(sys.argv[1] + '/*.h5')):
    if path.endswith('.partial.h5'):
        continue
    with h5py.File(path, 'r') as f:
        for g in f['trials'].values():
            label = g.attrs.get('operator_label', '')
            label = label.decode() if isinstance(label, bytes) else str(label)
            if label in ('success', 'failure'):
                counted += 1; successes += label == 'success'
                top = max(top, int(g.attrs['attempt_index']))
print(counted, top + 1, successes)" "$1"
}

topup_one() {  # name kind policy latency stress: bring a finished step up to TOPUP counted trials
  local name=$1 kind=$2 policy=$3 latency=$4 stress=$5 out params="" counts
  step_done "${name}" "${kind}" "${policy}" || return 0
  out="${EVAL_ROOT}/${name}"
  if [[ ${kind} == eval ]]; then
    params=$(policy_params "${policy}") || return 0
    if [[ $(first_eval_of "${policy}") == "${name}" ]]; then
      out=$(python3 -c "import json, sys
d = json.load(open(sys.argv[1]))
print(next(c['folder'] for c in d['candidates'] if c['step'] == d['selected_step']))" "$(selected_json "${policy}")")
    fi
  fi
  read -ra counts <<<"$(folder_counts "${out}")"
  (( counts[0] < TOPUP )) || return 0
  say "$(basename "${out}"): ${counts[0]} counted trials, topping up to ${TOPUP} from trial index ${counts[1]}"
  measure_dir "${out}" "${kind}" "${params}" "${latency}" "$((TOPUP - counts[0]))" "${stress}" "${counts[1]}"
}

# --- fresh Phase 1 demonstrations ----------------------------------------------------
phase1_files() {  # dir -> its closed Phase 1 recordings (a crashed session's .partial.h5 is left out)
  local f
  for f in "$1"/*.h5; do
    [[ -f ${f} && ${f} != *.partial.h5 ]] && echo "${f}"
  done
  return 0
}

accepted_successes() {  # dir -> accepted trials in its Phase 1 recordings so far
  local files; mapfile -t files < <(phase1_files "$1")
  (( ${#files[@]} )) || { echo 0; return 0; }
  cexec python3 -c "import sys, h5py
n = 0
for path in sys.argv[1:]:
    with h5py.File(path, 'r') as f:
        n += sum(bool(g.attrs.get('accepted', False)) for g in f['trials'].values())
print(n)" "${files[@]}" | tail -1
}

# The base policy (sampled, training seed, same randomization as everything else,
# and the step's injected latency) until N trials are accepted. A stopped
# collection resumes: the next session only collects what is still missing, into
# the same folder.
collect_phase1() {
  local name=$1 successes=$2 latency=$3 dir have need
  dir=$(phase1_dir "${name}")
  check_disk
  mkdir -p "${dir}" "${LOGS}"
  have=$(accepted_successes "${dir}")
  need=$((successes - have))
  if (( need <= 0 )); then
    say "${name}: ${have} accepted successes already recorded in ${dir}"
  else
    python3 "${PLAN_PY}" collect-p1 "${BASE_PHASE1}" "${COLLECT_P1}" "${RESET_JSON}" "${need}" >/dev/null
    validate_configs "${COLLECT_P1}"
    local clog="${LOGS}/${name}.collector.log" tlog="${LOGS}/${name}.trials.log"
    { echo "step ${name}"; echo "kind phase1 (base policy sampled, training seed)";
      echo "latency ${latency:-none}"; echo "target ${successes} accepted successes (${have} already recorded)";
      echo "pilot ${PILOT}"; echo "started $(date -u +%FT%TZ)"; } >>"${dir}/STEP"
    ACTIVE="${name}"
    say "=== ${name}: fresh Phase 1 demonstrations, latency '${latency:-none}', ${need} more accepted successes -> ${dir}"
    SPARR_CONFIG="${COLLECT_P1}" SPARR_LATENCY="${latency}" SPARR_PILOT="${PILOT}" \
      "${SESSION}" base --out "${dir}" </dev/null >>"${clog}" 2>&1 &
    BG_PIDS+=($!)
    wait_for_collector "${BG_PIDS[-1]}" 600 ||
      { close_session; fail "${name}: the collector did not come up (see ${clog})"; }
    local rc=0
    # 0 trials: run until the session reaches its target_successes.
    run_trials 0 "${tlog}" || rc=$?
    tail -2 "${tlog}" | sed 's/^/    /'
    close_session
    (( rc == 0 )) || fail "${name} stopped early (exit ${rc}; see ${tlog}). Rerun: ${0##*/} run --from ${name}"
    have=$(accepted_successes "${dir}")
    (( have >= successes )) || fail "${name}: only ${have} of ${successes} accepted successes recorded. Rerun: ${0##*/} run --from ${name}"
  fi
  { echo "campaign ${CAMPAIGN} step ${name}"; echo "finished $(date -u +%FT%TZ)";
    echo "latency ${latency:-none}"; echo "accepted successes ${have}"; } >"${dir}/${DONE}"
}

export_demos() {  # name source-phase1-step
  local name=$1 source=$2 src out files lengths
  src=$(phase1_dir "${source}"); out=$(demos_dir "${name}")
  [[ -f ${src}/${DONE} ]] || fail "${name}: no finished Phase 1 collection in ${src} (step ${source})"
  mapfile -t files < <(phase1_files "${src}")
  mkdir -p "${out}" "${LOGS}"
  rm -f "${out}/${DONE}"
  say "=== ${name}: exporting demonstrations from ${#files[@]} session(s) in ${src}"
  SPARR_PHASE2_CONFIG="${BASE_PHASE2}" "${SESSION}" demos "${files[@]}" -o "${out}/demos.pkl" </dev/null |
    tee "${LOGS}/${name}.log" || fail "${name}: demonstration export failed (see ${LOGS}/${name}.log)"
  [[ -f ${out}/demos.pkl ]] || fail "${name}: no demonstrations were written"
  lengths=$(sed -n 's/.*promotion_seed_lengths: *\(\[.*\]\).*/\1/p' "${LOGS}/${name}.log" | tail -1)
  [[ -n ${lengths} ]] || fail "${name}: the export printed no promotion_seed_lengths"
  echo "${lengths}" >"${out}/promotion_seed_lengths.json"
  { echo "from step ${source}"; printf '%s\n' "${files[@]}"; } >"${out}/SOURCE"
  touch "${out}/${DONE}"
  write_configs
  validate_configs
  say "${name}: demonstrations ${out}/demos.pkl; the training configs that use them carry their promotion seed lengths"
}

train_step() {  # a fresh residual trained with the step's latency, on its demos step
  local name=$1 latency=$2 trials=$3 demos=$4 ddir
  ddir=$(demos_dir "${demos}")
  [[ -f ${ddir}/demos.pkl && -f ${ddir}/${DONE} ]] ||
    fail "${name}: its demonstrations (step ${demos}) are not exported yet"
  DEMOS="${ddir}/demos.pkl"
  TRAIN_TRIALS=${trials}
  export SPARR_LATENCY="${latency}" SPARR_PILOT="${PILOT}"
  train_one "${name}"
  unset SPARR_LATENCY SPARR_PILOT
  local launch; launch=$(readlink -f "${RUNS_ROOT}/${name}/current")
  echo "latency ${latency}" >>"${launch}/${DONE}"
}

SOURCE_FRAMES_FILE="${CONFIGS}/source_frames"
apply_source_frames() {  # SPARR_SOURCE_FRAMES, or the choice an earlier run saved
  if [[ -n ${SPARR_SOURCE_FRAMES:-} ]]; then
    [[ ${SPARR_SOURCE_FRAMES} == [01] ]] || fail "SPARR_SOURCE_FRAMES must be 0 or 1"
    echo "${SPARR_SOURCE_FRAMES}" > "${SOURCE_FRAMES_FILE}"
  fi
  [[ -f ${SOURCE_FRAMES_FILE} ]] || return 0
  SPARR_SOURCE_FRAMES=$(<"${SOURCE_FRAMES_FILE}")
  export SPARR_SOURCE_FRAMES   # read by collect-p1 when it regenerates the Phase 1 config
  local value=true f
  [[ ${SPARR_SOURCE_FRAMES} == 0 ]] && value=false
  for f in "${EVAL_P1}" "${TRAIN_P1}"; do
    grep -qE '^  record_source_frames: ' "${f}" || fail "no recording.record_source_frames in ${f}"
    sed -i -E "s/^(  record_source_frames:) .*/\1 ${value}/" "${f}"
  done
  [[ ${SPARR_SOURCE_FRAMES} == 0 && -z ${SPARR_MIN_FREE_GB:-} ]] && MIN_FREE_GB=40
  say "uncropped camera frames: $([[ ${value} == true ]] && echo recorded || echo 'not recorded (crops only)'); free-disk guard ${MIN_FREE_GB} GB"
}

cmd_lat_run() {
  parse_run_opts "$@"; require_lat_prepared; apply_source_frames; preconditions; clear_stale_pause
  local line name group kind policy latency trials stress
  while IFS='|' read -r name group kind policy latency trials stress; do
    [[ ${latency} == - ]] && latency=""
    if step_done "${name}" "${kind}" "${policy}" && [[ ${FORCE} == 0 ]]; then
      say "${name}: already done, skipping"; continue
    fi
    case ${kind} in
      train)  train_step "${name}" "${latency}" "${trials}" "${policy}" ;;
      phase1) collect_phase1 "${name}" "${trials}" "${latency}" ;;
      demos)  export_demos "${name}" "${policy}" ;;
      *)      measure_one "${name}" "${kind}" "${policy}" "${latency}" "${trials}" "${stress}" ;;
    esac
  done < <(selected_steps)
  if (( TOPUP > 0 )); then
    say "top-ups: every finished eval and base step to ${TOPUP} counted trials"
    while IFS='|' read -r name group kind policy latency trials stress; do
      [[ ${kind} == eval || ${kind} == base ]] || continue
      [[ ${latency} == - ]] && latency=""
      topup_one "${name}" "${kind}" "${policy}" "${latency}" "${stress}"
    done < <(selected_steps)
  fi
  say "latency campaign ${CAMPAIGN}: selected steps finished. Results: ${EVAL_ROOT}   Summary: ${0##*/} report"
}

cmd_lat_plan() {
  parse_run_opts "$@"
  echo "campaign ${CAMPAIGN}   reset pose $([[ -f ${RESET_JSON} ]] && echo ready || echo 'missing: run prepare')   Pilot trace: $([[ ${PILOT} == 1 ]] && echo on || echo off)"
  echo "fresh Phase 1 data ${RUNS_ROOT}/_phase1/<step>   demonstrations ${RUNS_ROOT}/_demos/<step>"
  printf '%-28s %-3s %-6s %-22s %-5s %-7s %-5s %s\n' step grp kind uses cpu trials state latency
  local name group kind policy latency trials stress total=0 todo=0 state shown
  while IFS='|' read -r name group kind policy latency trials stress; do
    state=todo; step_done "${name}" "${kind}" "${policy}" && state=done
    shown=${trials}
    case ${kind} in
      phase1) shown="${trials}succ"; trials=$((trials * 2)) ;;  # ~50% base success: about twice the trials
      demos)  shown="-" ;;
    esac
    total=$((total + trials)); [[ ${state} == todo ]] && todo=$((todo + trials))
    printf '%-28s %-3s %-6s %-22s %-5s %-7s %-5s %s\n' "${name}" "${group}" "${kind}" "${policy}" "${stress}" "${shown}" "${state}" "${latency}"
  done < <(selected_steps)
  # ~20 s per trial plus ~2 min to start and stop each step's collector.
  echo "selected: ${total} trials, ${todo} still to run (roughly $(( (todo * 20 + 59) / 60 )) min of trials plus ~2 min per step)"
}

cmd_lat_report() {
  docker ps -q --filter "name=^${CONTAINER}$" | grep -q . || fail "container not running: ${SESSION} start"
  mkdir -p "${REPORT}"
  local dirs=() name d
  for name in $(step_names); do
    for d in "${EVAL_ROOT}/${name}" "${EVAL_ROOT}/${name}"_step*; do
      compgen -G "${d}/*.h5" >/dev/null && dirs+=("${d}")
    done
  done
  (( ${#dirs[@]} )) || fail "no recordings under ${EVAL_ROOT} yet"
  say "success, cycle time, smoothness and timing per step"
  cexec python3 -m sparr_phase1_collection.experiment_metrics "${dirs[@]}" --group-by folder \
    --csv "${REPORT}/conditions.csv" --trials-csv "${REPORT}/trials.csv" | tee "${REPORT}/conditions.txt"
  # Timing against success, from this campaign's recordings only: first the steps
  # with no injected delay (timing as the rig produces it), then every step.
  local natural=() line kind latency
  for d in "${dirs[@]}"; do
    line=$(step_line "$(basename "${d%_step*}")"); kind=$(cut -d'|' -f3 <<<"${line}"); latency=$(cut -d'|' -f5 <<<"${line}")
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
