#!/usr/bin/env bash
#
# A Phase 2 training campaign, unattended: one run per feature, back to back,
# then fixed-checkpoint evaluations of every trained policy.
#
#   campaign.sh prepare <phase1 recordings dir> [--reset-from S]   demos + intervention library + per-run configs
#   campaign.sh prepare --demos PKL --library NPZ --reset-from S    reuse existing demos + library (linked)
#     --reset-from: a session .h5 or launch dir whose taught reset pose every campaign
#     collector starts with -- no 'session.sh teach' (needs the collector's
#     trial_control reset-pose preset)
#   campaign.sh adopt <run> <launch dir>          count an already-trained launch as this campaign's <run>
#                                                 (train skips it, eval evaluates it)
#   campaign.sh plan                              what train/eval would do (no robot)
#   campaign.sh all   [--from RUN] [--only RUN,RUN] [--force]
#                     train each run, then evaluate it right away (final + best
#                     checkpoint x every noise level), run by run
#   campaign.sh train [--from RUN] [--only RUN,RUN] [--force]
#   campaign.sh eval  [--group trained|adopted|all] [--from RUN] [--only RUN,RUN] [--force]
#                     each run at its final checkpoint ('last') and its best one by last-20
#                     training success ('best_step<N>', exported from checkpoint_<N> if
#                     needed; skipped when it is the final one) -- SPARR_EVAL_CHECKPOINTS
#                     all (default): runs trained here first, then waits for you to change
#                     the rig (SPARR_EVAL_SWITCH_MSG) and press Enter, then the adopted runs
#   campaign.sh pause | resume   hold / continue after the current trial ('p' in the
#                     campaign terminal does the same)
#   campaign.sh status
#
# Runs (each: every optional feature off, then one on -- see container/campaign_configs.py):
#   baseline, vision_aug_simple, socket_noise_2mm, socket_noise_5mm, action_offset,
#   curriculum_continuous, curriculum_regions, interventions_retract_resume, vision_aug_complex
#
# Layout (CAMPAIGN=nov_20 by default):
#   data/runs/nov_20/<run>/<UTC launch>/        learner launch: checkpoints, tb/, actor_params.pkl, sessions/
#   data/runs/nov_20/_demos/demos.pkl           demonstrations exported from the Phase 1 recordings
#   data/runs/nov_20/_interventions/library.npz intervention library from the same recordings
#   data/runs/nov_20/_configs/<run>.yaml        the phase2 config each run used
#   data/runs/nov_20/_logs/<run>.{learner,collector,trials}.log
#   data/eval/nov_20/<run>/obs_<N>mm/           eval recordings at +-N mm socket-observation noise
#
# Before 'train' or 'eval': the container is up (session.sh start), and the robot
# driver and both camera drivers are running in their own terminals, as usual
# (session.sh robot / camera wrist_1 / camera wrist_2). No learner or collector
# may be running. Live robot motion needs SPARR_ALLOW_LIVE=<robot serial>.
#
# A finished run (or eval) leaves CAMPAIGN_DONE in its folder and is skipped on
# the next call, so after a stop just run the same command again. A run that was
# interrupted is started again from scratch in a new launch folder (the partial
# launch is kept). --force redoes finished ones too.

set -euo pipefail

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
REPO=$(cd -- "${SCRIPT_DIR}/../.." && pwd)
SESSION="${SCRIPT_DIR}/session.sh"
CONFIGS_PY="${SCRIPT_DIR}/container/campaign_configs.py"

CONTAINER=${SPARR_PHASE2_CONTAINER:-sparr-phase2}
ENTRYPOINT=/usr/local/lib/sparr-image/entrypoint.sh
LIVE_ENV="${REPO}/docker/phase2/container/live-env.sh"
ROS_DOMAIN_ID_VALUE=${SPARR_ROS_DOMAIN_ID:-221}

CAMPAIGN=${SPARR_CAMPAIGN:-nov_20}
BASE_PHASE1=${SPARR_CONFIG:-${REPO}/phase1_live.yaml}
BASE_PHASE2=${SPARR_PHASE2_CONFIG:-${REPO}/phase2_live.yaml}
TRAIN_TRIALS=${SPARR_TRAIN_TRIALS:-200}      # completed trials per training run
EVAL_TRIALS=${SPARR_EVAL_TRIALS:-50}         # completed trials per evaluation
EVAL_NOISES_MM=${SPARR_EVAL_NOISES_MM:-"1 2 3"}
EVAL_SEED=${SPARR_EVAL_SEED:-1000}           # evals' numpy_seed + torch_seed; training keeps phase1_live.yaml's
MAX_REJECTS=${SPARR_MAX_CONSECUTIVE_REJECTS:-20}  # stop a run after this many rejected attempts in a row
MIN_FREE_GB=${SPARR_MIN_FREE_GB:-150}        # refuse to start a run/eval below this much free disk
CKPT_PERIOD=${SPARR_CHECKPOINT_PERIOD:-2500} # learner checkpoint every N steps (the 'best' candidates)

RUNS_ROOT="${REPO}/data/runs/${CAMPAIGN}"
EVAL_ROOT="${REPO}/data/eval/${CAMPAIGN}"
CONFIGS="${RUNS_ROOT}/_configs"
LOGS="${RUNS_ROOT}/_logs"
DEMOS="${RUNS_ROOT}/_demos/demos.pkl"
SEED_LENGTHS="${RUNS_ROOT}/_demos/promotion_seed_lengths.json"
LIBRARY="${RUNS_ROOT}/_interventions/library.npz"
RESET_JSON="${CONFIGS}/reset_pose.json"
# phase1_live.yaml + the preset reset pose; beside it so its relative paths resolve.
TRAIN_P1="${BASE_PHASE1%.yaml}.campaign_train.yaml"
RESET_PY="${SCRIPT_DIR}/container/campaign_reset_pose.py"
BEST_PY="${SCRIPT_DIR}/container/campaign_best_ckpt.py"
DONE=CAMPAIGN_DONE

LEARNER_PAT='[s]parr_phase2_residual[.]learner_main'
COLLECTOR_PAT='[s]parr_phase2_residual[.]main --ros-args'
TRIALS_PAT='[r]un_trials[.]py'

fail() { echo "ERROR: $*" >&2; exit 1; }
say() { echo "[$(date '+%F %T')] $*"; }

robot_serial() {
  awk '/^robot:/{f=1;next} /^[^ #]/{f=0} f&&$1=="serial:"{print $2; exit}' "${BASE_PHASE1}" 2>/dev/null || true
}

cexec() {  # run in the container with the live ROS environment
  docker exec --env "ROS_DOMAIN_ID=${ROS_DOMAIN_ID_VALUE}" --env "SPARR_REPO=${REPO}" \
    "${CONTAINER}" "${ENTRYPOINT}" "${LIVE_ENV}" "$@"
}

alive() { docker exec "${CONTAINER}" pgrep -f "$1" >/dev/null 2>&1; }

# Ctrl-C equivalent for a process in the container; escalate if it does not exit.
stop_proc() {
  local pat=$1 label=$2 timeout=$3 waited=0
  alive "${pat}" || return 0
  say "stopping ${label} (SIGINT, up to ${timeout}s)"
  docker exec "${CONTAINER}" pkill -INT -f "${pat}" || true
  while alive "${pat}" && (( waited < timeout )); do
    sleep 2; waited=$((waited + 2))
    # The learner's training loop ignores the first Ctrl-C (it only lowers
    # config.max_steps, but the loop's target was fixed at start); the second
    # one ends it through the same path that writes the checkpoint.
    if (( waited == 20 )) && alive "${pat}"; then
      say "${label} still running after one SIGINT; sending the second"
      docker exec "${CONTAINER}" pkill -INT -f "${pat}" || true
    fi
  done
  if alive "${pat}"; then
    say "${label} still running; SIGTERM"
    docker exec "${CONTAINER}" pkill -TERM -f "${pat}" || true
    sleep 10
    alive "${pat}" && { docker exec "${CONTAINER}" pkill -KILL -f "${pat}" || true; }
  fi
  return 0
}

wait_for_line() {  # file pattern timeout_s pid-to-watch
  local file=$1 pat=$2 timeout=$3 pid=$4 waited=0
  until grep -q -- "${pat}" "${file}" 2>/dev/null; do
    kill -0 "${pid}" 2>/dev/null || return 1
    (( waited >= timeout )) && return 1
    sleep 3; waited=$((waited + 3))
  done
}

wait_for_collector() {  # pid timeout_s: the collector's trial services are up
  local pid=$1 timeout=$2 waited=0
  until cexec ros2 service type /sparr_phase1/start_trial >/dev/null 2>&1; do
    kill -0 "${pid}" 2>/dev/null || return 1
    (( waited >= timeout )) && return 1
    sleep 5; waited=$((waited + 5))
  done
}

preconditions() {
  docker ps -q --filter "name=^${CONTAINER}$" | grep -q . ||
    fail "container ${CONTAINER} is not running: ${SESSION} start"
  local sn; sn=$(robot_serial)
  [[ -n ${sn} && ${SPARR_ALLOW_LIVE:-} == "${sn}" ]] ||
    fail "this drives the robot: run with SPARR_ALLOW_LIVE=${sn:-<robot serial>}"
  alive '[f]lexiv' || fail "the robot driver is not running (session.sh robot)"
  alive '[s]parr_phase1_camera' || fail "no camera driver is running (session.sh camera wrist_1 / wrist_2)"
  ! alive "${LEARNER_PAT}" || fail "a learner is already running; stop it first"
  ! alive "${COLLECTOR_PAT}" || fail "a collector is already running; stop it first"
  grep -q -- "--pause-file" "${REPO}/docker/phase1/container/run_trials.py" ||
    fail "docker/phase1/container/run_trials.py has no --pause-file: apply the run_trials part of the patch"
  grep -q -- "--discard-aborted" "${REPO}/docker/phase1/container/run_trials.py" ||
    fail "docker/phase1/container/run_trials.py has no --discard-aborted: apply the run_trials part of the patch"
}

check_disk() {
  local free; free=$(df --output=avail -BG "${REPO}/data" | tail -1 | tr -dc 0-9)
  (( free >= MIN_FREE_GB )) || fail "only ${free} GB free under ${REPO}/data (need ${MIN_FREE_GB}; SPARR_MIN_FREE_GB)"
}

run_names() { python3 "${CONFIGS_PY}" runs; }

select_runs() {  # --from RUN / --only A,B -> names on stdout
  local from=$1 only=$2 started=0 name
  for name in $(run_names); do
    if [[ -n ${only} ]]; then
      [[ ,${only}, == *,${name},* ]] && echo "${name}"
      continue
    fi
    [[ -z ${from} || ${name} == "${from}" ]] && started=1
    (( started )) && echo "${name}"
  done
}

parse_opts() {  # sets FROM ONLY FORCE
  FROM=""; ONLY=""; FORCE=0
  while (( $# )); do
    case $1 in
      --from)  FROM=$2; shift 2 ;;
      --only)  ONLY=$2; shift 2 ;;
      --force) FORCE=1; shift ;;
      *) fail "unknown option: $1" ;;
    esac
  done
  local all; all=" $(run_names | tr '\n' ' ')"
  [[ -z ${FROM} || ${all} == *" ${FROM} "* ]] || fail "no run named ${FROM}; runs:${all}"
  local n
  for n in ${ONLY//,/ }; do [[ ${all} == *" ${n} "* ]] || fail "no run named ${n}; runs:${all}"; done
}

# --- the stop path shared by train and eval -------------------------------------
ACTIVE=""          # what is running, for the trap
BG_PIDS=()
close_session() {
  [[ -n ${ACTIVE} ]] || return 0
  say "closing ${ACTIVE}"
  # The trial driver runs inside the container and outlives its docker-exec client;
  # stop it first so it cannot drive a later collector.
  alive "${TRIALS_PAT}" && { docker exec "${CONTAINER}" pkill -INT -f "${TRIALS_PAT}" || true; sleep 2; }
  alive "${TRIALS_PAT}" && { docker exec "${CONTAINER}" pkill -KILL -f "${TRIALS_PAT}" || true; }
  if alive "${COLLECTOR_PAT}"; then
    "${SESSION}" abort </dev/null >/dev/null 2>&1 || true   # closes the recording cleanly
    sleep 3
    stop_proc "${COLLECTOR_PAT}" collector 120
  fi
  stop_proc "${LEARNER_PAT}" "learner (writes its checkpoint)" 900
  local p; for p in "${BG_PIDS[@]}"; do wait "${p}" 2>/dev/null || true; done
  BG_PIDS=(); ACTIVE=""
}
on_signal() { echo; say "interrupted"; close_session; exit 130; }

# --- pause / resume ---------------------------------------------------------------
# While PAUSE_FILE exists the trial driver holds before starting its next trial (a
# trial in progress always finishes). Toggle it with 'p' in the campaign's terminal,
# or 'campaign.sh pause' / 'campaign.sh resume' from any terminal.
PAUSE_FILE="${RUNS_ROOT}/PAUSE"

clear_stale_pause() {
  if [[ -e ${PAUSE_FILE} ]]; then
    rm -f "${PAUSE_FILE}"; say "removed a leftover pause flag (${PAUSE_FILE})"
  fi
}

# Run the trial driver for N trials into log $2, listening for 'p' meanwhile.
run_trials() {
  local count=$1 tlog=$2 pid rc=0 key
  # --discard-aborted: a trial an input check (camera sync, stale robot state) cut
  # short is discarded and replaced, never counted as a policy failure.
  "${SESSION}" run "${count}" --yes --max-consecutive-rejects "${MAX_REJECTS}" \
    --pause-file "${PAUSE_FILE}" --discard-aborted </dev/null >>"${tlog}" 2>&1 &
  pid=$!
  if [[ -t 0 ]]; then
    say "press 'p' to pause after the current trial (again to resume)"
    while kill -0 "${pid}" 2>/dev/null; do
      if read -rsn1 -t 1 key </dev/tty 2>/dev/null && [[ ${key} == [pP] ]]; then
        if [[ -e ${PAUSE_FILE} ]]; then
          rm -f "${PAUSE_FILE}"; say "RESUMING"
        else
          touch "${PAUSE_FILE}"; say "PAUSE requested: the robot holds after the current trial; 'p' to resume"
        fi
      fi
    done
  fi
  wait "${pid}" || rc=$?
  return "${rc}"
}

cmd_pause()  { mkdir -p "${RUNS_ROOT}"; touch "${PAUSE_FILE}"; say "paused: the campaign holds after its current trial ('${0##*/} resume' to continue)"; }
cmd_resume() { rm -f "${PAUSE_FILE}"; say "resumed"; }
trap on_signal INT TERM

# --- commands ---------------------------------------------------------------------
abspath() { [[ $1 = /* ]] && echo "$1" || echo "${REPO}/$1"; }

# The reset pose every campaign collector starts with (instead of 'session.sh
# teach'): the taught pose recorded in an earlier session, written into a copy
# of phase1_live.yaml. Needs the trial_control reset-pose preset in the collector.
write_reset_pose() {
  local from
  from=$(abspath "$1")
  [[ -e ${from} ]] || fail "no such session/launch for --reset-from: ${from}"
  mkdir -p "${CONFIGS}"
  cexec python3 "${RESET_PY}" "${from}" "${RESET_JSON}" || fail "could not read a taught reset pose from ${from}"
  python3 "${CONFIGS_PY}" phase1 "${BASE_PHASE1}" "${TRAIN_P1}" "${RESET_JSON}" >/dev/null
  cexec python3 -c "from sparr_phase1_collection.configuration import CollectionConfig as C; \
c = C.load('${TRAIN_P1}'); assert c.trial_control.reset_flange_pose_world_xyzw" ||
    fail "the collector does not accept trial_control.reset_flange_pose_world_xyzw yet: apply the collector part of the patch"
  say "reset pose preset in ${TRAIN_P1} (no 'teach' needed)"
}

cmd_prepare() {
  if [[ ${1:-} == --demos || ${1:-} == --library || ${1:-} == --reset-from ]]; then
    prepare_reuse "$@"; return
  fi
  local src=${1:-} reset_from=""
  [[ -n ${src} ]] || fail "usage: ${0##*/} prepare <Phase 1 recordings dir or .h5 files> [--reset-from S] | --demos PKL --library NPZ --reset-from S"
  [[ -e ${src} ]] || fail "no such recordings: ${src}"
  [[ ${2:-} == --reset-from ]] && reset_from=${3:-}
  write_reset_pose "${reset_from:-${src}}"
  docker ps -q --filter "name=^${CONTAINER}$" | grep -q . || fail "container not running: ${SESSION} start"
  mkdir -p "${RUNS_ROOT}/_demos" "${RUNS_ROOT}/_interventions" "${CONFIGS}" "${LOGS}"

  say "exporting demonstrations from ${src}"
  SPARR_PHASE2_CONFIG="${BASE_PHASE2}" "${SESSION}" demos "${src}" -o "${DEMOS}" </dev/null |
    tee "${LOGS}/demos.log"
  [[ -f ${DEMOS} ]] || fail "no demonstrations were written"
  local lengths
  lengths=$(sed -n 's/.*promotion_seed_lengths: *\(\[.*\]\).*/\1/p' "${LOGS}/demos.log" | tail -1)
  [[ -n ${lengths} ]] || fail "demo export printed no promotion_seed_lengths"
  echo "${lengths}" >"${SEED_LENGTHS}"

  say "building the intervention library from ${src}"
  SPARR_PHASE2_CONFIG="${BASE_PHASE2}" "${SESSION}" interventions build "${src}" -o "${LIBRARY}" </dev/null |
    tee "${LOGS}/library.log"
  [[ -f ${LIBRARY} ]] || fail "no intervention library was written"

  say "writing per-run configs to ${CONFIGS}"
  python3 "${CONFIGS_PY}" train "${BASE_PHASE2}" "${CONFIGS}" \
    --library "${LIBRARY}" --seed-lengths "${SEED_LENGTHS}"
  say "validating them with the Phase 2 config loader"
  local f
  for f in "${CONFIGS}"/*.yaml; do
    cexec python3 -c "from sparr_phase2_residual.config import Phase2Config as C; C.load('${f}')" ||
      fail "invalid config: ${f}"
  done
  echo "${src}" >"${RUNS_ROOT}/_demos/SOURCE"
  say "prepared. Next: SPARR_ALLOW_LIVE=$(robot_serial) ${0##*/} train"
}

# Reuse demonstrations and a library that already exist (e.g. those earlier runs
# trained on), so new runs are comparable with adopted ones. The promotion seed
# lengths stay as in the base phase2 config.
prepare_reuse() {
  local demos="" library="" reset_from=""
  while (( $# )); do
    case $1 in
      --demos)      demos=$(abspath "$2"); shift 2 ;;
      --library)    library=$(abspath "$2"); shift 2 ;;
      --reset-from) reset_from=$2; shift 2 ;;
      *) fail "usage: ${0##*/} prepare --demos PKL --library NPZ --reset-from SESSION_OR_LAUNCH" ;;
    esac
  done
  [[ -f ${demos} ]] || fail "no demonstrations at ${demos:-<--demos>}"
  [[ -f ${library} ]] || fail "no intervention library at ${library:-<--library>}"
  [[ -n ${reset_from} ]] || fail "--reset-from <session .h5 or launch dir>: whose taught reset pose to use"
  docker ps -q --filter "name=^${CONTAINER}$" | grep -q . || fail "container not running: ${SESSION} start"
  mkdir -p "${RUNS_ROOT}/_demos" "${RUNS_ROOT}/_interventions" "${CONFIGS}" "${LOGS}"
  write_reset_pose "${reset_from}"
  ln -sfn "${demos}" "${DEMOS}"
  ln -sfn "${library}" "${LIBRARY}"
  echo "reused ${demos}" >"${RUNS_ROOT}/_demos/SOURCE"
  say "demos ${DEMOS} -> ${demos}"
  say "library ${LIBRARY} -> ${library}"
  say "writing per-run configs to ${CONFIGS} (base ${BASE_PHASE2})"
  python3 "${CONFIGS_PY}" train "${BASE_PHASE2}" "${CONFIGS}" --library "${library}"
  local f
  for f in "${CONFIGS}"/*.yaml; do
    cexec python3 -c "from sparr_phase2_residual.config import Phase2Config as C; C.load('${f}')" ||
      fail "invalid config: ${f}"
  done
  say "prepared. Adopt finished runs with '${0##*/} adopt <run> <launch>', then: SPARR_ALLOW_LIVE=$(robot_serial) ${0##*/} train"
}

run_done() {  # trained in this campaign, or adopted from an earlier run
  local launch
  [[ -f ${RUNS_ROOT}/$1/ADOPTED ]] && return 0
  launch=$(readlink -f "${RUNS_ROOT}/$1/current" 2>/dev/null) || return 1
  [[ -f ${launch}/${DONE} ]]
}

cmd_adopt() {
  local name=${1:-} launch=${2:-}
  [[ -n ${name} && -n ${launch} ]] || fail "usage: ${0##*/} adopt <run> <launch dir>"
  run_names | grep -qx "${name}" || fail "no run named ${name}; runs: $(run_names | tr '\n' ' ')"
  launch=$(abspath "${launch}")
  [[ -d ${launch} ]] || fail "no such launch: ${launch}"
  launch=$(cd "${launch}" && pwd -P)
  [[ -f ${launch}/actor_params.pkl ]] || fail "${launch} has no actor_params.pkl"
  local run="${RUNS_ROOT}/${name}"
  [[ -e ${run} && ! -f ${run}/ADOPTED ]] && [[ -n $(ls -A "${run}" 2>/dev/null) ]] &&
    fail "${run} already holds a campaign launch; not overwriting"
  mkdir -p "${run}"
  ln -sfn "${launch}" "${run}/current"
  { echo "adopted ${launch}"; echo "on $(date -u +%FT%TZ)";
    [[ -f ${launch}/phase2_config.yaml ]] && echo "its config: ${launch}/phase2_config.yaml"; } >"${run}/ADOPTED"
  say "${name} -> ${launch}"
}

require_prepared() {
  [[ -f ${DEMOS} ]] || fail "no demonstrations at ${DEMOS}: run ${0##*/} prepare <phase1 dir>"
  local n
  for n in $(run_names); do [[ -f ${CONFIGS}/${n}.yaml ]] || fail "missing ${CONFIGS}/${n}.yaml: run prepare"; done
  [[ -f ${RESET_JSON} && -f ${TRAIN_P1} ]] || fail "no preset reset pose (${TRAIN_P1}): run prepare ... --reset-from"
}

train_one() {
  local name=$1 run="${RUNS_ROOT}/$1" cfg="${CONFIGS}/$1.yaml"
  if run_done "${name}" && [[ ${FORCE} == 0 ]]; then
    say "${name}: already trained ($(readlink -f "${run}/current")$([[ -f ${run}/ADOPTED ]] && echo ', adopted')), skipping"
    return 0
  fi
  # --force on an adopted run: train it fresh here (the adopted launch is untouched).
  [[ -f ${run}/ADOPTED ]] && { rm -f "${run}/ADOPTED" "${run}/current"; }
  check_disk
  mkdir -p "${run}" "${LOGS}"
  local llog="${LOGS}/${name}.learner.log" clog="${LOGS}/${name}.collector.log" tlog="${LOGS}/${name}.trials.log"
  ACTIVE="training run ${name}"
  say "=== ${name}: ${TRAIN_TRIALS} trials   config ${cfg}"

  SPARR_CONFIG="${TRAIN_P1}" SPARR_PHASE2_RUNS="${run}" SPARR_PHASE2_CONFIG="${cfg}" SPARR_DEMOS="${DEMOS}" \
    "${SESSION}" learner --checkpoint-period "${CKPT_PERIOD}" </dev/null >>"${llog}" 2>&1 &
  BG_PIDS+=($!)
  wait_for_line "${llog}" "serving actor link" 1200 "${BG_PIDS[-1]}" ||
    { close_session; fail "${name}: the learner did not come up (see ${llog})"; }
  say "${name}: learner up ($(readlink -f "${run}/current"))"

  SPARR_CONFIG="${TRAIN_P1}" SPARR_PHASE2_RUNS="${run}" SPARR_PHASE2_CONFIG="${cfg}" SPARR_DEMOS="${DEMOS}" \
    "${SESSION}" collect live </dev/null >>"${clog}" 2>&1 &
  BG_PIDS+=($!)
  wait_for_collector "${BG_PIDS[-1]}" 600 ||
    { close_session; fail "${name}: the collector did not come up (preflight? see ${clog})"; }
  say "${name}: collector up, running trials (progress: tail -f ${tlog})"

  local rc=0
  run_trials "${TRAIN_TRIALS}" "${tlog}" || rc=$?
  tail -2 "${tlog}" | sed 's/^/    /'
  local launch; launch=$(readlink -f "${run}/current")
  close_session
  if (( rc != 0 )); then
    fail "${name}: the trial driver stopped early (exit ${rc}; see ${tlog}). Fix the rig, then: ${0##*/} train --from ${name}"
  fi
  { echo "campaign ${CAMPAIGN} run ${name}"; echo "finished $(date -u +%FT%TZ)";
    echo "trials ${TRAIN_TRIALS}"; echo "config ${cfg}"; tail -1 "${tlog}"; } >"${launch}/${DONE}"
  say "${name}: done -> ${launch}"
}

# Each run is evaluated at its final checkpoint ('last' = actor_params.pkl) and at its
# best one ('best' = the checkpoint with the highest last-20 training success rate when
# it was saved; see container/campaign_best_ckpt.py), unless the two are the same.
EVAL_CKPTS=${SPARR_EVAL_CHECKPOINTS:-"last best"}

ckpt_json() { echo "${EVAL_ROOT}/$1/CHECKPOINTS.json"; }

# Pick the run's best checkpoint (cached in CHECKPOINTS.json) and export it to
# actor_params_step<N>.pkl if needed. Prints "<best step> <final step>".
select_checkpoints() {
  local name=$1 launch json best final
  launch=$(readlink -f "${RUNS_ROOT}/${name}/current")
  json=$(ckpt_json "${name}")
  mkdir -p "$(dirname "${json}")" "${EVAL_ROOT}/_logs"
  if [[ ! -f ${json} || ${FORCE} == 1 ]]; then
    cexec python3 "${BEST_PY}" "${launch}" "${json}" >&2 || fail "${name}: could not pick its best checkpoint"
  fi
  read -r best final < <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['best_step'], d['final_step'])" "${json}")
  if (( best != final )) && [[ ! -f ${launch}/actor_params_step${best}.pkl ]]; then
    say "${name}: exporting checkpoint_${best} -> actor_params_step${best}.pkl" >&2
    SPARR_CONFIG="${TRAIN_P1}" SPARR_PHASE2_CONFIG="${CONFIGS}/baseline.yaml" \
      "${SESSION}" export "${launch}" "${best}" </dev/null >>"${EVAL_ROOT}/_logs/${name}.export.log" 2>&1 ||
      fail "${name}: exporting checkpoint ${best} failed (see ${EVAL_ROOT}/_logs/${name}.export.log)"
    [[ -f ${launch}/actor_params_step${best}.pkl ]] || fail "${name}: the export wrote no actor_params_step${best}.pkl"
  fi
  echo "${best} ${final}"
}

eval_tags() {  # the eval folders a run gets: last, and best_step<N> unless best == final
  local best=$1 final=$2 kind
  for kind in ${EVAL_CKPTS}; do
    case ${kind} in
      last) echo last ;;
      best) (( best != final )) && echo "best_step${best}" ;;
    esac
  done
  return 0
}

eval_run() {
  local name=$1 sel best final tag noise
  if ! run_done "${name}"; then say "${name}: not trained yet, skipping its evals"; return 0; fi
  sel=$(select_checkpoints "${name}")
  read -r best final <<<"${sel}"
  say "${name}: final checkpoint step ${final}, best step ${best}$( ((best == final)) && echo ' (the same: evaluated once)')"
  for tag in $(eval_tags "${best}" "${final}"); do
    for noise in ${EVAL_NOISES_MM}; do eval_one "${name}" "${noise}" "${tag}"; done
  done
}

eval_one() {
  local name=$1 noise=$2 tag=$3
  local launch; launch=$(readlink -f "${RUNS_ROOT}/${name}/current" 2>/dev/null || true)
  local params out="${EVAL_ROOT}/${name}/${tag}/obs_${noise}mm"
  case ${tag} in
    last)       params="${launch}/actor_params.pkl" ;;
    best_step*) params="${launch}/actor_params_step${tag#best_step}.pkl" ;;
    *)          fail "unknown checkpoint tag ${tag}" ;;
  esac
  [[ -f ${params} ]] || fail "${name}: no ${params}"
  if [[ -f ${out}/${DONE} && ${FORCE} == 0 ]]; then
    say "${name} ${tag} @ ${noise} mm: already evaluated, skipping"; return 0
  fi
  check_disk
  mkdir -p "${out}" "${EVAL_ROOT}/_logs"
  # Beside phase1_live.yaml so its relative paths resolve the same way.
  local p1="${BASE_PHASE1%.yaml}.campaign_obs${noise}mm.yaml"
  python3 "${CONFIGS_PY}" eval "${BASE_PHASE1}" "${noise}" "${p1}" "${EVAL_SEED}" "${RESET_JSON}" >/dev/null ||
    fail "could not write the eval config ${p1}"
  local clog="${EVAL_ROOT}/_logs/${name}_${tag}_obs${noise}mm.collector.log"
  local tlog="${EVAL_ROOT}/_logs/${name}_${tag}_obs${noise}mm.trials.log"
  ACTIVE="eval ${name} ${tag} @ ${noise} mm"
  say "=== eval ${name} ${tag}: ${params}  socket-obs noise +-${noise} mm, ${EVAL_TRIALS} trials -> ${out}"

  # The baseline config for every eval: eval forces the residual active and
  # deterministic, and nothing else (interventions, curricula) should act.
  SPARR_CONFIG="${p1}" SPARR_PHASE2_CONFIG="${CONFIGS}/baseline.yaml" \
    "${SESSION}" eval "${params}" --out "${out}" </dev/null >>"${clog}" 2>&1 &
  BG_PIDS+=($!)
  wait_for_collector "${BG_PIDS[-1]}" 600 ||
    { close_session; fail "eval ${name} @ ${noise} mm: the collector did not come up (see ${clog})"; }
  local rc=0
  run_trials "${EVAL_TRIALS}" "${tlog}" || rc=$?
  tail -2 "${tlog}" | sed 's/^/    /'
  close_session
  (( rc == 0 )) || fail "eval ${name} ${tag} @ ${noise} mm stopped early (exit ${rc}; see ${tlog}). Rerun: ${0##*/} eval --from ${name}"
  { echo "campaign ${CAMPAIGN} eval ${name} ${tag} noise ${noise}mm"; echo "params ${params}";
    echo "finished $(date -u +%FT%TZ)"; tail -1 "${tlog}"; } >"${out}/${DONE}"
}

# Train each run and evaluate it right away, run by run (one setup for everything,
# so no groups and no pause between them). Finished trainings and evals are skipped.
cmd_all() {
  parse_opts "$@"; require_prepared; preconditions; clear_stale_pause
  local name
  for name in $(select_runs "${FROM}" "${ONLY}"); do
    train_one "${name}"
    eval_run "${name}"
  done
  say "campaign ${CAMPAIGN} finished: trained and evaluated. Results: ${EVAL_ROOT}"
}

cmd_train() {
  parse_opts "$@"; require_prepared; preconditions; clear_stale_pause
  local name
  for name in $(select_runs "${FROM}" "${ONLY}"); do train_one "${name}"; done
  say "training campaign finished. Next: ${0##*/} eval"
}

# Evals run in two groups, because the rig changed between them: the runs trained
# in this campaign (group "trained") saw the setup as it is now, the adopted runs
# (group "adopted", trained earlier) saw it before. 'trained' goes first; then the
# script waits for SPARR_EVAL_SWITCH_MSG to be done and Enter before 'adopted'.
EVAL_SWITCH_MSG=${SPARR_EVAL_SWITCH_MSG:-"Remove the cable from wrist_1's view (the adopted Nov 18 policies never saw it)."}

eval_pending() {  # names (from $@) with at least one eval still to do
  local name noise tag json best final
  for name in "$@"; do
    run_done "${name}" || continue
    json=$(ckpt_json "${name}")
    if [[ ${FORCE} == 1 || ! -f ${json} ]]; then echo "${name}"; continue; fi
    read -r best final < <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['best_step'], d['final_step'])" "${json}")
    for tag in $(eval_tags "${best}" "${final}"); do
      for noise in ${EVAL_NOISES_MM}; do
        [[ -f ${EVAL_ROOT}/${name}/${tag}/obs_${noise}mm/${DONE} ]] || { echo "${name}"; continue 3; }
      done
    done
  done
}

cmd_eval() {
  local group=all args=()
  while (( $# )); do
    case $1 in
      --group) group=$2; shift 2 ;;
      *) args+=("$1"); shift ;;
    esac
  done
  [[ ${group} == all || ${group} == trained || ${group} == adopted ]] || fail "--group trained|adopted|all"
  parse_opts "${args[@]}"; require_prepared; preconditions; clear_stale_pause
  local name noise trained=() adopted=()
  for name in $(select_runs "${FROM}" "${ONLY}"); do
    if [[ -f ${RUNS_ROOT}/${name}/ADOPTED ]]; then adopted+=("${name}"); else trained+=("${name}"); fi
  done

  if [[ ${group} != adopted ]]; then
    say "eval group 1 (trained in this campaign, current setup): ${trained[*]:-none}"
    for name in "${trained[@]}"; do eval_run "${name}"; done
  fi
  if [[ ${group} != trained ]]; then
    local pending; pending=$(eval_pending "${adopted[@]}")
    if [[ -n ${pending} ]]; then
      echo
      say "eval group 2 next (adopted, earlier setup): ${adopted[*]}"
      if [[ ${group} == all ]]; then
        if [[ -t 0 ]]; then
          echo "  >>> ${EVAL_SWITCH_MSG}"
          echo "  >>> Then press Enter to continue (Ctrl-C to stop here; '${0##*/} eval --group adopted' continues later)."
          read -r _ </dev/tty
        else
          say "no terminal to confirm the setup change. ${EVAL_SWITCH_MSG} Then run: ${0##*/} eval --group adopted"
          return 0
        fi
      fi
      for name in "${adopted[@]}"; do eval_run "${name}"; done
    fi
  fi
  say "evaluations finished: ${EVAL_ROOT}"
}

cmd_plan() {
  echo "campaign ${CAMPAIGN}: ${TRAIN_TRIALS} trials per run, evals ${EVAL_TRIALS} trials at ${EVAL_NOISES_MM} mm (eval seed ${EVAL_SEED})"
  echo "demos:   ${DEMOS} $([[ -f ${DEMOS} ]] && echo '(ready)' || echo '(missing: run prepare)')"
  echo "library: ${LIBRARY} $([[ -f ${LIBRARY} ]] && echo '(ready)' || echo '(missing: run prepare)')"
  local name
  for name in $(run_names); do
    printf '  %-30s config %s\n' "${name}" "${CONFIGS}/${name}.yaml"
    printf '  %-30s runs   %s/<UTC launch>/   evals %s/{last,best_step<N>}/obs_{%s}mm/\n' "" "${RUNS_ROOT}/${name}" "${EVAL_ROOT}/${name}" "${EVAL_NOISES_MM// /,}"
  done
}

cmd_status() {
  local name noise
  printf '%-30s %-28s %s\n' run "trained launch (run/launch)" evals
  for name in $(run_names); do
    local launch="" state="-" evals=""
    launch=$(readlink -f "${RUNS_ROOT}/${name}/current" 2>/dev/null || true)
    if [[ -n ${launch} ]]; then
      state="$(basename "$(dirname "${launch}")")/$(basename "${launch}")"
      if [[ -f ${RUNS_ROOT}/${name}/ADOPTED ]]; then state+=" adopted"
      elif [[ -f ${launch}/${DONE} ]]; then state+=" done"
      else state+=" (incomplete)"; fi
    fi
    local json best final tag n
    json=$(ckpt_json "${name}")
    if [[ -f ${json} ]]; then
      read -r best final < <(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(d['best_step'], d['final_step'])" "${json}")
      for tag in $(eval_tags "${best}" "${final}"); do
        n=0; for noise in ${EVAL_NOISES_MM}; do [[ -f ${EVAL_ROOT}/${name}/${tag}/obs_${noise}mm/${DONE} ]] && n=$((n + 1)); done
        evals+="${tag} ${n}/$(wc -w <<<"${EVAL_NOISES_MM}")  "
      done
    else
      evals="(checkpoints not selected yet)"
    fi
    printf '%-30s %-28s %s\n' "${name}" "${state}" "${evals}"
  done
}

# latency_campaign.sh sources this file for its helpers and runs its own commands.
[[ ${SPARR_CAMPAIGN_LIB:-0} == 1 ]] && return 0

case ${1:-} in
  prepare) shift; cmd_prepare "$@" ;;
  adopt)   shift; cmd_adopt "$@" ;;
  all)     shift; cmd_all "$@" ;;
  train)   shift; cmd_train "$@" ;;
  eval)    shift; cmd_eval "$@" ;;
  plan)    cmd_plan ;;
  pause)   cmd_pause ;;
  resume)  cmd_resume ;;
  status)  cmd_status ;;
  ""|-h|--help|help) sed -n '2,/^set -euo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//' ;;
  *) fail "unknown command: $1 (prepare | adopt | plan | all | train | eval | pause | resume | status)" ;;
esac
