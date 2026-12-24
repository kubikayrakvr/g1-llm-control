#!/usr/bin/env bash
# One headless parallel worker: sim_server (benchmark scene) + SONIC (zmq_manager), isolated
# from other workers, then run a RobotAPI script against it and tear down.
#   bash worker.sh K OUT_DIR script.py [script args...]
# Worker K: Unitree DDS domain 10+K, ports offset OFF=10K+10 (SONIC in 5556+OFF, SONIC out
# 5557+OFF, state 5560+OFF, requests 5561+OFF). The script gets WORKER_ID=K (RobotAPI picks
# its ports from it) and RUN_OUT=OUT_DIR. Needs the SONIC_DDS_DOMAIN patch (docs/SETUP.md).
set -u
K=$1; OUT=$(realpath -m "$2"); shift 2; SCRIPT=$(realpath "$1"); shift
mkdir -p "$OUT"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
R=${GROOT_DIR:-$ROOT/src/GR00T-WholeBodyControl}
A=$ROOT/src/llm_control/robot_api
OFF=$((10 * K + 10)); DOMAIN=$((10 + K))
log() { echo "[worker$K $(date +%T)] $*"; }
for p in $((5556 + OFF)) $((5557 + OFF)) $((5560 + OFF)) $((5561 + OFF)); do
  if ss -ltn "( sport = :$p )" | grep -q LISTEN; then log "port $p busy; is worker $K already running?"; exit 1; fi
done
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

teardown() {
  log "teardown (status $STATUS)"
  if [[ -n ${SONIC_WRAPPER:-} ]] && kill -0 "$SONIC_WRAPPER" 2>/dev/null; then
    timeout 2 bash -c 'printf O > "$1"' _ "$OUT/keys" 2>/dev/null
    sleep 3
  fi
  local controller
  controller=$(pgrep -f "^./target/release/g1_deploy_onnx_ref.*--zmq-port $((5556 + OFF)) ")
  if [[ -n "$controller" ]]; then
    kill -INT $controller 2>/dev/null
  fi
  if [[ -n ${SIM:-} ]]; then
    kill -INT "$SIM" 2>/dev/null
    sleep 2
    kill -KILL "$SIM" 2>/dev/null
    wait "$SIM" 2>/dev/null
  fi
  if [[ -n ${HOLD:-} ]]; then
    kill "$HOLD" 2>/dev/null
  fi
  rm -f "$OUT/keys"
  log "done"
}
STATUS=1
trap teardown EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

cd "$R"
python3 "$ROOT/src/llm_control/tasks/scene.py" "$OUT/scene.xml" > /dev/null
STATE_LOG=()
if [[ ${SONIC_WORKER_STATE_LOG:-1} == 1 ]]; then
  STATE_LOG=(--log "$OUT/state.jsonl")
fi
env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 .venv_sim/bin/python "$A/sim_server.py" --scene "$OUT/scene.xml" \
    --domain $DOMAIN --state-port $((5560 + OFF)) --req-port $((5561 + OFF)) "${STATE_LOG[@]}" \
    --no-enable-onscreen > "$OUT/sim.log" 2>&1 &
SIM=$!
# Clear any previous Init Done before the asynchronous controller opens its log.
: > "$OUT/sonic.log"
rm -f "$OUT/keys"; mkfifo "$OUT/keys"; (exec sleep infinity > "$OUT/keys") & HOLD=$!
( cd "$R/gear_sonic_deploy" && set +u && source scripts/setup_env.sh > /dev/null 2>&1 && \
  SONIC_DDS_DOMAIN=$DOMAIN exec script -eqfc "./target/release/g1_deploy_onnx_ref lo policy/release/model_decoder.onnx reference/example/ \
    --obs-config policy/release/observation_config.yaml --encoder-file policy/release/model_encoder.onnx \
    --planner-file planner/target_vel/V2/planner_sonic.onnx --input-type zmq_manager --output-type zmq \
    --zmq-host localhost --zmq-port $((5556 + OFF)) --zmq-out-port $((5557 + OFF)) --disable-crc-check" \
    "$OUT/sonic.log" < "$OUT/keys" > /dev/null 2>&1 ) &
SONIC_WRAPPER=$!

for _ in $(seq 240); do
  kill -0 "$SONIC_WRAPPER" "$SIM" 2>/dev/null || break
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/sonic.log" 2>/dev/null | grep -q "Init Done" && STATUS=0 && break
  sleep 1
done
if [ $STATUS = 0 ]; then
  log "SONIC ready (domain $DOMAIN, ports +$OFF); running $(basename "$SCRIPT")"
  ( cd "$R" && WORKER_ID=$K SONIC_WRAPPER_PID=$SONIC_WRAPPER RUN_OUT="$OUT" PYTHONPATH="$ROOT/src/llm_control" env -u LD_LIBRARY_PATH \
      PYTHONUNBUFFERED=1 .venv_sim/bin/python "$SCRIPT" "$@" ) 2>&1 | tee "$OUT/script.log"
  STATUS=${PIPESTATUS[0]}
else
  log "SONIC did not reach Init Done"
fi

exit $STATUS
