#!/usr/bin/env bash
# Headless sim_server + SONIC (zmq_manager), run a RobotAPI script, tear down.
#   bash run_with_sim.sh OUT_DIR script.py [script args...]
# SCENE=benchmark loads the task scene (tasks/scene.py) instead of the empty floor.
# The script runs with .venv_sim python from the GR00T repo root and gets OUT_DIR in
# $RUN_OUT. Refuses to start if a sim or SONIC is already running.
set -u
OUT=$(realpath -m "$1"); shift; SCRIPT=$(realpath "$1"); shift
mkdir -p "$OUT"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
R=${GROOT_DIR:-$ROOT/src/GR00T-WholeBodyControl}
A=$ROOT/src/llm_control/robot_api
log() { echo "[run_with_sim $(date +%T)] $*"; }

if pgrep -af "run_sim_loop|g1_deploy_onnx_ref|sim_logger.py|sim_server.py" | grep -v pgrep | grep -q .; then
  log "a sim or SONIC is already running; aborting"; exit 1
fi

cd "$R"
SCENE_ARGS=""
if [ "${SCENE:-}" = benchmark ]; then        # robot + wall + button station + box (tasks/scene.py)
  python3 "$ROOT/src/llm_control/tasks/scene.py" "$OUT/scene.xml" > /dev/null && SCENE_ARGS="--scene $OUT/scene.xml"
fi
env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 .venv_sim/bin/python "$A/sim_server.py" --log "$OUT/state.jsonl" $SCENE_ARGS > "$OUT/sim.log" 2>&1 &
SIM=$!
rm -f "$OUT/keys"; mkfifo "$OUT/keys"; (sleep infinity > "$OUT/keys") & HOLD=$!
(cd "$R/gear_sonic_deploy" && script -qfc "bash deploy.sh --input-type zmq_manager sim" "$OUT/sonic.log" < "$OUT/keys" > /dev/null 2>&1 &)
sleep 3; printf '\n' > "$OUT/keys"

STATUS=1
for _ in $(seq 240); do
  sed 's/\x1b\[[0-9;]*m//g' "$OUT/sonic.log" 2>/dev/null | grep -q "Init Done" && STATUS=0 && break
  sleep 1
done
if [ $STATUS = 0 ]; then
  log "SONIC ready; running $(basename "$SCRIPT")"
  RUN_OUT="$OUT" PYTHONPATH="$ROOT/src/llm_control" env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 \
    .venv_sim/bin/python "$SCRIPT" "$@" 2>&1 | tee "$OUT/script.log"
  STATUS=${PIPESTATUS[0]}
else
  log "SONIC did not reach Init Done"
fi

log "teardown (status $STATUS)"
printf 'O' > "$OUT/keys" 2>/dev/null; sleep 3
pkill -INT -f target/release/g1_deploy_onnx_ref; sleep 2
kill -INT $SIM 2>/dev/null; sleep 2; kill -9 $SIM 2>/dev/null
kill $HOLD 2>/dev/null; rm -f "$OUT/keys"
log "done: $OUT"
exit $STATUS
