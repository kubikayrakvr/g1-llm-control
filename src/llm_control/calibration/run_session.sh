#!/usr/bin/env bash
# One headless E1 session: sim + SONIC + protocol over one channel, then teardown.
#   bash run_session.sh ros2|zmq OUT_DIR
# Refuses to run if a sim or SONIC is already up.
set -u
CH=$1; OUT=$(realpath -m "$2"); mkdir -p "$OUT"
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)
R=${GROOT_DIR:-$ROOT/src/GR00T-WholeBodyControl}
E=$ROOT/src/llm_control/calibration
log() { echo "[session $(date +%T)] $*"; }
strip() { sed 's/\x1b\[[0-9;]*m//g' "$OUT/sonic.log" 2>/dev/null; }
wait_for() {  # pattern timeout_s
  for _ in $(seq "$2"); do strip | grep -q "$1" && return 0; sleep 1; done
  log "timeout waiting for '$1'"; return 1
}

if pgrep -af "run_sim_loop|g1_deploy_onnx_ref|sim_logger.py" | grep -v pgrep | grep -q .; then
  log "a sim or SONIC is already running; aborting"; exit 1
fi

rm -f "$OUT/band" "$OUT/keys"
cd "$R"
env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 .venv_sim/bin/python "$E/sim_logger.py" "$OUT/band" "$OUT/sim.csv" > "$OUT/sim.log" 2>&1 &
SIM=$!
sleep 4

mkfifo "$OUT/keys"; (sleep infinity > "$OUT/keys") & HOLD=$!
ARGS="sim"; [ "$CH" = zmq ] && ARGS="--input-type zmq_manager sim"
cd "$R/gear_sonic_deploy"
(script -qfc "bash deploy.sh $ARGS" "$OUT/sonic.log" < "$OUT/keys" > /dev/null 2>&1 &)
sleep 3
printf '\n' > "$OUT/keys"
STATUS=0
if wait_for "Init Done" 240; then
  if [ "$CH" = ros2 ]; then
    printf ']' > "$OUT/keys"; sleep 2
    touch "$OUT/band"; sleep 9
    # Publish wrist targets before `$`: without them SONIC's defaults make the robot fall.
    ( set +u; source /opt/ros/jazzy/setup.bash
      export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=224 PYTHONUNBUFFERED=1
      python3 "$E/run_protocol.py" ros2 --out "$OUT" --preroll 10 ) > "$OUT/cmd.log" 2>&1 &
    CMD=$!
    for _ in $(seq 30); do grep -q "publishing" "$OUT/cmd.log" 2>/dev/null && break; sleep 1; done
    sleep 1
    printf '$' > "$OUT/keys"
    wait_for "Switched to: ROS2" 10 || STATUS=1
    wait $CMD || STATUS=1
  else
    ( cd "$R"; env -u LD_LIBRARY_PATH PYTHONUNBUFFERED=1 .venv_sim/bin/python "$E/run_protocol.py" zmq \
        --out "$OUT" --band-flag "$OUT/band" --preroll 11 ) > "$OUT/cmd.log" 2>&1 || STATUS=1
  fi
else
  STATUS=1
fi

log "teardown (status $STATUS)"
printf 'O' > "$OUT/keys" 2>/dev/null; sleep 3
pkill -INT -f target/release/g1_deploy_onnx_ref; sleep 2
kill -TERM $SIM 2>/dev/null; sleep 2; kill -9 $SIM 2>/dev/null
kill $HOLD 2>/dev/null; rm -f "$OUT/keys"
log "done: $OUT"
exit $STATUS
