# Running the simulator by hand

The studies start the simulator and controller themselves (`src/llm_control/robot_api/worker.sh`). This page is for looking at the robot interactively. Install everything first: [SETUP.md](SETUP.md).

```
 LLM policy -> RobotAPI -- ZMQ --> SONIC controller <-- Unitree DDS --> MuJoCo simulator
```

## Start

Set `GROOT_DIR` to the absolute path of GR00T-WholeBodyControl.

1. **Terminal 1, simulator.** The robot appears hanging from an elastic band.
   ```bash
   cd "$GROOT_DIR"
   source .venv_sim/bin/activate
   unset LD_LIBRARY_PATH            # keep ROS libraries out of this environment
   python gear_sonic/scripts/run_sim_loop.py
   ```
2. **Terminal 2, controller.** Confirm the prompt and wait for `Init Done`.
   ```bash
   cd "$GROOT_DIR/gear_sonic_deploy"
   bash deploy.sh sim
   ```
3. Press `]` in terminal 2 to start control.
4. Press `9` in the MuJoCo window to release the band. The robot stands with its pelvis at about 0.78 m.

To stop, press `O` in terminal 2 (emergency stop), then Ctrl+C in terminal 1.

## Walk with the keyboard

Press `Enter` in terminal 2 for planner mode, then `1` for slow walk.

| Key | Action |
|---|---|
| `W` / `S` | Forward / backward |
| `A` / `D` | Curve left / right |
| `,` / `.` | Strafe left / right |
| `Q` / `E` | Turn in place |
| `R` | Halt |
| `Enter` | Leave planner mode |

## Run a script against the simulator

`run_with_sim.sh` starts a simulator and a controller without a window, runs a script that uses `RobotAPI`, and shuts both down:

```bash
SCENE=benchmark bash src/llm_control/robot_api/run_with_sim.sh OUT_DIR \
    src/llm_control/calibration/e3_events.py --reps 1
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| The robot never shows up in the controller | Enable multicast on loopback, once per boot: `sudo ip link set lo multicast on` |
| `No module named 'gear_sonic'` | The `.pth` file is missing, see [SETUP.md](SETUP.md) |
| The controller crashes at start-up with DDS errors | Mixed CycloneDDS libraries. After `source scripts/setup_env.sh`, `ldd target/release/g1_deploy_onnx_ref \| grep libdds` must point to `thirdparty/unitree_sdk2/` |
| Header errors when building | The patch is not applied, see [SETUP.md](SETUP.md) |
