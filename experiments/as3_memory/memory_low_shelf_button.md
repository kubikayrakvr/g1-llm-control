## Experience memory: lessons about this robot from earlier tasks
Each lesson comes from policy revisions that measurably helped on a different task with the same robot. They are about the robot, not about your task: use those that apply.

### What made tasks succeed

**[LO01] Stopping.** When walking toward a stopping point, staging pose, or tight working standoff (~0.25-0.45 m) near something to touch, move, or avoid, where the base coasts 0.13-0.58 m over 1.0-1.6 s (up to ~2.5 s) after a zero-velocity command and stride momentum can carry feet, legs, or arms into obstacles: Slow to near the minimum walking speed (~0.40-0.42 m/s) well ahead (~0.8-1.0 m) of stopping zones and obstacles, and run a continuous one-sided predictive-braking and clearance check (not a narrow two-sided band) in both coarse and fine approaches using a velocity-projected future position: either a ~0.26-0.78 s linear lookahead (pos + k * vel, longer ~0.55-0.78 s at higher speeds or tighter margins, optionally adapted online from measured coast/speed) or a nonlinear stopping-distance model (~0.72*(v - 0.05) + 0.22*v^2). Issue `[0, 0]` as soon as the projected position reaches the target standoff or safe obstacle margin, hold `[0, 0]` until measured speed settles below ~0.05-0.12 m/s, finish large heading turns (> ~0.35 rad) in place before closing, and actively command outward reverse velocity (~0.42 m/s) or back out to a safe staging distance (~0.68-0.72 m) if projected or actual clearance violates the critical margin.
```python
def stop_dist(v):
    return 0.0 if v <= 0.05 else 0.72 * (v - 0.05) + 0.22 * v * v

d_pred_target = d_target - stop_dist(v_toward) + stop_dist(v_away)
d_pred_surf = d_surface - stop_dist(v_toward)

if d_surface < d_safe - 0.04 or (v_toward > 0.18 and d_pred_surf < d_safe - 0.04):
    base_vel = [0.42 * nx, 0.42 * ny]
elif v_toward > 0.10 and (d_pred_target <= d_goal or d_pred_surf <= d_safe):
    base_vel = [0.0, 0.0]
```
*Not tested: Coasting duration varies substantially across runs so fixed linear lookaheads can still require retry steps or miss sudden speed spikes (>0.7-0.8 m/s); does not prevent foot-swing contacts during slow close-range stepping, stationary hand contacts during reaching, or narrow-passage lateral collisions. Seen with: Approaching the button panel after navigating around the wall. Seen in 6 start policies across 4 tasks.*

**[LO02] Clearance.** When walking, turning, braking, reversing, or maneuvering within ~0.6-0.9 m of something to avoid or through a narrow passage (close to the robot's ~0.40-0.50 m body width), where leaving both hand targets as None lets passive arms swing 0.30-0.45 m from the pelvis: Actively command both hands to compact pelvis-frame tuck targets close to the torso (around [0.15, +-0.21..0.22, -0.08..-0.15] m) during locomotion, turns, fine approach, and posture transitions near obstacles or passages (leaving both None only in open space >= ~0.80 m from obstacles). Wait until measured hand x retracts below ~0.20 m before entering a tight passage, keep the inactive hand tucked while reaching with the active hand, and slew the active hand smoothly back to the tucked pose before moving or changing posture.
```python
TUCK_L = [0.15, 0.22, -0.12]
TUCK_R = [0.15, -0.22, -0.12]
if min_obstacle_dist < 0.85 or in_passage_phase:
    left_hand, right_hand = list(TUCK_L), list(TUCK_R)
# Wait for hands to retract before entering a tight passage:
hands_tucked = max(lh_pelvis[0], rh_pelvis[0]) < 0.20 or t_in_phase > 0.9
```
*Not tested: Does not prevent foot, leg, upper-arm, or torso collisions when the pelvis drifts off centre in a tight passage or steps too close to a surface, nor stationary/post-outcome hand contacts when snapping back without slewing; not tested while carrying/pushing with hands, at walking speeds >0.68 m/s, or in passages narrower than ~0.50 m. Seen with: Maneuvering near and pressing a button on a forbidden panel. Seen in 4 start policies across 3 tasks.*

**[LO03] Reach.** When positioning the base to reach forward with one hand and push or press something to touch that requires inward travel and contact force (e.g., ~10 mm / ~2 N), where pelvis-frame forward hand commands clamp at x <= 0.40 m, forward tracking lags by 1-4 cm, and raising an arm can recoil the standing pelvis backward by 1-5 cm: Position the pelvis closer than the 0.40 m clamp—around 0.27-0.35 m from the contact surface when standing (accounting for protrusion from any backing surface to avoid while preserving >= ~0.255 m obstacle clearance; roughly 0.34 m squatting and 0.36 m kneeling) rather than >= 0.36-0.41 m—so ~0.05-0.15 m of forward command headroom remains. Align the target with one shoulder (offsetting ~0.13-0.16 m laterally so |y| sits around 0.06-0.26 m) or select whichever hand matches the target's pelvis-frame y sign after stopping rather than shuffling laterally. Ramp the forward hand target ~0.085-0.12 m past the contact face, and if a reach saturates near x = 0.40 m without succeeding (or pelvis-frame x > 0.365 m after a posture change), tighten the target and maximum acceptable standoff strictly below the failed attempt's measured distance (with a mandatory-move flag) so the base actually steps closer before retrying.
```python
# After base stops in [min_d, max_d] (e.g. [0.27, 0.365] m standing):
target_p = world_to_pelvis(target_world, r_pos, r_yaw)
side = "left" if target_p[1] >= 0.0 else "right"
last_attempt_d = d_curr
# During press: advance offset past surface once laterally aligned
if err_tangent < 0.05 or press_offset > 0.04:
    press_offset = max(-0.09, press_offset - 0.018)
# On saturated retry failure (x_cmd >= 0.399 without success):
btn_d_target = max(min_d + 0.01, btn_d_target - 0.035)
max_d = min(max_d, max(min_d + 0.02, last_attempt_d - 0.03))
```
*Not tested: Standing within ~0.27-0.35 m of a supporting surface to avoid increases close-range foot/leg/coasting collision risk; holding deep push-through hand targets after contact caused post-success hand contacts with backing surfaces; flush targets with zero protrusion, high-force pushes, and squatting/kneeling standoff distances were not directly verified in traces. Seen with: Standing in front of a panel to press a button requiring 10 mm travel (~2 N). Seen in 4 start policies across 3 tasks.*

**[LO04] Reach.** When reaching with one hand to touch or push a target mounted on or near a surface to avoid, where keeping safe pelvis clearance (~0.32-0.44 m) while facing straight-on places the contact or push-through point near or beyond the pelvis-frame forward hand clamp (x = 0.40 m) or across the torso midline: Search over both hands and stationary torso yaw offsets (~0.18-0.56 rad, up to ~0.82 rad, away from the active arm: +yaw for the right hand, -yaw for the left hand), optionally with a small lateral base offset (~0.05-0.08 m) away from the active side, so the active shoulder rotates forward and the target (plus ~0.025-0.065 m of push-through depth) sits strictly inside the hand workspace (e.g., x <= 0.365-0.388 m after accounting for posture pelvis shift, |y| ~ 0.05-0.31 m) while keeping torso, both shoulders (~0.21 m lateral), and the idle hand clear of forbidden surfaces. Rotate in place while standing before changing posture or extending, plan the push trajectory along the world surface normal into the pelvis frame (retracting near the torso before releasing), and if forward x still saturates (>= 0.394 m) during a standing reach, increment the in-place yaw twist (by ~0.04-0.12 rad, clearance permitting) before stepping closer.
```python
best = None
for delta in np.arange(-0.48, 0.49, 0.02):
    yaw_c = wrap(yaw_face + delta)
    if not clearance_ok(r_xy, yaw_c, obstacle):  # torso, shoulders, idle hand
        continue
    px, py = world_to_pelvis_xy(target_w - 0.04 * fwd(yaw_c), r_xy, yaw_c)
    for side in ('left', 'right'):
        if in_hand_box(px, py, side):
            best = pick_lower_cost(best, (side, yaw_c, delta, px, py))
# During reach, if x command saturates near 0.40 without completing touch:
if cmd_x >= 0.398 and not yaw_nudged:
    cand = wrap(press_yaw + (-0.12 if side == 'left' else 0.12))
    if shoulder_clear(r_xy, cand, side, obstacle):
        press_yaw = cand
    yaw_nudged = True
```
*Not tested: Low targets requiring squat or kneel postures (traces were at standing height), two-handed or high-force (>4 N) tasks, tight corridors blocking angled stances on both sides, and occasional remaining timeouts, post-contact idle hand brushes, leading-leg contacts, or brief wrist-torso self-contacts at larger yaw angles. Seen with: Pressing a button mounted on a panel that must not be touched. Seen in 4 start policies across 2 tasks.*

**[LO05] Stopping.** When making small base-position adjustments (< ~0.25-0.35 m) from standstill in front of something to touch near a forbidden surface, where the 0.40 m/s minimum walking speed causes 0.13-0.58 m of coasting while brief fixed open-loop pulses (0.1-0.4 s) fail to initiate a gait step and deadlock the base: Do not rely on fixed 0.1-0.4 s open-loop velocity pulses interleaved with stops. Instead, hold a 0.40 m/s command continuously until measured progress confirms a step has started—pelvis velocity along the step exceeding ~0.09-0.20 m/s or displacement exceeding ~0.025-0.11 m (or, if using a step cap, track zero-progress pulses < ~0.02 m and increment the next pulse budget)—and stop immediately on a one-sided coast-predicted check (~0.42-0.50 s velocity lookahead) reaching the target or clearance boundary. Wait for coasting to settle (speed < ~0.04-0.07 m/s for ~0.35-0.70 s) before commanding the next step, and preserve tightened standoff targets on retries.
```python
p_stop = (pos[0] + 0.48 * vel[0], pos[1] + 0.48 * vel[1])
rem = (target_xy[0] - p_stop[0]) * ux + (target_xy[1] - p_stop[1]) * uy
if not stepping:
    if speed < 0.07 and (t - last_stop_t) >= 0.35:
        stepping, step_start_t, step_start_xy = True, t, pos
        cmd_vel = (0.40 * ux, 0.40 * uy)
else:
    moved = math.hypot(pos[0] - step_start_xy[0], pos[1] - step_start_xy[1])
    if (rem <= 0.02
        or (toward_surface and dist_at(p_stop) < min_clear + 0.01)
        or (err_dist < 0.24 and moved >= min(0.11, 0.55 * err_dist) and speed > 0.16)
        or (err_dist < 0.14 and (t - step_start_t) >= 0.45 and speed > 0.10)):
        cmd_vel, stepping, last_stop_t = (0.0, 0.0), False, t
    else:
        cmd_vel = (0.40 * ux, 0.40 * uy)
```
*Not tested: High-speed stops (>0.6-0.8 m/s), sloped/uneven ground, carrying or moving a load, or eliminating all slow-maneuvering collisions and marginal-force contact timeouts. Seen with: Closing in on and fine-adjusting pelvis distance and lateral alignment in front of a button panel. Seen in 3 start policies across 2 tasks.*

**[LO06] Reach.** When lifting an arm and reaching forward to touch or press a small target whose accuracy requirement is tighter than the robot's 1-8 cm hand tracking error, where un-gated integral feedback during arm-raise transients or contact winds up the target several centimetres off: Select the hand matching the target's lateral side (or offset the base ~+-0.12 m to align with the active shoulder), keep forward x retracted (~0.10-0.14 m short of the target) while aligning laterally and vertically with closed-loop P+I feedback on world-frame error projected into the pelvis tangent plane (optionally initialized with a small downward z-bias around -0.03 m), and gate integral error updates until after initial arm lift (~0.45 s) and small error (< 0.06-0.16 m) with clamped integral bounds (+-0.035 to +-0.14 m, freezing integration during the forward push if needed to prevent windup). Once tangent error is small (< 0.02-0.055 m), ramp the forward target past the contact face (up to ~0.10 m) and hold >= 0.3 s, retracting promptly upon actuation; if a push fails, retract and scan small (~2-3 cm) lateral/vertical offsets or persist a hand-switch override across retract and re-entry.
```python
hand = 'left' if target_y_pelvis >= 0.0 else 'right'
# Update tangent-plane integral error only after initial arm lift
if (mode == 'PRESS' or mode_t >= 0.45) and err_tan < 0.16:
    int_err[1] = clamp(int_err[1] + 0.22 * err_p[1], -0.08, 0.08)
    int_err[2] = clamp(int_err[2] + 0.22 * err_p[2], -0.08, 0.08)
if mode == 'PRESS' and (err_tan < 0.042 or mode_t > 1.2):
    press_offset = max(-0.085, press_offset - 0.020)
```
*Not tested: Targets requiring squat/kneel postures; repeated multi-offset scan cycles can threaten episode time limits; deep over-travel held after actuation caused post-press hand contacts with surrounding surfaces; aggressive pre-alignment gains caused brief wrist-torso self-contacts; grazing contacts still occasionally fell short of full actuation depth. Seen with: Closed-loop hand servoing in REACH_PRESS to align and press a button on a panel. Seen in 3 start policies across 2 tasks.*

**[LO07] Stopping.** When fine-positioning or closing a short normal distance (< ~0.60 m, or smaller than one ~0.24-0.28 m stride) toward a surface to avoid in order to reach something to touch, where walking straight inward at the 0.40 m/s minimum walking speed coasts into the obstacle: Close normal distance obliquely at the 0.40 m/s minimum walking speed: cap the inward normal velocity component to a small value (~0.10-0.22 m/s, scaled down with remaining clearance margin) or direct a single standstill stride diagonally (forward fraction ~need_fwd / 0.24..0.28, clamped around [0.18, 0.72]) and put the remaining speed parallel to the surface. Pair this with a ~0.52-0.85 s velocity lookahead along the inward normal to command `[0, 0]` early (and for standstill steps, hold 0.40 m/s until speed >= ~0.14-0.16 m/s or displacement >= ~0.06 m confirms motion), then wait until fully settled (speed < ~0.05-0.07 m/s) before deciding the next action.
```python
# Continuous approach predictive braking toward an obstacle normal n_out
v_in = max(0.0, float(np.dot(rob_vel, -n_out)))
if d_along - 0.55 * v_in <= d_target + 0.03 and v_in > 0.12:
    return [0.0, 0.0]
# Single-stride diagonal step from standstill for small forward advance
if stepping:
    if moved >= 0.06 and rob_spd >= 0.14:
        return [0.0, 0.0]  # stop and settle
    return step_dir * 0.40
fwd_frac = max(0.18, min(0.72, need_fwd / 0.28))
lat_frac = math.sqrt(max(0.0, 1.0 - fwd_frac * fwd_frac))
step_dir = -fwd_frac * n_out + s_lat * lat_frac * tangent
```
*Not tested: Tight lateral spaces where another obstacle blocks diagonal/parallel travel on both sides, walking speeds >0.6 m/s near surfaces, cluttered approaches with a movable object beside the target window, and stationary hand contacts during reaching. Seen with: Approaching and fine-positioning in front of a panel-mounted button after pushing a box to a goal. Seen in 3 start policies across 2 tasks.*

**[LO08] Stopping.** When closing from a staging standoff (~0.50-0.85 m) into a tight working distance (~0.25-0.40 m) directly in front of something to touch mounted on or near something to avoid, where continuous walking at >= 0.40 m/s risks coasting into the obstacle: Pause outside the wider staging margin to align heading and correct large lateral offsets first, brake early during inward approach with a ~0.40-0.55 s velocity lookahead, and within close range (~0.22-0.44 m of the target standoff) move only in strictly time-bounded short velocity pulses at 0.40 m/s (1-4 control steps, ~0.10-0.40 s, cut off immediately if inward speed exceeds ~0.14 m/s or coast-predicted position reaches the target/clearance margin) followed by full settle waits (~0.85-0.90 s) between pulses.
```python
# Far from target standoff: stop early using coasting prediction and wait to settle
d_stop = d_curr - 0.55 * max(0.0, v_in)
if d_curr > d_target + 0.22:
    if v_in > 0.12 and (d_stop <= d_target + 0.06 or d_curr <= d_target + 0.24):
        vx, vy, wait_t, pulse_t = 0.0, 0.0, 0.90, 0.0
    else:
        vx, vy, pulse_t = -0.40 * nx, -0.40 * ny, pulse_t + dt
else:
    # Close range: strictly time-bounded short pulse, then full settle wait
    max_pulse = 0.25 if (d_curr - d_target) < 0.10 else 0.35
    if v_in > 0.14 or d_stop <= d_target + 0.02 or pulse_t >= max_pulse:
        vx, vy, wait_t, pulse_t = 0.0, 0.0, 0.85, 0.0
    else:
        vx, vy, pulse_t = -0.40 * nx, -0.40 * ny, pulse_t + dt
```
*Not tested: Moving obstacles, tight spaces lacking a ~0.65-0.85 m staging standoff, medium-speed transit collisions, stationary hand brushes during reaching, and occasional timeouts where the base never closes into reach. Seen with: Approaching the button panel after placing the box on the goal. Seen in 2 start policies across 2 tasks.*

**[LO09] Contact force.** When walking into a tall, freestanding, tippable movable object across the floor whose top sits near standing hanging-hand or pelvis height (~0.55-0.70 m vs ~0.78 m pelvis height) and whose sliding force (~12 N) is much smaller than a fast-walking impact: Before contact and throughout pushing and settling, lift both hands above the object's top (e.g., pelvis-frame [0.15, +-0.26, 0.18], ~0.85-0.90 m world height) so hanging arms do not strike high on it. Keep commanded push speeds near the minimum steady walking speed (0.40-0.46 m/s rather than >= 0.50 m/s), require tighter heading alignment before entering and during a push (~0.22 rad entry, ~0.42 rad abort), soften lateral steering gains close to the object, and pause base motion if the object's centre height rises (indicating rocking/tilting) so it settles flat before pushing again.
```python
if abs(heading_err) >= 0.22:
    base_vel = [0.0, 0.0]  # finish turning before pushing
elif obj_tilting:
    base_vel = [0.0, 0.0]  # let rocking settle
else:
    lat_corr = clamp(-2.0 * lat, -0.35, 0.35) if gap < 0.30 else clamp(-3.0 * lat, -0.55, 0.55)
    spd = 0.46 if dist_to_target > 0.90 else (0.42 if dist_to_target > 0.45 else 0.40)
    base_vel = make_vel(ux + lat_corr * nx, uy + lat_corr * ny, spd)
```
*Not tested: Objects taller than raised standing hand height (~0.90 m) or much lighter/higher-aspect-ratio items that can still tip at 0.40 m/s (rare tipping still occurred); the standalone recovery effect of the height-based tilt pause was not triggered in the shown trace. Seen with: Pushing the 0.40 x 0.40 x 0.70 m, 3 kg box to the green goal marker on the floor. Seen in 2 start policies across 2 tasks.*

**[LO10] Clearance.** When walking around or staging past something to avoid with a ~0.50 m wide base whose gait arm swing and stopping coast (~0.5 m) sweep beyond the pelvis center: Plan routes with ~0.60-0.72 m clearance around things to avoid (keeping fallback margins >= ~0.55-0.60 m and using outer corner waypoints), cap walking speed to ~0.40-0.56 m/s when near corners or within ~0.45 m of the safety margin, evaluate braking and obstacle repulsion at both current and coast-predicted base positions (pos + ~0.35-0.45 * vel), and slide tangentially at 0.40 m/s along the boundary if repulsion cancels the desired velocity rather than stalling at zero.
```python
p_pred = (pos[0] + 0.45 * vel[0], pos[1] + 0.45 * vel[1])
d, nx, ny = dist_and_normal(pos, avoid_region)
dp, npx, npy = dist_and_normal(p_pred, avoid_region)
if d < margin:
    push = clamp(0.45 * (margin - d) / 0.12, 0.06, 0.50)
    vn = vx * nx + vy * ny
    if vn < push: vx += (push - vn) * nx; vy += (push - vn) * ny
elif dp < margin - 0.02:
    brake = clamp(0.42 * (margin - dp) / 0.15, 0.0, 0.45)
    vnp = vx * npx + vy * npy
    if vnp < brake: vx += (brake - vnp) * npx; vy += (brake - vnp) * npy
if math.hypot(vx, vy) < 0.08:
    tx, ty = -ny, nx
    if tx * orig_ux + ty * orig_uy < 0.0: tx, ty = -tx, -ty
    vx, vy = 0.40 * tx, 0.40 * ty
```
*Not tested: Narrow passages (< ~0.60-1.1 m) where wide clearance margins cannot fit, dynamic obstacles, collisions after entering relaxed close-approach phases, and longer detours risking timeouts in tight time budgets. Seen with: Navigating around a wall placed between the robot and a panel with a button. Seen in 2 start policies across 2 tasks.*

**[LO11] Stopping.** When using walking contact at or near the 0.40 m/s minimum walking speed to push a sliding item to move into a small target region (~0.10 m radius) where lower-body contact is allowed and post-stop base coasting (~0.13-0.58 m), item sliding, or in-place turning can overshoot or bump the item back out: Keep standing pushes/nudges at minimum walking speed (~0.40-0.42 m/s) within ~1 m of the target and command zero base velocity early—around 0.20-0.28 m before the target—using a velocity-lead prediction that accounts for both the item's sliding stopping distance and the robot base's coasting impulse into the item (minus any current robot-to-item gap), plus close-range early-stop triggers on small item velocity (> ~0.10-0.20 m/s) or partial displacement (> ~0.035-0.085 m). Add a global standing guard that immediately enters a settle phase as soon as the item enters the target margin, freeze commanded heading to current yaw inside that margin, and wait until both robot and item nearly stop (e.g., item < 0.03-0.04 m/s, robot < 0.08-0.12 m/s) before holding, nudging again, or backing straight away radially (commanding reverse velocity immediately on abort without a zero-velocity tick first) to re-approach.
```python
item_v = max(0.0, item_vel_along)
robot_v = max(0.0, robot_vel_along)
item_coast = (item_v * item_v) / 7.5
robot_coast = max(0.0, 0.25 * robot_v - max(0.0, gap - 0.18))
pred_rem = target_dist - max(item_coast, robot_coast) - 0.04 * item_v
if target_dist <= 0.24 or pred_rem <= 0.20:
    vel = [0.0, 0.0]
    mode = "SETTLE"
elif abort_needed:
    vel = make_vel(-dir_x, -dir_y, 0.42)  # reverse immediately
    mode = "BACKUP"
```
*Not tested: Tasks prohibiting leg/body contact, much heavier/lighter/lower-friction items or sloped surfaces with different sliding deceleration, cluttered spaces blocking re-alignment orbits, and residual overshoots or 0.12-0.15 m shortfalls requiring fine-adjustment recovery. Seen with: Stopping and holding the sliding box inside the 0.10 m goal radius after a walking push. Seen in 2 start policies across 1 task.*

**[LO12] Sequencing.** When a pushing or touching stage fails or times out without succeeding and transitions back to base repositioning to step closer or switch hands for a retry, where shallow contacts can be missed or small target decrements leave the current base position inside the approach tolerance: Diagnose push failure from actual inward hand penetration past the contact surface (e.g., < 8 mm) rather than only checking if the hand stayed in front. Compute any closer retry standoff strictly relative to the robot's actual measured distance minus a step larger than the positioning tolerance (min(d_target, d_now) - step, respecting minimum obstacle clearance) so repositioning actually moves the base. If already near minimum safe clearance (or after failed attempts), switch to the opposite hand and persist that hand-switch override through intermediate posture stages rather than recomputing the hand from geometry.
```python
actual_depth = -((hw[0] - tgt[0]) * nx + (hw[1] - tgt[1]) * ny)
if actual_depth < 0.008:
    new_d = clamp(d_curr - clamp(0.05 - actual_depth, 0.035, 0.09), d_min_safe, 0.40)
    if d_curr - new_d >= 0.015:
        state['d_target'] = new_d
    else:
        state['hand'] = other_hand(state['hand'])
    state['after_retract'] = 'MOVE'
```
*Not tested: Cases where both hands are obstructed or out of vertical reach requiring posture change or re-navigation; does not prevent approach-phase collisions during repositioning. Seen with: Retrying button presses in front of a panel after shallow contact without triggering the 10 mm press. Seen in 2 start policies across 1 task.*

**[LO13] Speed (robot fact).** When starting from a standstill to make a small base-position adjustment (~0.05-0.30 m) toward something to touch while subject to the controller's ~0.40 m/s minimum walking speed: Expect ~0.3-0.7 s of continuous ~0.40 m/s velocity command before the gait controller initiates stepping and builds pelvis velocity (~1.0 s to reach full walking speed). Do not duty-cycle short (~0.2 s) open-loop velocity pulses interleaved with stop pauses to fake a slower speed, as they produce negligible velocity (<= 0.05-0.08 m/s) and < 0.01-0.03 m of drift, stalling the robot indefinitely. Sustain a continuous >= 0.40 m/s command (at least ~0.5 s, or angled obliquely with a small forward component and larger lateral component when slow closing is needed) until measured position/velocity confirms motion and closed-loop predictive braking stops it.
```python
if step_active:
    d_proj = d_target - 0.58 * max(0.0, v_toward)
    if (d_proj <= d_goal + 0.01 or d_target <= d_max - 0.015
            or d_obs <= d_obs_min + 0.02 or (t - step_t) >= 0.90):
        step_active = False
        settle_until = t + 0.75
        vel = [0.0, 0.0]
    else:
        vel = step_vel
```
*Not tested: Intermediate open-loop pulse durations (0.25-0.45 s), differences between forward and lateral startup latency, pulsing while already mid-stride, sub-5 cm precision without corrective steps, narrow passages blocking oblique walking, or preventing slow body/foot contacts during close-range repositioning. Seen with: Creeping the remaining 3-15 cm toward a button panel after stopping slightly too far back. Seen in 1 start policy across 1 task.*

**[LO14] Speed.** When Closing a short remaining normal distance (~0.10-0.30 m) to a target band in front of something to touch (or adjust position relative to a surface) when the robot cannot walk slower than 0.40 m/s and walking straight in risks overshooting: Use continuous oblique ('crab') walking: command a sustained velocity at the minimum walking speed (~0.42 m/s) with only a small component normal to the surface (0.13-0.25 m/s) and the remaining speed directed laterally parallel to the surface, with hysteresis on the lateral direction so the robot does not oscillate. Stop and settle only when a ~0.3 s velocity lookahead predicts the base will enter the target band.
```python
if abs(lat_err) > 0.14:
    crab_sign = -1.0 if lat_err > 0.0 else 1.0
d_pred = d_normal - 0.32 * v_inward
if v_inward > 0.05 and d_pred <= d_max - 0.01:
    vel = [0.0, 0.0]
    settle_until = t + 0.45
else:
    v_in = clamp(0.13 + 0.45 * (d_normal - d_target), 0.13, 0.25)
    v_lat = math.sqrt(max(0.0, 0.42**2 - v_in**2)) * crab_sign
    vel = [-v_in * nx + v_lat * lx, -v_in * ny + v_lat * ly]
```
*Not tested: Tight lateral corridors where sideways travel is blocked on both sides, or approaches requiring sub-5 cm lateral precision without a subsequent re-approach cycle. Seen with: Closing the final ~0.10-0.30 m in front of the panel to stand within arm reach of the red button without stalling or overshooting. Seen in 1 start policy across 1 task.*

**[LO15] Reach (robot fact).** When standing still and extending one hand forward near pelvis height to reach something to touch, sizing the stopping distance relative to the pelvis-frame hand workspace limits (x <= 0.40 m, |y| <= 0.35 m): Expect two systematic reach offsets: extending one arm forward shifts the standing pelvis backward by about 2-4 cm, and at the straight-ahead workspace clamp (x = 0.40 m, y ~ 0) the measured hand point falls ~3 cm short (reaching only ~0.37 m from the current pelvis, or ~0.33-0.35 m from the pre-reach pelvis), leaving no stroke to push past a target at 0.36-0.38 m; commanding toward the diagonal (x = 0.40 m, |y| ~ 0.26-0.28 m) achieves ~0.44-0.46 m of measured horizontal reach from the pelvis.
*Not tested: Squatting or kneeling postures, two-handed simultaneous reaches, or targets near the upper/lower z limits (-0.15 m or +0.28 m in the pelvis frame). Seen with: Standing reaches toward the panel button (z = 0.86 m vs standing pelvis z = 0.78-0.79 m) in both paired rollouts. Seen in 1 start policy across 1 task.*

**[LO16] Posture.** When deciding whether to change standing, squatting, or kneeling posture after a failed reach toward something to touch, given that the measured hand routinely sits 0.04-0.08 m off from the commanded z target: Trigger posture transitions only from the target's pelvis-frame z coordinate relative to the arm z-workspace limits (e.g. z < -0.11 m to lower posture, z > 0.24 m to raise posture), rather than from measured hand-to-target z error.
```python
if target_pelvis[2] < -0.11 and posture != "kneel":
    posture = "squat" if posture == "stand" else "kneel"
elif target_pelvis[2] > 0.24 and posture != "stand":
    posture = "squat" if posture == "kneel" else "stand"
```
*Not tested: Tasks where the target genuinely lies below -0.11 m or above 0.24 m in the pelvis frame and requires a posture change to reach. Seen with: Reaching for a button at z=0.86 m while standing (pelvis z=0.78-0.79 m), where steady-state hand z tracking overshoot reached 0.90-0.92 m. Seen in 1 start policy across 1 task.*

**[LO17] Repeatability.** When Positioning the base in front of something to touch before raising an arm, when a single closed-loop step and coast lands with several centimetres of distance scatter and ~5-10 deg of heading error: Accept a wider initial base stance window (~0.15 m deep, ~0.24 m lateral, ~0.16 rad heading) so arm reach absorbs base scatter, and only tighten the maximum standoff (e.g., by ~0.04 m) after retracting the arm if a reach command saturates near maximum forward reach short of contact.
```python
in_stance = (d_min <= d_target <= d_max) and (abs(lat_err) <= 0.24) and (abs(yaw_err) <= 0.16)
if pushing and t_push >= 1.5 and hand_cmd_x >= 0.395 and hand_normal_gap > 0.065:
    d_max = max(d_min + 0.03, min(d_max, d_target - 0.04))
    retract_and_reapproach()
```
*Not tested: Recovering from marginal contact where the hand touches the target without achieving enough travel or force (when the unreachable check only fires at >6.5 cm gap), or targets requiring precise hand orientation or two-handed contact. Seen with: Deciding when the robot is close enough in front of a panel to stop walking and reach for the button. Seen in 1 start policy across 1 task.*

**[LO18] Reach (robot fact).** When lowering from standing (pelvis z ≈ 0.78 m) into a deep squat (squat_height around 0.57 m, measured pelvis z ≈ 0.54-0.60 m) to reach or push something low in front of the robot with low, forward/inward hand targets (z ≈ -0.15 m, |y| <= 0.15 m in the pelvis frame), especially when gating forward command increments on measured hand x: Expect the pelvis to shift ~0.11-0.14 m backward during the deep-squat transition and expect a ~0.10-0.13 m forward reach shortfall: even at maximum x = 0.40 m, z = -0.15 m, measured hands reach only ~0.28-0.30 m horizontally ahead of the pelvis. Commanded inward near the midline at small x (0.16-0.18 m), hands stall near horizontal x ~ 0.02-0.06 m (~0.08-0.10 m in the tilted pelvis frame) while staying wide at |y| ≈ 0.26-0.29 m, and moving hands inward while lowering causes wrist-hip or shoulder-torso self-contact. Never cap forward hand x commands to a small margin above measured hand x (which deadlocks extension), keep hands outside the hips while squatting down, cap repeated stalled squat attempts so the policy can recover, and prefer standing body/leg contact when permitted.
*Not tested: Shallower squats (squat_height 0.65-0.72 m), kneeling posture, wider (|y| >= 0.20 m) or higher (z >= -0.05 m) hand targets while squatting, and whether removing the measured-x hand throttle alone makes deep-squat hand pushing succeed. Seen with: BEFORE's squat-and-hand-push cycles attempting to push a 0.70 m tall box from behind at pelvis height 0.54-0.60 m. Seen in 1 start policy across 1 task.*

**[LO19] Speed.** When repositioning the base by a short distance (<0.30 m) from standstill to align with something to move or something to touch, given the 0.40 m/s minimum walking speed and slow step initiation from rest: Do not use fixed-duration (0.1-0.2 s) open-loop velocity pulses alternated with zero velocity: starting a step from rest at 0.40 m/s takes ~0.8-1.5 s of continuous command, so short timed pulses leave the robot deadlocked in place. Instead, hold the minimum walking speed continuously until measured base speed actually rises (e.g., >0.18 m/s) or a short velocity-projected position (pos + 0.16 * vel) enters the ready zone, then command zero velocity to brake. Accept a wide longitudinal staging band (aiming purely laterally when already within that band) and stop walking to turn in place once inside the spatial zone.
```python
if in_spatial_ready:
    cmd_vel = [0.0, 0.0]  # turn in place
else:
    pred_pos = base_pos + 0.16 * base_vel
    if in_inner_ready(pred_pos):
        cmd_vel = [0.0, 0.0]
    elif dist_to_staging < 0.22 and base_speed > 0.18:
        cmd_vel = [0.0, 0.0]  # brake only after motion actually starts
    else:
        spd = 0.40 if dist_to_staging < 0.30 else min(0.68, 0.40 + 0.25 * dist_to_staging)
        cmd_vel = spd * unit_vec(staging_pos - base_pos)
```
*Not tested: Tasks requiring tight positioning in both base axes simultaneously, or tight passages where a single initiated step at 0.40 m/s risks hitting something to avoid. Seen with: Staging behind a box before a close-range standing nudge in Earlier Attempt 1 vs AFTER. Seen in 1 start policy across 1 task.*

**[LO20] Contact force.** When sliding a floor-standing object across the floor into a target zone that requires substantial push force (~12 N or more) and any body contact with the object is permitted: Stay standing with arms held high and wide out of the way (e.g., [0.15-0.18, +-0.28-0.29, 0.22] m in the pelvis frame) and push with the walking base, hips, and legs all the way through final positioning rather than switching to stationary squat hand-pushes near the target. Slow to minimum walking speed (~0.40 m/s) within ~0.42-0.60 m of the target and command a stop a coasting margin (~0.18-0.22 m predicted remaining distance) early so stopping coast finishes delivery, reserving squat hand-pushes only as a last-resort fallback.
```python
posture = 'stand'
l_hand, r_hand = [0.15, 0.29, 0.22], [0.15, -0.29, 0.22]
# Predicted stopping point of sliding object (decel ~ 4 m/s^2)
obj_stop = obj_pos + obj_vel * (np.linalg.norm(obj_vel) / 8.0)
rem_dist = np.linalg.norm(target_pos - obj_stop)
rem_proj = float(np.dot(target_pos - obj_stop, push_dir))
if rem_dist <= 0.22 or rem_proj <= 0.18:
    base_vel = [0.0, 0.0]  # brake and let coast finish delivery
    phase = 'BRAKE'
else:
    v_fwd = 0.40 if dist_to_target < 0.55 else 0.43
    v_lat = float(np.clip(-2.8 * lat_err, -0.42, 0.42))
    base_vel = v_fwd * push_dir + v_lat * left_dir
```
*Not tested: Tasks forbidding non-hand contact, fragile/low/easily tipped objects that cannot tolerate leg/pelvis impacts, much heavier objects, cluttered spaces restricting walking clearance, and reliably closing residual 0.16-0.26 m shortfalls or avoiding occasional repeated-overshoot timeouts. Seen with: Pushing a 3 kg box (0.40 x 0.40 x 0.70 m) across the floor to a goal marker within 0.10 m. Seen in 1 start policy across 1 task.*

**[LO21] Sequencing.** When a state machine alternates between an orbiting/go-around stage and a close-approach alignment stage behind something to move whose close staging target lies closer to the item than the obstacle-avoidance clearance radius (e.g., ~0.5-0.6 m from its centre), especially when transitions output zero velocity and reset stage timers: Do not test obstacle clearance against a close staging point that lies inside the clearance threshold. Evaluate path blocking in both stages against a single shared far outer staging point (about ~0.55 m behind the item's rear face, strictly outside the exit clearance radius)—testing only the forward interior of the segment and ignoring obstacles behind the travel direction—and separate go-around exit and re-entry thresholds (both longitudinal position and clearance/radial distance) by explicit non-overlapping hysteresis bands (~0.07-0.10 m). Stage through the wider standoff until laterally aligned before stepping in, command the new stage's velocity immediately on transition instead of zero, and include a mode timeout fallback.
```python
far_stage = item_xy - (item_ext + 0.55) * push_dir
clear_far = seg_point_dist(robot_xy, far_stage, item_xy)

if mode == "GO_AROUND":
    if along <= -(item_ext + 0.35) and (clear_far >= 0.62 or abs(lat) < 0.35):
        set_mode("ALIGN")
elif mode == "ALIGN":
    need_go_around = (
        (along > -0.10)
        or (along > -(item_ext + 0.08) and abs(lat) > 0.22)
        or (along > -(item_ext + 0.28) and clear_far < 0.54)
    )
    if need_go_around:
        set_mode("GO_AROUND")
```
*Not tested: Cluttered scenes with multiple obstacles or narrow passages where a single outer radial staging point is obstructed; does not prevent separate retry-counter loops or posture-change contacts in subsequent close manipulation stages. Seen with: Orbiting around a 0.40 x 0.40 x 0.70 m box to realign behind it for a close squat push after overshooting the goal. Seen in 1 start policy across 1 task.*

**[LO22] Reach.** When extending a hand forward near full reach (x ~ 0.35-0.40 m in the pelvis frame) to press something to touch, where the measured hand point sits 4-8 cm above the commanded pelvis-frame z while the contacting fingers sit below/beyond it: Do not close an integral feedback loop on (target_pos - measured_hand_point) in y/z during the push, because it drives the commanded z downward and pulls the contacting fingers off the target. Command the target's nominal pelvis-frame (y, z) steadily while ramping x, and only step through small discrete (y, z) offsets if the push stalls without effect.
```python
# Command nominal target (y, z) in pelvis frame; no integral hand-point error
search_offsets = ((0.0, 0.0), (0.0, 0.03), (0.0, -0.03), (0.03, 0.0), (-0.03, 0.0))
off_y, off_z = search_offsets[search_idx]
tgt_hand = clamp_hand(hand, push_x, target_y_pelvis + off_y, target_z_pelvis + off_z)
```
*Not tested: Very small targets where steady-state hand tracking error exceeds target size, or low targets requiring squat/kneel postures. Seen with: Pressing a standing-height button at z=0.86 m: BEFORE's integral feedback saw left_hand_z at 0.90-0.92 m and drove a_left[2] down from 0.07 to -0.04 (dropping button travel to 0.0 mm except when dither bumped z back up); AFTER held a_left[2]=0.07 steady and pressed cleanly despite measured left_hand_z=0.94 m. Seen in 1 start policy across 1 task.*

**[LO23] Clearance.** When walking closely past, pushing, circling around, or departing from an upright waist-high movable object (~0.7 m tall) that can snag, spin, or tip if struck near its top edge by hanging arms, while at least ~0.6 m away from anything that must not be touched: Command both hands high and close to the chest in the pelvis frame (around [0.15, +-0.24, 0.20..0.22] m, placing hands ~0.92-0.98 m above the floor) instead of None while pushing, decelerating, and departing within ~0.62 m of the movable object, gating this off whenever closer than ~0.60-0.65 m to something to avoid. Steer radially away when closer than ~0.44 m on the wrong side before circling, brake before a tight target region proportionally to both robot and object forward velocity, and terminate short nudges on actual motion rather than a short fixed timer.
```python
# During push and deceleration
left_hand, right_hand = [0.15, 0.24, 0.20], [0.15, -0.24, 0.20]
brake_dist = 0.16 + 0.28 * max(0.0, v_rob_along) + 0.20 * max(0.0, v_obj_along)
if rem < brake_dist:
    return [0.0, 0.0]  # settle
# When circling too close on wrong side
if d_obj < 0.44 and not behind_object:
    v_tan = to_stage - min(0.0, dot(to_stage, n_obj)) * n_obj
    v_cmd = unit(v_tan + 0.85 * n_obj) * 0.42
```
*Not tested: Movable objects taller than ~0.9 m (above raised standing hand height), heavier/taller objects still tipped by leg/pelvis impacts, or movable objects sitting within ~0.6 m of something to avoid. Seen with: Pushing a 0.40 x 0.40 x 0.70 m, 3 kg box to a floor goal and walking away from it afterward. Seen in 1 start policy across 1 task.*

**[LO24] Contact force.** When applying forward push force to something to touch or actuate, merely having the front contact surface inside the hand workspace is insufficient because the measured hand lags forward wrist targets by 1-4 cm; if the commanded target hits the x <= 0.40 m clamp shortly past the surface, the hand stalls with < 2 N of force: Before ending the approach stage, transform a push-through point (~0.06 m past the contact surface along the inward normal) into the robot's actual pelvis frame and require it to fit inside the hand's [x, y] workspace (with ~3 cm lateral margin). During the push stage, ramp the target well past the surface (up to ~0.10 m) rather than capping push depth at the remaining margin to x = 0.40 m.
```python
push_w = [target[0] - 0.06 * nx, target[1] - 0.06 * ny, target[2]]
push_p = world_to_pelvis(push_w, rob_pos, rob_yaw)
y_min, y_max = (-0.05, 0.35) if hand_key == 'left_hand' else (-0.35, 0.05)
reach_ok = (
    0.20 <= push_p[0] <= 0.415
    and (y_min + 0.03) <= push_p[1] <= (y_max - 0.03)
)
```
*Not tested: Heavy objects requiring much larger force (>10 N) where deep push-through targets might destabilize balance or cause unwanted body contacts; holding a deep push target after actuation still caused post-success hand brushes. Seen with: Pressing a spring-loaded button requiring 10 mm travel (~2 N) mounted on a panel. Seen in 1 start policy across 1 task.*

**[LO28] Clearance.** When transitioning between standing and squatting/kneeling close to something to move or avoid (within arm reach in front of the pelvis): Command explicit retracted, wide hand targets in the pelvis frame (e.g., x=0.15 m, y=+-0.28 m, z=-0.10 m) throughout the entire posture transition instead of leaving hand targets as None (hanging), so the arms do not swing into nearby objects or self-collide with the torso when moving to front targets.
```python
tuck_left = [0.15, 0.28, -0.10]
tuck_right = [0.15, -0.28, -0.10]
if mode in ("SQUAT_DOWN", "STAND_UP"):
    base_vel = [0.0, 0.0]
    left_hand = tuck_left
    right_hand = tuck_right
```
*Not tested: Standing up with wide tucked hands was not exercised in the shown trace; tight lateral clearance where y=+-0.28 m could brush side obstacles. Seen with: Squatting down and standing up close behind a box before and after a two-handed squat push. Seen in 1 start policy across 1 task.*

**[LO29] Stopping.** When aligning laterally behind something to move before transitioning into a forward walking push, given the robot's minimum walking speed (~0.4 m/s) and 0.13-0.58 m coasting when stopping or redirecting: Use a moderately wide lateral entry tolerance to start the forward push (around 0.13 m, relaxing to ~0.15 m after several seconds, roughly a quarter to a third of body width) and a looser lateral abort limit while still well behind the item (around 0.22 m beyond 0.35 m gap, tightening to ~0.17 m near contact), so residual lateral momentum from alignment settles onto the push line during the forward run-up instead of overshooting and triggering an abort/re-align cycle.
```python
if mode == "ALIGN":
    lat_ok = 0.15 if dt_mode > 4.0 else 0.13
    if (0.22 <= gap <= 0.75) and (abs(lat) < lat_ok):
        if abs(heading_err) < 0.28:
            set_mode("PUSH")
        else:
            base_vel = [0.0, 0.0]
elif mode == "PUSH":
    lat_abort = 0.22 if gap > 0.35 else 0.17
    if abs(lat) > lat_abort:
        set_mode("BACKUP" if gap < 0.32 else "ALIGN")
```
*Not tested: Does not prevent forward coasting into the item near the destination or high-tilt balance loss during sideways/backward orbiting; not tested with narrower items (< ~0.4 m wide) where 0.13-0.22 m lateral offset could cause glancing hits. Seen with: Lateral alignment behind a 0.40 m wide box prior to a walking push toward the floor goal on the compared layout. Seen in 1 start policy across 1 task.*

**[LO33] Balance.** When navigating around an obstacle or reposition arc that requires a large heading change (e.g., remaining detour angle > 0.9 rad or heading error > 0.45 rad relative to the body yaw): Point the commanded heading toward the travel waypoint during the large detour rather than snapping immediately to the final task heading, and cap the commanded walking speed to the minimum stable walking speed (0.40 m/s) whenever the heading error exceeds ~0.45 rad.
```python
if orbiting and ang_rem > 0.9 and dist_to_wp > 0.25:
    heading = math.atan2(to_wp[1], to_wp[0])
else:
    heading = final_heading

heading_err = _wrap_angle(heading - rob_yaw)
if abs(heading_err) > 0.45:
    speed = 0.40
```
*Not tested: Narrow passages or tight obstacles where turning to face the waypoint could sweep arms/body into side obstacles; did not prevent all tipped-object events. Seen with: Orbiting ~180 deg around a box to reach the opposite staging point to push it toward a goal. Seen in 1 start policy across 1 task.*

**[LO34] Sequencing.** When using a velocity-predictive stopping threshold (margin + k * forward_speed) to compensate for stopping coast in a walk-then-stop state machine while only slightly outside the target tolerance: Gate the predictive stop condition on actual forward motion above stance-sway noise (e.g., robot forward speed > 0.12 m/s or moved-object speed > 0.05 m/s), and track whether a walk cycle moved the target object; if a cycle stopped with no progress, disable the robot-velocity pre-stop on the next cycle until the object itself moves or enters the tolerance.
```python
if obj_moved >= 0.01:
    nomove_count = 0
should_stop = (
    dist_to_target < tol_inner
    or (dist_to_target <= margin + k * max(0.0, rob_v_fwd)
        and (rob_v_fwd > 0.12 or obj_v_fwd > 0.05))
)
if should_stop and obj_moved < 0.01:
    nomove_count += 1  # next cycle waits for obj_v_fwd > 0.05
```
*Not tested: Very low-friction objects or tolerances smaller than one walking step's coast distance where disabling the pre-stop could cause overshoot. Seen with: Final walk-push adjustments when a box stopped 0.111 m from the goal (just outside the 0.10 m goal radius). Seen in 1 start policy across 1 task.*

**[LO35] Sequencing.** When Switching between a fine base-positioning stage and a settle/check stage when the base is 0.05-0.25 m outside the desired stance and walking commands are clamped to >= 0.40 m/s: Do not let the positioning stage exit to the settle stage (except on a collision safety brake) until the robot has genuinely initiated a step (e.g., speed >= 0.16 m/s, displacement >= 0.07 m, or a ~1.5 s timeout). Add a lateral deadband (e.g., |d_lat| <= 0.15 m) so small lateral errors do not hijack the normalized 0.40 m/s velocity into alternating sideways bursts instead of pure normal-axis stepping, and relax stance acceptance bounds slightly after repeated failed settle retries.
```python
if move_start_t is None:
    move_start_t, move_start_xy = t, r_xy.copy()
move_dt = t - move_start_t
stepped = (r_spd >= 0.16) or (norm(r_xy - move_start_xy) >= 0.07) or (move_dt >= 1.5)
if (stepped and in_predicted_zone) or move_dt >= 2.2:
    return enter_settle()
if abs(d_lat) <= 0.15 and abs(err_n) >= 0.03:
    v_dir = (-1.0 if err_n > 0.0 else 1.0) * surf_n
else:
    v_dir = -1.2 * err_n * surf_n - 0.8 * d_lat * surf_t
vel = (v_dir / norm(v_dir)) * 0.40
```
*Not tested: Does not by itself eliminate all timeouts or moving hand collisions during approach; untested when an obstacle lies directly behind the robot during a committed step. Seen with: Closing the last ~0.10-0.20 m to the panel in front of the button: Earlier Attempt 1 bounced between approach and settle every 0.3-0.6 s with alternating sideways pulses and froze at [2.23, 0.97] for 40 s; AFTER committed to straight normal stepping and reached pressing range in ~3 s. Seen in 1 start policy across 1 task.*

### What reduced collisions, balance losses or falls (did not by itself complete the task)

**[LO25] Clearance (robot fact).** When walking, reversing, or turning near obstacles to avoid or through a narrow passage (width close to the robot's ~0.50 m standing body width) with both hand targets set to None, the uncommanded hanging arms do not stay within the torso width: they swing 0.31-0.48 m horizontally from the pelvis (up to ~0.40 m forward along pelvis +x and up to ~1.0 m high during reversals), causing arm and hand collisions even when the pelvis has ~0.19 m clearance: Command both hands to an explicit compact tucked pose in the pelvis frame (e.g. [0.15, 0.22, -0.12] and [0.15, -0.22, -0.12]) during all non-reaching phases, overriding a hand target only when actively reaching for something to touch or move. This pins measured hands to ~0.10-0.15 m along pelvis +x and ~0.25 m laterally (~0.25-0.30 m planar distance from the pelvis) across walking and reversals and removes arm-swing collisions; note plainly that this reduced unsafe collision episodes (8/8 to 4/8) but did not by itself complete the task (0/8 clean successes).
```python
TUCK_LEFT = [0.15, 0.22, -0.12]
TUCK_RIGHT = [0.15, -0.22, -0.12]

def default_hands(reaching_side=None, reach_target=None):
    lh = list(TUCK_LEFT)
    rh = list(TUCK_RIGHT)
    if reaching_side == 'left':
        lh = reach_target
    elif reaching_side == 'right':
        rh = reach_target
    return lh, rh
```
*Not tested: Does not prevent lower-body (leg/foot) collisions in narrow passages or near surfaces, arm brushes while actively reaching, or passage-crossing timeouts; kneeling tuck height was not exercised. Seen with: Traversing the 0.55 m wall/gate gap sideways and stopping/turning near the button panel. Seen in 1 start policy across 1 task.*

**[LO26] Clearance.** When aborting a misaligned approach within ~0.2-0.75 m of a narrow passage between obstacles to avoid (width close to the robot's ~0.50 m body width) after already aligning into a narrow-profile sideways heading: Use a dedicated retreat stage that commands omnidirectional backward/sideways base velocity while keeping the narrow-profile sideways heading strictly locked (and hands tucked, with obstacle repulsion within ~0.52 m) until the pelvis is well clear (~1.0-1.1 m from the passage face or beyond ~0.75 m of the staging point), rather than returning to a general approach stage that rotates body heading to face the retreat velocity and sweeps shoulders and arms into the passage edges. This reduces pre-entry and retreat collisions, though by itself it does not guarantee passage crossing or clean task completion.
```python
if phase == "RETREAT_PASSAGE":
    target_heading = narrow_profile_heading  # do NOT face retreat velocity
    left_hand, right_hand = TUCK_SIDE_L, TUCK_SIDE_R
    if n_cur <= -(half_thick + 1.00) or t_in_state > 4.0:
        phase = "PASS" if aligned else "ALIGN"
        base_vel = [0.0, 0.0]
    else:
        v_w = clamp(-0.9 * w_err - 0.55 * vel_w, -0.22, 0.22)
        base_vel = clamp_walk_vel(-0.44 * n_hat + v_w * w_hat, 0.42, 0.50)
```
*Not tested: Does not prevent leg, foot, arm, or torso collisions while actually traversing the narrow passage, does not prevent repeated abort-and-retreat timeouts when lateral centering oscillates, and was not tested when another obstacle sits directly behind the robot during retreat. Seen with: Aborting a misaligned sideways entry into the 0.55 m gate gap and backing away to retry. Seen in 1 start policy across 1 task.*

**[LO27] Clearance.** When Moving through a narrow passage (about 1.1x standing body width with hanging arms) bounded on both sides by obstacles to avoid: Traverse sideways (heading parallel to the passage sides rather than facing forward with arms tucked in front) from a pre-passage alignment standoff well back from the entrance (~0.85 m beyond the passage edge), finish large heading rotations (>0.22 rad) in place before fine lateral positioning, and use gentle, low-pass-filtered lateral centering feedback during traversal (lower proportional gain near centre, light filtered velocity damping, small integral trim, and a ~2 cm fore-aft pelvis offset) so lateral commands do not oscillate and swing the hanging arms into the sides. This reduced passage collisions substantially, though it did not by itself complete the task reliably.
```python
t_err_c = t_err - t_bias
t_vel_filt = 0.75 * t_vel_filt + 0.25 * t_vel
if abs(t_err_c) < 0.12:
    t_int = float(np.clip(t_int - 0.03 * t_err_c, -0.07, 0.07))
kp_t = 1.35 if abs(t_err_c) < 0.07 else 1.90
v_t = float(np.clip(-kp_t * t_err_c - 0.15 * t_vel_filt + t_int, -0.24, 0.24))
base_vel = 0.43 * passage_n + v_t * passage_t
```
*Not tested: Passages narrower than ~1.1x body width, faster crossings, or eliminating all foot and arm contacts and pre-crossing timeouts. Seen with: Crossing the 0.55 m gap between the two gate slabs. Seen in 1 start policy across 1 task.*

**[LO30] Speed (robot fact).** When Making a small base position adjustment (around 0.07-0.14 m) from near standstill (speed < 0.06 m/s) by pulsing the minimum walking speed (0.40 m/s) with settle pauses (>=0.45 s) between pulses: Do not cap minimum-speed (0.40 m/s) pulses from standstill at <=0.36-0.40 s: that pulse duration can fail to initiate a step at all (pelvis speed stays <=0.06 m/s with zero net displacement), deadlocking the robot until timeout. Hold the command longer (at least ~0.48-0.50 s) or escalate pulse duration/speed until measurable pelvis motion occurs. In this revision, conservative pulse-and-settle positioning avoided collisions in one case only by stalling before the passage and timing out.
```python
if moved_since_last_pulse < 0.015:
    pulse_limit = min(0.80, pulse_limit + 0.12)
else:
    pulse_limit = max(0.48, base_pulse_for(dist))
```
*Not tested: Short pulses at higher commanded speeds (>0.40 m/s) from standstill, or whether step-initiation latency differs between forward, backward, and sideways walking commands. Seen with: Fine lateral alignment in ALIGN_GAP before entering the narrow gate gap in Pair 2 AFTER (and repeated zero-progress pulses at t=2.00-4.00 in Pair 1 AFTER and t=15.70-19.70 in Pair 1 BEFORE). Seen in 1 start policy across 1 task.*

**[LO31] Speed.** When Steering laterally to stay centred on a narrow passage axis while walking forward toward it, when any non-zero walking command is clamped up to at least the controller's ~0.4 m/s minimum walking speed: Keep the commanded forward velocity component at or above the minimum walking speed (~0.42-0.44 m/s) and combine it with bounded, velocity-damped lateral corrections (e.g., PD or PD+I capped around +-0.22 to +-0.35 m/s), rather than slowing the forward component below 0.4 m/s when off-centre—otherwise minimum-speed rescaling amplifies small lateral errors into abrupt ~0.4 m/s sideways lunges and zigzagging. This reduces oscillation-driven collisions, though by itself it does not reliably clear the passage or produce clean task completions.
```python
# Keep forward speed >= min walk speed (~0.42 m/s) so min-speed
# clamping never amplifies the lateral correction v_w.
v_w = clamp(-1.0 * w_err - 0.55 * vel_w, -0.22, 0.22)
v_n = 0.44
base_vel = clamp_walk_vel(v_n * n_hat + v_w * w_hat, 0.42, 0.50)
```
*Not tested: Did not solve passage entry or clean completion across all layouts; foot, arm, and torso collisions still occurred when crossing off-centre, and large initial lateral offsets without runway space were not tested. Seen with: Pre-gap lateral centering in PASS_GAP while approaching the 0.55 m gap between the two wall slabs. Seen in 1 start policy across 1 task.*

**[LO32] Heading.** When Approaching a close stance in front of something to touch mounted on a surface to avoid, while arriving from a sideways heading or a lateral offset (>0.25 m): Do not walk diagonally straight to the final stance while still turning: route via a standoff waypoint (~0.45-0.75 m in front of the surface) using sampled Euclidean-distance clearance checks (>=0.42-0.46 m), command zero base velocity to finish large heading turns (>0.40 rad within ~0.65 m of stance, or >0.28 rad within ~0.25 m) in place before stepping closer, step straight back along the surface normal if pelvis clearance falls below the minimum standoff, and initiate braking using a coast-predicted position. This sharply cut moving collisions and eliminated accidental body hits on the thing to touch, but did not by itself complete the task or eliminate all coasting collisions.
```python
p_pred = pos + lookahead_s * vel
if dist_stance < 0.28 or np.linalg.norm(p_stance - p_pred) < 0.14:
    phase = 'ALIGN'
    base_vel = np.zeros(2)
elif dist_stance < 0.65 and abs(wrap_angle(yaw_stance - yaw)) > 0.40:
    base_vel = np.zeros(2)  # finish turning before stepping close
elif clearance_to_surface < min_clearance - 0.02:
    base_vel = 0.40 * surface_normal
```
*Not tested: Braking lookahead times longer than 0.30 s (0.30 s still allowed coasting collisions on two runs) or cramped spaces where a 0.45-0.75 m standoff waypoint does not fit. Seen with: Navigating from the gate exit to the stance in front of the panel to press the button without colliding arms or shoulders with the panel or accidentally depressing the button with an arm. Seen in 1 start policy across 1 task.*

### Lessons that disagree
- LO06, LO22: LO06 uses closed-loop P/PI feedback on measured hand-point y/z error to align with a target before and during pushing, whereas LO22 warns against closing an integral loop on measured hand-point y/z error during forward pushes near full reach because the measured hand point sits 4-8 cm above commanded z while the contacting fingers sit below it, pulling the fingers off the target.
- LO05, LO08: LO08 closes short distances near obstacles using strictly time-bounded 0.1-0.4 s velocity pulses interleaved with settle waits, whereas LO05 advises against fixed 0.1-0.4 s pulses from standstill because gait initiation takes longer and stalls the base, recommending holding 0.40 m/s continuously until measured velocity or displacement confirms a step.
- LO08, LO30: LO08 caps close-range pulses at 0.1-0.4 s from standstill, whereas LO30 reports that minimum-speed (0.40 m/s) pulses capped at <=0.36-0.40 s from standstill can fail to initiate a step at all and deadlock unless held >=0.48-0.50 s or escalated.
- LO08, LO13: LO08 relies on short 0.1-0.4 s velocity pulses with stop pauses to inch closer, whereas LO13 reports a ~0.3-0.7 s gait-startup lag from standstill at ~0.40 m/s under which short (~0.2 s) open-loop pulses produce negligible motion and stall indefinitely.
- LO08, LO19: LO08 prescribes short time-bounded 0.1-0.4 s pulses separated by settle pauses, whereas LO19 states that fixed 0.1-0.2 s pulses deadlock because step initiation from rest takes ~0.8-1.5 s and recommends holding 0.40 m/s continuously until base speed rises or predicted position enters the ready zone.
