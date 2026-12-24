## Experience memory: lessons about this robot from earlier tasks
Each lesson comes from policy revisions that measurably helped on a different task with the same robot. They are about the robot, not about your task: use those that apply.

### What made tasks succeed

**[PU01] Stopping.** When walking toward a stopping pose or staging point near something to avoid or something to touch, where coasting 0.13-0.58 m over 0.8-2.5 s after a stop command causes overshoots and unwanted contacts if braking uses only current position or a <=0.2 s lookahead: Slow to near the minimum walking speed (~0.40-0.42 m/s) well before the stopping zone (~0.8-1.0 m out, optionally stopping at a staging point first), and trigger zero-velocity stops, phase transitions, and reactive clearance checks using a velocity-predicted base position (pos + k * vel, with k ~ 0.30-0.78 s, or smoothed closing velocity) for both target arrival and minimum obstacle clearance (~0.30-0.35 m), keeping predictive braking active all the way into a forgiving target band. Hold zero velocity until measured speed drops (< ~0.07-0.12 m/s) instead of using a short fixed pause, and step straight back if coasting still leaves the pelvis inside minimum clearance.
```python
pos_pred = robot_xy + 0.50 * lin_vel
clear_pred = dist_to_obstacle(robot_xy + 0.55 * lin_vel)
moving_in = float(np.dot(lin_vel, outward_normal)) < -0.05
proj_rem = float(np.dot(stand_xy - pos_pred, approach_dir))

stop_now = (
    dist_to_obstacle(robot_xy) < d_min_safe
    or (moving_in and clear_pred < d_min_safe)
    or float(np.linalg.norm(stand_xy - pos_pred)) < 0.07
    or proj_rem <= 0.01
)
if stop_now:
    vx, vy = 0.0, 0.0
else:
    v_dir = (stand_xy - robot_xy) / max(dist, 1e-6)
    vx, vy = 0.40 * v_dir[0], 0.40 * v_dir[1]
```
*Not tested: Approach speeds above ~0.60-0.80 m/s, moving obstacles/targets, tight passages without >= 0.34 m clearance, and preventing stationary/squat/kneel hand contacts or occasional long gait-phase coasts. Seen with: Approaching the button panel after navigating around the wall. Seen in 4 start policies across 3 tasks.*

**[PU02] Reach.** When reaching with one hand—standing or squatting—toward something to touch mounted on or near something to avoid, where facing straight-on at a safe base clearance (~0.30-0.43 m, exacerbated in a squat by the ~0.07-0.16 m backward pelvis shift) places the target near the pelvis-frame forward clamp (x = 0.40 m) and torso midline: Rotate the body yaw off-axis by about 11-47 deg (0.20-0.82 rad, increasing with standoff distance) so the active shoulder leads and the target sits in the diagonal corner of the active hand's lateral workspace (|y| ~ 0.17-0.28 m, x <= 0.40 m), optionally offsetting the base laterally (~0.05-0.27 m) and picking whichever hand gives better multi-point clearance (pelvis, shoulders, knees, and idle arm) against nearby things to avoid. Reaching toward the workspace corner yields up to ~0.46 m horizontal reach without moving the pelvis closer, accommodates lateral offsets via yawing instead of extra steps, and pairs with pelvis-pitch compensation and ray-clamping along the approach ray when squatting; increase yaw offset or switch hands before stepping closer if a reach falls short.
```python
des_yaw = _wrap_angle(face_yaw - hand_side * alpha)  # alpha ~ 0.44 rad
fwd = np.array([math.cos(des_yaw), math.sin(des_yaw)])
left = np.array([-math.sin(des_yaw), math.cos(des_yaw)])
y_mag = 0.23
x_stand = float(np.clip(
    (d_target_des - y_mag * math.sin(alpha)) / max(math.cos(alpha), 0.5),
    0.19, 0.26,
))
stance_xy = target_xy - x_stand * fwd - (hand_side * y_mag) * left
if np.dot(stance_xy, normal) - obstacle_front < d_clear_min:
    stance_xy += (d_clear_min - (np.dot(stance_xy, normal) - obstacle_front)) * normal
```
*Not tested: Two-handed manipulation, high-force (> 4 N) pushing, targets requiring kneeling (< ~0.39 m), tight spaces where lateral obstacles block angled stances, and preventing all walking/approach collisions, post-press surface brushes, or occasional wrist-torso self-contacts at larger twist angles. Seen with: Standing clear of the panel while extending one hand to press the red button. Seen in 3 start policies across 2 tasks.*

**[PU03] Stopping.** When making short close-range base adjustments (< ~0.35-0.55 m) in front of something to touch or avoid, where the 0.40 m/s minimum walking speed risks 0.13-0.58 m coasting overshoots while fixed very brief bursts (0.1-0.4 s) fail to overcome gait-startup lag and stall: For long transit (> ~0.55 m), brake early with a ~0.36-0.45 m buffer or ~0.45-0.55 s velocity lookahead. For short close-range adjustments at ~0.40-0.42 m/s, do not rely on fixed short open-loop bursts: hold the command until measured motion feedback terminates the step—stopping as soon as measured speed along the step exceeds a small target-dependent cutoff (~0.09-0.34 m/s), small displacement (~0.025-0.11 m) is achieved, coast-predicted position (~0.42-0.48 s lookahead) reaches the target or clearance barrier, or an adaptive duration cap expires. After settling, measure actual net displacement and escalate the next step's duration/velocity cap if progress was < ~0.02-0.03 m (and trim it on overshoot), with reactive back-off if coasting breaches minimum clearance.
```python
if moved_last_pulse < 0.018:
    no_move = min(no_move + 1, 3)
else:
    no_move = 0
# Pick small-error cutoffs (e.g. for dist < 0.09 m: p_steps=3+no_move, v_cut=0.09, d_cut=0.025)
pred_xy = (x + 0.42 * vx, y + 0.42 * vy)
if (steps >= p_steps or v_along >= v_cut or moved >= d_cut or rem_along_pred <= 0.0):
    base_vel = [0.0, 0.0]  # switch to SETTLE
```
*Not tested: Narrow passages, uneven/sloped ground, fast stops from ~0.8-1.0 m/s, positioning while pushing/carrying something, and preventing post-stop manipulation collisions. Seen with: Closing the remaining ~0.07-0.15 m to stand in front of a panel-mounted button without colliding with the panel. Seen in 3 start policies across 2 tasks.*

**[PU04] Stopping.** When walking toward a precise stopping pose in front of something to touch or avoid, where even slow walking (0.27-0.40 m/s) can coast 0.32-0.39 m and coasting varies substantially across stops, so a short fixed linear lookahead underestimates stopping distance: Predict stopping coast using a conservative baseline/affine model (e.g. c0 + c1 * v with ~0.16-0.35 m baseline, or max(0.31, 0.62 * v)) or ~0.60-0.65 s velocity-scaled lookahead alongside an obstacle-clearance guard, measure actual displacement after each full stop, and update the coast estimate online for subsequent approaches. Before walking again to fix a small error, check whether turning in place or switching hands already puts the target in reach; if too close or short pulses stall, back straight away (~0.7-0.8 m) for a fresh calibrated approach.
```python
# Stop trigger while walking toward a target/obstacle
v_close_tgt = -(vx * n_tgt_x + vy * n_tgt_y)
v_close_obs = -(vx * n_obs_x + vy * n_obs_y)
if (d_tgt - coast_tau * max(0.0, v_close_tgt) <= d_desired
        or d_obs - coast_tau * max(0.0, v_close_obs) < d_safe):
    stop_xy, stop_v, stop_spd = rob_xy, (vx, vy), speed
    base_vel = [0.0, 0.0]

# After settling (speed < 0.05), adapt coast_tau online
if stop_spd >= 0.18:
    coast = ((x - stop_xy[0]) * stop_v[0] + (y - stop_xy[1]) * stop_v[1]) / stop_spd
    tau_obs = max(0.32, min(0.88, coast / stop_spd))
    coast_tau = 0.55 * coast_tau + 0.45 * tau_obs
```
*Not tested: Higher walking speeds (> 0.6 m/s) right up to obstacles, moving targets, narrow passages or blocked space behind the robot, and preventing timeouts from repeated short-pulse/backup cycles. Seen with: Approaching a button mounted on a panel that must not be touched by any body part other than the hand. Seen in 3 start policies across 2 tasks.*

**[PU05] Posture (robot fact).** When staging the standing base (pelvis z ~ 0.78 m) before lowering into a squat (pelvis z ~ 0.58-0.63 m) to touch or push something low ahead of the robot (including near something to avoid): Account for the pelvis shifting horizontally backward by ~0.07-0.12 m (~0.5 * height drop, larger for deeper squats) along the robot's facing direction during the squat transition while the knees bend forward (and shifting forward again on rising). Evaluate hand reachability (x <= 0.40 m with push-through margin) at the predicted backward-shifted post-squat pelvis pose while verifying knee and shoulder clearance (>= ~0.22 m in front of the knees, >= ~0.15 m laterally for shoulders) at both standing and lowered poses; stage ~0.08-0.12 m closer while standing or use an oblique heading (up to ~1.0 rad) so the backward shift pulls less away from a surface and the hand uses diagonal reach (~0.47 m vs ~0.38 m), update the shift estimate online after lowering, and stand up to reposition closer if post-squat x still saturates.
```python
shift = 0.085 + 0.035 * max(0.0, min(1.0, (0.70 - squat_h) / 0.13))
for hand, k_range in (('left_hand', range(-20, 6)), ('right_hand', range(-5, 21))):
    for k in k_range:
        yaw = wrap(yaw_face + k * 0.05)
        p_sq = [px - shift * math.cos(yaw), py - shift * math.sin(yaw), max(0.60, squat_h)]
        target_p = world_to_pelvis(target_w, p_sq, yaw)
        if inside_hand_limits(target_p, hand) and body_clearance(px, py, yaw) >= min_clear:
            # score clearance, reach margin, and arm extension
            ...
```
*Not tested: Horizontal pelvis shift and forward knee/arm sweep during kneeling (pelvis z ~ 0.49 m), shallow squats near 0.72 m, two-handed manipulation at oblique headings, and guaranteeing full push force near the edge of diagonal workspace. Seen with: Squatting in front of a panel to reach and press a button mounted at z=0.52 m. Seen in 3 start policies across 2 tasks.*

**[PU06] Clearance.** When walking, turning, braking, or maneuvering within ~0.60-0.85 m of something to avoid or through a narrow passage (width close to the robot's ~0.50 m body width), where leaving both hand targets as None lets hanging arms swing 0.30-0.45 m from the pelvis: Actively command both hands to compact pelvis-frame tuck targets close to the torso (around [0.15, +-0.21..0.22, -0.15..-0.08] m) whenever near things to avoid, traversing a narrow passage, aligning, or changing posture, leaving both hands None only in open space (>= ~0.80 m). Wait until measured hand x retracts below ~0.20 m before entering a tight passage, keep the inactive hand tucked during single-arm reaches, and pair with checking current and coast-predicted (~0.35 s ahead) base positions in obstacle-repulsion shields.
```python
TUCK_L = [0.15, 0.22, -0.12]
TUCK_R = [0.15, -0.22, -0.12]
if min_obstacle_dist < 0.85 or in_passage_phase:
    left_hand, right_hand = list(TUCK_L), list(TUCK_R)
# Wait for hands to retract before entering a tight passage:
hands_tucked = max(lh_pelvis[0], rh_pelvis[0]) < 0.20 or t_in_phase > 0.9
```
*Not tested: Passages narrower than ~0.50 m, fast walking (> ~0.65-0.68 m/s), carrying/pushing objects, preventing foot/leg/torso/upper-arm collisions when the pelvis drifts off passage centre, preventing stationary hand contacts near a forbidden surface, and occasional wrist-to-torso self-contacts entering cross-body reaches. Seen with: Walking sideways through a 0.55 m gap between two wall gate slabs and past a mounting panel. Seen in 3 start policies across 2 tasks.*

**[PU07] Reach.** When positioning the standing base in front of something to touch and push forward (~10 mm travel and a few newtons of force, possibly protruding from a backing surface to avoid), given the 0.40 m forward pelvis-frame hand-target clamp, 1-4 cm forward reach lag, and ~0.05 m backward pelvis recoil when raising an arm: Position the pelvis at about 0.27-0.34 m (accepting roughly 0.25-0.35 m, grounded on safe backing-surface clearance minus any target protrusion) in front of the contact face so at least 0.05-0.15 m of forward command margin remains below the 0.40 m clamp to ramp past the contact face (~0.12 m overshoot without saturating). Align the target with one shoulder rather than the body centerline—either offsetting laterally by ~0.13-0.16 m (keeping |y| in [0.06, 0.26] m) or using whichever hand is already on the target's lateral side (within +-0.20 m)—and trigger a re-approach if pelvis-frame target x exceeds ~0.365 m.
```python
d_standoff = max(0.295, 0.315 - target_protrusion)
lat_offset = -0.16 if left_side_clearer else 0.16
good_x = 0.245 <= target_pelvis[0] <= 0.345
good_y = 0.06 <= abs(target_pelvis[1]) <= 0.26
if good_x and good_y and d_avoid >= 0.275 and yaw_err < 0.14:
    phase = "REACH"
```
*Not tested: Low targets requiring squatting/kneeling, flush targets with zero protrusion, high-force pushing, foot-clearance trade-offs during close-range stepping (< ~0.32 m), and preventing post-press follow-through collisions when holding an extended hand target after completion. Seen with: Pressing a red button mounted on a panel where 10 mm travel (~2 N) is needed to trigger. Seen in 3 start policies across 2 tasks.*

**[PU08] Clearance.** When transitioning between standing and squatting/kneeling (or retracting an arm) within arm reach (~0.30-0.45 m) of something to move or avoid, where leaving hand targets as None lets passive arms swing 0.36-0.49 m forward as the torso pitches: Before lowering posture, explicitly command both hands to retracted pelvis-frame tuck targets (e.g. [0.15, +-0.22..0.28, -0.10..0.00]) and wait until measured hand x < 0.20 m. Hold both hands tucked throughout lowering and standing up, keep the inactive hand tucked while the other arm acts, and slew active hand targets smoothly (<= 0.04-0.05 m per 0.1 s step) out to the target and back to tuck before standing up.
```python
TUCK_L, TUCK_R = [0.15, 0.22, 0.00], [0.15, -0.22, 0.00]
if phase == 'TUCK_ARMS':
    lh_cmd, rh_cmd = TUCK_L, TUCK_R
    if lh_pelvis[0] < 0.20 and rh_pelvis[0] < 0.20 and elapsed >= 0.4:
        phase = 'LOWER_BODY'
# Hold TUCK_L/TUCK_R during LOWER_BODY & STAND_UP; hold inactive hand tucked during reach
diff = np.array(target_cmd) - np.array(prev_cmd)
norm = float(np.linalg.norm(diff))
if norm > max_step:
    cmd = (np.array(prev_cmd) + diff * (max_step / norm)).tolist()
```
*Not tested: Tight lateral clearance where wide tucking (|y| ~ 0.28 m) could brush side obstacles, tucking while walking, and preventing active-hand contacts with a backing surface behind something to touch. Seen with: Squatting down and standing up close behind a box before and after a two-handed squat push. Seen in 2 start policies across 2 tasks.*

**[PU09] Speed.** When making a small positional adjustment (~0.10-0.30 m) normal to a surface near something to touch or avoid, where short 0.1-0.2 s pulses at 0.40 m/s stall with almost no displacement while straight walking at 0.40 m/s risks overshooting into the surface: Use continuous oblique ('crab') walking: sustain a velocity command at or above minimum walking speed (~0.41-0.42 m/s total, held ~0.6-1.4 s or until braking triggers) decomposed into a small normal component (0.08-0.25 m/s) and a larger lateral component parallel to the surface (with hysteresis on lateral direction to avoid oscillation), stopping early on a normal braking lookahead (~0.3 s) or lateral bound.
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
*Not tested: Tight lateral corridors or corners lacking ~0.15-0.30 m of sideways clearance, achieving sub-5 cm lateral precision in one step, and preventing occasional long (~0.45 m) coasts. Seen with: Closing the final ~0.10-0.30 m in front of the panel to stand within arm reach of the red button without stalling or overshooting. Seen in 2 start policies across 2 tasks.*

**[PU10] Clearance (robot fact).** When Whenever the robot lowers into a squat, holds a squat, retracts a hand, or stands back up within ~0.20-0.50 m of something to avoid—including on single control steps during phase transitions: Never leave both hand targets set to None while lowered: with both hands None in a squat, the whole-body controller swings both arms ~0.34-0.50 m forward of the pelvis for counterbalance, and even a single 0.1 s tick of both hands None causes a ~0.24 m forward arm lunge and base jerk. Explicitly command both hands to a compact tucked pelvis-frame pose (e.g. [0.15..0.18, +-0.22, -0.10..-0.06], keeping measured hands ~0.11-0.18 m ahead of the pelvis), rate-limited with per-step slewing (~0.05-0.08 m/step), on every control step during lowering, reaching (for the idle hand), retracting, and standing up until pelvis height exceeds ~0.72-0.74 m.
```python
TUCK_L = [0.15, 0.22, -0.10]
TUCK_R = [0.15, -0.22, -0.10]
if posture != "stand" or pz < 0.74:
    lh_cmd = list(TUCK_L)
    rh_cmd = list(TUCK_R)
    if active_cmd is not None:
        if active_is_left:
            lh_cmd = slew_hand(active_cmd, prev_cmd, True, max_step=0.05)
        else:
            rh_cmd = slew_hand(active_cmd, prev_cmd, False, max_step=0.05)
```
*Not tested: Kneeling transitions, side/rear clearance when obstacles sit beside the torso at |y| ~ 0.22-0.30 m, and eliminating contacts during active reaching/retraction very close to a surface (fixing the 1-tick transition drop was not isolated in every rollout). Seen with: Squatting, reaching, retracting, and standing up close to a vertical panel to press a low button. Seen in 2 start policies across 1 task.*

**[PU11] Stopping.** When walking at ~0.40-0.60 m/s to push a sliding item into a tight target region, where commanding zero velocity leaves the base coasting ~0.25-0.35 m over ~0.4-1.1 s and continuing to push during deceleration: Walk at minimum speed (~0.40 m/s) near the target and predict remaining distance by subtracting both the item's own sliding stopping distance and the extra travel from the robot base coasting into it (velocity-dependent coast minus current robot-to-item gap). Command zero base velocity early (~0.20-0.28 m effective distance before the target) so braking coast delivers the final impulse without overshooting, apply the same projected stop to backup and alignment stops, and when aborting a push to back away, command reverse walking velocity immediately without a zero-velocity tick first.
```python
coast_d = min(0.45, 1.9 * max(0.0, rspeed - 0.08) ** 2)
stop_pos = pos + (vel / rspeed) * coast_d if rspeed > 1e-4 else pos
obj_slide = (max(0.0, obj_vel_u) ** 2) / 7.0
v_eff = max(0.38, vel_u)
robot_coast = min(0.34, 1.9 * max(0.0, v_eff - 0.08) ** 2)
coast_push = max(0.0, robot_coast - max(0.0, gap - 0.12))
extra_travel = max(obj_slide, coast_push) + 0.45 * min(obj_slide, coast_push)
if d_target - extra_travel <= target_margin:
    base_vel = [0.0, 0.0]
    set_mode('SETTLE')
```
*Not tested: Items with substantially different mass or sliding friction, confined spaces blocking orbiting, and recovering via stationary fine-positioning when early stopping leaves the item ~0.12-0.25 m short. Seen with: Walking-push of a 3 kg box (0.40 x 0.40 x 0.70 m) toward a floor goal marker with a 0.10 m success radius. Seen in 2 start policies across 1 task.*

**[PU12] Sequencing.** When a pushing or touching stage fails without succeeding (including shallow contacts) and transitions back to base repositioning to step closer or switch hands for a retry: Diagnose push failure from actual hand penetration past the contact surface along the inward normal (e.g., < 8 mm), and compute the new standoff strictly relative to actual measured distance minus a step larger than the positioning tolerance (min(d_target, d_now) - step, respecting minimum obstacle clearance and reducing distance by at least ~0.015 m) so repositioning actually moves instead of re-accepting the failed spot. If already at minimum safe clearance or after a failed retry, switch to the opposite hand and preserve that hand selection through intermediate posture stages rather than recomputing it from geometry.
```python
if d_now > min_d + 0.015:
    # Ensure d_now > d_target + d_tol so repositioning actually moves
    d_target = max(min_d, min(d_target, d_now) - 0.035)
else:
    active_hand = "right_hand" if active_hand == "left_hand" else "left_hand"
    lat_target = 0.13 if active_hand == "left_hand" else -0.13
```
*Not tested: Cases where both hands are obstructed or out of vertical reach requiring posture change or re-navigation, and preventing collisions during repositioning. Seen with: Retrying button presses in front of a panel after shallow contact without triggering the 10 mm press. Seen in 2 start policies across 1 task.*

**[PU13] Reach.** When reaching forward from a standing stop to touch or press a small target whose required accuracy is tighter than the robot's 1-8 cm hand-tracking error and arm/wrist geometry is asymmetric near the midline: Use closed-loop feedback (proportional-integral or world-frame error rotated into the pelvis frame, clamped to ~+-0.12-0.14 m) to align the hand laterally and vertically within ~2-2.5 cm at a retracted pre-contact standoff (~0.10-0.14 m short of the target) before ramping forward to push. If a push fails to complete the action, retract to the standoff and step through small (~2-3 cm) lateral/vertical offsets, or persist a hand-switch override across retract and re-entry stages near the midline rather than re-selecting the same hand from target sign alone, then step closer if retries are exhausted.
```python
OFFSETS = ((0, 0), (0, 0.028), (0, -0.028), (0.028, 0), (-0.028, 0))
ex, ey, ez = tgt_p[0] - hp[0], tgt_p[1] - hp[1], tgt_p[2] - hp[2]
ix = clamp(ix + 0.18 * ex, -0.04, 0.08)
iy = clamp(iy + 0.26 * ey, -0.14, 0.14)
iz = clamp(iz + 0.26 * ez, -0.14, 0.14)
cmd = [clamp(tgt_p[0] + kp_x * ex + ix, 0.15, 0.40),
       clamp(tgt_p[1] + 0.35 * ey + iy, y_min, y_max),
       clamp(tgt_p[2] + 0.35 * ez + iz, -0.15, 0.28)]
# Wait until hypot(ey, ez) < 0.02 before PUSH; on timeout retract to depth=-0.10 and advance OFFSETS
```
*Not tested: Squatting or kneeling reaches, preventing timeouts when multi-offset scans run without closing standoff sooner, guaranteeing sufficient push force on marginal contacts, preventing brief wrist-torso self-contacts at high pre-alignment gain, and retracting immediately on completion to avoid post-press surface contacts. Seen with: Pressing the red button (10 mm travel, ~2 N) mounted on the panel. Seen in 2 start policies across 1 task.*

**[PU14] Speed.** When Standing still near something to avoid or something to touch and needing a small base-position correction (too close to an obstacle or slightly out of reach): Do not issue brief (0.1-0.2 s) velocity pulses—the walker has ~0.4-0.5 s startup lag before stepping and brief pulses produce zero base displacement. Instead, walk continuously backward away from the obstacle (holding heading fixed until clear of it) to a runway standoff (~0.8-1.1 m away), stop, and execute a fresh sustained approach.
```python
if dist_to_obstacle < 0.48:
    v_dir = outward_normal
    heading = state['backup_yaw']
    cmd_vel = (0.45 * v_dir).tolist()
else:
    heading = approach_yaw
    diff = standoff_xy - robot_xy
    dist = float(np.linalg.norm(diff))
    v_dir = diff / max(dist, 1e-6)
    stop_d = max(0.16, 0.35 * min(1.05, max(0.0, np.dot(lin_vel, v_dir)) / 0.28))
    if dist <= stop_d and front_dist >= 0.78:
        cmd_vel = [0.0, 0.0]
        phase = 'ALIGN_PRE'
    else:
        cmd_vel = ((0.50 if dist > 0.60 else 0.42) * v_dir).tolist()
```
*Not tested: Confined spaces without ~0.8-1.1 m of backing runway behind the robot, intermediate pulse durations (0.5-0.8 s) vs. full back-up, and whether holding heading fixed during initial backup is independently necessary. Seen with: Recovering when the robot stopped too close to or too far from the button panel: BEFORE fired 0.1 s pulses and stayed frozen for 55 s, whereas AFTER backed up to 1.12 m in front of the button and re-approached. Seen in 1 start policy across 1 task.*

**[PU15] Repeatability.** When Standing still within ~0.25-0.44 m horizontally of something to touch while near something to avoid, after base locomotion stops with 15-40 cm position spread: Rather than walking again to hit one fixed (x, y, yaw) stance, search in place from the actual stopped pelvis position over both hands and heading angles (e.g. +/-50 deg from facing the target) to pick a (hand, yaw) where both the target and push-through depth lie inside the pelvis-frame hand bounds and projected shoulder (~0.23 m lateral) and knee (~0.21-0.24 m forward, 0.12 m lateral) points clear nearby obstacles; then rotate in place with zero base velocity before lowering and reaching.
```python
best = None
for side in ('left', 'right'):
    for deg in range(-52, 53, 2):
        yaw = wrap_pi(yaw_face + math.radians(deg))
        x_t, y_t = to_pelvis_xy(target_xy - robot_xy, yaw)
        x_p, y_p = to_pelvis_xy(push_xy - robot_xy, yaw)
        if not in_hand_bounds(side, x_t, y_t, x_p, y_p):
            continue
        if min_shoulder_clearance(robot_xy, yaw, obstacle) < 0.11:
            continue
        if min_knee_clearance(robot_xy, yaw, obstacle) < 0.055:
            continue
        score = shoulder_reach(side, x_p, y_p) + 0.0015 * abs(deg)
        if best is None or score < best[0]:
            best = (score, side, yaw)
```
*Not tested: Targets requiring two hands or a single fixed body heading, and targets low enough to require kneeling. Seen with: Pressing a low button mounted on a panel after stopping at an imprecise position in front of the panel: AFTER rotated in place to a clearance-checked yaw instead of walking to a single fixed pose. Seen in 1 start policy across 1 task.*

**[PU16] Reach.** When extending a hand in a squat (where forward torso tilt is ~14-16 deg) to align with and push something to touch straight along a surface normal without scraping an adjacent surface to avoid: Compensate for the systematic 0.06-0.12 m downward vertical sag of the measured hand in a squat by initializing an upward z bias (~0.075 m) and running closed-loop perpendicular error feedback (P+I or integral, with an offset cap of ~0.09-0.16 m) on the measured world hand position starting at a pre-contact hover standoff (~0.10 m in front of the target), gating forward advance on small perpendicular error (< ~0.035 m). When converting the push target to pelvis coordinates, clip the push along the approach ray against the pelvis-frame (x, y) hand limits rather than clamping axes independently so hitting a workspace boundary halts along the normal instead of sliding sideways.
```python
err_t = dot(target - h_world, t_axis)
err_z = (target[2] + z_bias) - h_world[2]
corr_t = clip(corr_t + gain * err_t, -0.10, 0.10)
corr_z = clip(corr_z + gain * err_z, -0.08, 0.16)  # init corr_z = 0.075
if phase == 'PRESS' and abs(err_t) < 0.035 and abs(err_z) < 0.035 and h_n > 0.005:
    push_depth = min(max_depth, push_depth + step)
w_base = target + corr_t * t_axis + (corr_z + z_bias) * z_axis
p_base = world_to_pelvis(w_base, pos, yaw)
dir_p = world_dir_to_pelvis(-normal, yaw)
h_cmd, clamped = ray_clamp_to_hand_limits(p_base, dir_p, push_depth, hand)
```
*Not tested: Guaranteeing actuation on every layout (some contacts still failed to depress the target), completely preventing finger brushes against a surrounding surface during pressing, multi-retry tangential scans or kneel fallbacks, and high push forces (> ~3 N). Seen with: Aligning and pushing a low panel-mounted button in a squat without brushing the surrounding panel. Seen in 1 start policy across 1 task.*

**[PU17] Stopping.** When positioning the standing base to a precise stand-off (~0.30-0.40 m) in front of something to avoid where the robot settles out of band or closer than one minimum step-and-coast length (~0.45-0.85 m) from the obstacle: Stop at a safe distant staging point (~0.9-1.2 m away) first to calibrate coasting and ensure braking runway. Do not command short straight-in forward steps toward something to avoid from within one coast length: if too close or out of band, back straight away to full runway distance (~0.75-1.15 m), settle, and execute a single steady-state forward approach with adaptive coast-based braking; or, at an intermediate distance shorter than one coast length, take a diagonal or purely lateral hop so total travel is at least one coast distance while the inward component lands at the desired stand-off.
```python
d_min_hop = d_coast + 0.08
if d < d_too_close:
    d_aim = max(0.76, d + d_min_hop + 0.08)
    s_aim = clamp(s, -0.14, 0.14)
elif d > d_target + d_min_hop - 0.04:
    d_aim, s_aim = d_target, clamp(s, -0.16, 0.16)
else:
    d_aim = d_target
    dd = d_aim - d
    req_ds = math.sqrt(max(0.0, d_min_hop * d_min_hop - dd * dd))
    s_aim = s - req_ds if abs(s - req_ds) < abs(s + req_ds) else s + req_ds
    s_aim = clamp(s_aim, -0.36, 0.36)
```
*Not tested: Confined spaces without ~0.75-1.15 m of backing runway or lateral space for diagonal hops, timeouts when narrow acceptance bands cause repeated backup-and-approach cycles, and post-approach kneeling collisions. Seen with: Approaching the panel to press the low red button without ramming feet, legs, or hands into the panel. Seen in 1 start policy across 1 task.*

**[PU18] Reach.** When standing still to reach forward near full extension (x ~ 0.40 m in the pelvis frame) and push something past its front surface at chest/pelvis height, where centering the pelvis pulls the wrist across the midline and forward-reach z-commands land 4-7 cm higher than commanded: Align the active shoulder with the push-through target (e.g., ~0.05 m past the contact face) by offsetting the base laterally (~+-0.12 m) or yawing up to +-0.30 rad (clearance permitting) to keep the target in the shoulder lane (|y| ~ 0.05-0.29 m). Servo lateral and vertical hand error using measured hand position in the world-level pelvis frame with P+I/I feedback initialized with a downward z-bias (~-0.03 to -0.04 m), wide integral range (~-0.14 to +0.10..0.14 m), and anti-windup gated on x-tracking while ramping push depth past the target face. If x saturates at 0.40 m without completing the press, abort early, alternate hands when centered, and enforce a strict distance-reduction threshold below the failed distance before retrying.
```python
push_w = [tgt[0] - 0.05 * nx, tgt[1] - 0.05 * ny, tgt[2]]
# Search hand in ('left_hand', 'right_hand') and yaw = face_yaw + delta (|delta| <= 0.30)
# Penalize push_p[0] > 0.395 and push_p[1] outside shoulder lane [0.05, 0.29] / [-0.29, -0.05]

# During servoing, compare measured world hand in world-level pelvis frame:
hp = world_to_pelvis(obs['robot'][hand]['world'], rob_pos, rob_yaw)
if abs(cmd_x - hp[0]) < 0.10:
    iz = clamp(iz + clamp(0.22 * (tgt_p[2] - hp[2]), -0.015, 0.015), -0.14, 0.10)

# On failed push, force actual base progress before retrying:
if est_tgt_p[0] >= 0.398 and err_n > 0.008:
    stuck_ticks += 1
if done_without_press:
    state['d_target'] = clamp(d_curr - step_in, 0.255, 0.36)
    state['must_move_d'] = d_curr - 0.025  # APPROACH must satisfy d_curr <= must_move_d
```
*Not tested: Squatting/kneeling or high (z >= 0.35 m) reaches, moving targets, tight corridors blocking lateral/yaw offsets, guaranteeing sufficient force when obstacles block stepping closer than ~0.25 m, and avoiding post-outcome hand contacts when holding a deep target after completion. Seen with: Pressing a panel-mounted button from a standing stance after walking around a wall, where BEFORE and rejected attempt 2 saturated a_right_x at 0.40 m and looped in place until timeout. Seen in 1 start policy across 1 task.*

**[PU19] Reach.** When Standing in front of something to touch or push when forward hand targets are clamped at x <= 0.40 m in the pelvis frame and extending an arm shifts the standing pelvis 1-4 cm backward away from the target (then shifts it back forward on retract): Choose an initial standing standoff well inside the 0.40 m forward clamp (~0.31 m rather than ~0.36 m) to leave push-through margin after pelvis recoil. When a reach attempt saturates x = 0.40 without achieving the required press depth, decrement the target standoff monotonically from min(target_standoff, pre_reach_standoff, current_standoff) and set a mandatory-move flag so the repositioning stage executes at least one base pulse instead of exiting early because retracting shifted the pelvis back into standoff tolerance.
```python
if cmd_x_raw >= 0.395 or err_normal > 0.002:
    d_ref = min(d_target, d_before_reach, d_curr)
    if d_ref > min_standoff + 0.01:
        d_target = clamp(d_ref - clamp(max(0.055, err_normal + 0.055), 0.05, 0.11), min_standoff, 0.40)
        must_move = True
        next_phase = 'APPROACH'
# In APPROACH SETTLE:
if must_move and (pulses_taken >= 1 or blocked_by_clearance):
    must_move = False
if not must_move and in_standoff_tolerance:
    next_phase = 'REACH'
```
*Not tested: Squatting or kneeling reaches, pulling tasks, and layouts where surrounding obstacles prevent stepping closer. Seen with: Pressing a standing-height panel button: BEFORE stood at ~0.36 m, saturated x=0.40, and looped 11 times without stepping closer because retracting shifted the pelvis 1-4 cm forward into good_d; AFTER stepped closer after its first saturated reach at ~0.385 m to ~0.33 m and pressed the button. Seen in 1 start policy across 1 task.*

**[PU20] Stopping.** When walking toward a surface to avoid in order to stop in front of something to touch, where stopping distance grows with approach speed (0.24 m at 0.64 m/s up to 0.54 m at 0.94 m/s) and stride momentum can carry the base past a simple stop: Slow to minimum walking speed (~0.40-0.42 m/s) well before (~0.55-0.90 m from) the stopping band, and run a highest-priority continuous predictive-braking guard on every tick using a velocity-dependent coast estimate (~0.32-0.58 s lookahead or nonlinear 0.72*(v - 0.05) + 0.22*v^2). Command zero velocity (and settle) as soon as predicted stopping position reaches the target stand-off or safe margin, and actively command an outward reverse velocity (~0.42 m/s away from the surface) whenever predicted stopping position breaches the critical clearance margin.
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
*Not tested: Speeds above ~0.7-0.8 m/s, non-level ground, pushing/carrying objects, foot-swing contacts during slow close-range stepping, and protecting outstretched/idle hands from surface contacts. Seen with: Approaching a vertical panel to press a red button without colliding with the panel. Seen in 1 start policy across 1 task.*

**[PU21] Stopping.** When Closing the base from a staging standoff (~0.5-0.7 m) into a tight working distance (~0.25-0.40 m) in front of something to touch that is mounted on or next to something to avoid, when the walker cannot command speeds below 0.4 m/s: Do not walk continuously toward something to avoid or rely on a short (~0.24 s) braking lookahead. Move in short, step-capped pulses (1-4 control steps at ~0.40 m/s, at most 0.4 s when closing) with settle pauses between pulses, use a ~0.40 s velocity lookahead (pos + 0.40 * vel) for both target-arrival and clearance stopping checks, and correct large lateral offsets before closing inside ~0.44 m.
```python
closing = (dir_x * obs_nx + dir_y * obs_ny) < -0.1
p_steps = 1 if dist < 0.06 else (2 if dist < 0.13 else (3 if dist < 0.22 else (4 if closing else 8)))
# Inside MOVE sub-state (0.1 s step):
pred_x = x + 0.40 * vx
pred_y = y + 0.40 * vy
rem_along = (tx - pred_x) * dir_x + (ty - pred_y) * dir_y
d_obs_pred = sdf(pred_x, pred_y, obstacle)
if steps >= p_steps or rem_along <= 0.0 or (closing and d_obs_pred < min_clear + 0.025):
    vel_cmd = [0.0, 0.0]
    sub_state = 'SETTLE'
```
*Not tested: Moving obstacles, walking faster than 0.66 m/s near obstacles, and preventing timeouts when short pulses fail to bring the base within reach. Seen with: Final approach to the button panel after navigating around the wall: BEFORE accelerated to 0.60-0.73 m/s and coasted into the panel (13-24 N hand brushes/collisions), whereas AFTER crept in via short pulses at <=0.25 m/s with zero moving contacts. Seen in 1 start policy across 1 task.*

**[PU22] Speed (robot fact).** When starting from standstill to make a small base-position adjustment (~0.05-0.30 m) toward something to touch while subject to the controller's ~0.40 m/s minimum walking speed: Expect ~0.3-0.7 s of gait-startup lag under a continuous ~0.40 m/s command before the pelvis begins stepping (~1.0 s to full walking speed), so do not duty-cycle short (~0.2 s) open-loop velocity pulses separated by stops—they produce virtually zero displacement (< 0.01-0.03 m, |v| <= 0.05-0.08 m/s) and deadlock indefinitely. Sustain a continuous >= 0.40 m/s walking command (at least ~0.5 s, up to ~0.9-1.2 s) until closed-loop motion/velocity-braking feedback terminates the step; when a slow closing speed (< 0.40 m/s) is needed, angle the continuous command obliquely (~0.14-0.23 m/s forward plus sideways motion with sign hysteresis) so total speed stays >= 0.40 m/s.
```python
# Latch lateral crab-walk sign with hysteresis to avoid flipping near zero
if side > 0 and (lat_err > 0.08 or lat_pred > lat_tol - 0.04):
    side = -1.0
elif side < 0 and (lat_err < -0.08 or lat_pred < -(lat_tol - 0.04)):
    side = 1.0

# Hold continuous oblique command (no short fixed-duration pulse timer)
v_fwd = 0.16 if gap < 0.12 else 0.22
v_lat = math.sqrt(0.42**2 - v_fwd**2) * side
base_vel = [-v_fwd * nx + v_lat * lx, -v_fwd * ny + v_lat * ly]
```
*Not tested: Adjustments smaller than ~0.05 m without first-step overshoot, narrow passages lacking lateral room for oblique walking, uneven terrain, pulsing while already mid-stride, pushing heavy loads, and eliminating all slow close-range body/hand contacts. Seen with: Creeping the remaining 3-15 cm toward a button panel after stopping slightly too far back. Seen in 1 start policy across 1 task.*

**[PU23] Reach.** When positioning the base and lowering the pelvis to touch a low target (~0.5 m high) with one hand while standing at ~0.30-0.38 m from the target: Offset the base laterally by about one shoulder offset (~0.14 m, accepting 0.03-0.26 m to the active hand's side) instead of centering the torso on the target, choose a moderate squat pelvis height slightly above the target (~0.08 m above, only lowering further if z commands saturate), and estimate pelvis pitch from the measured world-vs-pelvis hand vectors to rotate hand targets and errors into the tilted pelvis frame with slew-limited, 3D closed-loop tracking.
```python
y_desired = 0.14 if y_target_pelvis >= 0.0 else -0.14
squat_h = float(np.clip(target_z + 0.08, 0.57, 0.70))
# Estimate pelvis pitch theta from measured world vs pelvis hand vectors
cos_n = sum(vy[0]*hp[0] + vy[2]*hp[2] for vy, hp in hand_pairs)
sin_n = sum(vy[0]*hp[2] - vy[2]*hp[0] for vy, hp in hand_pairs)
theta = float(np.clip(math.atan2(sin_n, cos_n), -0.45, 0.45))
c, s = math.cos(theta), math.sin(theta)
v_tilted = np.array([v_yaw[0]*c - v_yaw[2]*s, v_yaw[1], v_yaw[0]*s + v_yaw[2]*c])
```
*Not tested: Applying enough forward push force/travel near the 0.40 m x-reach limit (some contacts still depressed below full actuation depth) and very low targets requiring kneeling (< 0.37 m). Seen with: Pressing a low panel button in a squat: Attempt 4 already had pitch compensation and slewing but stood centered on the button (y~0) in a deep squat, saturating the hand y-clamp at +-0.05 m with wrist-torso self-contacts and taking 56.78 s; AFTER aligned the right shoulder laterally (-0.195 m) at a 0.62 m squat height and pressed cleanly in 9.82 s. Seen in 1 start policy across 1 task.*

**[PU24] Repeatability.** When Positioning the base in front of something to touch before raising an arm, when a single closed-loop step and coast lands with several centimetres of distance scatter and ~5-10 deg of heading error: Accept a wider initial base stance window (~0.15 m deep, ~0.24 m lateral, ~0.16 rad heading) so arm reach absorbs base scatter, and only tighten the maximum standoff (e.g., by ~0.04 m) after retracting the arm if a reach command saturates near maximum forward reach short of contact.
```python
in_stance = (d_min <= d_target <= d_max) and (abs(lat_err) <= 0.24) and (abs(yaw_err) <= 0.16)
if pushing and t_push >= 1.5 and hand_cmd_x >= 0.395 and hand_normal_gap > 0.065:
    d_max = max(d_min + 0.03, min(d_max, d_target - 0.04))
    retract_and_reapproach()
```
*Not tested: Recovering from marginal contact where the hand touches the target without achieving enough travel or force, and targets requiring precise hand orientation or two-handed contact. Seen with: Deciding when the robot is close enough in front of a panel to stop walking and reach for the button. Seen in 1 start policy across 1 task.*

**[PU25] Reach (robot fact).** When lowering from standing (pelvis z ≈ 0.78 m) into a low or deep squat (squat_height around 0.57 m, measured pelvis z ≈ 0.54-0.60 m) to reach or push something low in front of the robot with both hands at low, inward pelvis-frame targets (z around -0.15 m, |y| <= 0.10-0.15 m): Account for the pelvis shifting ~0.11-0.14 m backward during the deep-squat transition and for a 10-13 cm forward reach shortfall (even at x = 0.40 m, z = -0.15 m, measured hands only reach ~0.28-0.30 m ahead of the pelvis). Commanded inward near the midline at small x (0.16-0.18 m), the hands stall near x ~ 0.02-0.10 m while staying wide at |y| ≈ 0.26-0.29 m, and moving hands inward while lowering causes hip-wrist or shoulder-torso self-contact. Never cap forward hand x commands to a small margin above measured hand x (which deadlocks extension), keep hands outside the hips while squatting down, cap repeated stalled squat attempts so the policy can recover, and prefer standing body/leg contact when permitted.
*Not tested: Shallower squats (squat_height 0.65-0.72 m), kneeling posture, wider (|y| >= 0.20 m) or higher (z >= -0.05 m) hand targets while squatting, and whether removing the measured-x hand throttle alone makes deep-squat hand pushing succeed. Seen with: BEFORE's squat-and-hand-push cycles attempting to push a 0.70 m tall box from behind at pelvis height 0.54-0.60 m. Seen in 1 start policy across 1 task.*

**[PU26] Stopping.** When pushing something to move into a small target region (around 0.10 m radius) where it must remain settled, and post-stop base coasting (0.13-0.58 m) or in-place turning near the object can bump it back out: Add a global guard across all active standing modes that immediately commands zero base velocity and enters a settle stage as soon as the object enters the target margin—without waiting for robot or object speed to drop first. Inside that margin, freeze the commanded heading to the robot's current yaw instead of tracking the rapidly shifting bearing to the target, and end active pushes early using a velocity-lead prediction of how far the object will slide.
```python
if mode not in ('HOLD', 'SETTLE') and posture == 'stand':
    if dist_to_target <= margin:
        set_mode('SETTLE')
# Inside SETTLE:
base_vel = [0.0, 0.0]
heading = ryaw if dist_to_target <= hold_radius else bearing_to_target
# Inside PUSH:
pred_dist = dist_to_target - 0.16 * max(0.0, obj_vel_toward_target)
if dist_to_target <= stop_d or pred_dist <= stop_pred:
    base_vel = [0.0, 0.0]
    set_mode('SETTLE')
```
*Not tested: Very low-friction or much heavier objects with longer coasting distances, or sloped surfaces where an object drifts after stopping. Seen with: Stopping and holding the sliding box inside the 0.10 m goal radius after a walking push. Seen in 1 start policy across 1 task.*

**[PU27] Stopping.** When using walking contact from close range (within ~0.30 m) to position a sliding item into a small target region (around 0.10 m radius) where lower-body contact is allowed, given the 0.40 m/s minimum walking speed, base coasting, and item sliding: Stay standing and use dedicated minimum-speed walking nudges (~0.40-0.42 m/s with tight lateral alignment) instead of switching to a static low-posture hand push. Command zero base velocity immediately as soon as the moved item's friction-predicted stopping position enters the target, it starts sliding near the target (> ~0.10-0.20 m/s), or a small close-range displacement (> ~0.035-0.085 m) is reached. Wait in a settle stage until both robot (< ~0.08-0.12 m/s) and item (< ~0.03-0.04 m/s) come nearly to rest before holding, nudging again, or orbiting around; if a push ends too close to or stalled against the item's rear extent, back straight away radially before orbiting.
```python
stop_scale = item_speed / 8.0 if item_speed > 1e-4 else 0.0
pos_stop = item_pos + item_vel * stop_scale
dist_stop = norm2(target_pos - pos_stop)
if (dist_stop <= 0.082 or proj_stop <= 0.055
        or (dist_target <= 0.18 and item_speed > 0.11)
        or (moved >= max(0.035, start_dist - 0.065) and dist_target <= 0.22)):
    vx_cmd, vy_cmd = 0.0, 0.0
    set_phase('STOP_CHECK')
elif s < r_extent + 0.06:
    vx_cmd, vy_cmd = 0.0, 0.0
    set_phase('BACK_OFF')
# In STOP_CHECK: wait until item_speed < 0.03 and robot_speed < 0.08
```
*Not tested: Hand-only manipulation tasks, much lighter or lower-friction items or tighter target radii where minimum-speed coasting impulses still cause repeated overshoots, cluttered spaces blocking orbiting, and squat fallback branches. Seen with: Final walk-nudge positioning of a 3 kg sliding box from 0.215 m away into a 0.10 m goal radius, plus radial back-off after earlier pushes. Seen in 1 start policy across 1 task.*

**[PU28] Contact force.** When using walking contact to push a tall, freestanding object to move whose top is near the robot's standing pelvis height (~0.78 m) and whose sliding force (~12 N) is much smaller than the momentum impact of a fast-walking base: Keep commanded push speeds near the walker's lower bound (0.40-0.46 m/s rather than >=0.50 m/s), require tighter heading alignment before entering and while continuing a push (~0.22 rad entry, ~0.42 rad abort), reduce lateral steering gains when close to the object, and pause base motion if the object's centre height rises (indicating rocking/tilting) so it settles flat before pushing again.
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
*Not tested: Objects much taller or lighter that might tip even at 0.40 m/s, and standalone recovery effect of the height-based tilt pause (not triggered when tilt stayed small). Seen with: Walking pushes against the 0.40 x 0.40 x 0.70 m, 3 kg box where pelvis/hip contacts at high coasting speed tipped the box over. Seen in 1 start policy across 1 task.*

**[PU29] Contact force.** When sliding a floor-standing object across the floor that requires substantial push force (~12 N or more) into a target zone and any body contact with the object is permitted: Stay standing with arms held high and wide out of the way (e.g., [0.15..0.18, +-0.28..0.29, 0.22] m in the pelvis frame) and use walking pushes (legs, hips, and pelvis) all the way through final positioning rather than switching to stationary squat hand-pushes. Slow to minimum walking speed (~0.40 m/s) within ~0.4-0.6 m of the target and command a stop a coasting margin (~0.18-0.22 m predicted remaining distance) early so stopping coast delivers the object, reserving stationary squat hand-pushes only as a last-resort fallback.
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
*Not tested: Hand-only contact tasks, fragile/low/easily tipped objects or much heavier objects, cluttered spaces restricting walking clearance, and verifying the squat fallback or closing residual ~0.16-0.26 m shortfalls without overshooting. Seen with: Pushing a 3 kg box (0.40 x 0.40 x 0.70 m) across the floor to a goal marker within 0.10 m. Seen in 1 start policy across 1 task.*

**[PU30] Sequencing.** When a state machine alternates between a go-around/orbit stage and a close-approach/alignment stage behind something to move whose close staging point lies inside the obstacle-avoidance clearance radius, and transitions output zero velocity and reset stage timers: Evaluate obstacle-clearance guards in both modes against a single shared outer staging point placed strictly outside the clearance radius (~0.55 m behind the item's surface)—or test blocking strictly on the forward interior of the segment—rather than against the close staging target. Separate exit and re-entry guards with explicit non-overlapping hysteresis margins (~0.07-0.10 m on longitudinal position and radial/segment clearance), stage through the wider ~0.55 m standoff until laterally aligned before stepping in, command the new stage's velocity immediately on transition, and include a mode timeout to advance to a fallback.
```python
def path_blocked(rx, ry, tx, ty, ox, oy, thresh):
    dx, dy = tx - rx, ty - ry
    l2 = dx * dx + dy * dy
    if l2 < 1e-9:
        return False
    proj = ((ox - rx) * dx + (oy - ry) * dy) / l2
    if proj <= 0.0:  # obstacle is behind travel direction
        return False
    tc = 1.0 if proj > 1.0 else proj
    return math.hypot(ox - (rx + tc * dx), oy - (ry + tc * dy)) < thresh

# Shared safe_stage at dist = obj_ext + safe_gap > exit_clear > enter_clear
# GO_AROUND -> APPROACH: behind_ok and not path_blocked(rx, ry, sx, sy, ox, oy, exit_clear)
# APPROACH  -> GO_AROUND: not behind_ok or path_blocked(rx, ry, sx, sy, ox, oy, enter_clear)
```
*Not tested: Cluttered environments with additional obstacles or narrow passages around the outer staging point, preventing unrelated post-approach fine-positioning timeouts, or kneeling/tipping failures. Seen with: Orbiting around a 0.40 x 0.40 x 0.70 m box to realign behind it for a close squat push after overshooting the goal. Seen in 1 start policy across 1 task.*

**[PU31] Reach.** When extending a hand forward near full reach (x ~ 0.35-0.40 m in the pelvis frame) to press something to touch, where the measured hand point sits 4-8 cm above the commanded pelvis-frame z while the contacting fingers sit below/beyond it: Do not close an integral feedback loop on (target_pos - measured_hand_point) in y/z during the push, because it drives the commanded z downward and pulls the contacting fingers off the target. Command the target's nominal pelvis-frame (y, z) steadily while ramping x, and only step through small discrete (y, z) offsets if the push stalls without effect.
```python
# Command nominal target (y, z) in pelvis frame; no integral hand-point error
search_offsets = ((0.0, 0.0), (0.0, 0.03), (0.0, -0.03), (0.03, 0.0), (-0.03, 0.0))
off_y, off_z = search_offsets[search_idx]
tgt_hand = clamp_hand(hand, push_x, target_y_pelvis + off_y, target_z_pelvis + off_z)
```
*Not tested: Very small targets where steady-state hand tracking error exceeds target size, or low targets requiring squat/kneel postures. Seen with: Pressing a standing-height button at z=0.86 m: BEFORE's integral feedback saw left_hand_z at 0.90-0.92 m and drove a_left[2] down from 0.07 to -0.04 (dropping button travel to 0.0 mm except when dither bumped z back up); AFTER held a_left[2]=0.07 steady and pressed cleanly despite measured left_hand_z=0.94 m. Seen in 1 start policy across 1 task.*

**[PU32] Clearance.** When walking around something to avoid with a base that is about 0.50 m wide and coasts up to ~0.5 m after stopping or reversing: Plan routes with clearance well above the robot's half-width (about 0.60-0.72 m when space permits), slow to 0.40-0.55 m/s near corners and things to avoid, evaluate line-of-sight shortcuts and velocity-filter braking at a coast-predicted position (pos + ~0.35-0.45 * vel) rather than only current position, and fall back to sliding tangentially at 0.40 m/s along the closer boundary when repulsion cancels the desired velocity instead of commanding zero velocity.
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
*Not tested: Narrow passages tighter than ~0.60 m, dynamic things to avoid, and idle-mode hand brushes with a surface adjacent to something to touch. Seen with: Navigating around a wall placed between the robot and a panel with a button. Seen in 1 start policy across 1 task.*

**[PU33] Stopping (robot fact).** When Stopping the robot near something to avoid or inside a narrow positioning band (~0.05-0.15 m) after walking at slow speed (~0.28-0.40 m/s): Model stopping coast with a near-constant baseline distance (~0.35 m, adapted online from observed stops within ~0.22-0.48 m) plus only a small slope above minimum walking speed, rather than a linear tau*speed term. Ramp predicted coast to zero below ~0.08 m/s and gate braking triggers on actually moving (speed along travel > ~0.10-0.12 m/s after >= 0.15 s) so braking never fires from rest and stalls the robot.
```python
def predict_coast(speed, d_coast):
    if speed < 0.08:
        return 0.0
    frac = min(1.0, (speed - 0.08) / 0.22)
    return frac * d_coast + 0.12 * max(0.0, speed - 0.40)

# Gate braking on actual motion:
d_coast_pred = predict_coast(speed, d_coast)
should_brake = (
    (t_move >= 0.15 and v_along > 0.12 and rem_along <= d_coast_pred)
    or (v_inward > 0.10 and d_to_obstacle - d_coast_pred * (v_inward / max(speed, 1e-3)) <= d_min_safe)
)
```
*Not tested: Turning while braking, high-speed obstacle grazing, surfaces with different friction, or preventing slow multi-hop convergence. Seen with: Walking up to a panel to press a low button without colliding: BEFORE used tau*v (predicting ~0.10 m at 0.40 m/s) and coasted into the panel on all 10 layouts; rejected Attempt 3 braked from rest and stalled for 45 s; AFTER used baseline d_coast=0.35 with motion-gated braking. Seen in 1 start policy across 1 task.*

**[PU34] Stopping.** When Approaching a target mounted on or near something to avoid at walking speed (>=0.4 m/s), especially when arriving at a different heading than the final facing direction: Command zero velocity early using a coasting lookahead (at least pos + 0.40 * vel, braking ~0.45-0.60 m from the obstacle face), wait for the base to settle, and rotate in place to within ~0.35 rad of the final heading before stepping into close range (<0.5 m).
```python
p_stop = pos + 0.40 * vel
d_stop = float(np.dot(p_stop - target_pos, surface_normal))
if dist_wp < 0.42 or (dist_wp < 0.60 and d_stop <= d_stance + 0.04):
    base_vel = [0.0, 0.0]
    # Enter close-range alignment in SETTLE mode
elif abs(yaw_err) > 0.35 and d_actual < d_stance + 0.20:
    base_vel = [0.0, 0.0]  # Turn in place before stepping closer
```
*Not tested: Full-speed (~0.8 m/s) approaches and eliminating all coasting contacts when 0.40 s lookahead is shorter than actual coast. Seen with: Approaching a panel-mounted button sideways after exiting the gate gap and turning to face the panel. Seen in 1 start policy across 1 task.*

**[PU35] Reach.** When reaching with a hand toward something to touch while squatting or kneeling, the pelvis tilts forward by 13-18 deg (not reported directly as scalar pitch/roll in the observation), so converting world-frame hand targets into the pelvis frame using only scalar yaw introduces ~0.10 m vertical error at ~0.40 m reach: Reconstruct the full 3D world-to-pelvis rotation matrix from the observed world and pelvis coordinates of both hands (falling back to yaw-only if the two vectors are short or nearly collinear), and transform world-frame hand targets with that 3D rotation while holding heading fixed during lowering and reaching.
```python
lh_w = left_hand_world - pelvis_pos
rh_w = right_hand_world - pelvis_pos
cr_w, cr_p = np.cross(lh_w, rh_w), np.cross(lh_p, rh_p)
if np.linalg.norm(cr_w) > 0.015 and np.linalg.norm(cr_p) > 0.015:
    e1_w = lh_w / np.linalg.norm(lh_w)
    e3_w = cr_w / np.linalg.norm(cr_w)
    e2_w = np.cross(e3_w, e1_w)
    e1_p = lh_p / np.linalg.norm(lh_p)
    e3_p = cr_p / np.linalg.norm(cr_p)
    e2_p = np.cross(e3_p, e1_p)
    R_w2p = np.column_stack((e1_p, e2_p, e3_p)) @ np.column_stack((e1_w, e2_w, e3_w)).T
else:
    R_w2p = R_yaw
cmd_pelvis = R_w2p @ (target_world - pelvis_pos)
```
*Not tested: High reaches above pelvis height or poses where both arms are nearly collinear; does not by itself eliminate all no-press contacts, timeouts, or hand-to-obstacle collisions during kneeling retries. Seen with: Reaching forward in a squat (tilt 13-16 deg, pelvis z=0.58-0.61 m) to press a low button at z=0.52 m mounted on a panel. Seen in 1 start policy across 1 task.*

**[PU41] Posture.** When the robot must lower into a squat to touch something below standing hand reach (~0.42-0.63 m above the floor), because the robot cannot walk while squatting and lowering into a squat shifts the pelvis ~0.10-0.14 m backward and pitches it forward ~10-17 deg (more in deeper squats), pushing targets beyond the 0.40 m forward hand reach and tilting pelvis-frame z targets: Choose a squat pelvis height just low enough for the target to sit comfortably inside the hand's downward pelvis-frame workspace (e.g. target_z + ~0.11 m, clamped to [0.57, 0.72] m) instead of bottoming out at 0.57 m; pre-position the standing base closer to the target by the expected backward squat shift (~0.05-0.13 m, increasing with squat depth, while respecting obstacle clearance) before squatting; and estimate pelvis pitch from the measured world-vs-pelvis hand vectors to rotate world hand targets into the tilted pelvis frame. If a squat reach still falls short, stand up and step closer relative to the actual pre-squat standing distance.
```python
squat_h = float(np.clip(target_z + 0.11, 0.57, 0.72))
est_shift = 0.05 + 0.08 * (0.72 - squat_h) / 0.15
d_stand = max(0.37 - est_shift, min_obs_clear - target_protrusion)
# Estimate pelvis pitch theta from measured world vs pelvis hand vectors:
v_yaw = world_to_pelvis_yaw(world_target - pelvis_pos, yaw)
c, s = math.cos(theta), math.sin(theta)
cmd_pelvis = np.array([v_yaw[0]*c - v_yaw[2]*s, v_yaw[1], v_yaw[0]*s + v_yaw[2]*c])
```
*Not tested: Targets low enough to require kneeling (< ~0.40 m above the floor), sustained high-force pushing while squatting, and preventing hand-obstacle contacts during reaching/retracting. Seen with: Squatting to press a low button at z=0.52 m mounted on a panel. Seen in 1 start policy across 1 task.*

**[PU42] Balance.** When navigating around an obstacle or reposition arc that requires a large heading change (e.g., remaining detour angle > 0.9 rad or heading error > 0.45 rad relative to the body yaw): Point the commanded heading toward the travel waypoint during the large detour rather than snapping immediately to the final task heading, and cap the commanded walking speed to the minimum stable walking speed (0.40 m/s) whenever the heading error exceeds ~0.45 rad.
```python
if orbiting and ang_rem > 0.9 and dist_to_wp > 0.25:
    heading = math.atan2(to_wp[1], to_wp[0])
else:
    heading = final_heading

heading_err = _wrap_angle(heading - rob_yaw)
if abs(heading_err) > 0.45:
    speed = 0.40
```
*Not tested: Navigating narrow passages or tight obstacles where turning to face the waypoint could sweep the arms/body into side obstacles. Seen with: Orbiting ~180 deg around a box to reach the opposite staging point to push it toward a goal. Seen in 1 start policy across 1 task.*

**[PU43] Sequencing.** When using a velocity-predictive stopping threshold (margin + k * forward_speed) to compensate for stopping coast in a walk-then-stop state machine while only slightly outside the target tolerance: Gate the predictive stop condition on actual forward motion above stance-sway noise (e.g., robot forward speed > 0.12 m/s or moved-object speed > 0.05 m/s), and track whether a walk cycle moved the target object; if a cycle stopped with no progress, disable the robot-velocity pre-stop on the next cycle until the object itself moves or enters the tolerance.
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

### What reduced collisions, balance losses or falls (did not by itself complete the task)

**[PU36] Clearance (robot fact).** When walking, reversing, or turning near obstacles to avoid or through a narrow passage (width close to the robot's ~0.50 m standing body width) with both hand targets set to None, the uncommanded hanging arms do not stay within the torso width: they swing 0.31-0.48 m horizontally from the pelvis (up to ~0.40 m forward along pelvis +x and up to ~1.0 m high during reversals), causing arm and hand collisions even when the pelvis has ~0.19 m clearance: Command both hands to an explicit compact tucked pose in the pelvis frame (e.g. [0.15, 0.22, -0.12] and [0.15, -0.22, -0.12]) during all non-reaching phases, overriding a hand target only when actively reaching for something to touch or move. This pins measured hands to ~0.10-0.15 m along pelvis +x and ~0.25 m laterally (~0.25-0.30 m planar distance from the pelvis) across walking and reversals and removes arm-swing collisions; note plainly that this reduced unsafe collision episodes (8/8 to 4/8) but did not by itself complete the task (0/8 clean successes).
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
*Not tested: Does not prevent lower-body (leg/foot) collisions in narrow passages, arm brushes during active reaching, or ensure passage traversal / task completion; kneeling tuck height was not exercised. Seen with: Traversing the 0.55 m wall/gate gap sideways and stopping/turning near the button panel. Seen in 1 start policy across 1 task.*

**[PU37] Clearance.** When aborting a misaligned approach and retreating within ~0.2-0.75 m of a narrow passage between obstacles to avoid (width close to the robot's ~0.50 m body width), where the robot has already aligned into its narrow sideways profile: Use a dedicated retreat stage that commands omnidirectional backward base velocity while keeping the narrow-profile sideways heading locked (never turning body heading toward the retreat velocity direction) and hands tucked until the pelvis is at least ~1.0 m clear of the passage face, adding obstacle repulsion while staging. This reduced pre-entry turning-induced arm and hand collisions, though by itself it did not reliably cross the passage or complete the task.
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
*Not tested: Does not by itself complete the task or prevent foot, arm, or torso collisions while actually traversing a ~0.55 m passage, nor repeated abort-and-retreat timeouts when lateral centering fails; retreats with another obstacle directly behind the robot were not tested. Seen with: Aborting a misaligned sideways entry into the 0.55 m gate gap and backing away to retry. Seen in 1 start policy across 1 task.*

**[PU38] Clearance.** When Moving through a narrow passage (about 1.1x standing body width with hanging arms) bounded on both sides by obstacles to avoid: Traverse sideways (heading parallel to the passage sides rather than facing forward with arms tucked in front) from a pre-passage alignment standoff well back from the entrance (~0.85 m beyond the passage edge), finish large heading rotations (>0.22 rad) in place before fine lateral positioning, and use gentle, low-pass-filtered lateral centering feedback during traversal (lower proportional gain near centre, light filtered velocity damping, small integral trim, and a ~2 cm fore-aft pelvis offset) so lateral commands do not oscillate and swing the hanging arms into the sides. This reduced passage collisions substantially, though it did not by itself complete the task reliably.
```python
t_err_c = t_err - t_bias
t_vel_filt = 0.75 * t_vel_filt + 0.25 * t_vel
if abs(t_err_c) < 0.12:
    t_int = float(np.clip(t_int - 0.03 * t_err_c, -0.07, 0.07))
kp_t = 1.35 if abs(t_err_c) < 0.07 else 1.90
v_t = float(np.clip(-kp_t * t_err_c - 0.15 * t_vel_filt + t_int, -0.24, 0.24))
base_vel = 0.43 * passage_n + v_t * passage_t
```
*Not tested: Passages narrower than ~1.1x body width, faster crossings, or eliminating all foot and arm contacts when off centre. Seen with: Crossing the 0.55 m gap between the two gate slabs. Seen in 1 start policy across 1 task.*

**[PU39] Speed (robot fact).** When Making a small base position adjustment (around 0.07-0.14 m) from near standstill (speed < 0.06 m/s) by pulsing the minimum walking speed (0.40 m/s) with settle pauses (>=0.45 s) between pulses: Do not cap minimum-speed (0.40 m/s) pulses from standstill at <=0.36-0.40 s: that pulse duration can fail to initiate a step at all (pelvis speed stays <=0.06 m/s with zero net displacement), deadlocking the robot until timeout. Hold the command longer (at least ~0.48-0.50 s) or escalate pulse duration/speed until measurable pelvis motion occurs. In this revision, conservative pulse-and-settle positioning avoided collisions in one case only by stalling before the passage and timing out.
```python
if moved_since_last_pulse < 0.015:
    pulse_limit = min(0.80, pulse_limit + 0.12)
else:
    pulse_limit = max(0.48, base_pulse_for(dist))
```
*Not tested: Short pulses at higher commanded speeds (> 0.40 m/s) from standstill, or whether step-initiation latency differs between forward, backward, and sideways walking. Seen with: Fine lateral alignment in ALIGN_GAP before entering the narrow gate gap in Pair 2 AFTER (and repeated zero-progress pulses at t=2.00-4.00 in Pair 1 AFTER and t=15.70-19.70 in Pair 1 BEFORE). Seen in 1 start policy across 1 task.*

**[PU40] Speed.** When Centering laterally onto a narrow passage axis while walking forward toward it, given the controller's ~0.40 m/s minimum non-zero walking speed clamp: Keep the commanded forward velocity component at or above the minimum walking speed (~0.42-0.44 m/s) and pair it with bounded, velocity-damped lateral corrections (e.g., capped around +-0.22-0.35 m/s) rather than slowing the forward component below 0.40 m/s when off-centre—otherwise minimum-speed rescaling amplifies small lateral commands into abrupt ~0.40 m/s sideways lunges, overshoots, and zigzagging. This reduced oscillation-driven collisions in some cases, though by itself it did not reliably cross the passage or complete the task.
```python
# Keep forward speed >= min walk speed (~0.42 m/s) so min-speed
# clamping never amplifies the lateral correction v_w.
v_w = clamp(-1.0 * w_err - 0.55 * vel_w, -0.22, 0.22)
v_n = 0.44
base_vel = clamp_walk_vel(v_n * n_hat + v_w * w_hat, 0.42, 0.50)
```
*Not tested: Did not by itself solve passage entry or prevent foot/arm/torso contacts when crossing off-centre; large initial lateral offsets close to the passage without runway space were not tested. Seen with: Pre-gap lateral centering in PASS_GAP while approaching the 0.55 m gap between the two wall slabs. Seen in 1 start policy across 1 task.*

### Lessons that disagree
- PU18, PU31: PU18 closes y/z PI/I feedback on measured hand-point error with a downward z-bias (-0.03 to -0.04 m) during standing forward pushes because the palm lands 4-7 cm high, whereas PU31 advises against any y/z integral feedback on measured hand-point error because the contacting fingers sit below the palm and driving z down pulls them off target.
- PU13, PU31: PU13 aligns standing forward reaches using closed-loop P/PI feedback on measured hand-point y/z error (clamped to +-0.12-0.14 m), whereas PU31 advises commanding nominal pelvis-frame (y, z) steadily without hand-point integral feedback and using discrete offset steps only if stalled.
- PU33, PU01: PU33 (and PU04) states that slow-walking stopping coast has a near-constant ~0.35 m baseline and warns against a purely linear tau*v lookahead, whereas PU01 triggers braking with a purely linear velocity lookahead (pos + k * vel).
- PU03, PU21: PU21 recommends short step-capped 1-4 tick (0.1-0.4 s) velocity pulses at 0.40 m/s for close-range approach, whereas PU03 (along with PU39, PU22, another lesson, PU14) warns that fixed 0.1-0.4 s pulses fail to overcome gait-startup lag and stall.
- PU17, PU03: PU17 forbids short straight-in forward adjustments within one coasting length (~0.45-0.85 m) of an obstacle and backs out to a ~0.75-1.15 m runway instead, whereas PU03 (and PU21) takes short close-range forward steps directly toward the target.
