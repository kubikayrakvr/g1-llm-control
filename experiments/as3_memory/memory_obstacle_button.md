## Experience memory: lessons about this robot from earlier tasks
Each lesson comes from policy revisions that measurably helped on a different task with the same robot. They are about the robot, not about your task: use those that apply.

### What made tasks succeed

**[OB01] Stopping.** When walking at >= 0.40 m/s toward a stopping or staging pose near something to avoid or something to move, where commanding a stop only on current position or a short (<= 0.2 s) lookahead—or within a narrow two-sided predicted band—causes the base to coast 0.13–0.58 m over ~0.8–2.5 s into overshoot or unwanted contact: Use a one-sided velocity-projected braking condition (pos + k * lin_vel, with lookahead k typically ~0.35–0.78 s during minimum-speed ~0.40 m/s final approaches and ~0.25–0.45 s during transit/staging, or a smoothed closing-velocity margin ~0.52 * v_ema) to command zero velocity early whenever predicted arrival reaches the target or predicted clearance crosses the minimum safe standoff. Also evaluate reactive obstacle repulsion and velocity shielding at both current and ~0.35–0.45 s projected positions, stripping inward velocity when moving toward something to avoid. Stop and settle before rotating in place into close range (< ~0.5 m), cap short repositioning steps (< 0.24 m) once velocity along the step reaches ~0.14–0.22 m/s, and back out to a safe staging distance (~0.68–0.72 m) if the base ends up too close.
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
*Not tested: High-speed approaches (> 0.6–0.8 m/s) right up to obstacles, moving obstacles, tight passages, and gait-phase coast variability (even linear 0.35–0.78 s lookaheads occasionally under-predicted long ~0.40–0.45 m coasts or needed retry steps, and did not eliminate slow maneuvering or post-stop hand contacts). Seen with: Coarse APPROACH to the staging point behind the box before WALK_PUSH in BEFORE vs AFTER. Seen in 6 start policies across 4 tasks.*

**[OB02] Reach.** When standing still or lowering into a squat/kneel to reach and push something to touch mounted on or near something to avoid, where maintaining safe base clearance (~0.30–0.44 m standing, or ~0.40–0.51 m after the ~0.06–0.16 m backward squat pelvis shift) leaves a straight-on reach near or beyond the pelvis-frame forward hand clamp (x <= 0.40 m, with 1–4 cm forward tracking lag and required push travel): Angle the body heading away from the active arm (typically ~0.18–0.56 rad while standing, and up to ~0.44–0.80 rad while squatting) so the active shoulder leads toward the target and places it near the shoulder's lateral offset (|y| roughly 0.10–0.31 m in the pelvis frame), exploiting the box-clamped workspace corner (up to ~0.46 m along the surface normal) without moving the pelvis closer to what must be avoided. Search over both hands and stationary yaw offsets before extending (and before lowering posture), requiring both the contact face (e.g., x <= 0.35–0.365 m) and push-through point (e.g., x <= 0.385–0.388 m after predicting any squat shift and compensating pelvis pitch) to stay inside the workspace while verifying obstacle clearance for the torso, shoulders (~0.21 m lateral), idle hand (~0.11–0.22 m clearance), and knees when squatting. Drive the hand along the world surface normal (ray-clamping in squats) and retract close to the torso before releasing. During a standing press, if commanded x still nears 0.40 m (>= 0.394–0.398 m), nudge heading further in place (0.04–0.12 rad increments up to ~0.42–0.56 rad, subject to shoulder clearance) before walking closer; on retry after failure, either allow full 0.40 m reach or tighten stance acceptance so the robot actually steps closer.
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
*Not tested: Lateral obstacles blocking an angled/offset stance, two-handed manipulation, higher contact forces (> 2 N), dynamic yaw nudges while squatting or kneeling, and kneeling heights (< ~0.39 m); remaining failures across evaluations still included occasional timeouts, incomplete press depth, leading-leg contacts, and light post-contact or idle-hand brushes. Seen with: Pressing a button mounted on a panel that must not be touched. Seen in 5 start policies across 2 tasks.*

**[OB03] Posture (robot fact).** When standing upright (pelvis z ~ 0.78–0.79 m) and lowering into a squat (pelvis z ~ 0.58–0.63 m) to reach or push something low ahead of the robot (including near something to avoid): Account for the pelvis shifting horizontally backward by ~0.07–0.12 m along the robot's heading (~0.5 × height drop, larger in deeper squats) during the stand-to-squat transition—and forward again on rising—while the knees bend forward. Evaluate hand reachability (keeping both contact and ~0.06 m push-through inside x <= 0.40 m) from the predicted post-squat pelvis pose (p_stand - shift * [cos(yaw), sin(yaw)]) while verifying body, shoulder (|y| ~ 0.20 m, clearance >= ~0.15 m), and forward-knee clearance (>= ~0.22 m standing) at both standing and lowered poses. Stage ~0.08–0.12 m closer while standing or use oblique body headings (up to ~1.0 rad from facing the target) so the backward shift pulls less away from the surface and the active hand uses the workspace diagonal (~0.47 m vs ~0.38 m straight ahead). Update the shift estimate online from measured post-squat displacement, keep both hands tucked during transitions instead of hanging or switching to a kneel, and if post-squat hand x still saturates near 0.40 m without reaching, stand up, reduce the standing target distance, and reposition closer.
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
*Not tested: Horizontal pelvis shift during kneeling (z ~ 0.49 m, where kneeling at ~0.35 m standoff caused uncontrolled forward arm/leg sweep), shallow squats near z = 0.72 m, targets below ~0.42 m that genuinely require kneeling, two-handed reaches that preclude oblique headings, and sufficient push force near the edge of the diagonal workspace. Seen with: Squatting in front of a panel to reach and press a button mounted at z=0.52 m. Seen in 3 start policies across 2 tasks.*

**[OB04] Clearance.** When walking, turning, or backing up within ~0.8–0.9 m of something to avoid or through a narrow passage to get through (width ~0.55 m, close to the robot's ~0.50 m body width), where leaving both hand targets as None allows hanging arms to swing 0.30–0.45 m out from the pelvis: Explicitly command both hands to compact pelvis-frame tuck targets close to the torso (around [0.15, ±0.21–0.22, -0.15 to -0.08] m) whenever walking, turning, or maneuvering near something to avoid or through a narrow passage. Wait until measured hand x-positions retract below ~0.20 m before entering a tight passage, keep the inactive hand tucked while reaching with the other hand, and slew the active hand smoothly back to the tucked pose before moving or changing posture.
```python
TUCK_L = [0.15, 0.22, -0.12]
TUCK_R = [0.15, -0.22, -0.12]
if min_obstacle_dist < 0.85 or in_passage_phase:
    left_hand, right_hand = list(TUCK_L), list(TUCK_R)
# Wait for hands to retract before entering a tight passage:
hands_tucked = max(lh_pelvis[0], rh_pelvis[0]) < 0.20 or t_in_phase > 0.9
```
*Not tested: Does not prevent foot, leg, torso, or upper-arm collisions when the pelvis drifts off-centre (e.g., 0.06–0.17 m) inside a tight passage, nor contacts from snapping an extended hand directly to tuck without slewing; walking speeds above ~0.65 m/s and carrying/pushing something to move with tucked hands were not tested, and occasional wrist-to-torso self-contacts occurred during cross-body transitions. Seen with: Maneuvering near and pressing a button on a forbidden panel. Seen in 3 start policies across 2 tasks.*

**[OB05] Clearance.** When transitioning between standing and squatting or kneeling (or retracting an arm) close to something to move or something to avoid (within ~0.30–0.45 m / arm reach in front of the pelvis), where leaving hand targets unset (None) lets passive arms swing 0.36–0.49 m forward as the torso pitches: Before lowering posture, command both hands to an explicit retracted pelvis-frame tuck pose (e.g., [0.15, ±0.22, 0.00] m for tight clearance or [0.15, ±0.28, -0.10] m for wider torso clearance) and wait until measured hand x < 0.20 m. Hold both hands tucked throughout lowering and standing up, keep the inactive hand tucked while the other arm acts, and slew active hand targets smoothly (<= 0.04–0.05 m per 0.1 s step) out to the target and back to tuck before standing up.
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
*Not tested: Tight lateral clearance where y = ±0.28 m could brush side obstacles, walking transit clearance, tipping of a pushed movable object, or preventing the active hand from brushing a surface immediately behind something to touch after pushing past it. Seen with: Squatting down and standing up close behind a box before and after a two-handed squat push. Seen in 2 start policies across 2 tasks.*

**[OB06] Stopping.** When moving from transit into a tight standing standoff (~0.25–0.40 m) directly in front of something to touch mounted on or near something to avoid, where the 0.40 m/s minimum walking speed can overshoot and coast 0.13–0.58 m while fixed brief pulses (~0.2 s) can fail to overcome gait startup inertia and stall: Use a two-regime approach: during continuous walking (beyond ~0.55–0.85 m), pause to align heading and brake early using a ~0.36–0.40 m distance buffer or ~0.55–0.60 s inward velocity lookahead so coasting finishes short of the target. Within close range (<= ~0.22–0.55 m), step from a standstill using settled minimum-speed (~0.40–0.42 m/s) pulses bounded by duration (~0.25–0.90 s, scaled to remaining distance), cutting the pulse early as soon as a velocity-predicted stop reaches the target, measured inward speed hits a low cap (~0.14–0.34 m/s, tighter when closer), or a clearance barrier triggers, followed by a full settle wait (~0.85 s or until settled). Measure net progress after each settle and adapt pulse duration/velocity cap upward if progress is < ~0.03 m (and shorten on overshoot), while avoiding tight lateral centering when the target is already within one hand's lateral reach (~0.22 m).
```python
if not short_pulse:
    if rem_along <= 0.40 or (moving_in and d_clear - 0.55 * v_in <= d_clear_des + 0.02):
        vx, vy = 0.0, 0.0; sub = 'settle'
else:
    t_pulse = float(np.clip(0.36 + 0.80 * want_dist + pulse_bias, 0.42, 0.90))
    early = (v_along > 0.22 and rem_pulse <= 0.24) or (v_along > 0.34 and rem_pulse <= 0.34)
    if sub_elapsed >= t_pulse or early or (moving_in and d_clear - 0.55 * v_in <= d_clear_des):
        vx, vy = 0.0, 0.0; sub = 'settle'
# After settling:
if actual_move < 0.03: pulse_bias = min(0.30, pulse_bias + 0.08)
elif actual_move > want_dist + 0.09: pulse_bias = max(-0.12, pulse_bias - 0.07)
```
*Not tested: Narrow passages without pre-approach standoff room, medium/high-speed transit collisions near obstacles, moving targets, and post-stop hand contacts during squatting or reaching. Seen with: Approaching the button panel after placing the box on the goal. Seen in 2 start policies across 2 tasks.*

**[OB07] Contact force.** When using walking contact to push a tall, freestanding, tippable movable object across the floor whose top is near hanging-hand or standing pelvis height (~0.55–0.78 m) and whose sliding force (~12 N) is much smaller than the momentum impact of a fast-walking base: Keep commanded push speeds near the walker's lower bound (0.40–0.46 m/s rather than >= 0.50 m/s) to avoid impulsive tipping kicks, and before contact and throughout pushing and settling lift both hands above the object's top (e.g., pelvis-frame [0.15, ±0.26, 0.18] m, ~0.85–0.90 m floor height) so the arms do not strike high on the object. Require tighter heading alignment before entering and while continuing a push (~0.22 rad entry, ~0.42 rad abort), reduce lateral steering gains when close to the object, and pause base motion if the object's centre height rises (indicating rocking/tilting) so it settles flat before pushing again.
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
*Not tested: Objects taller than raised hand height (~0.90 m) or much lighter/more top-heavy objects (one layout still tipped even at minimum speed); the standalone recovery effect of the tilt-pause branch was not exercised in traces. Seen with: Pushing the 0.40 x 0.40 x 0.70 m, 3 kg box to the green goal marker on the floor. Seen in 2 start policies across 2 tasks.*

**[OB08] Reach.** When reaching forward with a hand to press or push something to touch that requires inward travel (~10 mm) and contact force (~2 N) while avoiding a surrounding surface, given the 0.40 m forward pelvis-frame hand-target clamp and 1–4 cm forward reach lag: Position the pelvis closer than the 0.40 m x-clamp—around 0.29–0.34 m from the contact surface when standing (and ~0.34 m squatting, ~0.36 m kneeling) rather than >= 0.36–0.41 m—so the command retains ~0.05–0.11 m of forward headroom for tracking lag and inward push travel. Choose whichever hand matches the target's pelvis-frame lateral sign after the base stops (accepting lateral offsets within ~±0.20 m) rather than shuffling sideways, command the inward hand target past the contact surface (~0.085–0.09 m deep) once aligned, and if a saturated press fails (x_cmd >= 0.399 m), tighten the upper acceptable stance distance below the previous attempt (e.g., last_d - 0.03 m) so the base actually steps closer on retry.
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
*Not tested: Standing within ~0.28–0.34 m of a surrounding surface to avoid reduces foot, leg, and hanging-hand clearance (causing approach and post-contact collisions on some layouts); squat and kneel standoff targets (0.34 m, 0.36 m) were not directly verified in traces, and some geometries still fell slightly short of full press travel. Seen with: Standing in front of a panel to press a button requiring 10 mm travel (~2 N). Seen in 2 start policies across 2 tasks.*

**[OB09] Clearance (robot fact).** When Whenever the robot lowers into a squat, holds a squat, retracts a hand while squatted, or stands back up within ~0.20–0.50 m of something to avoid—including on single 0.1 s control steps during phase transitions: Never leave both hand targets set to None while lowered or during squat transitions: with both hands None, the whole-body squat controller swings both arms 0.34–0.50 m forward of the pelvis for counterbalance, and even a single 0.1 s tick of both hands None triggers a ~0.24 m forward arm lunge and base jerk. Explicitly command compact tucked pelvis-frame hand targets (e.g., [0.15–0.18, ±0.22, -0.10 to -0.06] m, keeping measured hands ~0.11–0.18 m ahead) on every control step throughout lowering, reaching (for the idle hand), retracting (slew-limited at ~0.05–0.08 m/step), and standing up until pelvis height returns above ~0.72–0.74 m, ensuring phase transitions never skip setting hand commands.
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
*Not tested: Arm sweep during kneeling transitions (posture='kneel'), side/rear clearance when obstacles sit beside the torso at |y| ~ 0.22–0.30 m, and active-reach or post-press finger brushes against a surface right behind something to touch. Seen with: Squatting, reaching, retracting, and standing up close to a vertical panel to press a low button. Seen in 2 start policies across 1 task.*

**[OB10] Stopping.** When positioning the standing base to a precise stand-off (~0.30–0.40 m) directly in front of something to touch mounted on or near something to avoid, where the desired stand-off is smaller than the robot's 0.13–0.58 m coasting distance and even slow walking (0.27–0.40 m/s) can coast 0.32–0.39 m—nearly as far as fast walking: Stop first at a distant staging runway (~0.9–1.2 m away) to calibrate coasting before the final approach. Predict stopping distance with a conservative baseline/affine coast model (e.g., c0 + c1 * v with ~0.16–0.40 m baseline or max(0.31, 0.62 * v_along)) plus a hard obstacle-clearance guard, then measure actual stopping displacement after settling and update the coast estimate online. Before walking again to fix a small error, check whether turning in place or switching hands already makes the target reachable. Never take a short straight-in forward step toward something to avoid from within one coast length (< ~0.75–0.85 m): if too close or out of band, back straight away to full runway (~0.75–1.15 m) for a fresh calibrated approach, or take a diagonal/parallel hop whose total length is at least one coast distance (~0.40–0.45 m).
```python
coast_in = 0.04 + tau * max(0.0, v_in)
if (can_brake and d - coast_in <= d_target) or d <= d_hard_stop:
    cmd_vel = [0.0, 0.0]
    sub = 'settling'
# After settling, if no valid pose and too close for a safe run-up:
if not has_valid_pose:
    if d < 0.85:
        sub = 'backing'   # back up to d >= 1.05 m before next approach
    else:
        sub = 'moving'
# Update tau after a braking stop from moving:
if bv_norm > 0.25 and b_dist > 0.04:
    tau = max(0.28, min(0.72, 0.5 * tau + 0.5 * (b_dist - 0.04) / bv_norm))
```
*Not tested: Confined environments lacking ~0.75–1.15 m of rear backing runway or lateral space for diagonal hops, approaches > 0.5 m/s right up to obstacles, moving targets, and tight time limits where repeated backup-and-reapproach loops or narrow retry bands can time out; also does not prevent post-approach kneeling/idle arm contacts. Seen with: Approaching the panel to press the low red button without ramming feet, legs, or hands into the panel. Seen in 2 start policies across 1 task.*

**[OB11] Reach.** When positioning the base (~0.30–0.38 m away) and lowering into a squat or kneel to touch a low target (~0.5 m high) with one hand, where the pelvis tilts forward by 13–18 deg (not reported directly as scalar pitch/roll in the observation) and yaw-only world-to-pelvis conversion introduces ~0.10 m vertical error at ~0.40 m reach: Reconstruct the 3D world-to-pelvis rotation matrix or pelvis pitch angle from the observed world and pelvis coordinates of both hands (falling back to yaw-only if vectors are short or nearly collinear), and transform world-frame hand targets and errors into the tilted pelvis frame with slew-limited closed-loop tracking while holding heading fixed during lowering and reaching. Offset the base laterally by about one shoulder offset (~0.14 m, accepting 0.03–0.26 m to the active hand's side) instead of centering the torso on the target, and choose a moderate squat pelvis height (~0.08 m above the target, lowering further only if z commands saturate).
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
*Not tested: High reaches above pelvis height, nearly collinear arm configurations, very low targets requiring kneeling (< 0.37 m), and guaranteeing enough forward push travel/force near the 0.40 m x-reach limit (some touches still fell short of full actuation depth or timed out, and kneeling retries still risked hand-obstacle collisions). Seen with: Reaching forward in a squat (tilt 13-16 deg, pelvis z=0.58-0.61 m) to press a low button at z=0.52 m mounted on a panel. Seen in 2 start policies across 1 task.*

**[OB12] Stopping.** When using walking contact (~0.40–0.60 m/s) to push a sliding object to move into a small target region (~0.10 m radius) where it must remain settled, and post-stop base coasting (0.13–0.58 m over 0.4–1.1 s), object sliding, or in-place turning near the object can push or bump it past the target: Predict remaining distance to the target by subtracting the combined extra travel from both the object's own sliding deceleration and the robot base's forward stopping coast into the object (minus any current robot-to-object gap), and command zero base velocity early (~0.20–0.28 m effective remaining distance while walking at minimum speed ~0.40 m/s) so braking coast delivers the final impulse without overshooting. Add a global guard across standing modes that immediately enters a settle phase with zero base velocity as soon as the object enters the target margin—freezing heading to current yaw inside that margin—and use the same projected stop position for backing up and alignment. When aborting a push to back away, command reverse walking velocity immediately rather than sending a zero-velocity tick first.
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
*Not tested: Objects with much lower friction, higher/lower mass, or sloped surfaces that invalidate the sliding deceleration model; cases where stopping early leaves the object 0.12–0.25 m short and relies on a stationary squat fallback; and confined spaces that block orbiting to re-align. Seen with: Stopping and holding the sliding box inside the 0.10 m goal radius after a walking push. Seen in 2 start policies across 1 task.*

**[OB13] Stopping.** When approaching or making small standing base adjustments (under ~0.20–0.28 m) from a standstill in front of something to touch mounted on or near something to avoid, where the 0.40 m/s minimum walking speed, ~0.5–0.7 s gait-initiation delay, and 0.13–0.58 m stopping coast cause fixed 0.1–0.2 s pulses to produce zero motion while straight-forward steps overshoot and collide: During continuous approach, brake early using a one-sided coast-ahead check along the surface normal (~0.45–0.55 s velocity lookahead, decoupled from lateral error, plus ~0.32 s lookahead in obstacle avoidance). For small corrective steps from standstill, do not send brief 0.1–0.2 s timed pulses; instead hold the minimum 0.40 m/s command continuously until measured pelvis motion confirms a step has started (speed >= 0.12–0.20 m/s, displacement >= 0.06 m or >= 0.20 s, capped at ~0.80–0.85 s), then immediately command zero velocity and wait until settled (speed < 0.04–0.07 m/s for ~0.35–0.70 s). When the required inward advance toward something to avoid is smaller than one stride (~0.24–0.28 m), direct that single stride diagonally (forward fraction scaled to need_fwd / stride, remainder lateral) so one gait step produces only the small desired forward shift without coasting into the obstacle.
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
*Not tested: Narrow passages or cluttered areas where lateral clearance for a diagonal stride is blocked, high-speed approaches (> 0.8 m/s where a 0.45 s linear lookahead can still under-predict coasting), slopes, or preventing occasional slow maneuvering collisions. Seen with: Approaching and fine-positioning in front of a panel-mounted button after pushing a box to a goal. Seen in 2 start policies across 1 task.*

**[OB14] Speed.** When Standing still near something to avoid or something to touch and needing a small base-position correction (too close to an obstacle or slightly out of reach): Do not issue brief (0.1-0.2 s) velocity pulses—the walker has ~0.4-0.5 s startup lag before stepping and brief pulses produce zero base displacement. Instead, walk continuously backward away from the obstacle (holding heading fixed until clear of it) to a runway standoff (~0.8-1.1 m away), stop, and execute a fresh sustained approach.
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
*Not tested: Confined spaces without ~0.8–1.1 m of free backing runway behind the robot, intermediate pulse durations (0.5–0.8 s) vs. full backup, and whether holding heading fixed during initial backup is independently necessary. Seen with: Recovering when the robot stopped too close to or too far from the button panel: BEFORE fired 0.1 s pulses and stayed frozen for 55 s, whereas AFTER backed up to 1.12 m in front of the button and re-approached. Seen in 1 start policy across 1 task.*

**[OB15] Repeatability.** When Standing still within ~0.25-0.44 m horizontally of something to touch while near something to avoid, after base locomotion stops with 15-40 cm position spread: Rather than walking again to hit one fixed (x, y, yaw) stance, search in place from the actual stopped pelvis position over both hands and heading angles (e.g. +/-50 deg from facing the target) to pick a (hand, yaw) where both the target and push-through depth lie inside the pelvis-frame hand bounds and projected shoulder (~0.23 m lateral) and knee (~0.21-0.24 m forward, 0.12 m lateral) points clear nearby obstacles; then rotate in place with zero base velocity before lowering and reaching.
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
*Not tested: Two-handed tasks or tasks requiring one fixed body heading (such as pushing an object along one direction), and low targets requiring kneeling. Seen with: Pressing a low button mounted on a panel after stopping at an imprecise position in front of the panel: AFTER rotated in place to a clearance-checked yaw instead of walking to a single fixed pose. Seen in 1 start policy across 1 task.*

**[OB16] Reach.** When extending a hand in a squat (forward torso tilt ~14–16 deg) toward something to touch that requires centimetre-level vertical and lateral alignment along a surface normal without scraping an adjacent surface to avoid: Compensate for the systematic 0.06–0.12 m downward vertical tracking sag in a squat by initializing an upward z bias (~0.075 m) and running closed-loop P+I or integral alignment perpendicular to the approach normal (using measured world hand position) while hovering at a pre-contact standoff (~0.10 m in front) and throughout the forward push, with an offset cap large enough to absorb the sag (~0.09–0.16 m). Gate forward advance on small perpendicular error (< ~0.035 m), and clip push targets along the approach ray against the pelvis-frame (x, y) hand workspace limits rather than clamping x and y independently, so hitting a forward bound stops along the normal instead of sliding sideways.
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
*Not tested: Applying high push forces (> ~3 N) such as sliding a heavy object, preventing every light finger brush against a surrounding surface during pressing, or guaranteeing actuation on every layout (some layouts still reached close contact without full depression or timed out). Seen with: Aligning and pushing a low panel-mounted button in a squat without brushing the surrounding panel. Seen in 1 start policy across 1 task.*

**[OB17] Reach (robot fact).** When lowering from standing (pelvis z ≈ 0.78 m) into a low or deep squat (squat_height around 0.57 m, measured pelvis z ≈ 0.54–0.60 m) to reach or push something low in front of the robot with both hands commanded forward at low pelvis-frame height (z ≈ -0.15 m), especially near the lateral midline (|y| <= 0.10–0.15 m) or when gating forward increments on measured hand x: Account for a 10–13 cm forward reach shortfall in a low squat (even at x = 0.40 m, z = -0.15 m, measured hands only reach ~0.28–0.30 m ahead of the pelvis) alongside a ~0.11–0.14 m backward pelvis shift during the deep-squat transition. When commanded inward near the midline at small x (0.16–0.18 m), hands stall near horizontal x ≈ 0.02–0.06 m (~0.08–0.10 m in the tilted pelvis frame) while staying wide at |y| ≈ 0.26–0.29 m, and moving hands inward while lowering causes hip-wrist or shoulder-torso self-contact. Never cap forward hand commands to a small margin above measured hand x (which deadlocks extension), keep hands outside the hips while squatting down, cap repeated stalled squat attempts so the policy can recover, and prefer standing body/leg contact when permitted.
*Not tested: Shallower squats (squat_height 0.65–0.72 m), wider (|y| >= 0.20 m) or higher (z >= -0.05 m) hand targets while squatting, kneeling pushes, and whether removing the measured-x hand throttle alone makes deep-squat hand pushing succeed. Seen with: BEFORE's squat-and-hand-push cycles attempting to push a 0.70 m tall box from behind at pelvis height 0.54-0.60 m. Seen in 1 start policy across 1 task.*

**[OB18] Stopping.** When using walking contact to position a sliding object to move into a tight target region (~0.10 m radius) from close range (within ~0.30 m) where lower-body contact is allowed, and the 0.40 m/s minimum walking speed plus base coasting and object sliding would otherwise overshoot: Stay standing and use short minimum-speed (~0.40–0.42 m/s) walking nudges with tight lateral alignment instead of switching to stationary low-posture hand pushes. Cut base velocity to zero immediately as soon as the friction-predicted stopping position enters the target, or the object shows small close-range velocity (> ~0.10–0.20 m/s) or partial displacement (> ~0.035–0.085 m within ~0.22–0.28 m of the target). Wait in a stationary settle stage until both robot and object come nearly to rest (e.g., object speed < 0.03–0.04 m/s and robot speed < 0.08–0.12 m/s) before holding, nudging again, or orbiting around on overshoot; if a push ends stalled close against the object (within ~0.06 m of its rear extent), back straight away radially before orbiting.
```python
if phase == 'PUSH':
    if (dist_to_target <= 0.095 or dist_stop <= 0.078
            or (dist_to_target < 0.24 and item_v_fwd > 0.20)
            or (dist_to_target < 0.17 and (item_v_fwd > 0.10 or item_moved > 0.035))
            or (dist_to_target < 0.28 and item_moved > 0.085)):
        cmd_vel = [0.0, 0.0]
        phase = 'SETTLE'
    else:
        cmd_vel = min_speed_push_vel(0.40, lat_err)
elif phase == 'SETTLE':
    cmd_vel = [0.0, 0.0]
    if (dt >= 0.30 and item_speed < 0.04 and base_speed < 0.12) or dt >= 0.85:
        phase = 'HOLD' if dist_to_target <= 0.096 else ('PUSH' if aligned else 'APPROACH')
```
*Not tested: Hand-only manipulation tasks where leg/hip contact is prohibited, much lighter or lower-friction objects where minimum-speed coasting repeatedly overshoots (one layout still timed out after overshooting a 0.10 m target), cluttered spaces blocking orbiting, and squat fallback recovery. Seen with: Final walk-nudge positioning of a 3 kg sliding box from 0.215 m away into a 0.10 m goal radius, plus radial back-off after earlier pushes. Seen in 1 start policy across 1 task.*

**[OB19] Contact force.** When sliding a floor-standing object to move that requires substantial push force (~12 N or more) into a target zone and any body contact with the object is permitted: Stay standing with arms raised high and wide out of the way (e.g., [0.15–0.18, ±0.28–0.29, 0.22] m in the pelvis frame) and use walking pushes (driving the legs, hips, and pelvis into the object) all the way through final positioning rather than switching to stationary squat hand-pushes (reserving squat hand-pushes only as a last-resort fallback). Slow to minimum walking speed (~0.40 m/s) within ~0.4–0.6 m of the target and command a stop a coasting margin (~0.18–0.22 m predicted remaining distance) before the target so stopping coast carries the object into the zone.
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
*Not tested: Hand-only manipulation tasks, fragile/low/easily tipped objects that cannot tolerate 20–175 N leg/pelvis impacts, much heavier objects, cluttered environments restricting walking clearance, and whether repeated walk-taps or squat fallbacks reliably close remaining 0.16–0.26 m shortfalls without overshooting. Seen with: Pushing a 3 kg box (0.40 x 0.40 x 0.70 m) across the floor to a goal marker within 0.10 m. Seen in 1 start policy across 1 task.*

**[OB20] Sequencing.** When a state machine alternates between an obstacle-orbiting / go-around stage and a close-approach alignment stage behind something to move whose close staging target lies inside the obstacle-clearance radius (~0.5–0.6 m from the object centre), especially when mode transitions output zero velocity and reset stage timers: Evaluate obstacle-clearance guards for both modes against the same shared outer staging point strictly outside the exit clearance radius (~0.55 m behind the object surface)—or test path blocking strictly on the interior of the travel segment ignoring obstacles behind the travel direction (projection <= 0) and targets intentionally inside the clearance radius. Separate go-around exit and re-entry thresholds on the same geometric quantities (longitudinal position behind the object and clearance/radial distance) with explicit non-overlapping hysteresis margins (e.g., ~0.07–0.10 m), stage through the wider standoff (~0.55 m) until laterally aligned before stepping in, command the new stage's walking velocity immediately on transition instead of zero velocity, and include a mode timeout fallback.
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
*Not tested: Cluttered scenes with multiple obstacles or narrow passages obstructing the outer staging point; also does not prevent separate downstream failures such as kneeling collisions, object tipping, or cyclic retry loops in stationary fine-positioning stages. Seen with: Orbiting around a 0.40 x 0.40 x 0.70 m box to realign behind it for a close squat push after overshooting the goal. Seen in 1 start policy across 1 task.*

**[OB21] Speed.** When the robot must make a small positional adjustment (< ~0.25 m) toward or away from something to avoid while standing still, 0.1-0.2 s velocity pulses at 0.40 m/s produce almost no displacement, whereas sustained straight walking at the 0.40 m/s minimum speed risks coasting into the obstacle: Sustain repositioning commands for 0.6-1.4 s at >= 0.41 m/s total speed, and when closing in, decompose the velocity obliquely into a small normal component (0.08-0.16 m/s) plus a large tangential/sideways component (sqrt(0.41^2 - v_norm^2) ~ 0.38-0.40 m/s), stopping early on a small normal braking margin or lateral bound.
```python
v_min = 0.41
if mode == 'in':
    v_norm = min(0.16, max(0.08, 0.75 * max(0.0, d_front - d_target)))
    v_dir = -n_xy
elif mode == 'back':
    v_norm = 0.24
    v_dir = n_xy
v_lat = math.sqrt(max(0.0, v_min * v_min - v_norm * v_norm))
v_vec = v_norm * v_dir + (lat_sign * v_lat) * t_xy
```
*Not tested: Tight passages or corners lacking ~0.15–0.30 m of lateral clearance for sideways crab-walking, and occasional long (~0.45 m) stopping coasts. Seen with: Fine standing adjustments in front of the button panel: BEFORE's 0.1-0.2 s straight pulses left the robot stuck for 55 s without moving; AFTER's oblique creep shifted smoothly inward, outward, and sideways without hitting the panel. Seen in 1 start policy across 1 task.*

**[OB22] Reach.** When using closed-loop hand feedback to lift a hanging arm, align with a small target to touch mounted on a surface to avoid, and push straight along the surface normal despite 3–8 cm measured hand tracking lag and undershoot: Pick left or right hand after the base finishes settling based on the target's lateral sign in the pelvis frame (within ~±0.24 m) so the hand never crosses the midline into the ±0.05 m y-clamp. Align in the plane tangent to the contact normal using closed-loop P+I correction—gating integral updates until after initial arm lift (~0.45 s and tangent error < ~0.16 m) with integral bounds around ±0.08 m—then ramp the commanded target ~0.085–0.10 m past the contact face only while tangent error stays small (< ~0.04–0.055 m), holding >= 0.3 s for the arm controller to settle. Stop advancing or retract promptly once actuation is detected, because continued over-travel risks brushing the surrounding surface to avoid.
```python
err_w = target_w - hand_w
en = err_w[0] * nx + err_w[1] * ny
et = [err_w[0] - en * nx, err_w[1] - en * ny, err_w[2]]
if math.hypot(math.hypot(et[0], et[1]), et[2]) < 0.055:
    offset = max(-0.10, offset - 0.020)  # ramp past surface
ep = world_vec_to_pelvis(et, yaw)
ie = [clamp(ie[i] + ki[i] * ep[i], -lim[i], lim[i]) for i in range(3)]
cmd = clamp_hand([p_cmd[i] + kp[i] * ep[i] + ie[i] for i in range(3)], side)
```
*Not tested: Does not prevent the unused hanging arm from brushing a nearby surface to avoid, does not guarantee full actuation depth on glancing contacts, and can still produce light post-press hand contacts with the surrounding surface. Seen with: Lifting an arm from hanging at the side to align with and press a small button on a panel. Seen in 1 start policy across 1 task.*

**[OB23] Stopping.** When walking closer to a forbidden surface (e.g., to stand ~0.30 m away to reach something on or near it) while the walker cannot walk slower than 0.40 m/s and coasts 0.13-0.58 m over 1.0-1.6 s after a stop command: Stage from a laterally offset waypoint and close the normal distance obliquely at the 0.40 m/s minimum speed by keeping the normal velocity component small (0.10-0.22 m/s toward the surface) and putting the remaining speed parallel to the surface. Predict stopping distance along the normal with a ~0.6 s velocity lookahead, enter a full stop-and-settle hold (base_velocity=[0, 0] until speed < 0.05 m/s or ~1.25 s) as soon as predicted position reaches the stand-off target, and perform final fine adjustments with brief (~0.12 s) oblique or parallel pulses followed by full stops.
```python
d_pred = d_surf + 0.62 * v_norm
if v_norm < -0.04 and (d_pred <= d_des + 0.015 or d_surf <= d_des + 0.05):
    vx, vy = 0.0, 0.0
    state['braking'] = True  # hold [0,0] until speed < 0.05 or 1.25 s
elif d_surf > d_des + 0.02:
    rem = d_surf - d_des
    v_n = -0.22 if rem > 0.26 else (-0.15 if rem > 0.13 else -0.10)
    v_t = math.sqrt(max(0.0, 0.40 * 0.40 - v_n * v_n))
    vx = v_n * n_x + (t_dir * v_t) * t_x
    vy = v_n * n_y + (t_dir * v_t) * t_y
    if rem <= 0.13:
        state['pulse_t'] = 0.12  # micro-pulse then brake
```
*Not tested: Layouts where another obstacle blocks lateral space parallel to the surface to avoid, and high-speed transit past obstacles far from the approach phase. Seen with: Approaching the button panel from a pre-approach waypoint to stand ~0.30 m in front of the button without colliding with the panel. Seen in 1 start policy across 1 task.*

**[OB24] Clearance.** When walking closely behind or past, pushing with the legs/pelvis, circling around, or departing from an upright waist-high movable object (~0.7 m tall) that can tip or spin if struck near its top edge, to place it into a tight target region (~0.10 m radius) while at least ~0.6 m away from anything that must not be touched: Raise and tuck both hands high and close to the chest in the pelvis frame (e.g., [0.15, ±0.24, 0.20–0.22] m, ~0.92–0.98 m floor height) instead of leaving them as None (~0.50–0.68 m) while pushing, decelerating, and departing within ~0.62 m of the movable object—gating this off whenever closer than ~0.60–0.65 m to something to avoid. Steer radially away when closer than ~0.44 m on the wrong side of the movable object before circling around it, brake before the target region using a distance proportional to both robot and object forward velocity (e.g., 0.16 + 0.28 * v_rob + 0.20 * v_obj), and terminate short corrective nudges on actual stride/object motion rather than a short fixed timer.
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
*Not tested: Movable objects taller than ~0.9 m (above raised standing hand height) or heavier/more tippable objects struck by the legs/pelvis, maneuvering around a movable object situated within ~0.6 m of something to avoid, and follow-up deep-squat (0.57 m) two-hand pushes (which caused forward balance losses > 25 deg and hip-wrist self-contacts). Seen with: Pushing a 0.40 x 0.40 x 0.70 m, 3 kg box to a floor goal and walking away from it afterward. Seen in 1 start policy across 1 task.*

**[OB25] Stopping (robot fact).** When Stopping the robot near something to avoid or inside a narrow positioning band (~0.05-0.15 m) after walking at slow speed (~0.28-0.40 m/s): Model stopping coast with a near-constant baseline distance (~0.35 m, adapted online from observed stops within ~0.22-0.48 m) plus only a small slope above minimum walking speed, rather than a linear tau*speed term. Ramp predicted coast to zero below ~0.08 m/s and gate braking triggers on actually moving (speed along travel > ~0.10-0.12 m/s after >= 0.15 s) so braking never fires from rest and stalls the robot.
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
*Not tested: Turning while braking, high-speed obstacle grazing, surfaces with different friction, and avoiding multi-hop back-and-forth convergence delays on unseen geometries. Seen with: Walking up to a panel to press a low button without colliding: BEFORE used tau*v (predicting ~0.10 m at 0.40 m/s) and coasted into the panel on all 10 layouts; rejected Attempt 3 braked from rest and stalled for 45 s; AFTER used baseline d_coast=0.35 with motion-gated braking. Seen in 1 start policy across 1 task.*

**[OB29] Clearance.** When Navigating past or staging near something to avoid while walking (where body width with hanging arms is ~0.50 m and gait arm swing plus stopping coast sweep beyond the pelvis center): Use a navigation clearance margin of ~0.72 m around the obstacle (never relaxing fallback paths below ~0.55–0.60 m, and including outer corner waypoints around it), cap walking speed to ~0.42–0.56 m/s when within ~0.45 m of that margin, and brake or deflect along the obstacle normal predictively (~0.38 s lookahead) whenever current velocity carries the pelvis into the safety margin.
```python
dp, nx, ny = dist_and_normal_to_obstacle(rx, ry, obs)
dp_pred, _, _ = dist_and_normal_to_obstacle(rx + 0.38 * vx, ry + 0.38 * vy, obs)
v_into = -(vx * nx + vy * ny)
if dp < margin - 0.06:
    return 0.45 * nx, 0.45 * ny, ryaw
if dp_pred < margin - 0.08 and v_into > 0.10:
    return (0.45 * nx, 0.45 * ny, ryaw) if dp < margin + 0.06 else (0.0, 0.0, ryaw)
spd = min(0.56, 0.42 if dp < margin + 0.45 else 0.56)
```
*Not tested: Close-approach phases where the margin must be relaxed, narrow passages (< 1.1 m wide) where a 0.55–0.72 m margin cannot fit, and tight time limits where longer detours risk timeout. Seen with: Navigating around the panel while repositioning to push the box and transiting to the button: BEFORE (0.52–0.54 m margin relaxing to 0.40 m, 0.65 m/s) had collisions on 2/8 layouts; Earlier Attempt 1 (margin >= 0.48 m, 0.68 m/s) hit the panel at 0.83 m/s (37.9 N) during Phase 1; AFTER (0.72 m margin, >= 0.55 m fallback, 0.38 s predictive braking) cut colliding layouts to 1/8 and eliminated Phase-1 panel collisions. Seen in 1 start policy across 1 task.*

**[OB31] Stopping.** When aligning laterally behind something to move before transitioning into a forward walking push, given the robot's minimum walking speed (~0.4 m/s) and 0.13-0.58 m coasting when stopping or redirecting: Use a moderately wide lateral entry tolerance to start the forward push (around 0.13 m, relaxing to ~0.15 m after several seconds, roughly a quarter to a third of body width) and a looser lateral abort limit while still well behind the item (around 0.22 m beyond 0.35 m gap, tightening to ~0.17 m near contact), so residual lateral momentum from alignment settles onto the push line during the forward run-up instead of overshooting and triggering an abort/re-align cycle.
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
*Not tested: Forward coasting into the object when stopping near the destination, balance loss during sideways/backward orbiting, and narrower objects (< ~0.4 m wide) where a 0.13–0.22 m offset risks glancing hits. Seen with: Lateral alignment behind a 0.40 m wide box prior to a walking push toward the floor goal on the compared layout. Seen in 1 start policy across 1 task.*

**[OB35] Posture.** When the robot must lower into a squat to touch something below standing hand reach (~0.42-0.63 m above the floor), because the robot cannot walk while squatting and lowering into a squat shifts the pelvis ~0.10-0.14 m backward and pitches it forward ~10-17 deg (more in deeper squats), pushing targets beyond the 0.40 m forward hand reach and tilting pelvis-frame z targets: Choose a squat pelvis height just low enough for the target to sit comfortably inside the hand's downward pelvis-frame workspace (e.g. target_z + ~0.11 m, clamped to [0.57, 0.72] m) instead of bottoming out at 0.57 m; pre-position the standing base closer to the target by the expected backward squat shift (~0.05-0.13 m, increasing with squat depth, while respecting obstacle clearance) before squatting; and estimate pelvis pitch from the measured world-vs-pelvis hand vectors to rotate world hand targets into the tilted pelvis frame. If a squat reach still falls short, stand up and step closer relative to the actual pre-squat standing distance.
```python
squat_h = float(np.clip(target_z + 0.11, 0.57, 0.72))
est_shift = 0.05 + 0.08 * (0.72 - squat_h) / 0.15
d_stand = max(0.37 - est_shift, min_obs_clear - target_protrusion)
# Estimate pelvis pitch theta from measured world vs pelvis hand vectors:
v_yaw = world_to_pelvis_yaw(world_target - pelvis_pos, yaw)
c, s = math.cos(theta), math.sin(theta)
cmd_pelvis = np.array([v_yaw[0]*c - v_yaw[2]*s, v_yaw[1], v_yaw[0]*s + v_yaw[2]*c])
```
*Not tested: Targets low enough to require kneeling (< ~0.40 m above the floor), sustained high-force pushing while squatting, and preventing hand-obstacle brushes during active reaching/retracting. Seen with: Squatting to press a low button at z=0.52 m mounted on a panel. Seen in 1 start policy across 1 task.*

**[OB36] Balance.** When navigating around an obstacle or reposition arc that requires a large heading change (e.g., remaining detour angle > 0.9 rad or heading error > 0.45 rad relative to the body yaw): Point the commanded heading toward the travel waypoint during the large detour rather than snapping immediately to the final task heading, and cap the commanded walking speed to the minimum stable walking speed (0.40 m/s) whenever the heading error exceeds ~0.45 rad.
```python
if orbiting and ang_rem > 0.9 and dist_to_wp > 0.25:
    heading = math.atan2(to_wp[1], to_wp[0])
else:
    heading = final_heading

heading_err = _wrap_angle(heading - rob_yaw)
if abs(heading_err) > 0.45:
    speed = 0.40
```
*Not tested: Narrow passages or tight obstacles where turning to face the waypoint could sweep arms/body into side obstacles, and preventing tipping of a pushed movable object. Seen with: Orbiting ~180 deg around a box to reach the opposite staging point to push it toward a goal. Seen in 1 start policy across 1 task.*

**[OB37] Sequencing.** When using a velocity-predictive stopping threshold (margin + k * forward_speed) to compensate for stopping coast in a walk-then-stop state machine while only slightly outside the target tolerance: Gate the predictive stop condition on actual forward motion above stance-sway noise (e.g., robot forward speed > 0.12 m/s or moved-object speed > 0.05 m/s), and track whether a walk cycle moved the target object; if a cycle stopped with no progress, disable the robot-velocity pre-stop on the next cycle until the object itself moves or enters the tolerance.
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
*Not tested: Very low-friction objects or target tolerances smaller than one walking step's coast distance where disabling the pre-stop could cause overshoot. Seen with: Final walk-push adjustments when a box stopped 0.111 m from the goal (just outside the 0.10 m goal radius). Seen in 1 start policy across 1 task.*

**[OB38] Sequencing.** When Switching between a fine base-positioning stage and a settle/check stage when the base is 0.05-0.25 m outside the desired stance and walking commands are clamped to >= 0.40 m/s: Do not let the positioning stage exit to the settle stage (except on a collision safety brake) until the robot has genuinely initiated a step (e.g., speed >= 0.16 m/s, displacement >= 0.07 m, or a ~1.5 s timeout). Add a lateral deadband (e.g., |d_lat| <= 0.15 m) so small lateral errors do not hijack the normalized 0.40 m/s velocity into alternating sideways bursts instead of pure normal-axis stepping, and relax stance acceptance bounds slightly after repeated failed settle retries.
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
*Not tested: Obstacles directly behind the robot during a committed step, and eliminating all timeouts or moving hand collisions during approach. Seen with: Closing the last ~0.10-0.20 m to the panel in front of the button: Earlier Attempt 1 bounced between approach and settle every 0.3-0.6 s with alternating sideways pulses and froze at [2.23, 0.97] for 40 s; AFTER committed to straight normal stepping and reached pressing range in ~3 s. Seen in 1 start policy across 1 task.*

### What reduced collisions, balance losses or falls (did not by itself complete the task)

**[OB26] Clearance (robot fact).** When walking, reversing, or turning near obstacles to avoid or through a narrow passage (width close to the robot's ~0.50 m standing body width) with both hand targets set to None, the uncommanded hanging arms do not stay within the torso width: they swing 0.31-0.48 m horizontally from the pelvis (up to ~0.40 m forward along pelvis +x and up to ~1.0 m high during reversals), causing arm and hand collisions even when the pelvis has ~0.19 m clearance: Command both hands to an explicit compact tucked pose in the pelvis frame (e.g. [0.15, 0.22, -0.12] and [0.15, -0.22, -0.12]) during all non-reaching phases, overriding a hand target only when actively reaching for something to touch or move. This pins measured hands to ~0.10-0.15 m along pelvis +x and ~0.25 m laterally (~0.25-0.30 m planar distance from the pelvis) across walking and reversals and removes arm-swing collisions; note plainly that this reduced unsafe collision episodes (8/8 to 4/8) but did not by itself complete the task (0/8 clean successes).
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
*Not tested: Does not prevent leg/foot collisions in narrow passages or near surfaces, does not prevent arm brushes while actively reaching, does not by itself complete passage traversal or the task, and kneeling tuck height was not exercised. Seen with: Traversing the 0.55 m wall/gate gap sideways and stopping/turning near the button panel. Seen in 1 start policy across 1 task.*

**[OB27] Clearance.** When aborting a misaligned approach and retreating within ~0.2–0.75 m of a narrow passage (width close to the robot's ~0.50 m standing body width) between obstacles to avoid, after the robot has already aligned into its narrow sideways profile: Use a dedicated retreat stage that walks away omnidirectionally (commanding backward/sideways base velocity with tucked hands and obstacle repulsion within ~0.52 m) while keeping the narrow-profile sideways heading locked—never turning to face the retreat velocity—until the pelvis is well clear of the passage face (~1.0 m away, or outside ~0.75 m of a staging point ~1.0–1.1 m before the passage). This cut pre-entry arm and hand collisions, though it did not by itself reliably solve passage crossing or complete the task.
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
*Not tested: Did not prevent leg, foot, torso, or arm collisions once inside a ~0.55 m passage, did not prevent repeated abort-and-retreat timeouts when lateral centering failed, and was not tested with an obstacle directly behind the robot. Seen with: Aborting a misaligned sideways entry into the 0.55 m gate gap and backing away to retry. Seen in 1 start policy across 1 task.*

**[OB28] Clearance.** When Moving through a narrow passage (about 1.1x standing body width with hanging arms) bounded on both sides by obstacles to avoid: Traverse sideways (heading parallel to the passage sides rather than facing forward with arms tucked in front) from a pre-passage alignment standoff well back from the entrance (~0.85 m beyond the passage edge), finish large heading rotations (>0.22 rad) in place before fine lateral positioning, and use gentle, low-pass-filtered lateral centering feedback during traversal (lower proportional gain near centre, light filtered velocity damping, small integral trim, and a ~2 cm fore-aft pelvis offset) so lateral commands do not oscillate and swing the hanging arms into the sides. This reduced passage collisions substantially, though it did not by itself complete the task reliably.
```python
t_err_c = t_err - t_bias
t_vel_filt = 0.75 * t_vel_filt + 0.25 * t_vel
if abs(t_err_c) < 0.12:
    t_int = float(np.clip(t_int - 0.03 * t_err_c, -0.07, 0.07))
kp_t = 1.35 if abs(t_err_c) < 0.07 else 1.90
v_t = float(np.clip(-kp_t * t_err_c - 0.15 * t_vel_filt + t_int, -0.24, 0.24))
base_vel = 0.43 * passage_n + v_t * passage_t
```
*Not tested: Passages narrower than ~1.1x body width, faster crossings, or eliminating all foot and hand contacts when off-centre or misaligned. Seen with: Crossing the 0.55 m gap between the two gate slabs. Seen in 1 start policy across 1 task.*

**[OB30] Stopping.** When positioning the base at a close standoff (about 0.30-0.40 m) in front of a surface to avoid so the hands can reach something to touch, where the robot's minimum walking speed (~0.4 m/s) and stopping coast (0.13-0.58 m over 1.0-1.6 s) exceed the remaining clearance: Do not take short direct inward steps toward the surface to avoid. Stage laterally off to one side of the surface and align via passes parallel to the surface tangent so stopping coast runs along the surface rather than into it; clamp inward velocity components small, zero them near target standoff, trigger an inward-coasting emergency stop using at least ~0.65 s of inward velocity lookahead, and back straight away if standoff drops below ~0.29 m. This eliminates walking/coasting collisions, though it does not by itself guarantee task completion or prevent collisions during subsequent low-posture manipulation.
```python
v_in = float(np.dot(lin_vel, -n_out))
if d_surface < 0.30 or (v_in > 0.08 and d_surface - 0.65 * v_in < 0.30):
    cmd_vel = [0.0, 0.0]  # halt inward coast
else:
    d_err = d_standoff - d_surface
    max_in = 0.26 if d_surface > 0.50 else 0.16
    v_n = max(-max_in, min(0.24, 0.85 * d_err))
    if d_surface <= d_standoff + 0.03 or (v_in > 0.04 and d_surface - 0.55 * v_in <= d_standoff):
        v_n = max(0.0, v_n)
    v = v_n * n_out + (s_dir * 0.42) * t_tangent
    v = v * (0.41 / np.linalg.norm(v))
    cmd_vel = [float(v[0]), float(v[1])]
```
*Not tested: Narrow passages lacking ~1 m of lateral runway beside the surface to avoid, curved/complex obstacles, preventing subsequent squat/kneel collisions, or guaranteeing completion across all layouts. Seen with: Approaching a vertical panel with a low button mounted on its front face; BEFORE took direct inward steps at ~0.4 m/s and coasted into the panel/button with its feet, legs, and hanging hands, whereas AFTER staged laterally and made parallel passes along the panel. Seen in 1 start policy across 1 task.*

**[OB32] Speed (robot fact).** When Making a small base position adjustment (around 0.07-0.14 m) from near standstill (speed < 0.06 m/s) by pulsing the minimum walking speed (0.40 m/s) with settle pauses (>=0.45 s) between pulses: Do not cap minimum-speed (0.40 m/s) pulses from standstill at <=0.36-0.40 s: that pulse duration can fail to initiate a step at all (pelvis speed stays <=0.06 m/s with zero net displacement), deadlocking the robot until timeout. Hold the command longer (at least ~0.48-0.50 s) or escalate pulse duration/speed until measurable pelvis motion occurs. In this revision, conservative pulse-and-settle positioning avoided collisions in one case only by stalling before the passage and timing out.
```python
if moved_since_last_pulse < 0.015:
    pulse_limit = min(0.80, pulse_limit + 0.12)
else:
    pulse_limit = max(0.48, base_pulse_for(dist))
```
*Not tested: Short pulses at higher commanded speeds (> 0.40 m/s) from standstill, or whether step-initiation latency differs between forward, backward, and sideways walking commands. Seen with: Fine lateral alignment in ALIGN_GAP before entering the narrow gate gap in Pair 2 AFTER (and repeated zero-progress pulses at t=2.00-4.00 in Pair 1 AFTER and t=15.70-19.70 in Pair 1 BEFORE). Seen in 1 start policy across 1 task.*

**[OB33] Speed.** When Steering laterally to stay centred on a narrow passage axis while walking forward toward it, given the controller's ~0.4 m/s minimum non-zero walking speed clamp: Keep the commanded forward velocity component at or above the minimum walking speed (~0.42–0.44 m/s) and combine it with bounded, velocity-damped lateral corrections (capped around ±0.22–0.35 m/s, with stronger damping relative to position gain or small integral trim), rather than slowing the forward component below 0.4 m/s when off-centre—otherwise minimum-speed rescaling amplifies small lateral commands into abrupt ~0.4 m/s sideways lunges, overshoot, and zigzagging near the passage. This reduced oscillation-driven collisions, though by itself it did not reliably complete passage traversal or the task.
```python
# Keep forward speed >= min walk speed (~0.42 m/s) so min-speed
# clamping never amplifies the lateral correction v_w.
v_w = clamp(-1.0 * w_err - 0.55 * vel_w, -0.22, 0.22)
v_n = 0.44
base_vel = clamp_walk_vel(v_n * n_hat + v_w * w_hat, 0.42, 0.50)
```
*Not tested: Did not reliably prevent passage-entry timeouts or off-centre foot/arm/torso collisions inside a ~0.55 m passage, and was not tested with large initial lateral offsets close to a passage without runway space. Seen with: Pre-gap lateral centering in PASS_GAP while approaching the 0.55 m gap between the two wall slabs. Seen in 1 start policy across 1 task.*

**[OB34] Heading.** When Approaching a close stance in front of something to touch mounted on a surface to avoid, while arriving from a sideways heading or a lateral offset (>0.25 m): Do not walk diagonally straight to the final stance while still turning: route via a standoff waypoint (~0.45-0.75 m in front of the surface) using sampled Euclidean-distance clearance checks (>=0.42-0.46 m), command zero base velocity to finish large heading turns (>0.40 rad within ~0.65 m of stance, or >0.28 rad within ~0.25 m) in place before stepping closer, step straight back along the surface normal if pelvis clearance falls below the minimum standoff, and initiate braking using a coast-predicted position. This sharply cut moving collisions and eliminated accidental body hits on the thing to touch, but did not by itself complete the task or eliminate all coasting collisions.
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
*Not tested: Braking lookahead times longer than 0.30 s (a 0.30 s lookahead was still shorter than 0.60–0.88 s stopping coasts on some layouts), and cramped spaces where a 0.45–0.75 m standoff waypoint does not fit. Seen with: Navigating from the gate exit to the stance in front of the panel to press the button without colliding arms or shoulders with the panel or accidentally depressing the button with an arm. Seen in 1 start policy across 1 task.*

### Lessons that disagree
- OB02, OB08: OB02 recommends keeping a safer pelvis clearance (~0.35–0.44 m) and angling torso yaw so the active shoulder leads instead of stepping closer, whereas OB08 recommends positioning the pelvis closer (~0.29–0.34 m standing) and tightening standoff to step closer on saturated retries.
- OB28, OB04: OB28 traverses a narrow passage sideways with hanging arms controlled via gentle lateral centering feedback, whereas OB04 (like OB26 and another lesson) advises never leaving arms as None in narrow passages and always commanding explicit tucked hand targets.
- OB04, OB24: OB04 requires explicitly tucking both hands close to the torso whenever within ~0.8–0.9 m of something to avoid rather than setting them to None, whereas OB24 gates raised hands back to None when closer than ~0.60–0.65 m to something to avoid.
- OB25, OB01: OB25 states that slow-walking stopping coast requires a near-constant baseline (~0.35 m) rather than a linear tau * v model, whereas OB01 triggers stops using purely linear k * v velocity lookaheads (0.26–0.78 s).
- OB01, OB10: OB01 relies on linear velocity lookahead (0.26–0.78 s) and short corrective steps, whereas OB10 argues slow walking coasts nearly as far as fast walking (requiring an affine/baseline coast model) and forbids short straight-in forward steps within one coast length.
- OB30, OB06: OB30 advises never taking short direct inward steps toward a surface to avoid (using parallel tangential passes instead), whereas OB06 steps straight inward from close range (<= 0.55 m) in short settled velocity pulses.
- OB10, OB06: OB10 prohibits short straight-in forward steps from within one coast length (< ~0.75–0.85 m) in favor of backing out to full runway or taking diagonal hops, whereas OB06 uses short time- and velocity-capped straight inward pulses within <= 0.55 m.
- OB13, OB23: OB23 uses brief ~0.12 s oblique/parallel micro-pulses for final fine adjustments, whereas OB13 explicitly warns that 0.1–0.2 s pulses fail to initiate a gait step and holds 0.40 m/s until measured velocity/displacement confirms motion.
