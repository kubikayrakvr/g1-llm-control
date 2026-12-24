## Experience memory: lessons about this robot from earlier tasks
Each lesson comes from policy revisions that measurably helped on a different task with the same robot. They are about the robot, not about your task: use those that apply.

### What made tasks succeed

**[BO01] Stopping.** When walking toward a stopping pose, staging point, or something to touch near something to avoid at >= 0.40 m/s, where post-stop coasting (0.13-0.58 m over 0.8-2.5 s) carries the base, feet, or arms into contact if braking waits for current position or a short (< ~0.25 s) lookahead: Drop walking speed to near the minimum (~0.40-0.42 m/s) well before (~0.8-1.0 m from) the stopping zone (and finish large heading turns > ~0.35 rad in place before closing inside ~0.5 m). Run a continuous, high-priority predictive braking and obstacle-clearance check using a velocity-projected stop position—typically 0.30-0.75 s ahead along velocity/inward normal (or a nonlinear curve ~0.72*(v - 0.05) + 0.22*v^2)—and trigger a zero-velocity stop via a one-sided inequality as soon as predicted position reaches the target standoff or minimum obstacle clearance. Hold [0, 0] until speed genuinely settles (< ~0.07-0.12 m/s) rather than a short fixed pause; actively command outward velocity (~0.40-0.42 m/s) or back out to a safe staging distance (~0.68-0.72 m) if current or predicted clearance violates the critical margin.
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
*Not tested: Fast approach speeds (> ~0.7-0.8 m/s), moving obstacles, stopping while pushing/carrying loads, tight spaces where backing out is blocked, or eliminating stationary hand contacts and close-range foot-swing contacts after stopping. Seen with: Approaching the button panel after navigating around the wall. Seen in 7 start policies across 4 tasks.*

**[BO02] Reach.** When reaching with one hand (standing or lowered) toward something to touch mounted on or near something to avoid, where maintaining safe base clearance (~0.30-0.44 m standing, plus ~0.06-0.16 m backward pelvis shift when squatting) leaves a straight-on reach near or beyond the pelvis-frame forward hand clamp (x <= 0.40 m, ~0.37 m effective straight reach) or pulls the arm across the midline: Before reaching, search over both hands and angled body yaw offsets (~0.18-0.82 rad off facing the target, positive for right hand and negative for left hand) so the active shoulder leads and the target sits in the diagonal shoulder lane of the pelvis-frame hand box (|y| ~ 0.05-0.32 m, x <= 0.35-0.388 m at the touch or push-through point after accounting for any posture-induced pelvis shift). Verify obstacle clearance for the torso, both shoulders (~0.21-0.22 m lateral), idle arm (~0.11 m clear), and knees when squatting; optionally offset the base slightly (~0.05-0.27 m) toward the non-working side. Drive the hand along the world surface normal (ray-clamping against workspace limits so saturation halts on the normal) and explicitly retract close to the torso before releasing arm control; if forward x still saturates near 0.40 m while standing, increment the in-place yaw twist (~0.04-0.12 rad up to ~0.42-0.56 rad, subject to clearance) or switch hands before stepping closer.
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
*Not tested: Two-handed manipulation, tasks requiring high force (> ~4 N), tight spaces where flanking obstacles block angled stances on both sides, kneeling for very low targets (<0.39 m), or eliminating post-contact idle hand brushes and leading-leg contacts in tight clearances. Seen with: Pressing a button mounted on a panel that must not be touched. Seen in 6 start policies across 3 tasks.*

**[BO03] Clearance.** When walking, turning, reversing, traversing a narrow passage (~0.55 m wide), changing posture (squat transitions), or performing close-range positioning within ~0.60-0.90 m of something to avoid, where leaving hand targets as None allows hanging arms to swing 0.30-0.49 m from the pelvis: Explicitly command both hands to compact tucked pelvis-frame targets close to the torso (around [0.15, +-0.21 to +-0.22, -0.15 to 0.00] m) whenever within ~0.60-0.90 m of something to avoid, traversing a narrow passage, or transitioning posture (leaving both hands None only in open space >= ~0.80 m clear). Wait until measured hand x retracts below ~0.20 m before entering a tight passage or lowering posture, keep the inactive hand tucked while reaching with the other, and slew the active hand smoothly (<= 0.04-0.05 m per 0.1 s step) out and back to the tucked pose before moving or changing posture.
```python
TUCK_L = [0.15, 0.22, -0.08]
TUCK_R = [0.15, -0.22, -0.08]
if d_avoid < 0.88 or in_close_maneuver:
    left_cmd, right_cmd = TUCK_L, TUCK_R
elif acting_with_left:
    left_cmd, right_cmd = slew(prev_l, target_l, 0.05), TUCK_R
```
*Not tested: Preventing foot, leg, torso, or upper-arm collisions when the pelvis drifts off-centre in tight passages, preventing stationary hand contacts right behind a touch target or from unslewed post-completion snaps, carrying/pushing heavy loads with tucked arms, or fast walking (> ~0.68 m/s). Seen with: Maneuvering near and pressing a button on a forbidden panel. Seen in 5 start policies across 4 tasks.*

**[BO04] Reach.** When positioning the base to reach forward and push something to touch requiring inward travel and force (e.g., ~10 mm / ~2 N), given the pelvis-frame forward hand clamp (x <= 0.40 m), 1-4 cm forward reach lag, and 1-5 cm backward pelvis recoil when extending an arm: Position the pelvis closer than the 0.40 m clamp—around 0.27-0.35 m from the contact face when standing (~0.34 m squatting, ~0.36 m kneeling, accounting for target protrusion while respecting backing-surface clearance >= ~0.255-0.28 m) instead of 0.36-0.41 m—so 0.05-0.15 m of forward command headroom remains to ramp push targets ~0.085-0.12 m past the contact face. Align the target with one shoulder (either choosing the hand matching the target's pelvis-frame y sign after stopping within +-0.20 m, or offsetting laterally ~0.12-0.16 m so |y| is in [0.06, 0.26] m). If a reach saturates at x = 0.40 m without succeeding (or target x > 0.365 m after a posture change), tighten the acceptable standoff strictly below the failed distance (with a mandatory-move flag so arm-retract pelvis shift cannot bypass repositioning) so the base actually steps closer.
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
*Not tested: Flush targets with zero protrusion where obstacles block standing within ~0.35 m, high-force pushing, squat/kneel standoff targets in detail, or preventing foot-clearance collisions during close stepping and post-success hand contacts when holding deep push targets. Seen with: Standing in front of a panel to press a button requiring 10 mm travel (~2 N). Seen in 4 start policies across 3 tasks.*

**[BO05] Stopping.** When Walking toward a stopping pose near something to avoid or something to touch at >= 0.40 m/s, where slow walking (0.27-0.40 m/s) can still coast 0.32-0.39 m and actual stopping coast varies across stops and layouts: Predict stopping distance with a conservative baseline/affine model (e.g., max(0.31, 0.62*v) m, c0 + c1*v with c0 ~ 0.16 m and c1 ~ 0.42 s, or ~0.35-0.40 m scaled by speed) or velocity-scaled coast_tau (~0.60-0.65 s) plus an obstacle-clearance guard, and measure actual post-stop displacement after coming to rest (speed < ~0.05 m/s) to update the coasting estimate online for any re-approach. Before walking again for a small error, check whether turning in place or switching hands already brings the target into reach; if too close, back away in capped pulses or back up ~0.7-0.8 m for a fresh calibrated approach.
```python
coast_pred = state['coast_est'] * max(0.0, min(1.05, speed_along / 0.25))
if (proj_rem <= coast_pred
        or dist_to_obstacle < min_safe_clearance + 0.08):
    cmd_vel = [0.0, 0.0]
    if speed_along > 0.15:
        state['stop_pos'] = robot_xy.copy()
    phase = 'SETTLE'
# After settling (speed < 0.05 m/s):
if state.get('stop_pos') is not None:
    moved = float(np.dot(robot_xy - state['stop_pos'], approach_dir))
    if 0.08 <= moved <= 0.65:
        state['coast_est'] = max(0.18, min(0.50, 0.5 * state['coast_est'] + 0.5 * moved))
    state['stop_pos'] = None
```
*Not tested: Approaching at higher speeds (> ~0.6 m/s) or through narrow passages, moving targets, environments where backing up is blocked, or sudden transient speed spikes before online calibration converges. Seen with: Approaching a button mounted on a panel that must not be touched by any body part other than the hand. Seen in 3 start policies across 2 tasks.*

**[BO06] Reach.** When reaching forward from a standing stop to touch or press a small target whose required accuracy is tighter than the robot's 1-8 cm hand tracking error (where forward-reach z-commands can land 4-7 cm high and midline geometry is asymmetric): Align the hand laterally and vertically at a pre-contact standoff (~0.10-0.14 m in front of the target) using closed-loop proportional-integral (P+I) feedback on the measured world/pelvis hand error tangent to the contact normal (optionally initialized with a small downward z-bias of ~-0.03 to -0.04 m for standing forward reaches, gated after initial arm lift ~0.15-0.45 s or x-tracking, with integral limits ~+-0.08 to +-0.14 m) until tangent error is small (< ~0.02-0.055 m). Then ramp the push target ~0.05-0.10 m past the contact face (gated on small tangent error) and hold >= 0.3 s to settle through lag, retracting promptly once actuation succeeds. Offset the base laterally (~+-0.12 m) or choose the hand matching target y sign after settling; if a push fails, retract to standoff to scan small (~2-3 cm) lateral/vertical offsets, persist a hand-switch override across re-entry near the midline, or enforce a strict closer distance before retrying.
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
*Not tested: Squatting or kneeling reaches, high targets (z >= 0.35 m in pelvis frame), tight corridors blocking lateral shoulder offsets, guaranteeing sufficient contact force on glancing contacts, preventing brief wrist-torso self-contacts under aggressive gains, or avoiding post-completion surface brushes if deep targets are held. Seen with: Pressing the red button (10 mm travel, ~2 N) mounted on the panel. Seen in 3 start policies across 2 tasks.*

**[BO07] Stopping.** When making small base-position adjustments (< ~0.28 m) from a standstill near something to avoid or something to touch, where gait-initiation lag (~0.5-0.7 s) causes fixed short velocity pulses (0.1-0.4 s at 0.40 m/s) to produce zero motion and deadlock while unbraked forward steps overshoot: Do not use fixed 0.1-0.4 s open-loop velocity pulses from standstill. Instead, hold the 0.40 m/s minimum walking command continuously (capped around ~0.80-0.85 s) until measured pelvis velocity (>= ~0.10-0.20 m/s, optionally for >= 0.20 s) and/or displacement (>= ~0.06 m) confirms a step has started, or until a one-sided coast-ahead brake check (~0.45-0.55 s velocity lookahead) reaches the target or safety boundary; then command [0, 0] and wait to settle (speed < ~0.04-0.07 m/s). When the needed forward advance toward something to avoid is smaller than one stride (~0.24-0.28 m), direct that single stride diagonally (forward fraction ~ need_fwd / stride) so the full stride produces only the small desired inward advance.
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
*Not tested: Tight corridors where lateral space for a diagonal step is blocked on both sides, cluttered spaces with adjacent movable objects, slopes, carrying loads, or guaranteeing zero collisions from high-speed coasts (> ~0.8 m/s). Seen with: Approaching and fine-positioning in front of a panel-mounted button after pushing a box to a goal. Seen in 3 start policies across 2 tasks.*

**[BO08] Stopping.** When making short base adjustments (<= ~0.55 m) to reach a tight standoff (~0.25-0.40 m) in front of something to touch mounted on or near something to avoid, where continuous walking overshoots while very brief pulses fail to overcome gait startup inertia and stall: Use a two-regime approach: brake continuous walking early (~0.36-0.40 m buffer or ~0.55 s velocity lookahead), then close fine errors with settled pulses at minimum walking speed (~0.40-0.42 m/s, lasting ~0.30-0.90 s scaled to distance) terminated early as soon as velocity exceeds a small cutoff (~0.09-0.34 m/s), displacement hits a small threshold (~0.025-0.10 m), or a coast lookahead (~0.42-0.60 s) reaches the target or clearance barrier. After each settle, measure net displacement: if < ~0.02-0.03 m, increment a stall counter/bias to lengthen the next pulse (and shorten it on overshoot) so the base breaks out of the zero-movement deadband without jumping past the target.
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
*Not tested: Narrow passages, sloped/uneven ground, high-speed transit coasts (0.8-1.0 m/s) near obstacles, moving targets, or post-stop hand contacts during squatting and reaching. Seen with: Walking up to a low button mounted on a vertical panel without coasting into the panel or stalling during fine alignment. Seen in 2 start policies across 2 tasks.*

**[BO09] Stopping.** When Closing from a staging standoff (~0.50-0.85 m) into a tight working distance (~0.25-0.40 m) directly in front of something to avoid, where the 0.40 m/s minimum walking speed and post-stop coasting (0.13-0.58 m) can carry the base, feet, or arms into contact: Pause outside a transit staging margin (~0.65-0.85 m) and align heading first (fixing large lateral offsets before closing inside ~0.44 m), then brake inward approaches early using a ~0.40-0.55 s velocity lookahead and settle. Within ~0.22 m of the target standoff, make adjustments only with strictly time-bounded short velocity pulses at ~0.40 m/s (1-4 control steps / 0.10-0.40 s, cut off immediately if inward speed exceeds ~0.14 m/s or predicted position hits target/clearance) followed by full settle waits (~0.85 s) between pulses.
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
*Not tested: Tight passages without a 0.65-0.85 m pre-approach standoff, medium-speed transit collisions around obstacles, moving obstacles, or idle hand brushes while reaching. Seen with: Approaching the button panel after placing the box on the goal. Seen in 2 start policies across 2 tasks.*

**[BO10] Speed.** When making a small positional adjustment (< ~0.25-0.30 m) toward or away from a surface or target band while standing still, where brief (0.1-0.2 s) pulses stall and straight walking at the 0.40 m/s minimum speed risks overshooting: Use sustained continuous oblique ('crab') walking at >= 0.41-0.42 m/s total speed (e.g. for 0.6-1.4 s until predictive braking triggers) by decomposing velocity into a small component normal to the surface (~0.08-0.25 m/s) and a large tangential/sideways component (sqrt(v_min^2 - v_norm^2)), using hysteresis on the lateral direction so the robot does not oscillate, and stopping early on a ~0.3 s normal velocity lookahead or lateral bound.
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
*Not tested: Narrow corridors or corners without ~0.15-0.30 m of lateral clearance on either side, sub-5 cm lateral precision without a follow-up step, or preventing occasional long (~0.45 m) coasts. Seen with: Closing the final ~0.10-0.30 m in front of the panel to stand within arm reach of the red button without stalling or overshooting. Seen in 2 start policies across 2 tasks.*

**[BO11] Stopping.** When fine-positioning the base close to a surface to avoid (within ~0.35-0.80 m) to reach something to touch, where the walker cannot walk slower than 0.40 m/s and straight-in steps coast 0.13-0.58 m into the surface: Stage laterally and close the normal distance obliquely at the 0.40 m/s minimum walking speed by capping the inward normal velocity component small (~0.10-0.22 m/s, or proportionally to remaining clearance margin (d - safe_clear) / 0.95) and diverting the remaining speed parallel/tangential to the surface. Predict stopping position ~0.60-0.85 s ahead along velocity/normal and enter a full stop-and-settle hold ([0, 0] until speed < ~0.05 m/s or ~1.25 s) as soon as predicted position reaches the target standoff or minimum safe clearance.
```python
pred_xy = (rob_xy[0] + 0.85 * vx, rob_xy[1] + 0.85 * vy)
if surf_dist(pred_xy) < safe_clear and -(vx * nx + vy * ny) > 0.04:
    return [0.0, 0.0]
v_cmd = 0.40
v_in = min(-(ux * nx + uy * ny) * v_cmd, max(0.0, (surf_dist(rob_xy) - safe_clear) / 0.95))
v_lat = lat_sign * math.sqrt(max(0.0, v_cmd * v_cmd - v_in * v_in))
return [-v_in * nx + v_lat * tx, -v_in * ny + v_lat * ty]
```
*Not tested: Tight lateral spaces where another obstacle blocks tangential/lateral motion on both sides, speeds above ~0.6 m/s near surfaces, or stationary hand contacts during manipulation. Seen with: Approaching the button panel from a pre-approach waypoint to stand ~0.30 m in front of the button without colliding with the panel. Seen in 2 start policies across 2 tasks.*

**[BO12] Clearance.** When navigating around or staging near something to avoid while walking, where body width with arms is ~0.50 m and gait swing plus stopping coast (~0.5 m) sweep beyond the pelvis center: Plan routes with generous clearance around things to avoid (~0.60-0.72 m, never relaxing fallback paths below ~0.55-0.60 m, including outer corner waypoints), cap walking speed to ~0.40-0.56 m/s when near corners or within ~0.45 m of the safety margin, and evaluate shortcuts, braking, and obstacle deflection at both current and coast-predicted base positions (pos + ~0.35-0.45 * vel). When repulsion cancels desired velocity, fall back to sliding tangentially at ~0.40 m/s along the closer boundary instead of stopping.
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
*Not tested: Narrow passages tighter than ~1.1 m where 0.55-0.72 m margins do not fit, dynamic obstacles, collisions after entering close-approach phases where margins relax, or timeout risk from longer detours. Seen with: Navigating around a wall placed between the robot and a panel with a button. Seen in 2 start policies across 2 tasks.*

**[BO13] Clearance (robot fact).** When Whenever lowering the pelvis into a squat, holding a squat, retracting a hand while squatted, or standing back up within ~0.20-0.50 m of something to avoid—including single 0.1 s control steps during transitions between reaching and retracting: Never leave both hand targets set to None while squatting or transitioning into/out of a squat: with both hands None, the whole-body controller swings both arms 0.34-0.50 m forward of the pelvis for counterbalance, and even a single 0.1 s tick of None causes a ~0.24 m forward arm lunge and base jerk. Explicitly command both hands to compact tucked pelvis-frame targets (around [0.15-0.18, +-0.22, -0.10 to -0.06] m, keeping measured hands ~0.11-0.18 m ahead of the pelvis) on every control step during lowering, reaching (for the idle hand), slewed retraction (~0.05-0.08 m/step), and standing up until pelvis height exceeds ~0.72-0.74 m.
```python
TUCK_L, TUCK_R = [0.15, 0.22, -0.10], [0.15, -0.22, -0.10]
def slew(tgt, prev, max_step=0.07):
    if prev is None: return list(tgt)
    d = np.array(tgt) - np.array(prev)
    n = float(np.linalg.norm(d))
    return (np.array(prev) + d * (max_step / n)).tolist() if n > max_step else list(tgt)
# Always command both hands while squatting/standing up (never fall through to None):
if phase in ("LOWER", "RETRACT", "STAND_UP") or just_exited_reach:
    lh_cmd = slew(TUCK_L, state["prev_lh"])
    rh_cmd = slew(TUCK_R, state["prev_rh"])
```
*Not tested: Arm sweep during kneeling transitions, side/rear clearance when obstacles sit beside the torso at |y| ~ 0.22-0.30 m, or preventing active-reach finger contacts against a backing surface right next to the touch target. Seen with: Squatting, reaching, retracting, and standing up close to a vertical panel to press a low button. Seen in 2 start policies across 1 task.*

**[BO14] Posture (robot fact).** When standing near something low to touch (mounted on or near something to avoid) and planning to lower from standing (pelvis z ~ 0.78-0.79 m) into a squat (pelvis z ~ 0.60-0.63 m), where the robot cannot walk once lowered: Account for the fact that transitioning from standing into a squat shifts the pelvis horizontally backward by ~0.07-0.12 m along the robot's facing direction (-heading, roughly ~0.5 * height drop and larger for deeper squats) while the knees bend forward. Stand closer before lowering (e.g., ~0.21-0.26 m standing standoff so the squatted pelvis lands ~0.31-0.35 m away, keeping standing clearance >= ~0.22 m for forward-projecting knees and checking shoulder clearance >= ~0.15 m) and evaluate hand reachability (x <= 0.40 m plus push-through margin) at the predicted backward-shifted post-squat pelvis pose. Optionally update the shift estimate online from measured post-lower displacement, allow oblique body headings (up to ~1.0 rad) so backward shift pulls less away from the surface while extending diagonal reach (~0.47 m), keep hands tucked during turns/transitions, and stand up to reposition closer if post-lower x still saturates.
```python
pred_pelvis = [px + shift_d * nx, py + shift_d * ny, squat_z]
target_p = world_to_pelvis(target_pos, pred_pelvis, yaw)
if 0.155 <= target_p[0] <= 0.390 and y_min <= target_p[1] <= y_max:
    # Also verify body clearance at both (px, py) and pred_pelvis[:2]
    ...
# After lowering completes:
obs_shift = d_now - d_before_lower
if -0.04 <= obs_shift <= 0.14:
    shift_d = max(0.0, min(0.10, 0.5 * shift_d + 0.5 * obs_shift))
if world_to_pelvis(target_pos, pos_now, yaw_now)[0] > 0.425:
    reposition_closer()
```
*Not tested: Pelvis horizontal shift during kneeling (pelvis z ~ 0.49 m, which caused uncontrolled arm/leg sweeps at ~0.35 m standoff), shallow squats (0.65-0.72 m), targets below ~0.42 m requiring kneeling, two-handed simultaneous tasks, or push-force shortfalls near the edge of diagonal reach. Seen with: Squatting in front of a panel to reach and press a button mounted at z=0.52 m. Seen in 2 start policies across 1 task.*

**[BO15] Reach.** When positioning the base and reaching with a hand toward a low target (~0.5 m high) to touch while squatting or kneeling (standing ~0.30-0.38 m away), where the pelvis tilts forward by 13-18 deg (not reported directly as scalar pitch/roll) and yaw-only world-to-pelvis transforms introduce ~0.10 m vertical error at ~0.40 m reach: Estimate pelvis pitch or reconstruct the full 3D world-to-pelvis rotation matrix from the observed world and pelvis coordinates of both hands (falling back to yaw-only if the two vectors are short or nearly collinear), and transform world-frame hand targets and errors using that 3D/tilted frame while holding heading fixed during lowering and reaching. Pair this with offsetting the base laterally by about one shoulder offset (~0.14 m, accepting 0.03-0.26 m to the active hand's side) instead of centering on the torso, choosing a moderate squat pelvis height slightly above the target (~target_z + 0.08 m, lowering further only if z commands saturate), and slewing closed-loop 3D hand commands.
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
*Not tested: High reaches above pelvis height, near-collinear arm poses, very low targets requiring kneeling (<0.37 m), guaranteeing full push travel/force near the 0.40 m x-reach limit, or eliminating hand-to-obstacle contacts during kneeling retries. Seen with: Reaching forward in a squat (tilt 13-16 deg, pelvis z=0.58-0.61 m) to press a low button at z=0.52 m mounted on a panel. Seen in 2 start policies across 1 task.*

**[BO16] Sequencing.** When a standing touching or pushing stage fails or times out without completing the action and transitions back to base repositioning to step closer or switch hands, where adjusting a nominal target by less than the approach acceptance tolerance causes an infinite retract-and-retry loop without moving the base: Diagnose shallow push failure from actual hand penetration past the contact surface along the inward normal (e.g., < 8 mm). Compute the new standoff strictly relative to the robot's actual measured distance minus a step larger than the positioning tolerance (min(d_target, d_now) - step > tol, while respecting minimum obstacle clearance and moving by at least ~1.5 cm) so repositioning actually steps closer. If already at minimum safe clearance or after a failed attempt, switch to the opposite hand and preserve that retry hand choice through intermediate posture stages instead of recomputing it from geometry.
```python
if d_now > min_d + 0.015:
    # Ensure d_now > d_target + d_tol so repositioning actually moves
    d_target = max(min_d, min(d_target, d_now) - 0.035)
else:
    active_hand = "right_hand" if active_hand == "left_hand" else "left_hand"
    lat_target = 0.13 if active_hand == "left_hand" else -0.13
```
*Not tested: Cases where both hands are obstructed or out of vertical reach requiring posture change or re-navigation, or preventing approach collisions during repositioning. Seen with: Retrying button presses in front of a panel after shallow contact without triggering the 10 mm press. Seen in 2 start policies across 1 task.*

**[BO17] Speed.** When Standing still near something to avoid or something to touch and needing a small base-position correction (too close to an obstacle or slightly out of reach): Do not issue brief (0.1-0.2 s) velocity pulses—the walker has ~0.4-0.5 s startup lag before stepping and brief pulses produce zero base displacement. Instead, walk continuously backward away from the obstacle (holding heading fixed until clear of it) to a runway standoff (~0.8-1.1 m away), stop, and execute a fresh sustained approach.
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
*Not tested: Confined spaces without ~0.8-1.1 m of free backing runway behind the robot, intermediate pulse durations (0.5-0.8 s) vs full back-up, or whether holding heading fixed during initial backup is independently necessary. Seen with: Recovering when the robot stopped too close to or too far from the button panel: BEFORE fired 0.1 s pulses and stayed frozen for 55 s, whereas AFTER backed up to 1.12 m in front of the button and re-approached. Seen in 1 start policy across 1 task.*

**[BO18] Repeatability.** When Standing still within ~0.25-0.44 m horizontally of something to touch while near something to avoid, after base locomotion stops with 15-40 cm position spread: Rather than walking again to hit one fixed (x, y, yaw) stance, search in place from the actual stopped pelvis position over both hands and heading angles (e.g. +/-50 deg from facing the target) to pick a (hand, yaw) where both the target and push-through depth lie inside the pelvis-frame hand bounds and projected shoulder (~0.23 m lateral) and knee (~0.21-0.24 m forward, 0.12 m lateral) points clear nearby obstacles; then rotate in place with zero base velocity before lowering and reaching.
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
*Not tested: Targets requiring two hands or a single fixed body heading (such as pushing an object along one direction), or targets low enough to require kneeling. Seen with: Pressing a low button mounted on a panel after stopping at an imprecise position in front of the panel: AFTER rotated in place to a clearance-checked yaw instead of walking to a single fixed pose. Seen in 1 start policy across 1 task.*

**[BO19] Reach.** When extending a hand in a squat (forward torso tilt ~14-16 deg) to push something to touch straight along an approach normal with centimetre-level vertical and lateral alignment without scraping an adjacent surface to avoid: Compensate for the systematic 0.06-0.12 m downward vertical tracking offset in a squat by initializing an upward z bias (~0.075 m) and running closed-loop P+I feedback on perpendicular error (using measured world hand position) while hovering at a pre-contact standoff (~0.10 m in front) and continuing during the push with an offset cap large enough to absorb sag (~0.09-0.16 m). Gate forward push advance on small perpendicular error (< ~0.035 m), and clip push targets along the approach ray against the pelvis-frame (x, y) hand workspace limits rather than clamping x and y independently so hitting a forward bound stops the hand on the normal line instead of sliding it sideways.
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
*Not tested: Guaranteeing actuation on every geometry, completely preventing finger contacts against a surrounding surface during pressing, applying high forces (> ~3 N) such as sliding a heavy object, or kneel fallback and tangential scan retries. Seen with: Aligning and pushing a low panel-mounted button in a squat without brushing the surrounding panel. Seen in 1 start policy across 1 task.*

**[BO20] Stopping.** When positioning the standing base to a precise close standoff (~0.30-0.40 m) in front of something to avoid before lowering to reach something low to touch, when current distance is inside ~0.85 m or less than one minimum step-and-coast length (~0.40-0.45 m) from the target standoff: Come to a full stop at a distant staging point (~0.9-1.2 m away) first to calibrate an online-adapted coasting estimate (~0.35 m or 0.04 + tau*v with tau ~ 0.48 s). Never take short straight-in steps toward something to avoid from close range (< ~0.85 m or within one coast length): if too close or out of band, back away to full runway distance (~0.75-1.15 m), settle, and execute a single steady-state forward approach with early coast-predicted braking; or, at an intermediate distance shorter than one coast length, take a diagonal or pure-lateral hop whose total length is at least one coast distance (sqrt(d_min_hop^2 - dd^2)) so the inward component lands at the desired standoff.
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
*Not tested: Confined spaces without ~0.75-1.15 m of free backing runway or lateral room for diagonal hops, timeouts from repeated backup-and-approach loops when acceptance bands are narrow, or arm/leg contacts during subsequent kneeling transitions. Seen with: Approaching the panel to press the low red button without ramming feet, legs, or hands into the panel. Seen in 1 start policy across 1 task.*

**[BO21] Speed (robot fact).** When starting from standstill to make a small standing base-position adjustment (~0.05-0.30 m) near something to touch while subject to the controller's ~0.40 m/s minimum walking speed: Expect ~0.3-0.7 s of continuous >= 0.40 m/s velocity command before the gait controller initiates stepping and builds pelvis velocity (~1.0 s for full walking speed), so duty-cycling short (~0.2 s) open-loop velocity pulses interleaved with stops produces virtually zero displacement (< 0.01-0.03 m, |v| <= 0.05-0.08 m/s) and stalls indefinitely. Sustain any walking command continuously (at least ~0.5 s, up to ~0.9-1.2 s) until measured velocity/position confirms motion and predictive braking stops it; when a slower closing speed (< 0.40 m/s) is needed, walk continuously at a shallow oblique angle (total speed >= 0.40-0.42 m/s, ~0.14-0.23 m/s toward target, remainder sideways with hysteresis on lateral sign).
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
*Not tested: Intermediate pulse durations (0.25-0.45 s), mid-stride pulsing, narrow passages blocking oblique walking, sub-5 cm adjustments without first-step overshoot, pushing heavy loads, or preventing slow-repositioning body/foot contacts. Seen with: Creeping the remaining 3-15 cm toward a button panel after stopping slightly too far back. Seen in 1 start policy across 1 task.*

**[BO22] Reach (robot fact).** When standing still and extending one hand forward near pelvis height to reach something to touch, sizing the stopping distance relative to the pelvis-frame hand workspace limits (x <= 0.40 m, |y| <= 0.35 m): Expect two systematic reach offsets: extending one arm forward shifts the standing pelvis backward by about 2-4 cm, and at the straight-ahead workspace clamp (x = 0.40 m, y ~ 0) the measured hand point falls ~3 cm short (reaching only ~0.37 m from the current pelvis, or ~0.33-0.35 m from the pre-reach pelvis), leaving no stroke to push past a target at 0.36-0.38 m; commanding toward the diagonal (x = 0.40 m, |y| ~ 0.26-0.28 m) achieves ~0.44-0.46 m of measured horizontal reach from the pelvis.
*Not tested: Squatting or kneeling postures, two-handed simultaneous reaches, or targets near the upper/lower z limits (-0.15 m or +0.28 m in the pelvis frame). Seen with: Standing reaches toward the panel button (z = 0.86 m vs standing pelvis z = 0.78-0.79 m) in both paired rollouts. Seen in 1 start policy across 1 task.*

**[BO23] Posture.** When deciding whether to change standing, squatting, or kneeling posture after a failed reach toward something to touch, given that the measured hand routinely sits 0.04-0.08 m off from the commanded z target: Trigger posture transitions only from the target's pelvis-frame z coordinate relative to the arm z-workspace limits (e.g. z < -0.11 m to lower posture, z > 0.24 m to raise posture), rather than from measured hand-to-target z error.
```python
if target_pelvis[2] < -0.11 and posture != "kneel":
    posture = "squat" if posture == "stand" else "kneel"
elif target_pelvis[2] > 0.24 and posture != "stand":
    posture = "squat" if posture == "kneel" else "stand"
```
*Not tested: Tasks where the target genuinely lies below -0.11 m or above 0.24 m in the pelvis frame and requires a posture change to reach. Seen with: Reaching for a button at z=0.86 m while standing (pelvis z=0.78-0.79 m), where steady-state hand z tracking overshoot reached 0.90-0.92 m. Seen in 1 start policy across 1 task.*

**[BO24] Repeatability.** When Positioning the base in front of something to touch before raising an arm, when a single closed-loop step and coast lands with several centimetres of distance scatter and ~5-10 deg of heading error: Accept a wider initial base stance window (~0.15 m deep, ~0.24 m lateral, ~0.16 rad heading) so arm reach absorbs base scatter, and only tighten the maximum standoff (e.g., by ~0.04 m) after retracting the arm if a reach command saturates near maximum forward reach short of contact.
```python
in_stance = (d_min <= d_target <= d_max) and (abs(lat_err) <= 0.24) and (abs(yaw_err) <= 0.16)
if pushing and t_push >= 1.5 and hand_cmd_x >= 0.395 and hand_normal_gap > 0.065:
    d_max = max(d_min + 0.03, min(d_max, d_target - 0.04))
    retract_and_reapproach()
```
*Not tested: Recovering from marginal contact where the hand touches the target without achieving enough travel or force, or targets requiring precise hand orientation or two-handed contact. Seen with: Deciding when the robot is close enough in front of a panel to stop walking and reach for the button. Seen in 1 start policy across 1 task.*

**[BO25] Reach.** When extending a hand forward near full reach (x ~ 0.35-0.40 m in the pelvis frame) to press something to touch, where the measured hand point sits 4-8 cm above the commanded pelvis-frame z while the contacting fingers sit below/beyond it: Do not close an integral feedback loop on (target_pos - measured_hand_point) in y/z during the push, because it drives the commanded z downward and pulls the contacting fingers off the target. Command the target's nominal pelvis-frame (y, z) steadily while ramping x, and only step through small discrete (y, z) offsets if the push stalls without effect.
```python
# Command nominal target (y, z) in pelvis frame; no integral hand-point error
search_offsets = ((0.0, 0.0), (0.0, 0.03), (0.0, -0.03), (0.03, 0.0), (-0.03, 0.0))
off_y, off_z = search_offsets[search_idx]
tgt_hand = clamp_hand(hand, push_x, target_y_pelvis + off_y, target_z_pelvis + off_z)
```
*Not tested: Very small targets where steady-state hand tracking error exceeds the target's size, or low targets requiring squat/kneel postures. Seen with: Pressing a standing-height button at z=0.86 m: BEFORE's integral feedback saw left_hand_z at 0.90-0.92 m and drove a_left[2] down from 0.07 to -0.04 (dropping button travel to 0.0 mm except when dither bumped z back up); AFTER held a_left[2]=0.07 steady and pressed cleanly despite measured left_hand_z=0.94 m. Seen in 1 start policy across 1 task.*

**[BO26] Clearance.** When walking closely past, circling around, departing from, or using the legs/pelvis to push an upright waist-high (~0.7 m tall) tippable movable object into a tight target region (~0.10 m radius) without hanging arms snagging or tipping it, while at least ~0.60-0.65 m clear of anything to avoid: Raise and tuck both hands high near the chest in the pelvis frame ([0.15, +-0.24, 0.20-0.22] m, ~0.92-0.98 m floor height) instead of leaving them None while pushing, decelerating, and departing within ~0.62 m of the movable object (gating this off whenever closer than ~0.60-0.65 m to something to avoid). Steer radially away when closer than ~0.44 m on the wrong side before circling, brake before the target region using a distance proportional to both robot and object speed (e.g., 0.16 + 0.28 * v_rob + 0.20 * v_obj), and terminate short corrective nudges on actual motion rather than a short fixed timer.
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
*Not tested: Movable objects taller than ~0.9 m (above raised standing hand height), heavier/taller objects tipped by leg/pelvis impacts, maneuvering around a movable object within ~0.6 m of something to avoid, or deep-squat two-handed follow-up pushes (which caused forward balance losses of 26-29 deg). Seen with: Pushing a 0.40 x 0.40 x 0.70 m, 3 kg box to a floor goal and walking away from it afterward. Seen in 1 start policy across 1 task.*

**[BO27] Contact force.** When applying forward push force to something to touch or actuate, merely having the front contact surface inside the hand workspace is insufficient because the measured hand lags forward wrist targets by 1-4 cm; if the commanded target hits the x <= 0.40 m clamp shortly past the surface, the hand stalls with < 2 N of force: Before ending the approach stage, transform a push-through point (~0.06 m past the contact surface along the inward normal) into the robot's actual pelvis frame and require it to fit inside the hand's [x, y] workspace (with ~3 cm lateral margin). During the push stage, ramp the target well past the surface (up to ~0.10 m) rather than capping push depth at the remaining margin to x = 0.40 m.
```python
push_w = [target[0] - 0.06 * nx, target[1] - 0.06 * ny, target[2]]
push_p = world_to_pelvis(push_w, rob_pos, rob_yaw)
y_min, y_max = (-0.05, 0.35) if hand_key == 'left_hand' else (-0.35, 0.05)
reach_ok = (
    0.20 <= push_p[0] <= 0.415
    and (y_min + 0.03) <= push_p[1] <= (y_max - 0.03)
)
```
*Not tested: Heavy objects requiring much larger force (>10 N) where deeper push-through targets might destabilize balance or cause unwanted body contacts, or preventing post-success hand brushes when holding a deep push target. Seen with: Pressing a spring-loaded button requiring 10 mm travel (~2 N) mounted on a panel. Seen in 1 start policy across 1 task.*

**[BO28] Stopping (robot fact).** When Stopping the robot near something to avoid or inside a narrow positioning band (~0.05-0.15 m) after walking at slow speed (~0.28-0.40 m/s): Model stopping coast with a near-constant baseline distance (~0.35 m, adapted online from observed stops within ~0.22-0.48 m) plus only a small slope above minimum walking speed, rather than a linear tau*speed term. Ramp predicted coast to zero below ~0.08 m/s and gate braking triggers on actually moving (speed along travel > ~0.10-0.12 m/s after >= 0.15 s) so braking never fires from rest and stalls the robot.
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
*Not tested: Turning while braking, high-speed obstacle grazing, surfaces with different friction, or reducing multi-hop convergence time. Seen with: Walking up to a panel to press a low button without colliding: BEFORE used tau*v (predicting ~0.10 m at 0.40 m/s) and coasted into the panel on all 10 layouts; rejected Attempt 3 braked from rest and stalled for 45 s; AFTER used baseline d_coast=0.35 with motion-gated braking. Seen in 1 start policy across 1 task.*

**[BO33] Speed (robot fact).** When making small standing base adjustments (such as backing away from something to avoid or fine-tuning position before reaching) using discrete velocity pulses at the ~0.40 m/s minimum walking speed, a single 0.1 s pulse does not initiate a step and leaves the base stationary: Use multi-tick velocity pulses of at least 0.2 s (2 ticks) with an explicit tick counter, measure actual base displacement after settling, and automatically lengthen subsequent pulses (up to ~0.4 s) if the robot moved less than ~0.03 m.
```python
if pulse_start_xy is not None:
    if float(np.linalg.norm(robot_xy - pulse_start_xy)) < 0.03:
        min_pulse_ticks = min(4, min_pulse_ticks + 1)
    pulse_start_xy = None

# Start a new corrective pulse
pulse_ticks_left = max(min_pulse_ticks, 3 if err_dist > 0.16 else 2)
pulse_start_xy = robot_xy.copy()
```
*Not tested: Direct isolation of the exact 0.2-0.4 s adaptation thresholds in rollouts, or eliminating timeouts and kneeling-retry collisions. Seen with: Backing away from a panel after overshooting too close to a low button during standing alignment. Seen in 1 start policy across 1 task.*

**[BO36] Posture.** When the robot must lower into a squat to touch something below standing hand reach (~0.42-0.63 m above the floor), because the robot cannot walk while squatting and lowering into a squat shifts the pelvis ~0.10-0.14 m backward and pitches it forward ~10-17 deg (more in deeper squats), pushing targets beyond the 0.40 m forward hand reach and tilting pelvis-frame z targets: Choose a squat pelvis height just low enough for the target to sit comfortably inside the hand's downward pelvis-frame workspace (e.g. target_z + ~0.11 m, clamped to [0.57, 0.72] m) instead of bottoming out at 0.57 m; pre-position the standing base closer to the target by the expected backward squat shift (~0.05-0.13 m, increasing with squat depth, while respecting obstacle clearance) before squatting; and estimate pelvis pitch from the measured world-vs-pelvis hand vectors to rotate world hand targets into the tilted pelvis frame. If a squat reach still falls short, stand up and step closer relative to the actual pre-squat standing distance.
```python
squat_h = float(np.clip(target_z + 0.11, 0.57, 0.72))
est_shift = 0.05 + 0.08 * (0.72 - squat_h) / 0.15
d_stand = max(0.37 - est_shift, min_obs_clear - target_protrusion)
# Estimate pelvis pitch theta from measured world vs pelvis hand vectors:
v_yaw = world_to_pelvis_yaw(world_target - pelvis_pos, yaw)
c, s = math.cos(theta), math.sin(theta)
cmd_pelvis = np.array([v_yaw[0]*c - v_yaw[2]*s, v_yaw[1], v_yaw[0]*s + v_yaw[2]*c])
```
*Not tested: Targets low enough to require kneeling (< ~0.40 m above the floor), sustained high-force pushing while squatting, or eliminating hand-obstacle collisions during reaching/retracting. Seen with: Squatting to press a low button at z=0.52 m mounted on a panel. Seen in 1 start policy across 1 task.*

**[BO37] Contact force.** When Pushing a tall, tippable movable object across the floor by walking into it when its top is near standing hanging-hand height (around 0.55-0.70 m, just below the ~0.78 m pelvis height): Before making contact and throughout pushing and settling, lift both hands above the object's top (e.g., pelvis-frame [0.15, +-0.26, 0.18], ~0.85-0.90 m world height when standing) so the arms do not strike high on the object, and push at the minimum steady walking speed (0.40-0.42 m/s) rather than faster speeds (0.52+ m/s) to avoid impulsive tipping kicks.
```python
# Before contacting and while pushing a tall movable object, keep hands above its top
if mode in ("ALIGN_PUSH", "PUSH_OBJ") or (mode == "SETTLE_OBJ" and dist_to_obj < 0.80):
    left_hand = [0.15, 0.26, 0.18]   # ~0.85-0.90 m world z when standing
    right_hand = [0.15, -0.26, 0.18]
if mode == "PUSH_OBJ":
    # Use minimum steady walking speed to avoid impulsive tipping kicks
    spd = 0.40 if dist_to_dest < 0.70 else 0.42
    vx, vy = spd * push_dir_x, spd * push_dir_y
```
*Not tested: Guaranteeing zero tipping from pelvis/hip contacts, objects taller than raised standing hand height (~0.90 m), or objects with substantially different mass or aspect ratios. Seen with: Pushing the 0.40 x 0.40 x 0.70 m, 3 kg box to the green goal marker on the floor. Seen in 1 start policy across 1 task.*

**[BO38] Sequencing.** When Switching between a fine base-positioning stage and a settle/check stage when the base is 0.05-0.25 m outside the desired stance and walking commands are clamped to >= 0.40 m/s: Do not let the positioning stage exit to the settle stage (except on a collision safety brake) until the robot has genuinely initiated a step (e.g., speed >= 0.16 m/s, displacement >= 0.07 m, or a ~1.5 s timeout). Add a lateral deadband (e.g., |d_lat| <= 0.15 m) so small lateral errors do not hijack the normalized 0.40 m/s velocity into alternating sideways bursts instead of pure normal-axis stepping, and relax stance acceptance bounds slightly after repeated failed settle retries.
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
*Not tested: Preventing all timeouts or moving hand collisions during approach, or stepping when an obstacle lies directly behind the robot. Seen with: Closing the last ~0.10-0.20 m to the panel in front of the button: Earlier Attempt 1 bounced between approach and settle every 0.3-0.6 s with alternating sideways pulses and froze at [2.23, 0.97] for 40 s; AFTER committed to straight normal stepping and reached pressing range in ~3 s. Seen in 1 start policy across 1 task.*

### What reduced collisions, balance losses or falls (did not by itself complete the task)

**[BO29] Clearance (robot fact).** When walking, reversing, or turning near obstacles to avoid or through a narrow passage (width close to the robot's ~0.50 m standing body width) with both hand targets set to None, the uncommanded hanging arms do not stay within the torso width: they swing 0.31-0.48 m horizontally from the pelvis (up to ~0.40 m forward along pelvis +x and up to ~1.0 m high during reversals), causing arm and hand collisions even when the pelvis has ~0.19 m clearance: Command both hands to an explicit compact tucked pose in the pelvis frame (e.g. [0.15, 0.22, -0.12] and [0.15, -0.22, -0.12]) during all non-reaching phases, overriding a hand target only when actively reaching for something to touch or move. This pins measured hands to ~0.10-0.15 m along pelvis +x and ~0.25 m laterally (~0.25-0.30 m planar distance from the pelvis) across walking and reversals and removes arm-swing collisions; note plainly that this reduced unsafe collision episodes (8/8 to 4/8) but did not by itself complete the task (0/8 clean successes).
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
*Not tested: Preventing lower-body (leg/foot) collisions in narrow passages or near surfaces, preventing arm brushes during active reaching, completing passage traversal by itself, or kneeling tuck height. Seen with: Traversing the 0.55 m wall/gate gap sideways and stopping/turning near the button panel. Seen in 1 start policy across 1 task.*

**[BO30] Clearance.** When aborting a misaligned approach to a narrow passage between obstacles to avoid (width close to the robot's ~0.50 m standing body width) and retreating to re-align after already turning into the narrow sideways profile: Use a dedicated retreat stage that walks away omnidirectionally (backward/sideways via base_velocity) while keeping the narrow-profile sideways heading locked—never turning to face the retreat velocity—and keeping hands tucked until well clear of the passage face (> ~1.0 m away, and within ~0.75 m of the staging point), adding obstacle repulsion within ~0.52 m of passage boundaries. This cuts pre-entry arm/hand collisions on retreats, though by itself it does not guarantee passage crossing or full task completion.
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
*Not tested: Eliminating leg, foot, arm, or torso collisions once inside a ~0.55 m passage, preventing repeated abort-and-retreat timeouts when lateral centering oscillates, or retreats where another obstacle lies directly behind the robot. Seen with: Aborting a misaligned sideways entry into the 0.55 m gate gap and backing away to retry. Seen in 1 start policy across 1 task.*

**[BO31] Clearance.** When Moving through a narrow passage (about 1.1x standing body width with hanging arms) bounded on both sides by obstacles to avoid: Traverse sideways (heading parallel to the passage sides rather than facing forward with arms tucked in front) from a pre-passage alignment standoff well back from the entrance (~0.85 m beyond the passage edge), finish large heading rotations (>0.22 rad) in place before fine lateral positioning, and use gentle, low-pass-filtered lateral centering feedback during traversal (lower proportional gain near centre, light filtered velocity damping, small integral trim, and a ~2 cm fore-aft pelvis offset) so lateral commands do not oscillate and swing the hanging arms into the sides. This reduced passage collisions substantially, though it did not by itself complete the task reliably.
```python
t_err_c = t_err - t_bias
t_vel_filt = 0.75 * t_vel_filt + 0.25 * t_vel
if abs(t_err_c) < 0.12:
    t_int = float(np.clip(t_int - 0.03 * t_err_c, -0.07, 0.07))
kp_t = 1.35 if abs(t_err_c) < 0.07 else 1.90
v_t = float(np.clip(-kp_t * t_err_c - 0.15 * t_vel_filt + t_int, -0.24, 0.24))
base_vel = 0.43 * passage_n + v_t * passage_t
```
*Not tested: Passages narrower than ~1.1x body width, faster crossings, or eliminating all foot and arm contacts when off-centre. Seen with: Crossing the 0.55 m gap between the two gate slabs. Seen in 1 start policy across 1 task.*

**[BO32] Speed (robot fact).** When Making a small base position adjustment (around 0.07-0.14 m) from near standstill (speed < 0.06 m/s) by pulsing the minimum walking speed (0.40 m/s) with settle pauses (>=0.45 s) between pulses: Do not cap minimum-speed (0.40 m/s) pulses from standstill at <=0.36-0.40 s: that pulse duration can fail to initiate a step at all (pelvis speed stays <=0.06 m/s with zero net displacement), deadlocking the robot until timeout. Hold the command longer (at least ~0.48-0.50 s) or escalate pulse duration/speed until measurable pelvis motion occurs. In this revision, conservative pulse-and-settle positioning avoided collisions in one case only by stalling before the passage and timing out.
```python
if moved_since_last_pulse < 0.015:
    pulse_limit = min(0.80, pulse_limit + 0.12)
else:
    pulse_limit = max(0.48, base_pulse_for(dist))
```
*Not tested: Short pulses at higher commanded speeds (>0.40 m/s) from standstill, or whether step-initiation latency differs between forward, backward, and sideways walking commands. Seen with: Fine lateral alignment in ALIGN_GAP before entering the narrow gate gap in Pair 2 AFTER (and repeated zero-progress pulses at t=2.00-4.00 in Pair 1 AFTER and t=15.70-19.70 in Pair 1 BEFORE). Seen in 1 start policy across 1 task.*

**[BO34] Speed.** When Centering laterally onto a narrow passage axis while advancing toward it, given that any non-zero walking command is clamped up to at least the robot's ~0.40 m/s minimum walking speed: Keep the forward velocity component at or above the minimum walking speed (~0.42-0.44 m/s) and combine it with bounded, velocity-damped lateral corrections (e.g., PD or PD+I capped at +-0.22 to +-0.35 m/s) rather than slowing the forward component below 0.40 m/s when off-centre—otherwise minimum-speed rescaling amplifies small lateral commands into abrupt ~0.40 m/s sideways lunges and zigzagging. This reduced oscillation-driven collisions, though by itself it did not reliably achieve clean passage crossings or task completion.
```python
# Keep forward speed >= min walk speed (~0.42 m/s) so min-speed
# clamping never amplifies the lateral correction v_w.
v_w = clamp(-1.0 * w_err - 0.55 * vel_w, -0.22, 0.22)
v_n = 0.44
base_vel = clamp_walk_vel(v_n * n_hat + v_w * w_hat, 0.42, 0.50)
```
*Not tested: Eliminating passage-side contacts once inside a ~0.55 m passage, preventing abort-loop timeouts from tight abort thresholds, or large initial lateral offsets close to a passage without runway space. Seen with: Pre-gap lateral centering in PASS_GAP while approaching the 0.55 m gap between the two wall slabs. Seen in 1 start policy across 1 task.*

**[BO35] Heading.** When Approaching a close stance in front of something to touch mounted on a surface to avoid, while arriving from a sideways heading or a lateral offset (>0.25 m): Do not walk diagonally straight to the final stance while still turning: route via a standoff waypoint (~0.45-0.75 m in front of the surface) using sampled Euclidean-distance clearance checks (>=0.42-0.46 m), command zero base velocity to finish large heading turns (>0.40 rad within ~0.65 m of stance, or >0.28 rad within ~0.25 m) in place before stepping closer, step straight back along the surface normal if pelvis clearance falls below the minimum standoff, and initiate braking using a coast-predicted position. This sharply cut moving collisions and eliminated accidental body hits on the thing to touch, but did not by itself complete the task or eliminate all coasting collisions.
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
*Not tested: Braking lookahead times longer than 0.30 s (0.30 s still under-predicted 0.60-0.88 s coasting), or cramped spaces where a 0.45-0.75 m standoff waypoint does not fit. Seen with: Navigating from the gate exit to the stance in front of the panel to press the button without colliding arms or shoulders with the panel or accidentally depressing the button with an arm. Seen in 1 start policy across 1 task.*

### Lessons that disagree
- BO06, BO25: On standing forward reaches near full extension, BO06 closes a P+I feedback loop on measured hand position in y/z (even adding downward z-bias), whereas BO25 warns not to run integral y/z feedback on the measured hand point because it drives commanded z down and pulls the lower contacting fingers off the target.
- BO28, BO01: For predicting stopping coast at slow walking speeds (~0.28-0.40 m/s), BO28 models coasting with a near-constant ~0.35 m baseline plus a small slope rather than a linear tau*speed term, whereas BO01 primarily uses linear velocity-proportional lookahead (0.30-0.75 s * lin_vel).
- BO07, BO09: For small close-range adjustments from standstill at 0.40 m/s, BO09 commands strictly time-capped short pulses (0.10-0.40 s) with settle pauses, whereas BO07 states fixed 0.1-0.4 s pulses fail to initiate a gait step and stall, requiring holding 0.40 m/s continuously until measured velocity or displacement confirms motion.
- BO33, BO21: On gait startup from standstill at ~0.40 m/s, BO33 recommends 0.2 s pulses (lengthening up to 0.4 s) to step, whereas BO21 finds ~0.3-0.7 s startup lag where ~0.2 s pulses yield negligible motion and requires sustaining commands >= 0.5 s or continuously until motion is confirmed.
- BO32, BO33: BO32 finds that 0.40 m/s pulses from standstill capped at <= 0.36-0.40 s can fail to initiate a step at all and require >= 0.48-0.50 s, whereas BO33 recommends 0.2 s pulses capped at 0.4 s for corrective base adjustments.
- BO20, BO08: Inside ~0.85 m of something to avoid, BO20 forbids short close-range forward steps and backs out to a ~0.75-1.15 m runway (or takes a full-coast diagonal hop), whereas BO08 steps directly inward from <= 0.55 m using stall-escalating settled pulses.
- BO20, BO09: Inside ~0.85 m of something to avoid, BO20 forbids short close-range forward steps and backs out to a ~0.75-1.15 m runway, whereas BO09 adjusts directly from close range using strictly time-capped short pulses (0.10-0.40 s).
- BO17, BO10: For small (< ~0.25-0.30 m) standing base adjustments near something to avoid, BO17 backs continuously out to a ~0.8-1.1 m runway for a fresh approach, whereas BO10 adjusts in place using sustained continuous oblique walking at >= 0.41-0.42 m/s.
