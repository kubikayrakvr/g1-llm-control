## Experience memory: lessons about this robot from earlier tasks
Each lesson comes from policy revisions that measurably helped on a different task with the same robot. They are about the robot, not about your task: use those that apply.

### What made tasks succeed

**[NA01] Reach.** When reaching with one hand (standing or lowered) to touch or push something mounted on or near something to avoid, where keeping safe pelvis clearance (~0.30-0.44 m, worsened by a ~0.06-0.16 m backward pelvis shift when squatting) places a straight-on reach near or beyond the pelvis-frame forward clamp (x <= 0.40 m) or near the torso midline: Search across both hands and angled body headings (~0.18-0.82 rad / ~11-47 deg away from facing straight, +angle for the right hand and -angle for the left hand, optionally with a small lateral offset toward the active shoulder) so the active shoulder leads and the target—including push-through depth (~0.025-0.065 m past the face)—sits in the diagonal corner of the pelvis-frame hand box (|y| ~ 0.03-0.32 m, x <= 0.365-0.388 m after accounting for any posture-induced pelvis shift). Verify clearance for the pelvis, both shoulders (~0.21 m lateral), knees, and the idle hand (~0.11 m clear) before accepting the pose; rotate in place while standing before lowering or reaching. Plan the hand trajectory in world space along the surface normal (ray-clamping against workspace limits) and retract the hand close to the body before releasing on retries; if forward x still saturates during a standing reach, increase the in-place yaw twist (~0.04-0.12 rad, subject to shoulder clearance) or switch hands before stepping closer.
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
*Not tested: Two-handed manipulation, high forces (> ~4 N), tight spaces where lateral obstacles block both angled stances, and kneeling reaches for targets below ~0.39 m; does not eliminate walking-approach collisions, leading-leg contacts in very tight standoffs, or light post-press hand brushes against surrounding surfaces. Seen with: Pressing a button mounted on a panel that must not be touched. Seen in 6 start policies across 3 tasks.*

**[NA02] Stopping.** When making short base-position adjustments (< ~0.20-0.55 m) from a standstill near something to touch or avoid, where the 0.40 m/s minimum walking speed causes 0.13-0.58 m of coasting on a stop while brief open-loop pulses (0.1-0.4 s) fail to overcome gait startup inertia and stall: Do not use fixed short 0.1-0.4 s open-loop bursts. Instead, hold a ~0.40-0.42 m/s step command continuously from standstill until measured progress confirms a step has started or a predictive guard fires: stop as soon as measured velocity along the step exceeds a low target-dependent cutoff (~0.09-0.24 m/s, or up to ~0.34 m/s for larger adjustments), displacement reaches a small cutoff (~0.025-0.11 m), a one-sided coast-predicted stop position (~0.42-0.60 s velocity lookahead) reaches the target or obstacle clearance floor, or a safety duration cap (~0.42-0.90 s) expires. Wait until settled (speed < ~0.05-0.07 m/s), measure net progress, and if a pulse stalled (< ~0.02-0.03 m movement) increment the next pulse's duration/velocity budget (or reduce bias on overshoot). Back away reactively if coasting violates minimum clearance, and avoid forcing tight pelvis-center lateral alignment when the target is already within one hand's lateral reach.
```python
v_in = -float(np.dot(lin_vel, outward_normal))
too_close = (d_obs < min_clear - 0.035) or (d_obs - max(v_in, 0.0) * 0.60 < min_clear - 0.03)
pred_d = d_tgt - max(v_in, 0.0) * k_brake
if too_close or pred_d <= d_des + 0.01 or v_in >= v_cap or sub_t >= max_dur:
    vx, vy = 0.0, 0.0
    enter_settle()
# On settle, escalate if a pulse stalled (< 3 cm progress):
if just_moved:
    moved = float(np.dot(robot_xy - move_start_xy, move_dir))
    stall_count = min(stall_count + 1, 5) if moved < 0.03 else 0
    max_dur = base_dur + 0.09 * min(stall_count, 4)
    v_cap = base_v + 0.08 * min(stall_count, 4)
```
*Not tested: Sloped/uneven ground, narrow passages, high-speed stops (> ~0.8 m/s), carrying/pushing objects, and post-stop contacts during squatting or reaching; occasional slow-approach contacts still occurred in tight geometries. Seen with: Closing in on and fine-adjusting pelvis distance and lateral alignment in front of a button panel. Seen in 4 start policies across 3 tasks.*

**[NA03] Stopping.** When walking toward a stopping pose near something to avoid (such as a surface holding something to touch), where the base coasts 0.13-0.58 m over 0.8-1.6 s after a stop command so stopping on current distance, a narrow two-sided band, or a short lookahead overshoots into contact: Slow to near the minimum walking speed (~0.40-0.42 m/s) well before the stopping zone (~0.8-1.0 m out, optionally pausing at a ~0.9 m staging distance) and keep a highest-priority predictive-braking guard active continuously all the way into the target zone. Trigger a zero-velocity stop on a one-sided coast-predicted inequality using a velocity lookahead of ~0.35-0.75 s (typically 0.45-0.70 s, or a nonlinear stopping curve `0.72 * (v - 0.05) + 0.22 * v^2`; ~0.25-0.30 s is tight and risks overshoots unless paired with a forgiving standoff band) for both target arrival and obstacle clearance along the inward normal, then hold `[0, 0]` until measured speed settles (< ~0.07-0.12 m/s). In obstacle velocity shielding, strip inward velocity when the projected position enters the safety margin, and actively command an outward reverse velocity (~0.40-0.42 m/s) if current or coast-projected clearance drops below the critical margin (backing out to ~0.68-0.72 m before re-approaching if caught too close).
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
*Not tested: Approach speeds above ~0.7-0.8 m/s near obstacles, moving obstacles, pushing objects, narrow passages lacking ~0.34 m clearance, and preventing foot-swing or stationary hand contacts once stopped. Seen with: Approaching the button panel after navigating around the wall. Seen in 4 start policies across 3 tasks.*

**[NA04] Stopping.** When walking toward a stopping position near something to avoid or something to touch, where even slow walking (0.27-0.40 m/s) can coast 0.32-0.39 m and coasting varies substantially across stops, so a fixed short linear lookahead underpredicts stopping distance: Predict stopping distance with an adaptive conservative coast model—either an affine model (`c0 + c1 * v`, e.g. `c0 ~ 0.16 m`), a floored linear model (`max(0.31, 0.62 * v)`), a speed-scaled baseline (~0.35-0.40 m), or an adaptive velocity lookahead (`coast_tau * v`, initialized ~0.60-0.65 s)—applied to both target arrival and obstacle clearance while approaching at ~0.40-0.42 m/s. After each full stop (speed < 0.05 m/s), measure actual coast displacement or stop error and update the coast parameters online for any subsequent re-approach; before walking again to fix a small error, check whether turning in place or switching hands already brings the target into reach, and back straight away if coasting lands inside minimum clearance.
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
*Not tested: High speeds (> 0.6 m/s) near obstacles, narrow passages or blocked rear space preventing a backup-and-reapproach cycle, and transient speed spikes before online parameters adapt. Seen with: Approaching a button mounted on a panel that must not be touched by any body part other than the hand. Seen in 3 start policies across 2 tasks.*

**[NA05] Posture (robot fact).** When staging the standing base (pelvis z ~ 0.78-0.79 m) before lowering into a squat (pelvis z ~ 0.58-0.63 m) to touch or push something low ahead of the robot, including near something to avoid: Expect the pelvis to shift horizontally backward along the robot's facing direction by ~0.07-0.12 m (~0.5 * height drop, larger for deeper squats) during the stand-to-squat transition while the knees bend forward (and to shift forward again on rising). Stand ~0.08-0.12 m closer before lowering (keeping >= ~0.22 m standing clearance from obstacles for forward-projecting knees and >= ~0.15 m lateral shoulder clearance), evaluate hand reachability (including push-through margin inside x <= 0.40 m) at the predicted backward-shifted post-squat pelvis pose while verifying body clearance at both standing and lowered poses, and update the shift estimate online from measured post-lower displacement. Allowing oblique body headings (up to ~1.0 rad) reduces how far the backward shift pulls away from the surface and unlocks diagonal hand reach (~0.47 m) while keeping hands tucked instead of kneeling; if post-squat forward x still saturates, stand up and reposition closer.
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
*Not tested: Horizontal pelvis shift during kneeling (pelvis z ~ 0.49 m, which caused forward arm/leg contacts at ~0.35 m standoff), shallow squats near 0.72 m, targets below ~0.42 m requiring kneeling, and two-handed reaches that preclude oblique headings. Seen with: Squatting in front of a panel to reach and press a button mounted at z=0.52 m. Seen in 3 start policies across 2 tasks.*

**[NA06] Reach.** When positioning the base in front of something to touch and push forward (requiring inward travel and force) near something to avoid, where forward hand targets clamp at x <= 0.40 m, extending an arm can recoil the standing pelvis 1-5 cm backward, and standing at >= 0.36-0.41 m leaves little or no push-through headroom: Position the pelvis closer to the contact face—around 0.27-0.35 m when standing (roughly 0.34 m squatting, 0.36 m kneeling), accounting for target protrusion beyond any backing surface to avoid—so the contact face and a ~0.05 m push-through point leave ~0.05-0.15 m of forward headroom inside x <= 0.40 m. Align the active shoulder laterally (~0.12-0.16 m offset, or pick the hand matching the target's pelvis-frame y sign after stopping, optionally adding up to +-0.30 rad yaw) to keep |y| in the shoulder lane (~0.05-0.29 m). During the push, ramp the inward hand target ~0.085-0.12 m past the contact face. If a reach saturates x = 0.40 m without completing the press, trigger a re-approach that strictly reduces the acceptable standoff below the failed distance (setting a mandatory-move flag so retract-induced pelvis recoil cannot re-accept the same spot) or alternates hands.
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
*Not tested: Flush targets with zero protrusion when obstacles block standing within ~0.35 m, high forces (> ~4 N), and verified squat/kneel distances in traces; standing closer increases approach coasting-collision risk, and holding deep overshoot targets after completion causes post-success hand contacts with the backing surface. Seen with: Standing in front of a panel to press a button requiring 10 mm travel (~2 N). Seen in 3 start policies across 2 tasks.*

**[NA07] Stopping.** When fine-positioning the base within ~0.30-0.80 m of a surface to avoid to close a small normal distance (smaller than one stride, ~0.24-0.28 m), given the 0.40 m/s minimum walking speed, ~0.5-0.7 s gait-initiation lag, and 0.13-0.58 m stopping coast: Close small normal distances obliquely/diagonally rather than stepping straight toward the surface: cap the inward normal velocity component small (0.10-0.22 m/s, scaled to remaining clearance margin) or set the step's forward fraction to `need_fwd / ~0.24-0.28` and divert the remainder of the 0.40 m/s minimum speed parallel/laterally along the surface so a single stride produces only a small inward advance without coasting into the obstacle. Brake along the normal using a ~0.50-0.85 s velocity lookahead, hold `[0, 0]` until fully settled (speed < 0.05-0.07 m/s), and for fine adjustments from standstill hold 0.40 m/s until measured speed/displacement confirms motion (e.g. speed >= 0.14-0.16 m/s and displacement >= 0.06 m or duration >= 0.20 s) before stopping.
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
*Not tested: Tight passages where obstacles block tangential/lateral space on both sides, speeds above 0.6 m/s near surfaces, cluttered target windows, and stationary hand contacts during manipulation. Seen with: Approaching and fine-positioning in front of a panel-mounted button after pushing a box to a goal. Seen in 3 start policies across 2 tasks.*

**[NA08] Clearance.** When transitioning between standing and squatting/kneeling (or retracting an arm) close to something to move or avoid (within ~0.30-0.45 m / arm reach in front of the pelvis): Before lowering posture, command both hands to an explicit retracted, wide pelvis-frame tuck pose (e.g. x = 0.15 m, |y| = 0.22-0.28 m, z = -0.10 to 0.00 m) instead of None, and wait until measured hand x < 0.20 m before lowering. Hold both hands tucked throughout lowering and standing up, keep the inactive hand tucked while one arm acts, and slew active hand targets smoothly (<= 0.04-0.05 m per 0.1 s step) out to the target and back to tuck before standing up to avoid obstacle impacts and torso self-contacts.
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
*Not tested: Tight side clearance where |y| = 0.28 m could brush lateral obstacles, walking with tucked hands, and active-hand contacts with a backing surface immediately behind something to touch. Seen with: Squatting down and standing up close behind a box before and after a two-handed squat push. Seen in 2 start policies across 2 tasks.*

**[NA09] Clearance.** When walking, turning, braking, backing up, or performing fine base positioning and single-arm reaches within roughly 0.60-0.90 m of something that must not be touched: Do not leave both hand targets as None near obstacles (hanging arms swing widely beyond the ~0.50 m body width during gait and turns). Actively command both hands to a compact tucked pelvis-frame pose (e.g. [0.15, +-0.22, -0.08]) whenever within ~0.60-0.90 m of something to avoid and throughout alignment, fine approach, posture changes, and retraction—leaving both hands None only in open space. Keep the inactive hand tucked while the other hand acts, slew the working hand smoothly back to tuck before moving or changing posture (rather than snapping), and pair with coast-predicted (~0.35 s) obstacle-repulsion checks.
```python
TUCK_L = [0.15,  0.22, -0.08]
TUCK_R = [0.15, -0.22, -0.08]
if phase == 'NAVIGATE' and min_clearance_to_avoid >= 0.80:
    left_hand, right_hand = None, None
else:
    left_hand, right_hand = TUCK_L, TUCK_R  # override only the active hand during reach
```
*Not tested: Narrow passages (< ~0.5 m) where tucked arms at |y| = 0.22 m may clip, fast walking (> 0.68 m/s) where arm swing may aid balance, and stationary hand contacts during active reaching or abrupt post-outcome snaps to tuck. Seen with: Maneuvering near and pressing a button on a forbidden panel. Seen in 2 start policies across 2 tasks.*

**[NA10] Reach.** When lifting a hanging arm and reaching forward near full extension to touch or press a small target mounted on a surface to avoid, where hand tracking error (1-8 cm, including standing forward-reach z landing 4-7 cm high) exceeds target accuracy: Select the active hand after settling from the target's lateral sign (or offset the base laterally by ~+-0.12 m so the target sits in front of the active shoulder). Run closed-loop P+I servoing on measured hand error in the tangent / (y, z) plane through both pre-contact standoff (~0.10 m) alignment and forward pushing—gating integral updates until after initial arm lift (~0.15-0.45 s) with integral bounds around +-0.08 to +-0.14 m (and optionally initializing a ~-0.03 m downward z bias when standing near full reach). Only advance inward push depth (ramping up to ~0.085-0.10 m past the contact face and holding >= 0.3 s) while lateral/vertical error remains small (~0.02-0.055 m), and stop advancing or retract promptly once actuation is detected to avoid brushing the surrounding surface. If a push stalls without effect, retract to standoff before stepping through small (~2-3 cm) lateral/vertical offsets, then switch hands or step closer.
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
*Not tested: Squat or kneel postures, tight corridors blocking lateral shoulder offsets, and preventing all unused hanging-arm or post-press surface contacts; running lengthy multi-offset scan cycles without closing distance sooner can exhaust episode time limits. Seen with: Pressing the red button (10 mm travel, ~2 N) mounted on the panel. Seen in 2 start policies across 2 tasks.*

**[NA11] Stopping.** When Closing the base from a staging standoff (~0.50-0.85 m) into a tight working distance (~0.25-0.40 m) directly in front of something to touch that is mounted on or next to something to avoid, when the walker cannot command speeds below 0.40 m/s: Pause outside a wider transit margin (~0.65-0.85 m) to align heading and correct large lateral offsets before closing inside ~0.44 m; stop the initial inward approach early using a ~0.40-0.55 s coasting velocity lookahead and wait to settle (~0.9 s). Close the final ~0.22-0.50 m only via strictly time-bounded short velocity pulses at 0.40 m/s (1-4 control steps, ~0.10-0.40 s, cut off immediately if inward speed exceeds ~0.14 m/s or the ~0.40-0.55 s lookahead reaches the target or clearance margin) followed by full settle pauses (~0.85 s) between pulses.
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
*Not tested: Moving obstacles, medium-speed transit collisions around obstacles, idle hand brushes during reaching, and tight passages lacking a 0.65-0.85 m pre-approach standoff. Seen with: Approaching the button panel after placing the box on the goal. Seen in 2 start policies across 2 tasks.*

**[NA12] Speed.** When making a small normal positional adjustment (~0.10-0.30 m) toward or away from a surface or something to avoid while standing still, where 0.1-0.2 s velocity pulses stall and sustained straight walking at the 0.40 m/s minimum speed risks coasting into contact: Use continuous oblique ('crab') walking: sustain a velocity command at >= 0.41-0.42 m/s total speed (for ~0.6-1.4 s until braking triggers) decomposed into a small normal component (~0.08-0.25 m/s) plus a large tangential/lateral component (`sqrt(v_min^2 - v_norm^2)`) with hysteresis on the lateral sign to prevent oscillation. Stop and settle once a normal braking margin (~0.32 s velocity lookahead) predicts entering the target band or a lateral bound is reached.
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
*Not tested: Narrow corridors or corners lacking ~0.15-0.30 m of lateral clearance, sub-5 cm lateral precision without a second step, and occasional long (~0.45 m) coasting overshoots. Seen with: Closing the final ~0.10-0.30 m in front of the panel to stand within arm reach of the red button without stalling or overshooting. Seen in 2 start policies across 2 tasks.*

**[NA13] Contact force.** When using walking contact to push a tall, freestanding, tippable movable object whose top is near standing hanging-hand or pelvis height (~0.55-0.78 m) and whose sliding force (~12 N) is smaller than fast-walking impact momentum: Before contact and throughout pushing and settling, lift both hands above the object's top (e.g. pelvis-frame [0.15, +-0.26, 0.18], ~0.85-0.90 m world height when standing) so the arms do not strike high on it. Keep commanded push speeds near the walker's lower bound (0.40-0.46 m/s rather than >= 0.50 m/s) to avoid impulsive tipping kicks, require tighter heading alignment before entering and continuing a push (~0.22 rad entry, ~0.42 rad abort), reduce lateral steering gains when close, and pause base motion if the object's center height rises (indicating rocking/tilting) so it settles flat before pushing again.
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
*Not tested: Objects taller than raised hand height (~0.90 m), lighter or more easily tipped objects, and the standalone recovery effect of the height-based rocking pause; occasional tipping still occurred on some layouts. Seen with: Pushing the 0.40 x 0.40 x 0.70 m, 3 kg box to the green goal marker on the floor. Seen in 2 start policies across 2 tasks.*

**[NA14] Clearance.** When navigating past or staging near something to avoid while walking, where body width with hanging arms is ~0.50 m and gait swing plus stopping coast (~0.5 m) sweep beyond the pelvis center: Plan routes (including outer corner waypoints) with a navigation clearance margin of ~0.60-0.72 m around things to avoid (never relaxing fallback paths below ~0.55-0.60 m), and slow to ~0.40-0.56 m/s near corners and within ~0.45 m of the margin. Evaluate line-of-sight shortcuts and velocity-filter braking/deflection at a coast-predicted base position (`pos + 0.35-0.45 * vel`) in addition to current position, and fall back to sliding tangentially at 0.40 m/s along the closer boundary when repulsion cancels desired velocity instead of commanding zero.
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
*Not tested: Narrow passages tighter than ~0.60-1.1 m where wide clearance margins cannot fit, dynamic obstacles, close-approach phases where margins are relaxed, and idle hand brushes near something to touch; wider detours also increase path length and time usage. Seen with: Navigating around a wall placed between the robot and a panel with a button. Seen in 2 start policies across 2 tasks.*

**[NA15] Clearance (robot fact).** When Whenever lowering the pelvis into a squat, holding a squat, retracting a hand while squatted, or standing back up within ~0.20-0.50 m of something to avoid—including on single control steps during phase transitions: Never leave both hand targets set to None while squatting or transitioning into/out of a squat: with both hands None, the whole-body controller swings both arms 0.34-0.50 m forward of the pelvis for counterbalance, and even a single 0.1 s tick of None while squatting causes a ~0.24 m forward arm lunge and base jerk. Explicitly command compact tucked pelvis-frame hand targets (e.g. [0.15-0.18, +-0.22, -0.10 to -0.06]), slew-limited at ~0.05-0.08 m/step, on every control tick throughout lowering, reaching (for the idle hand), retracting, and standing up until measured pelvis height returns to standing (~0.72-0.74 m), keeping measured hands ~0.11-0.18 m ahead of the pelvis.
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
*Not tested: Arm sweep during kneeling transitions, side obstacles at |y| ~ 0.22-0.30 m, and active-reaching contacts very close to a forbidden surface (which tucking alone does not prevent). Seen with: Squatting, reaching, retracting, and standing up close to a vertical panel to press a low button. Seen in 2 start policies across 1 task.*

**[NA16] Reach.** When lowering into a squat or kneel to reach a low thing to touch (~0.5 m high, ~0.30-0.38 m away), where the pelvis tilts forward by 13-18 deg (not reported directly as scalar pitch/roll) so converting world-frame hand targets using only scalar yaw introduces ~0.10 m vertical error at ~0.40 m reach: Reconstruct the 3D world-to-pelvis rotation matrix (or estimate pelvis pitch) from the observed world and pelvis coordinates of both hands (falling back to yaw-only if the vectors are short or nearly collinear), and transform world-frame hand targets and tracking errors with that tilted frame while holding heading fixed and slewing hand commands smoothly. Pair this with offsetting the base laterally by about one shoulder offset (~0.14 m, accepting 0.03-0.26 m to the active hand's side) instead of centering the torso, and choosing a moderate squat pelvis height slightly above the target (~0.08 m above, lowering further only if z commands saturate).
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
*Not tested: High reaches above pelvis height, nearly collinear arms, very low targets requiring kneeling (<0.37 m), and applying high forward push travel/force right near the 0.40 m x-reach limit (some layouts still touched cleanly but fell short of full actuation depth or had hand-obstacle collisions during kneeling retries). Seen with: Reaching forward in a squat (tilt 13-16 deg, pelvis z=0.58-0.61 m) to press a low button at z=0.52 m mounted on a panel. Seen in 2 start policies across 1 task.*

**[NA17] Stopping.** When using standing walking contact to position something to move into a small target region (~0.10 m radius) where it must remain settled, given the 0.40 m/s minimum walking speed, post-stop base coasting, and the risk of in-place turning bumping it back out: Add a global guard across standing modes that immediately commands zero base velocity and enters a settle stage as soon as the object enters the target margin, freezing commanded heading to current yaw inside that margin instead of tracking the shifting target bearing. Close the final ~0.30 m with short minimum-speed (~0.40-0.42 m/s) standing nudges (with tight lateral alignment) that immediately cut commanded velocity to zero as soon as a velocity/friction-predicted stopping point enters the target, the object starts sliding at close range (> ~0.10-0.20 m/s), or a small partial displacement (~0.035-0.085 m) occurs. Wait in a settle stage until both robot (< ~0.08-0.12 m/s) and object (< ~0.03-0.04 m/s) nearly stop before holding, nudging again, or backing straight away radially (if within ~0.06 m of its rear extent) to orbit and push back on overshoot.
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
*Not tested: Hand-only manipulation tasks prohibiting lower-body contact, much lighter or lower-friction objects or sloped floors where coasting causes repeated overshoots, and cluttered spaces blocking orbiting after overshoot. Seen with: Stopping and holding the sliding box inside the 0.10 m goal radius after a walking push. Seen in 2 start policies across 1 task.*

**[NA18] Stopping.** When walking at ~0.40-0.60 m/s to push a sliding movable object toward a tight target position (or switching to stationary fine adjustment near the target), where commanding zero velocity still leaves the base coasting ~0.25-0.35 m and continuing to push during deceleration: Predict remaining distance to the target by subtracting both the moved object's own sliding stopping distance (`v_obj^2 / ~7-8`) and the additional forward travel from the robot base coasting into it (a speed-dependent robot coast distance or ~0.12-0.25 * v_rob minus any current gap). Walk at minimum speed (~0.40 m/s) within ~1 m of the target, command zero base velocity early (~0.20-0.28 m before the target or once `d_target - extra_travel <= target_margin`) so braking coast delivers the final impulse without overshooting, and use the same projected stop position when backing up or aligning. When aborting a push to back away, command reverse walking velocity immediately on the transition step rather than sending a zero-velocity stop tick first.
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
*Not tested: Objects with substantially different mass or sliding friction, confined spaces blocking orbiting to re-align, and cases where stopping early leaves the object 0.12-0.25 m short and reliant on stationary fine positioning. Seen with: Walking-push of a 3 kg box (0.40 x 0.40 x 0.70 m) toward a floor goal marker with a 0.10 m success radius. Seen in 2 start policies across 1 task.*

**[NA19] Sequencing.** When a touching or pushing stage fails or times out without succeeding and transitions back to base repositioning to step closer or switch hands for a retry, where decrementing a nominal target within the approach acceptance band causes an infinite retry loop without moving: Diagnose push failure from actual hand penetration past the contact surface along the inward normal (e.g. < 8 mm) rather than only checking if the hand stayed in front of the target. Compute the new standoff strictly relative to the robot's actual measured distance minus a step larger than the positioning tolerance (`min(d_target, d_now) - step`, moving by at least ~1.5 cm while respecting minimum safe obstacle clearance) so repositioning actually steps closer. If already at minimum safe clearance (or after a failed attempt), switch to the opposite hand and preserve that hand/side override through intermediate posture stages instead of recomputing the hand from geometry.
```python
if d_now > min_d + 0.015:
    # Ensure d_now > d_target + d_tol so repositioning actually moves
    d_target = max(min_d, min(d_target, d_now) - 0.035)
else:
    active_hand = "right_hand" if active_hand == "left_hand" else "left_hand"
    lat_target = 0.13 if active_hand == "left_hand" else -0.13
```
*Not tested: Cases where both hands are obstructed or out of vertical reach requiring posture changes or re-navigation, and preventing collisions during re-approach. Seen with: Retrying button presses in front of a panel after shallow contact without triggering the 10 mm press. Seen in 2 start policies across 1 task.*

**[NA20] Reach.** When reaching forward from a standing stop with passive hands to touch something using closed-loop lateral and vertical feedback on measured hand position, where running integration during arm-raise transients or during forward push/contact can wind up the target off the intended alignment: Align the hand laterally and vertically using closed-loop feedback on measured hand error while keeping forward x retracted (~0.14 m short of the target), gating integral accumulation until after the arm has settled (>= ~0.45 s) and error is small (< ~0.06 m) with low gain and bounded integral limits (+-0.035 m to avoid windup, up to +-0.12 m). Once lateral/vertical error is small (< ~0.025 m), freeze the integrator and hold the y/z offsets constant while ramping x forward during the push phase. If a contact attempt fails near the midline, persist a hand-switch override across retract and re-entry stages rather than re-selecting the same hand from target sign.
```python
if sub_phase == 'PRE' and dt_sub >= 0.45:
    ey = target_p[1] - hand_p[1]
    ez = target_p[2] - hand_p[2]
    if abs(ey) < 0.06:
        iy = max(-0.035, min(0.035, iy + 0.08 * ey))
    if abs(ez) < 0.06:
        iz = max(-0.035, min(0.035, iz + 0.08 * ez))
# During 'PUSH', hold iy, iz constant (no integration)
cmd = [clamp(target_p[0], 0.15, 0.40),
       clamp(target_p[1] + iy, y_lo, y_hi),
       clamp(target_p[2] + iz, -0.15, 0.28)]
```
*Not tested: Squatting or kneeling reaches; aggressive pre-alignment gains (~0.35) can cause brief wrist-torso self-contacts, holding the target after completion causes idle-mode surface contacts, and some layouts still touched with too little force/travel. Seen with: Closed-loop hand servoing in REACH_PRESS to align and press a button on a panel. Seen in 2 start policies across 1 task.*

**[NA21] Speed.** When Standing still near something to avoid or something to touch and needing a small base-position correction (too close to an obstacle or slightly out of reach): Do not issue brief (0.1-0.2 s) velocity pulses—the walker has ~0.4-0.5 s startup lag before stepping and brief pulses produce zero base displacement. Instead, walk continuously backward away from the obstacle (holding heading fixed until clear of it) to a runway standoff (~0.8-1.1 m away), stop, and execute a fresh sustained approach.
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
*Not tested: Confined spaces without ~0.8-1.1 m of free backing runway behind the robot, intermediate pulse durations (0.5-0.8 s) vs full back-up, and whether holding heading fixed during initial backup is independently necessary. Seen with: Recovering when the robot stopped too close to or too far from the button panel: BEFORE fired 0.1 s pulses and stayed frozen for 55 s, whereas AFTER backed up to 1.12 m in front of the button and re-approached. Seen in 1 start policy across 1 task.*

**[NA22] Repeatability.** When Standing still within ~0.25-0.44 m horizontally of something to touch while near something to avoid, after base locomotion stops with 15-40 cm position spread: Rather than walking again to hit one fixed (x, y, yaw) stance, search in place from the actual stopped pelvis position over both hands and heading angles (e.g. +/-50 deg from facing the target) to pick a (hand, yaw) where both the target and push-through depth lie inside the pelvis-frame hand bounds and projected shoulder (~0.23 m lateral) and knee (~0.21-0.24 m forward, 0.12 m lateral) points clear nearby obstacles; then rotate in place with zero base velocity before lowering and reaching.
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
*Not tested: Targets requiring two hands or a fixed body heading, or targets low enough to require kneeling. Seen with: Pressing a low button mounted on a panel after stopping at an imprecise position in front of the panel: AFTER rotated in place to a clearance-checked yaw instead of walking to a single fixed pose. Seen in 1 start policy across 1 task.*

**[NA23] Reach.** When extending a hand in a squat (forward torso tilt ~14-16 deg) to align with and push something to touch straight along a surface normal without scraping an adjacent surface to avoid: Because the measured hand sags 0.06-0.12 m below the naive commanded pelvis-frame target in a squat, initialize an upward z bias (~0.075 m) and run closed-loop perpendicular (P+I or integral) error feedback on the measured world hand position while hovering at a pre-contact standoff (~0.10 m) and continuing through the forward push with an offset cap large enough to absorb the sag (~0.09-0.16 m). Gate forward push advance on small perpendicular error (< ~0.035 m), and clip push targets along the approach ray against the pelvis-frame (x, y) hand workspace limits rather than clamping x and y independently so hitting a forward bound halts along the normal instead of sliding sideways.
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
*Not tested: Completely preventing finger brushes against a surrounding surface during pressing, applying high forces (> ~3 N) such as sliding heavy objects, or guaranteeing actuation on every geometry (some layouts still missed full press depth). Seen with: Aligning and pushing a low panel-mounted button in a squat without brushing the surrounding panel. Seen in 1 start policy across 1 task.*

**[NA24] Stopping.** When positioning the standing base to a precise stand-off (~0.30-0.40 m) in front of something to avoid (such as a surface holding something to touch), and the base settles out of band within ~0.85 m or less than one coast length (~0.40-0.45 m) from the target stand-off: Come to a full stop at a distant staging point (~0.9-1.2 m away) first to calibrate coasting and ensure clean braking runway, then brake during a single steady-state approach using an adaptive coasting estimate (~0.35 m or `0.04 + tau * v`, `tau ~ 0.48 s` adapted online) plus a hard proximity stop. Never take short straight-in forward steps toward something to avoid from within ~0.85 m / one coast length: if too close or out of band, either back straight out to full runway distance (~0.75-1.15 m) before approaching again, or take a purely lateral / diagonal hop whose total length is at least one coast distance while its inward component lands at the desired stand-off.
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
*Not tested: Confined spaces without ~0.75-1.15 m of free backing space or lateral room for diagonal hops, narrow post-retry acceptance bands (which can cause repeated backup/approach loops to time out), and post-approach kneeling collisions. Seen with: Approaching the panel to press the low red button without ramming feet, legs, or hands into the panel. Seen in 1 start policy across 1 task.*

**[NA25] Speed (robot fact).** When starting to walk from a standstill to make a small base-position adjustment (~0.05-0.30 m) near something to touch while subject to the controller's ~0.40 m/s minimum walking speed: Expect ~0.3-0.7 s of continuous >= 0.40 m/s velocity command before the gait controller initiates stepping and builds pelvis speed (~1.0 s to reach full walking speed): do not duty-cycle short (~0.2 s) open-loop velocity pulses separated by stops, because they produce negligible speed (<= 0.05-0.08 m/s) and < 0.01-0.03 m of displacement, stalling the robot indefinitely. Sustain any walking command continuously for at least ~0.5 s (up to ~0.9-1.2 s) until measured velocity/position confirms stepping and closed-loop predictive braking stops it; when a closing speed slower than 0.40 m/s is needed, walk continuously at a shallow oblique angle (total speed >= 0.40 m/s, ~0.14-0.23 m/s toward the target, remainder lateral with sign hysteresis).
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
*Not tested: Intermediate open-loop pulse durations (0.25-0.45 s), pulsing while already mid-stride, narrow passages blocking oblique walking, sub-5 cm adjustments without first-step overshoot, and eliminating all slow close-range foot/hand contacts. Seen with: Creeping the remaining 3-15 cm toward a button panel after stopping slightly too far back. Seen in 1 start policy across 1 task.*

**[NA26] Reach (robot fact).** When standing still and extending one hand forward near pelvis height to reach something to touch, sizing the stopping distance relative to the pelvis-frame hand workspace limits (x <= 0.40 m, |y| <= 0.35 m): Expect two systematic reach offsets: extending one arm forward shifts the standing pelvis backward by about 2-4 cm, and at the straight-ahead workspace clamp (x = 0.40 m, y ~ 0) the measured hand point falls ~3 cm short (reaching only ~0.37 m from the current pelvis, or ~0.33-0.35 m from the pre-reach pelvis), leaving no stroke to push past a target at 0.36-0.38 m; commanding toward the diagonal (x = 0.40 m, |y| ~ 0.26-0.28 m) achieves ~0.44-0.46 m of measured horizontal reach from the pelvis.
*Not tested: Squatting or kneeling postures, two-handed simultaneous reaches, or targets near the upper/lower z limits (-0.15 m or +0.28 m in the pelvis frame). Seen with: Standing reaches toward the panel button (z = 0.86 m vs standing pelvis z = 0.78-0.79 m) in both paired rollouts. Seen in 1 start policy across 1 task.*

**[NA27] Posture.** When deciding whether to change standing, squatting, or kneeling posture after a failed reach toward something to touch, given that the measured hand routinely sits 0.04-0.08 m off from the commanded z target: Trigger posture transitions only from the target's pelvis-frame z coordinate relative to the arm z-workspace limits (e.g. z < -0.11 m to lower posture, z > 0.24 m to raise posture), rather than from measured hand-to-target z error.
```python
if target_pelvis[2] < -0.11 and posture != "kneel":
    posture = "squat" if posture == "stand" else "kneel"
elif target_pelvis[2] > 0.24 and posture != "stand":
    posture = "squat" if posture == "kneel" else "stand"
```
*Not tested: Tasks where the target genuinely lies below -0.11 m or above 0.24 m in the pelvis frame and requires a posture change to reach. Seen with: Reaching for a button at z=0.86 m while standing (pelvis z=0.78-0.79 m), where steady-state hand z tracking overshoot reached 0.90-0.92 m. Seen in 1 start policy across 1 task.*

**[NA28] Repeatability.** When Positioning the base in front of something to touch before raising an arm, when a single closed-loop step and coast lands with several centimetres of distance scatter and ~5-10 deg of heading error: Accept a wider initial base stance window (~0.15 m deep, ~0.24 m lateral, ~0.16 rad heading) so arm reach absorbs base scatter, and only tighten the maximum standoff (e.g., by ~0.04 m) after retracting the arm if a reach command saturates near maximum forward reach short of contact.
```python
in_stance = (d_min <= d_target <= d_max) and (abs(lat_err) <= 0.24) and (abs(yaw_err) <= 0.16)
if pushing and t_push >= 1.5 and hand_cmd_x >= 0.395 and hand_normal_gap > 0.065:
    d_max = max(d_min + 0.03, min(d_max, d_target - 0.04))
    retract_and_reapproach()
```
*Not tested: Recovering from marginal contact where the hand touches without enough travel/force (when the retry check only fires on large gaps), and targets requiring precise hand orientation or two-handed contact. Seen with: Deciding when the robot is close enough in front of a panel to stop walking and reach for the button. Seen in 1 start policy across 1 task.*

**[NA29] Reach (robot fact).** When lowering from standing (pelvis z ≈ 0.78 m) into a deep squat (pelvis height 0.54-0.60 m, squat_height around 0.57 m) to reach or push something low in front of the robot with both hands commanded to low, inward targets (z around -0.15 m, |y| <= 0.15 m in the pelvis frame): Expect the pelvis to shift ~0.11-0.14 m backward during the deep-squat transition and expect a 10-13 cm forward reach shortfall: even at the maximum x = 0.40 m, z = -0.15 m command, measured hands only reach ~0.28-0.30 m horizontally ahead of the pelvis. Commanded inward near the midline at small x (0.16-0.18 m), the hands stall near horizontal x ~ 0.02-0.06 m while staying wide at |y| ≈ 0.26-0.29 m, and moving hands inward while lowering causes wrist-hip or shoulder-torso self-contact. Never cap or throttle forward hand x commands to measured hand x plus a small margin (which deadlocks extension), keep hands outside the hips while squatting down, cap repeated stalled squat attempts so the policy can recover, and prefer standing body/leg contact when permitted.
*Not tested: Shallower squats (squat_height 0.65-0.72 m), kneeling posture, wider (|y| >= 0.20 m) or higher (z >= -0.05 m) hand targets while squatting, and whether removing the measured-x hand throttle alone makes deep-squat pushing succeed. Seen with: BEFORE's squat-and-hand-push cycles attempting to push a 0.70 m tall box from behind at pelvis height 0.54-0.60 m. Seen in 1 start policy across 1 task.*

**[NA30] Speed.** When repositioning the base by a short distance (<0.30 m) from standstill to align with something to move or something to touch, given the 0.40 m/s minimum walking speed and slow step initiation from rest: Do not use fixed-duration (0.1-0.2 s) open-loop velocity pulses alternated with zero velocity: starting a step from rest at 0.40 m/s takes ~0.8-1.5 s of continuous command, so short timed pulses leave the robot deadlocked in place. Instead, hold the minimum walking speed continuously until measured base speed actually rises (e.g., >0.18 m/s) or a short velocity-projected position (pos + 0.16 * vel) enters the ready zone, then command zero velocity to brake. Accept a wide longitudinal staging band (aiming purely laterally when already within that band) and stop walking to turn in place once inside the spatial zone.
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

**[NA31] Contact force.** When sliding a floor-standing object that requires substantial push force (~12 N or more) into a target zone and any body contact with the object is allowed: Stay standing with both arms held high and wide out of the way (e.g. [0.15-0.18, +-0.28 to +-0.29, 0.22] m in the pelvis frame) and use walking pushes with the legs, hips, and pelvis all the way through final positioning rather than switching to stationary squat hand-pushes. Slow to minimum walking speed (~0.40 m/s) within ~0.42-0.60 m of the target and command a stop a coasting margin (~0.18-0.22 m predicted remaining distance) before the target so stopping coast delivers the object; reserve squat hand-pushes only as a last-resort fallback if repeated walking nudges overshoot.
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
*Not tested: Tasks restricting contact to hands only, fragile or very low/easily tipped objects, heavier items, confined spaces restricting walking clearance, and whether the squat-push fallback succeeds when triggered. Seen with: Pushing a 3 kg box (0.40 x 0.40 x 0.70 m) across the floor to a goal marker within 0.10 m. Seen in 1 start policy across 1 task.*

**[NA32] Sequencing.** When a state machine alternates between an orbiting/go-around stage and a close-approach/alignment stage behind something to move whose close staging target lies inside the obstacle-avoidance clearance radius (e.g. ~0.5-0.6 m from the object center), especially when mode transitions output zero velocity and reset stage timers: Evaluate obstacle-clearance guards for both modes against a single shared outer staging point placed strictly outside the exit clearance radius (e.g. ~0.55 m behind the object's face), rather than testing segment-to-center clearance against a close final staging point that lies inside the threshold. Separate exit and re-entry guards on the same geometric quantities (longitudinal position behind the item and clearance/radial distance) with explicit non-overlapping hysteresis margins (~0.07-0.10 m), test segment blocking strictly on the forward interior (ignoring obstacles behind the travel direction or endpoints), stage at the wider standoff until laterally aligned before stepping in, command the new stage's walking velocity immediately on transition instead of zero velocity, and include a mode timeout fallback.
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
*Not tested: Cluttered scenes with multiple obstacles or narrow passages where an outer radial staging point (~0.55 m behind or ~0.9-1.0 m orbit radius) is obstructed; does not prevent separate retry-counter loops or subsequent close-manipulation timeouts. Seen with: Orbiting around a 0.40 x 0.40 x 0.70 m box to realign behind it for a close squat push after overshooting the goal. Seen in 1 start policy across 1 task.*

**[NA33] Reach.** When extending a hand forward near full reach (x ~ 0.35-0.40 m in the pelvis frame) to press something to touch, where the measured hand point sits 4-8 cm above the commanded pelvis-frame z while the contacting fingers sit below/beyond it: Do not close an integral feedback loop on (target_pos - measured_hand_point) in y/z during the push, because it drives the commanded z downward and pulls the contacting fingers off the target. Command the target's nominal pelvis-frame (y, z) steadily while ramping x, and only step through small discrete (y, z) offsets if the push stalls without effect.
```python
# Command nominal target (y, z) in pelvis frame; no integral hand-point error
search_offsets = ((0.0, 0.0), (0.0, 0.03), (0.0, -0.03), (0.03, 0.0), (-0.03, 0.0))
off_y, off_z = search_offsets[search_idx]
tgt_hand = clamp_hand(hand, push_x, target_y_pelvis + off_y, target_z_pelvis + off_z)
```
*Not tested: Very small targets where steady-state hand tracking error exceeds the target's size, or low targets requiring squat/kneel postures. Seen with: Pressing a standing-height button at z=0.86 m: BEFORE's integral feedback saw left_hand_z at 0.90-0.92 m and drove a_left[2] down from 0.07 to -0.04 (dropping button travel to 0.0 mm except when dither bumped z back up); AFTER held a_left[2]=0.07 steady and pressed cleanly despite measured left_hand_z=0.94 m. Seen in 1 start policy across 1 task.*

**[NA34] Clearance.** When pushing, circling around, walking closely past, or departing from an upright waist-high movable object (~0.7 m tall) that can tip or spin if struck by hanging arms, while at least ~0.60-0.65 m away from anything that must not be touched: Command both hands high and tucked close to the chest in the pelvis frame (e.g. [0.15, +-0.24, 0.20-0.22], placing hands ~0.92-0.98 m above the floor) instead of leaving hand targets as None while pushing, decelerating, and departing within ~0.62 m of the movable object—gating this off whenever closer than ~0.60-0.65 m to something that must not be touched. When circling on the wrong side of the object closer than ~0.44 m, steer radially away before orbiting around it, and brake before a tight target region using a distance proportional to both robot and object forward velocities (`0.16 + 0.28 * v_rob + 0.20 * v_obj`).
```python
if dist_to_movable < 0.62 and dist_to_avoid > 0.65:
    left_hand = [0.15, 0.24, 0.22]
    right_hand = [0.15, -0.24, 0.22]
else:
    left_hand = None
    right_hand = None
```
*Not tested: Movable objects taller than ~0.9 m (above raised standing hands), maneuvering around a movable object sitting within ~0.6 m of something to avoid, and preventing all leg/pelvis tipping impacts. Seen with: Pushing a 0.40 x 0.40 x 0.70 m, 3 kg box to a floor goal and walking away from it afterward. Seen in 1 start policy across 1 task.*

**[NA35] Contact force.** When applying forward push force to something to touch or actuate, merely having the front contact surface inside the hand workspace is insufficient because the measured hand lags forward wrist targets by 1-4 cm; if the commanded target hits the x <= 0.40 m clamp shortly past the surface, the hand stalls with < 2 N of force: Before ending the approach stage, transform a push-through point (~0.06 m past the contact surface along the inward normal) into the robot's actual pelvis frame and require it to fit inside the hand's [x, y] workspace (with ~3 cm lateral margin). During the push stage, ramp the target well past the surface (up to ~0.10 m) rather than capping push depth at the remaining margin to x = 0.40 m.
```python
push_w = [target[0] - 0.06 * nx, target[1] - 0.06 * ny, target[2]]
push_p = world_to_pelvis(push_w, rob_pos, rob_yaw)
y_min, y_max = (-0.05, 0.35) if hand_key == 'left_hand' else (-0.35, 0.05)
reach_ok = (
    0.20 <= push_p[0] <= 0.415
    and (y_min + 0.03) <= push_p[1] <= (y_max - 0.03)
)
```
*Not tested: Heavy objects requiring much larger force (> 10 N) where deeper push-through targets might destabilize balance or cause collisions; holding deep push targets after actuation can cause post-success hand brushes. Seen with: Pressing a spring-loaded button requiring 10 mm travel (~2 N) mounted on a panel. Seen in 1 start policy across 1 task.*

**[NA36] Stopping (robot fact).** When Stopping the robot near something to avoid or inside a narrow positioning band (~0.05-0.15 m) after walking at slow speed (~0.28-0.40 m/s): Model stopping coast with a near-constant baseline distance (~0.35 m, adapted online from observed stops within ~0.22-0.48 m) plus only a small slope above minimum walking speed, rather than a linear tau*speed term. Ramp predicted coast to zero below ~0.08 m/s and gate braking triggers on actually moving (speed along travel > ~0.10-0.12 m/s after >= 0.15 s) so braking never fires from rest and stalls the robot.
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
*Not tested: Turning while braking, high-speed obstacle grazing, or surfaces with different friction; repeated back-and-forth hops can still take ~30 s to converge inside a narrow band. Seen with: Walking up to a panel to press a low button without colliding: BEFORE used tau*v (predicting ~0.10 m at 0.40 m/s) and coasted into the panel on all 10 layouts; rejected Attempt 3 braked from rest and stalled for 45 s; AFTER used baseline d_coast=0.35 with motion-gated braking. Seen in 1 start policy across 1 task.*

**[NA37] Stopping.** When aligning laterally behind something to move before transitioning into a forward walking push, given the robot's minimum walking speed (~0.4 m/s) and 0.13-0.58 m coasting when stopping or redirecting: Use a moderately wide lateral entry tolerance to start the forward push (around 0.13 m, relaxing to ~0.15 m after several seconds, roughly a quarter to a third of body width) and a looser lateral abort limit while still well behind the item (around 0.22 m beyond 0.35 m gap, tightening to ~0.17 m near contact), so residual lateral momentum from alignment settles onto the push line during the forward run-up instead of overshooting and triggering an abort/re-align cycle.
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
*Not tested: Does not prevent forward coasting into the item near the destination or balance loss during sideways/backward orbiting; not tested with narrower movable items (< ~0.4 m wide). Seen with: Lateral alignment behind a 0.40 m wide box prior to a walking push toward the floor goal on the compared layout. Seen in 1 start policy across 1 task.*

**[NA38] Speed (robot fact).** When making small standing base adjustments (such as backing away from something to avoid or fine-tuning position before reaching) using discrete velocity pulses at the ~0.40 m/s minimum walking speed, a single 0.1 s pulse does not initiate a step and leaves the base stationary: Use multi-tick velocity pulses of at least 0.2 s (2 ticks) with an explicit tick counter, measure actual base displacement after settling, and automatically lengthen subsequent pulses (up to ~0.4 s) if the robot moved less than ~0.03 m.
```python
if pulse_start_xy is not None:
    if float(np.linalg.norm(robot_xy - pulse_start_xy)) < 0.03:
        min_pulse_ticks = min(4, min_pulse_ticks + 1)
    pulse_start_xy = None

# Start a new corrective pulse
pulse_ticks_left = max(min_pulse_ticks, 3 if err_dist > 0.16 else 2)
pulse_start_xy = robot_xy.copy()
```
*Not tested: Exact 0.2-0.4 s adaptation thresholds were not directly exercised in the traced rollout (which landed without invoking a pulse), and kneeling retries still timed out or collided on some layouts. Seen with: Backing away from a panel after overshooting too close to a low button during standing alignment. Seen in 1 start policy across 1 task.*

**[NA39] Posture.** When the robot must lower into a squat to touch something below standing hand reach (~0.42-0.63 m above the floor), because the robot cannot walk while squatting and lowering into a squat shifts the pelvis ~0.10-0.14 m backward and pitches it forward ~10-17 deg (more in deeper squats), pushing targets beyond the 0.40 m forward hand reach and tilting pelvis-frame z targets: Choose a squat pelvis height just low enough for the target to sit comfortably inside the hand's downward pelvis-frame workspace (e.g. target_z + ~0.11 m, clamped to [0.57, 0.72] m) instead of bottoming out at 0.57 m; pre-position the standing base closer to the target by the expected backward squat shift (~0.05-0.13 m, increasing with squat depth, while respecting obstacle clearance) before squatting; and estimate pelvis pitch from the measured world-vs-pelvis hand vectors to rotate world hand targets into the tilted pelvis frame. If a squat reach still falls short, stand up and step closer relative to the actual pre-squat standing distance.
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

**[NA40] Balance.** When navigating around an obstacle or reposition arc that requires a large heading change (e.g., remaining detour angle > 0.9 rad or heading error > 0.45 rad relative to the body yaw): Point the commanded heading toward the travel waypoint during the large detour rather than snapping immediately to the final task heading, and cap the commanded walking speed to the minimum stable walking speed (0.40 m/s) whenever the heading error exceeds ~0.45 rad.
```python
if orbiting and ang_rem > 0.9 and dist_to_wp > 0.25:
    heading = math.atan2(to_wp[1], to_wp[0])
else:
    heading = final_heading

heading_err = _wrap_angle(heading - rob_yaw)
if abs(heading_err) > 0.45:
    speed = 0.40
```
*Not tested: Navigating narrow passages or tight obstacles where turning to face the waypoint could sweep arms/body into side obstacles; does not prevent movable-object tipping. Seen with: Orbiting ~180 deg around a box to reach the opposite staging point to push it toward a goal. Seen in 1 start policy across 1 task.*

**[NA41] Sequencing.** When using a velocity-predictive stopping threshold (margin + k * forward_speed) to compensate for stopping coast in a walk-then-stop state machine while only slightly outside the target tolerance: Gate the predictive stop condition on actual forward motion above stance-sway noise (e.g., robot forward speed > 0.12 m/s or moved-object speed > 0.05 m/s), and track whether a walk cycle moved the target object; if a cycle stopped with no progress, disable the robot-velocity pre-stop on the next cycle until the object itself moves or enters the tolerance.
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

**[NA42] Sequencing.** When Switching between a fine base-positioning stage and a settle/check stage when the base is 0.05-0.25 m outside the desired stance and walking commands are clamped to >= 0.40 m/s: Do not let the positioning stage exit to the settle stage (except on a collision safety brake) until the robot has genuinely initiated a step (e.g., speed >= 0.16 m/s, displacement >= 0.07 m, or a ~1.5 s timeout). Add a lateral deadband (e.g., |d_lat| <= 0.15 m) so small lateral errors do not hijack the normalized 0.40 m/s velocity into alternating sideways bursts instead of pure normal-axis stepping, and relax stance acceptance bounds slightly after repeated failed settle retries.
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
*Not tested: Obstacles directly behind the robot during a committed step; does not by itself eliminate all timeouts or moving hand collisions during approach. Seen with: Closing the last ~0.10-0.20 m to the panel in front of the button: Earlier Attempt 1 bounced between approach and settle every 0.3-0.6 s with alternating sideways pulses and froze at [2.23, 0.97] for 40 s; AFTER committed to straight normal stepping and reached pressing range in ~3 s. Seen in 1 start policy across 1 task.*

### Lessons that disagree
- NA10, NA33: NA10 uses closed-loop P+I feedback on measured hand (y, z) error during forward pushing (including downward z bias when standing), whereas NA33 forbids y/z integral feedback on the measured hand point during near-full-reach pushes because it pulls the lower contacting fingers off the target.
- NA20, NA10: NA20 freezes the lateral/vertical hand integrator during the forward push phase to prevent contact windup, whereas NA10 continues updating integral error feedback throughout the push.
- NA36, NA03: NA36 models slow-walking stopping coast as a near-constant ~0.35 m baseline rather than linear tau*speed, whereas NA03 primarily uses velocity-proportional tau*v stopping lookaheads (0.35-0.75 s) that underpredict coast at slow speeds.
- NA24, NA02: When settled out of band within ~0.55-0.85 m of something to avoid, NA24 prohibits short straight-in forward adjustments and backs out to >=0.75-1.15 m runway (or hops diagonally), whereas NA02 steps directly inward from standstill with motion-terminated micro-steps.
- NA02, NA11: For close-range base adjustments near something to avoid, NA02 warns against fixed 0.1-0.4 s velocity pulses and holds 0.40 m/s until measured speed/displacement confirms stepping, whereas NA11 uses strictly time-bounded 0.1-0.4 s velocity pulses separated by settle pauses.
- NA38, NA25: NA38 reports that 0.2 s (2-tick) velocity pulses at 0.40 m/s initiate small base steps (extending up to 0.4 s), whereas NA25 reports that 0.2 s pulses fail to move the base due to 0.3-0.7 s gait startup lag and require sustained >=0.5 s commands.
