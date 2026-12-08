# supervisor

`supervisor.node:SafetySupervisor` sits between the task node and the controller: `arm/goal` -> `arm/command`, plus
`safety` at 30 Hz. Speed and separation monitoring between your hands and the arm. Settings are in
`config/supervisor.yaml` (flat keys: the fixed rule, `ssm:` the velocity based part), `config/hand_tracking.yaml`
(validity, latency budget) and `config/handover.yaml`. Contracts: [`docs/interfaces.md`](../docs/interfaces.md).

| File | What |
|---|---|
| `node.py` | The node: inputs, mode, which rule runs, goal forwarding, `safety` |
| `ssm.py` | ISO 10218-2 math: closest points, closing speed, protective distance, fallback S, speed scale |
| `modes.py` | Mode machine: `normal`, `handover_approach`, `monitored_stop`, `release`, `retreat`, `fallback` |

## Velocity based SSM (`normal`, `handover_approach`, `retreat`)

- Hand: the filtered palm from `hand/state` (Kalman), predicted to now, as a sphere of `ssm.hand_radius`.
- Arm: one capsule of `link_radius` per moving link (shoulder out to the jaw, plus gripper to tool tip).
- For every hand and capsule: closest point on the capsule axis, its velocity from the MuJoCo Jacobian and the joint
  velocities (differenced `arm/state`, so the closest link counts, not only the tool), and with `u` the unit vector
  from the hand to that point:

```
v_h = v_hand . u      v_r = -v_arm . u      v_c = v_h + v_r   (closing speed, positive = approaching)
S_p = max(v_c, v_min) * T_r + max(v_h, v_min) * T_s + S_s + C + Z_d + Z_r
T_r = tracking_latency + 1 / rate_hz + command_latency    (comm and processing: per sample, in the hand's age)
Z_d = sigma_factor * hand position std along u (Kalman covariance)
```

During the reaction time both keep their velocity, so the gap closes by `v_c * T_r`; an arm moving away is credited.
During the stopping time the hand keeps `v_h` and the arm's own travel is `S_s`; an arm moving away is not credited
there. The pair with the smallest margin `d - S_p` decides (`d` = surface distance):

| Margin | Zone | Arm |
|---|---|---|
| > `ssm.slow_buffer` | `clear` | full speed |
| 0 to `ssm.slow_buffer` | `slow` | speed scale `margin / slow_buffer` |
| < 0 | `stop` | holds; released above `ssm.hysteresis` |

A hand following the arm at the arm's speed has `v_c` about 0 and keeps the arm at full speed. With the old
distance zones the same hand put the arm in `slow`, caught up and forced a stop (`test_catch_up_*`).

`safety` carries `protective_distance` (S_p), `closing_speed`, `min_distance` (d), `mode`, `fallback` and
`hand_stamp` (bridge receive time of the hand data used, so `stamp - hand_stamp` is the processing latency).

### Bounded hand acceleration (`ssm.hand_accel_max`)

S_p above holds the measured hand speed through T_r and T_s, so a hand that speeds up after the measurement isn't
covered (UPPAAL finds contact with the arm moving). With `ssm.hand_accel_max > 0` (on, 5 m/s^2) S_p bounds the hand's
acceleration instead (`ssm.protective_distance_accel`). From the hand measurement to the arm standing still,
`tau = age + T_r + T_s`, the hand closes at most

```
reach(v, tau) = v * tau + hand_accel_max * tau^2 / 2, at most hand_speed_max * tau
v = v_h + hand_speed_error
S_p = reach(v, tau) - v_h * age + reach_arm(v_r, arm_age + T_r) + S_s + C + Z_d + Z_r
```

`v_h * age` is taken off because the position is already predicted to now. `hand_speed_error` (0.1 m/s) covers the
Kalman lag and noise: the filter's speed trails a hand that speeds up, so it may read low. The arm gets the same:
its speed is measured one `arm/state` ago (`arm_age`) and it may speed up at `ssm.arm_accel` up to `arm_speed` until
the stop reaches controls. `hand_accel_max: 0` gives back the measured-speed rule.

| Hand | measured speed held | a_max 2 | a_max 5 | a_max 10 |
|---|---|---|---|---|
| still | 0.115 m | 0.258 m | 0.282 m | 0.290 m |
| moving away at 0.3 m/s | 0.115 m | 0.184 m | 0.249 m | 0.274 m |
| approaching at 0.3 m/s | 0.192 m | 0.296 m | 0.297 m | 0.298 m |

(Arm standing, `hand_speed_max` 0.5 m/s, measured p95 latency 0.095 s, Z_d 3 cm; the fixed S is 0.233 m.) From
about 5 m/s^2 up the hand reaches `hand_speed_max` within tau and the cap decides, so S_p is close to a fixed zone,
with credit for a hand moving away. The price: a still hand within about 0.3 m of the arm stops it (a hand
following the arm, a hand waiting at the handover point during the approach). `hand_accel_max` and
`hand_speed_max` are assumptions about the operator, not measurements: real fast hand motions reach several m/s^2
and well above 0.5 m/s (ISO 13855 uses 1.6 to 2.0 m/s), so S_p is only as safe as these two numbers. `arm_accel`,
`stopping_time`, `stopping_distance` and `command_latency` are placeholders until they are measured on the arm.

`ssm.hysteresis` and `hysteresis` are 6 cm: a detection may read up to `tracking_error` (5 cm) off, differently
every time, and with 3 cm one far reading releases a stop.

## Fallback (`fallback`)

Entered from the SSM modes when SSM can't be trusted:

- no `latency` report for 3 publish periods, or `budget_exceeded`
- a hand that has been seen has no `hand/state`, a stale one (older than `validity.max_sample_age` + 1 tick), an
  invalid one, or a position std above `validity.max_position_std`

It leaves after `ssm.fallback_recovery_time` with everything fine, back to the mode it came from. In fallback the
fixed rule below runs with S raised to the ISO 13855 worst case:

```
S_fb = max(S, K * (T_r + T_s) + v_r_max * T_r + S_s + C + Z_d_fb + Z_r)
K = human_speed_fallback (2.0 m/s); if that gives more than far_distance, K = human_speed_fallback_far (1.6 m/s)
and at least far_distance. T_r at the latency budget, v_r_max = arm_speed, Z_d_fb = human_position_uncertainty.
```

With the current config (latency budget 0.12 s) S_fb = 0.680 m. The supervisor starts in fallback (no latency report yet).

### The fixed rule

- Arm: points along every moving link, forward kinematics on the MuJoCo model. The fixed base is not counted.
- Hands: all 26 joints of every hand (`hand`, Quest or sim) at its last tracked detection, and how long ago that was
  (`age`). Only a tracked message resets `age`; a hand that stops being tracked is never forgotten.
- Distance: minimum point distance minus 3 cm link radius and 1 cm finger radius, minus `hand_speed * age`.

| Distance | Zone | Arm |
|---|---|---|
| > S + 15 cm | `clear` | full speed |
| S to S + 15 cm | `slow` | speed scale falls linearly from 1 to 0 |
| < S | `stop` | holds (goal kept); released above S + 3 cm |
| no hand seen yet | `clear` | full speed |

`ssm.enabled: false` runs this rule with the fixed S all the time (the old supervisor, no fallback).

`raw_distance` in `safety` is always this distance without the `hand_speed * age` term, in every mode; the trial log
(`task/trials.py`) records it as `min_hand_arm_m`, so tracking dropouts don't show up as near misses.

## Static handover

| Mode | Rule |
|---|---|
| `handover_approach` | SSM. Entered on an active, locked `HandoverGoal` (unlocked goals are ignored) |
| `monitored_stop` | Tool within `handover_position_tolerance` of the target, no goal running in controls (`ArmState.goal_id` is none: a paused approach trajectory would resume) and every joint below `standstill_joint_speed` for `standstill_time`. No distance rule, the hand may be inside S. Arm goals other than `stop` and opening the gripper are held and answered with `rejected` on `arm/status`. Measured joint speed above `standstill_joint_speed` stops the arm, unless a valid palm is within `near_radius` of the target (then it is a tug, see `release`). Hand-arm distance and fingertip / palm distance to the target are logged |
| `release` | One of: a thumb or index tip of a valid hand (and fine latency) within `handover_radius` (0.06 m) of the target for `release_dwell` (0.3 s), an invalid hand resets the timer; a tug (palm within `near_radius` 0.15 m while the arm or the gripper, faster than `tug_gripper_speed`, is measured moving: the human pulls the cube); the gripper measured open. The cause is logged (`release triggered by ...`). Measured motion with the hand near does not stop the arm (a stop would keep the gripper from opening). The task sends the open-gripper goal. It reaches controls only in `release` with a valid hand still at the target on that tick (a fingertip within `handover_radius` or the palm within `near_radius`); otherwise it is answered `rejected` (`hand not at the handover point`) and the task sends it again |
| `retreat` | Gripper above `gripper_open_threshold`. SSM again |
| `normal` | `HandoverGoal` with `active: false`, from any handover mode (end or cancel) |

The headset shows "reach in" only in `monitored_stop` without a stop (quest_app, Handover marker). During the
approach a hand waiting near the point is inside S_p of the arm and stops it (above), so the person waits about
0.35 m back until the marker turns green (the sim's scripted hand rests at x 0.82 m).

The task cancels a handover whose approach goal is still running (paused by stops) after `release_timeout`, and one
whose open-gripper goal is still held for the hand after `release_timeout` (the cube stays in the gripper). The
retreat has no timeout: it waits for the hand to move back.

The monitored stop doesn't send `stop` to controls, because controls scales the gripper motion with the speed scale
too and the gripper must still open. The arm stands still because no motion goal gets through; if it moves anyway,
the next tick stops it.

## Lost hands

`ssm.lost_hand_model: reachable_set` (default): an invalid hand keeps its last valid palm, grown at
`human_speed_fallback` (2.0 m/s, ISO 13855) since that sample's capture time; SSM uses the nearest point of that
sphere approaching at 2.0 m/s and the arm point at its full speed, and `FALLBACK` starts once the margin is negative.
The ISO speed bound stays; this is not an ignore rule. Grace is about (surface distance - S_p) / 2.0 m/s, i.e. none
below ~0.7 m with today's placeholder numbers. `fallback`: any invalid hand means `FALLBACK` (the behavior before
Dec 3). A hand never valid since startup, and a missing or stale `hand/state` stream, always mean `FALLBACK`.
`ssm.active_hand: left | right` (default `both`) is a study assumption: the other hand's tracking loss is ignored.
Fallback entry and end are logged with cause and duration (`fallback ended after ... (cause: ...)`).

## Every mode

`arm/state` older than `arm_max_age`, or none yet, means stop. `enabled: false` only monitors and logs, never slows
the arm and forwards every goal (baseline trials). `passthrough.py` is the old placeholder (no checks).

Known limitation: a hand that has never been tracked since startup is ignored, so if only the right hand was ever
seen, the left one counts as clear. The UPPAAL model covers one hand.

## Separation distance S

ISO/TS 15066 speed and separation monitoring:

```
S = v_h * (T_r + T_s) + v_r * T_r + v_r * T_s / 2 + C        T_r = latency + 1 / rate_hz
```

`v_h` hand speed, `v_r` arm speed, `T_r` reaction time, `T_s` stopping time, `C` margin. With the current config
S = 0.233 m; the node logs it and S_fb at startup. `latency`, `arm_speed` and `stop_time` are estimates until we
measure them on the real arm.

The task planner (`task/allocator.py`) reads S and `slow_buffer` from this config for its interference prediction,
so it follows any change here (it does not know about S_p).

## UPPAAL

| File | What it is |
|---|---|
| `uppaal/safe_hands_v1.xml` | Fixed 0.2 s timeout on stale hand data. Shows a hand losing tracking while close can touch the arm before it stops |
| `uppaal/safe_hands_v2.xml` | The current rule, verifies the stop |
| `uppaal/gen_model.py` | Writes the model's constants from `config/supervisor.yaml` and runs verifyta |
| `uppaal/check_conformance.py` | Runs the real node and checks every decision against the model's rule |
| `uppaal/accel_check.py` | Coarse model of the SSM rule with the bounded hand acceleration (`ssm.hand_accel_max`) |

The model is 1D and discrete (11.1 ms steps, 5.6 mm units). Every step the hand can move toward the arm, away or
stay, and the detection can be there or missing, so it covers every motion and every dropout or flicker pattern.
Rounding is always on the safe side, the arm always moves toward the hand, slow mode counts as full speed and every
detection may read `tracking_error` too far.

| Query | Result |
|---|---|
| `A[] not deadlock` | satisfied |
| `A[] (d == 0 imply mode == STP)`, hand touches arm only when the arm is fully stopped | satisfied |
| `E<> d == 0`, the hand can reach the arm | satisfied |
| `E<> (stopped_once and mode == MOV)`, the arm can resume after a stop | satisfied |
| `E<> (age >= 15 and mode == MOV and zone == CLEAR)`, no stop during a short dropout when the hand is far | satisfied |

### SSM with the bounded hand acceleration (`accel_check.py`)

One step per supervisor tick, 1D (hand and arm straight toward each other). The units follow the bound: one velocity
unit per tick is `a_max * tick^2`, so the hand changes its speed by at most one unit per tick, and positions are in
half units so both move by the mean of their old and new speed. The rule's S tables come from
`ssm.protective_distance_accel` itself, rounded down, run with the model's hand speed cap, arm speed, `arm_accel` and
stop (each rounded up from the config). Against the supervisor: the decision reaches the arm
`ceil(T_r / tick)` ticks after the state it used, the measured position reads anywhere from exact to
`tracking_error` too far (a new value every tick), the measured hand speed up to `hand_speed_error` too low, the
measured arm speed a tick old, no slow zone (full speed until stopped), hysteresis rounded down. Contact is the palm
sphere touching the capsule while the arm moves; `C` is left to the fingers.

```
python supervisor/uppaal/accel_check.py --a-max 5
python supervisor/uppaal/accel_check.py --a-max 5 --shrink 5            sanity: S 5 cm too small
python supervisor/uppaal/accel_check.py --a-max 10 --rule-a-max 2       a hand faster than the rule assumes
```

| a_max | Hand at most / arm | No contact while the arm moves | Arm at full speed within 20 cm of the hand | Arm stops and moves again |
|---|---|---|---|---|
| 2 m/s^2 | 0.53 m/s / 0.53 m/s at 4 m/s^2 | not finished in 1 h (finer units: 2.2 mm) | not finished in 5 min | satisfied (14 s) |
| 5 m/s^2 | 0.50 m/s / 0.50 m/s at 5 m/s^2 | satisfied (106 s) | satisfied (0.1 s) | satisfied (0.5 s) |
| 10 m/s^2 | 0.67 m/s / 0.67 m/s at 10 m/s^2 | satisfied (16 s) | satisfied (0.1 s) | satisfied (0.2 s) |

Sanity: S 5 or 10 cm too small fails at a_max 5 and 10 (counterexamples in under a second); 1 to 3 cm too small
still passes at a_max 5 (the palm-sphere contact leaves C as slack). A rule that assumes 2 m/s^2 against a hand that
accelerates at 10 fails; one that assumes 5 passes against 10 (the speed cap decides). So the proof holds only for
hands within `hand_accel_max` and `hand_speed_max`, and says nothing about the real values of those.

Sim, seed 0 (`hand_accel_max` 5):

| Scenario | Result | Stopped | Min clearance while moving |
|---|---|---|---|
| sorting_baseline | done in 40.9 s | 25.0 s | see below |
| static_handover | done in 16.1 s | 1.5 s | 0.350 m |
| tracking_loss | done in 17.9 s | 0.7 s | 0.350 m |
| catch_up | 30 s | 28.4 s | |
| sudden_approach | 25 s | 21.5 s | 0.262 m |

The measured-speed rule (`hand_accel_max: 0`, 3 cm hysteresis): sorting done in 37.1 s, stopped 19.8 s; catch_up
stopped 0.1 s; sudden_approach stopped 3.8 s with 1.1 cm clearance while moving. In sorting the operator takes a
cube next to the arm: the arm is already stopped, the padded spheres overlap and the cube pushes the stopped arm a
little, which shows as a negative `min_clearance_moving_m` with every rule (the sim hand doesn't collide with the arm).

### How the velocity based supervisor relates to the model

The model verifies the fixed rule. The node keeps that rule, unchanged, as the floor:

- In `fallback` it runs exactly the modelled rule (same distance update, same `hand_speed * age` term, same
  hysteresis and slow zone) with S_fb >= S. A larger S only makes the arm stop earlier and resume later, so the
  safety query should carry over; that is an argument, not a proof, so `gen_model.py --fallback` checks S_fb in
  the model directly (in a temporary copy, `safe_hands_v2.xml` keeps the fixed S). `check_conformance.py` drives the node without latency report and hand
  state, i.e. in fallback, and checks it against the rule with S_fb; `--legacy` checks the fixed S.
- SSM replaces the rule only while its preconditions hold: a valid, fresh, tight Kalman state for every seen hand and
  measured latency inside the budget. It may let the hand closer than S, which the model does not cover; the
  argument there is ISO 10218-2: S_p bounds how far hand and arm can close during reaction and stopping with the
  measured speeds and latency, plus the covariance margin. As soon as a precondition fails, the next tick is back on
  the verified rule (and stops at once if the hand is inside S_fb).
- `monitored_stop` / `release` let the hand anywhere, but only with the arm verified at standstill and every motion
  goal held, which is the model's `d == 0 imply mode == STP` with the arm already stopped.

With a 10 cm stop distance, or with `C` 0.05 (S = 0.208 m), the safety query fails: one detection that reads a bit
too far releases a stop and the arm stops too late. That's why `margin` is 0.075.

Keeping the model and the node in sync, run both after changing the yaml or `node.py`:

```
python supervisor/uppaal/gen_model.py --verify
python supervisor/uppaal/check_conformance.py
```

`gen_model.py` reads the yaml, takes S from `safe_distance` in `node.py`, converts everything into model units
(times and `tracking_error` rounded up, S, `slow_buffer` and `hysteresis` rounded down) and writes the constants into
`safe_hands_v2.xml`, then runs verifyta. `--check` only compares and exits 1 if the model is out of date. Don't edit
the model's constants by hand.

`check_conformance.py` drives the real `SafetySupervisor` (in fallback, see above) with a fake clock and bus: 200
runs of 30 s with a hand moving toward and away from the moving arm at up to `hand_speed`, tracking that drops out, flickers or goes silent,
and `arm/state` going stale now and then. Every tick it checks that zone, speed scale and stop follow the model's
thresholds and hysteresis, that the distance matches the model's update (only a tracked message resets `age`), that
it is never more than the true distance, and that goals are forwarded unchanged. Exit 1 on any mismatch. `--mutate`
breaks the age rule on purpose to show the check catches it. Takes about 3 minutes.
