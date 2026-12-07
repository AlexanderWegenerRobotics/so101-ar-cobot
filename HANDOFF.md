# Hardware bring-up hand-off (Dec 7)

State of the real SO-101 after one working session by Florin: what runs, what was measured, what changed in the
code, and what is left. Everything below is on Florin's Mac in his working copy. **Nothing has been committed or
pushed yet.**

## Where things stand

| Area | Status |
|---|---|
| Arm calibrated, joint directions checked against the model | Done |
| Timing and stopping measurements (your `Delay_Measurements_Needed` list) | Done, except gripper position with a ruler |
| Measured values in `config/supervisor.yaml` | Done, UPPAAL model not regenerated |
| Real controller driving the arm through the launcher | Works (`real_arm` profile) |
| Blind grasp, lift, carry, release of a small object | Works |
| Camera | It is the wrist camera on the gripper, not a fixed overhead camera. Tag detection from it works, lens calibrated, positions not verified yet |
| Camera-guided pick | Not done |
| Safety supervisor on the real arm | Not started, needs Quest hand tracking |
| Task node (sorting, handover) on the real arm | Not started |
| Sim | 5 handover tests fail when the real calibration file is present (parked) |

## The hardware as found

- SO-101 follower, 12 V STS3215 servos (bus reads 12.3 V), port `/dev/tty.usbmodem5CE51157671`, LeRobot 0.7.0,
  macOS, conda env `cobot` (Python 3.12).
- **No RealSense.** The only robot camera is the USB camera mounted on top of the gripper. It is a wide (fisheye)
  lens at 1920x1080. macOS numbers it camera 0 or 1 depending on the session; the other number is the laptop camera.
- No cubes, bins or 3D-printed base plate on site. QR codes and AprilTags were printed on paper (see Print sheets).
- Quest 3: not used in this session.

## Arm calibration

`config/calibration/so101_follower.json` exists locally. Three things were wrong on the way and are fixed in it:

- Shoulder pan had a range of 18 ticks (never moved during the first calibration). Recalibrated: 733 to 3301.
- Wrist roll zero was 92 degrees off after the recalibration. `homing_offset` set back to -85 by hand (the value of
  the first calibration, within 8 degrees of the servo center).
- Gripper `range_min` had a stray reading of 900. Set to 1475 by hand (measured closed position).

Joint directions: all six match the MuJoCo model with `sign: 1`, no `joint_map` change. In the reference pose
(upper arm vertical, forearm horizontal) every joint reads about 0. The camera sits on top of the gripper at wrist
roll -90.

**Do not commit the calibration file as is.** The sim loads it when present, and the real gripper range then makes
5 tests in `tests/test_sim_handover.py` fail ("missed the grasp (gripper at 0)"); with the file moved away all 20
pass. Either fix how the sim maps the real gripper range or keep the file untracked.

## Servo gain

LeRobot's default position gain (P = 16) left the arm 5 degrees off its command at rest and 8 cm behind it at full
speed. Raised to **P = 32** (`position_p_coefficient` in `config/robot.yaml`, new key, passed through
`make_robot()`). 48 was tried: 5 to 13 % better, first signs of less damping on the pan, not kept.

The same key reaches the sim arm (it scales its stiffness), so rerun the sim tests before committing it.

## Measurement results

Tool: `python -m controls.measure` (new, see Files). It drives the robot directly with the controller's planner
and trajectory, commands at 60 Hz, encoders sampled at about 1 kHz. 10 runs per case, worst case reported.
Positions are from the encoders through the kinematic model. Raw data: `logs/measure/<time>/raw.csv` and
`summary.csv` on Florin's Mac (also `measure_gain32.zip` on his Desktop, `logs/measure/measure_run.zip` for gain 16).

### Worst cases at task speed (`max_speed` 0.25, speed scale 1)

| Quantity | Placeholder | P = 16 | P = 32 | In config now |
|---|---|---|---|---|
| Command latency (command sent to servo moving) | 0.03 s | 0.085 s | 0.070 s | 0.10 (incl. bus stall) |
| Stopping time (stop to gripper within 5 mm of rest) | 0.10 s | 0.20 s | 0.122 s | 0.13 |
| Gripper stopping distance | 0.025 m | 0.081 m | 0.058 m | 0.06 |
| Elbow stopping distance | none | 0.028 m | 0.016 m | comment only |
| Top gripper speed | 0.5 m/s | 0.63 m/s | 0.66 m/s | 0.66 |
| Gripper acceleration | 3.0 m/s^2 | 2.2 m/s^2 | 2.3 m/s^2 | 3.0 (bound holds) |
| Gripper position error at rest | 0.01 m | about 0.03 m | 0.018 m | 0.02 |

### By speed, P = 32 (worst of 10, pan / lift / elbow sweeps)

| `max_speed` | Gripper speed at stop | Gripper stopping distance |
|---|---|---|
| 0.10 | 0.25 to 0.27 m/s | 0.017 to 0.021 m |
| 0.175 | 0.43 to 0.45 m/s | 0.034 to 0.038 m |
| 0.25 | 0.51 to 0.61 m/s | 0.043 to 0.058 m |

### Notes on the numbers

- Stop = the command freezes (what the controller does at speed scale 0) and the servos catch up. The stopping
  distance is the servo lag at that speed.
- The pan creeps through its last millimeters for up to 0.67 s. That is counted as distance, not time.
- Motor bus stalls: at the controller's rates (60 Hz send, 30 Hz read) the worst call in 3 minutes took 30 ms
  (11 calls over 10 ms). Under 1 kHz reading, stalls reached 114 ms. The 30 ms is added to `command_latency`.
- Speed and acceleration peaks come from the 69 of 90 runs without a stall (time stamps next to a stall are late).
- Rest error in joints at P = 32: shoulder lift up to 2.2 degrees, elbow 1.5, others under 0.7.
- **Not measured:** real gripper position against the calculated one with a ruler (none on site). A grasp test
  showed the gripper picks cleanly when commanded about 1 cm below the object's middle, so use
  `--grasp-offset -0.01` for now.

## Changes in `config/supervisor.yaml`

Top section (fixed S, what UPPAAL checks): `latency` 0.05 to 0.15 (0.05 hand tracking estimate, still unmeasured,
plus 0.10 command latency), `arm_speed` 0.5 to 0.66, `stop_time` 0.10 to 0.18 (so `arm_speed * stop_time / 2`
covers the measured 0.058 m).

`ssm:` section: `command_latency` 0.10, `stopping_time` 0.13, `stopping_distance` 0.06,
`robot_position_uncertainty` 0.02, `arm_accel` unchanged.

Consequences the team has to decide on:

- **Fixed S grows from 0.23 m to 0.44 m**, more than the arm's reach (about 0.32 m). With the fixed rule any hand
  near the work area stops the arm. Lower task speed is the lever: at `max_speed` 0.175 the stopping distance is
  0.038 m and top speed 0.46 m/s.
- **Regenerate and verify the UPPAAL model** (`python supervisor/uppaal/gen_model.py --verify`). `margin` was tuned
  for the old numbers and may need retuning.
- `ssm.standstill_joint_speed` still carries its "tune on the real arm" note, not touched.

## Camera and perception

The code assumed a fixed overhead RealSense located once from the three base-plate QR codes. With the camera on the
gripper that cannot work (from the highest look-down pose it cannot see all three codes, and it moves with every
pick). What was built instead:

- `make_camera("opencv")`: plain USB camera, settings in a new `opencv:` block of `config/camera.yaml`.
- `perception/wrist_camera.py`, `WristTagTracker`: the camera pose comes from the joint angles through the
  `wrist_cam` camera of `sim/model/so101.xml`. No QR codes needed.
- `perception.node:WristObjectPublisher`: looks only after the arm has stood still for 0.3 s, publishes `objects`,
  keeps the last seen pose of tags out of view, saves the current image to `logs/wrist_camera.png`.
- `python -m controls.demo --look PAN`: moves to a look-down pose (camera about 21 cm above the table) and prints
  the tags in view.

Tested on the arm: the look pose works and the camera read tags 1, 10 and 14 from the printed sheet. Detection
flickered in dim light.

`perception/calibrate_lens.py` (new) calibrates the lens from the uncut printed tag sheet and writes the
`intrinsics:` line of `config/camera.yaml` itself. It was run on the real camera and wrote
`fx: 981.1, fy: 978.3, cx: 977.3, cy: 605.9` with 8 distortion coefficients (the first guess had been fx 1200). The
reprojection error of that run was not recorded; rerun it if positions look wrong. **Positions from the camera have
not been checked against the arm yet** (the hover test below).

Limits of a wrist camera that affect the project design:

- It sees a patch of the table, only while the arm stands still. A cube moved since the last look has a stale pose.
- `controls/demo.py` pick-and-place checks the cube against the gripper while carrying and checks it in the bin
  after release. Both assume continuous tracking and need adapting.
- The task node's tracking of cubes the human takes needs a look step or a second, fixed camera.

## Print sheets

`cobot_print_sheets.pdf` (generated in this session, not in the repo): page 1 is a paper base plate, the base
outline with the three QR codes in their `world_markers.yaml` positions (checked with the repo's detector, within
0.1 mm); page 2 has two copies of cube tags 10 to 17 (24 mm, for 3 cm cubes) and bin tags 1 and 2 (40 mm). Print at
100 %. Page 1 is still needed for the Quest; the wrist camera does not use it.

## Files added or changed

| File | Change | Tested on |
|---|---|---|
| `controls/measure.py` | New: latency, stop, bus tests, CSV output | Real arm |
| `controls/README.md` | One table row for `measure.py` | n/a |
| `controls/demo.py` | `--pose X Y Z`, `--gripper`, `--look PAN` | Real arm |
| `hardware/__init__.py` | Servo gains from `robot.yaml`; `opencv` camera backend; intrinsics from config | Real arm |
| `config/robot.yaml` | Local: port, `position_p_coefficient: 32`, `_i_: 0`, `_d_: 32` | Real arm |
| `config/supervisor.yaml` | Measured values (above) | Loads; UPPAAL not rerun |
| `config/launch.yaml` | Profiles `real_arm` (controller + pass-through) and `real` (+ wrist camera) | Real arm |
| `config/camera.yaml` | `opencv:` block (index, 1920x1080, calibrated intrinsics) | Real arm |
| `perception/__init__.py`, `perception/node.py` | `camera` parameter, `apriltag_wrist` source, `WristObjectPublisher` | Real arm |
| `perception/wrist_camera.py` | New: `WristTagTracker` | Real arm (detection), synthetic (geometry) |
| `perception/calibrate_lens.py` | New: lens calibration | Real camera (result not yet verified by a hover test) |
| `config/calibration/so101_follower.json` | Local calibration, two values edited by hand | Real arm |

`controls/measure_stop.py` is untouched; `measure.py` supersedes it for the config numbers. The sim defaults
(`backend: sim` everywhere) are unchanged; the real profiles select hardware through node parameters.

## How to run what works

```
conda activate cobot                      # every new terminal starts in (base)

# terminal 1: real controller, pass-through supervisor, NO safety checks
python launch.py real_arm                 # or: real  (adds the wrist camera)

# terminal 2
python -m controls.demo --home
python -m controls.demo --pose 0.20 0 0.10 --gripper 60 --speed 0.05
python -m controls.demo --look 0          # needs the real profile

# measurements (launcher stopped, hold the arm upright at the start)
python -m controls.measure                # about 10 minutes
python -m controls.measure --tests bus    # 3 minutes, arm holds still
```

The arm goes limp when the launcher or a measurement exits: hold it first. The `real` profile needs
`sim/generated/scene_manifest.json` (`python -m sim.scene_builder`).

## Next steps, in order

1. **Commit and push** Florin's working copy (without the calibration file, or after the sim fix), and add the
   print sheets PDF to the repo.
2. Lens calibration: done (see Camera and perception). Redo with `python -m perception.calibrate_lens` if the camera
   or its focus changes; want a reprojection error under 1 px.
3. **Hover test:** bin tag 1 flat on the table (or a tagged 3 cm cube) 20 cm in front of the base, `--look 0`, then
   `--pose` to the printed x y at z 0.05. If the gripper is not above the tag by a consistent offset, the camera
   mount differs from the model (correct the `wrist_cam` pose or add an offset). Add light if detection flickers.
4. **Adapt pick-and-place to the wrist camera** (look, pick from the snapshot, look again to confirm the bin), then
   `python -m controls.demo --tag N --grasp-offset -0.01`.
5. **Decide the camera question as a team:** wrist camera with look steps, or an additional fixed overhead camera
   for continuous cube tracking (the original design).
6. **Regenerate and verify UPPAAL**, retune `margin`, and decide the task speed given the 0.44 m fixed S.
7. **Supervisor on the real arm:** Quest app deployed, hand tracking over the bridge, QR page 1 under the base, then
   replace the pass-through supervisor in the `real` profile and measure the hand-tracking latency (the 0.05 s in
   `latency` is still an estimate).
8. **Task node on the real arm** (sorting, then handover).
9. **Sim:** fix the gripper range mapping with a real calibration file, rerun all tests with P = 32.
10. Optional: ruler check of the gripper position, a proper checkerboard calibration, `standstill_joint_speed`
    tuning.
