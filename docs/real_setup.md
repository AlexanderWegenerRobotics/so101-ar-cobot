# Real setup: status, new location, Quest

Status on Dec 9, 2026 (branch `real-quest`).

## Status

The robot side works on the real hardware: the SO-101 sorted all 8 real cubes with the safety supervisor in the loop. What is left is the Meta Quest.

| Part | State |
| --- | --- |
| Overhead camera finds cubes and bins | Done |
| Arm reaches where it is told (within ~0.5 cm) | Done |
| Grasp, carry, set down in the bin | Done (8 of 8) |
| Safety supervisor in the loop | Done, no hand data yet |
| Arm slows, stops and resumes (camera guard) | Done |
| Quest hand tracking into the supervisor | To do |
| Person and robot sorting together | To do |
| Tests | 180 passed, 2 sim stacking failures (Alex) |

Measurements behind each setting: project doc "Hardware Bring-up (Dec 9)".

## Setup at a new location

Moving the camera or the arm means redoing steps 5 to 8. Allow about 45 minutes.

**Bring:** SO-101 with power supply and USB cable, RealSense (tape stays over its projector window) with a USB-C cable, a camera stand, the printed base plate sheet (W1 to W3), the 8 cubes (tags 10 to 17), the 2 bin tags, the Mac.

1. **Light:** bright and even. No other tags or QR codes in view.
2. **Arm:** sheet taped flat, arm on its outline, clamped.
3. **Bins and cubes:** blue bin tag (1) about 17 cm forward, 18 cm left of the base; red bin tag (2) about 19 cm forward, 17 cm right. Cubes tag up, 16 to 24 cm out, 3 cm apart.
4. **Terminals:**
   ```bash
   conda activate cobot
   cd ~/Documents/GitHub/so101-ar-cobot/so101-ar-cobot
   ```
5. **Find the camera:** `lerobot-find-cameras opencv`. If the overhead camera is not index 0, set `index_or_path` in the `overhead` block of `config/camera.yaml`.
6. **Place the camera with the live view:**
   ```bash
   python -m tools.camera_check --camera overhead --manifest config/real_objects.json --live
   ```
   Behind the arm, about 50 cm up, looking forward and down. Stop when at least 2 QR codes are green and all 8 cubes and both bins are blue. Fix it in place, press `q`.
7. **Camera-to-arm calibration** (only cube 10 on the table):
   ```bash
   caffeinate -i python launch.py real_overhead          # terminal 1, wait for "table camera at"
   PYTHONUNBUFFERED=1 python -m tools.calibrate_pick --tag 10   # terminal 2
   ```
   Put cube 10 in the open jaws, tag up, ENTER at each spot. It must end with `wrote arm_correction`.
8. **Hover check:** restart terminal 1, then `python -m controls.demo --hover 13`. The jaws should be centred over the cube.
9. **Dry run:**
   ```bash
   caffeinate -i python launch.py real_supervised_sort   # terminal 1, wait for "table camera at" + 5 s
   python -m tools.task_cmd start                        # terminal 2
   ```
   It should end with `all cubes sorted`.

## Finishing with the Quest

**First:** Quest and Mac on the same Wi-Fi. Get the Mac's address with `ipconfig getifaddr en0` and set it as the bridge host in the headset app. Allow incoming connections for Python in the firewall (port 5560).

1. **Frame check:** `python launch.py real_quest_nocubes`, calibrate the headset on the QR codes, then `python -m tools.frame_check`. Touch W1, W2, W3 and the gripper tip: the offsets should be a few mm everywhere.
2. **Hand test:** same profile, move the arm with `python -m controls.demo --pose 0.20 0.10 0.10`. A hand coming closer must slow, then stop the arm; it resumes when the hand leaves.
3. **Full run:** `caffeinate -i python launch.py real_quest_overhead`, wait for the camera, press GO in the headset. Person and robot sort all 8 cubes together.

## Presentation order

1. Camera live view (step 6 above).
2. Robot sorts alone with the supervisor (`real_supervised_sort`).
3. Camera guard: hand slows and stops the arm (`real_arm_camera` + `camera_guard_overhead` in env `cobot-cam`). Optional once the Quest works.
4. Person and robot sort together with the Quest (`real_quest_overhead`).

Record the dry run as a backup video.

## Safety

- Without the Quest nothing reacts to hands: keep hands out while the arm moves.
- Keep a hand near the power switch.
- The arm goes limp when a launcher stops: hold it before Ctrl+C.
- Only one program can use the camera at a time.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `failed to set capture_height` or `fps` | Camera on USB 2; already set to 1280x720 at 15 fps |
| Dots in the camera picture | Tape over the RealSense projector window |
| `plate QR codes seen: none` | Use the live view; move closer, swing the arm off the paper |
| `no objects on the bus` | Wait for `table camera at` |
| `out_of_reach` | Place cubes 16 to 24 cm out |
| `missed the grasp` | Retried automatically; a moved cube is tried again |
| `blocked (tracking error ...)` | Check cables and clearance; if it repeats, `lerobot-calibrate` |

## Open items

- [ ] Alex: review and merge the pull request into `feat/real-quest`.
- [ ] Alex: where the headset app's bridge host is set.
- [ ] Alex: the 2 failing tests in `tests/test_sim_stacking.py` (sim arm latency 0.16 s on every command; `ready_standoff` 0.40 inside the safety distance).
- [ ] Everyone: Quest session (3 steps above).
- [ ] Everyone: dry run in the presentation room.
