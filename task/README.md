# task

Shares the sorting work between robot and human, runs the robot's part, and tells the headset who should do what.

```
mjpython launch.py dev_viewer     # sim + controller + task node + a sim human that does its part of the plan
mjpython launch.py vr             # with the Quest: the task node waits for Go on the wrist menu; the scenario
                                  # button switches between sorting and stacking
```

| File | What |
|---|---|
| `allocator.py` | Who does which cube and in which order (exact DP over the joint schedule). |
| `node.py` | `TaskManager`: tracks cubes, replans on events, executes the robot's jobs, publishes `task/state`. |
| `objects.py` | Cube and bin registry (color, mass, too heavy) from the scene manifest. |
| `trials.py` | One row per trial in `logs/trials.csv` (sorting study, live numbers for the headset). |
| `handover.py` | Static handover: handover point from the predicted hand, `HandoverMachine` (phases after the pick). |
| `stacking.py` | Stacking: pyramid slots, next slot, exact order search, get-ready spot, gone timer. |
| `metrics.py` | Metrics for all scenarios, `logs/runs/<run>/trials.csv`, `events.csv` and (stacking) `handovers.csv`. |
| `summarize.py` | `python -m task.summarize [run_dir]`: comparison per scenario. |

## Allocation

Every open cube is a job: from where it lies to its bin. Robot or human can do it, with three exceptions that make it
a human-only job (shown in the headset as "robot can't: ..."):

- `too_heavy` (registry, payload limit in `robot.yaml`),
- `out_of_reach` (exact IK check with the controller's planner, top-down grasp with up to 25 deg tilt),
- `tilted` (cube not lying flat), `robot_failed` (3 failed attempts), or the operator locked it to the human.

**Time models.** Robot: tool path like the controller plans it (lift, arc around the pan axis, descend) at
0.12 m/s with min-jerk timing, plus pick and place overheads (calibrated against logged runs, within about 15 %).
Human: straight hand path at 0.45 m/s plus about 1.3 s for grasp and release.

**Human paths around the arm.** The human never crosses the robot base: every hand path (hand -> cube -> bin) that
would pass within `keep_out_radius` (14 cm) of the pan axis goes around that circle instead. The detour counts in
the human's time, the sim human walks it, and the headset draws the suggested path on the table.

**Interference.** For a robot job and a human job, `conflict` in [0, 1] is the expected slowdown the safety
supervisor would impose while both run: its speed ramp (1 at S + slow_buffer, 0 at S, both from
`config/supervisor.yaml` plus link and finger radius, so about 42 cm and 27 cm now) applied to the distance between
the human's detoured hand path and the robot's sweep (tool path cube -> bin plus points along the arm back to the
base), averaged along the hand path. Running both at the same time costs `w_interference (1) x conflict x overlap`
seconds: each predicted second of slowed arm counts as one second of time, so `FAST` (alpha 0) is the plan that
really finishes first. A higher weight biases the plan toward keeping you away from the arm at the cost of time.

**Waiting.** Besides picking a cube, the human may wait until the robot finishes its current cube (only offered when
every cube the human could take next conflicts with it). The headset then shows `you: NEXT in 6 s`.

**Solver.** Exact search over the joint schedule with memoization (DP). Whichever agent is free first picks its next
cube or stops. State = (cubes left, free agent, where each agent is, the other agent's current job and remaining
time rounded to 0.25 s, the human's remaining budget). Cost = makespan + interference + 0.05 x human time. Checked
against brute force on random 5-cube instances (identical). 8 cubes: about 13k states, 30 to 60 ms; replans after
the first are 1 to 10 ms.

**Trade-off (alpha).** The human is about 5x faster than the SO-101, so a weighted sum of "time until done" and
"human work" only flips between the two extremes. Instead the node solves for the fastest plan in which the human
does at most K cubes, with K = forced + round((1 - alpha) x doable). Solving all K gives the Pareto front (logged
when the run starts or alpha changes):

```
front: human does <= 2: 2 human / 6 robot cubes, done in 102 s, human 5.5 s
front: human does <= 5: 5 human / 3 robot cubes, done in  50 s, human 13.4 s
front: human does <= 8: 8 human / 0 robot cubes, done in  19 s, human 19.5 s
```

- `alpha = 0`: fastest plan (the robot only takes what it can do without slowing things down)
- `alpha = 1`: least human work (human only gets the human-only cubes)
- `alpha = 0.5`: the robot takes about half of what it can do

## Replanning

The plan is a suggestion. The node replans whenever reality changes: a cube lands in a bin, the human lifts a cube
(any cube, also one planned for the robot), the human puts a cube down outside its bin, a cube moves more than 2 cm,
the robot fails, an operator command, a mode or alpha change, a hand appears, a scene reset. The robot's current
job stays locked; if the human grabs the cube the robot is reaching for, the robot stops and replans.

## Trials and reset

`Reset` on the wrist (`reset_scene`) starts a new trial: the robot stops, drives home with a normal min-jerk move
(gripper opens there), then the sim puts the cubes back (`reset_world` to `sim.control`), then the node waits
paused: `trial N ready, press Go`. A trial runs from Go until all cubes are sorted. Each trial is one row in
`logs/trials.csv`:

`date, trial, completed, layout (seed or default), alpha, duration_s, planned_makespan_s, robot_cubes, human_cubes, human_deviations
(took another cube than suggested), operator_assignments, robot_failures, min_hand_arm_m, slow_s, stop_s, stops`

Safety numbers (minimum hand-arm distance, time in the slow and stop zones, number of stops) only count while the
robot is working on a cube. A reset in the middle writes the row with `completed = 0`.

## Robot execution

Step machine over `arm/goal`: `approach` (6 cm above, gripper open) -> `descend` -> `close` -> `check_grasp`
(gripper must stop on the cube, above 6) -> `carry` (lift and travel to a free spot in the bin as one goal, grasp
monitored every tick: gripper reading and cube distance from the tool) -> `release` -> `check_place` (cube inside
the bin). Bins have 4 drop spots (2x2, 2.5 cm off center); the robot picks the one farthest from cubes already
there. When the plan has no cube left for the robot (all done, or everything open belongs to the human) it drives home
after 1 s (`idle_home_delay`) and waits there. A failure opens the gripper, waits 1 s and replans; after 3 failures the cube goes to the human. A move that
fails as `blocked` (arm hit something, see controls) does not count as an attempt.

## Scenarios

`scenario` param (`sorting` default, `handover`, `stacking`) or `set_scenario` on `operator/command` (`mode: sorting /
handover / stacking`). Switching ends the running trial (`completed = 0`) and waits for the next one; it is refused while the
robot holds a cube.

**Handover** (robot to human, static). The robot does nothing on its own. Pointing at a cube (`select_object`) means
"bring me this one" (queued if the robot is busy, refused with the reason if the robot cannot lift it). Phases:

| Phase | What happens | Leaves when |
|---|---|---|
| `idle` | nothing requested | a request comes in |
| `select` | request queued | the arm is free and the cube lies still |
| `pick` | the normal pick steps (approach, descend, close, check grasp) | grasp ok (or failure: retry, up to 3) |
| `approach` | handover point computed **once** and locked, published on `handover/goal` (Quest shows it), `pose` goal after `propose_time` | goal succeeded **and** supervisor mode `monitored_stop` (it needs `ssm.standstill_time` of measured standstill after the trajectory ends; nothing is sent in that gap) |
| `monitored_stop` | wait for the supervisor | supervisor mode `release` (fingertips dwelled at the point, or a tug). If the gripper closes without the cube while a hand is at the cube (palm within `near_radius` or fingertips within `handover_radius`, seen within `taken_memory`), the cube was taken: open the gripper and continue as after a release. Without a hand near it is lost |
| `release` | open the gripper to `handover_gripper_open` (90, above the supervisor's `gripper_open_threshold` 60) | gripper open and supervisor in `retreat` |
| `retreat` | `retreat` goal (up, then home); SSM may hold it while the hand is still at the arm, no timeout | done: `handover/goal` with `active: false` |

Handover point: palm from `hand/state` (Kalman, if valid and fresh) or the raw `hand` sample, predicted forward by
its age plus `predict_horizon` at constant velocity, moved `standoff` toward the robot, clamped into
`reachable_region` and IK checked (see controls/README). No hand within `hand_wait` (3 s): the default spot from
`human_rest`. The task only follows the supervisor's mode; the release decision (fingertips within `handover_radius`
for `release_dwell`, or a tug) is the supervisor's. A cube pulled out of the closed gripper at the point (also during
the approach, once the supervisor stopped the arm there) counts as taken, never as lost.

Cancel: no reachable point, approach rejected, approach goal still running (paused by stops) after
`release_timeout`, nobody reaches in within `release_timeout` (20 s), or the open-gripper goal still held for the hand
after `release_timeout`: the marker
is cleared and the robot puts the cube into its bin like in sorting. Losing the cube on the way counts as a failed
attempt. Pause stops the arm and resumes the same phase toward the same locked point. A handed over cube is `done`
and no longer tracked.

**Stacking** (robot fetches, human stacks; config/stacking.yaml). It replaced the handover scenario on the headset's
scenario button and runs in the normal scene: switching to it (or back to sorting) drives the arm home and resets the
cubes, in stacking with every cube inside the spawn ring (`reset_world` `mode: near`), and the robot leaves the
heavy cubes where they are (on the real table they are put away). The sim study uses
`config/scene_stacking.yaml` (6 standard cubes only). The cubes lie
in the robot's workspace, the pyramid (`layers` [3, 2, 1]) is built in the stacking `zone`, outside the arm's reach
(x 0.41 to 0.50, y 0.28 to 0.42: its nearest corner is 0.47 m from the pan axis, the reach map says 0.44 m). The
operator never takes a cube from the workspace (study rule; in VR the sim grasp only allows the open gripper and the
zone). The node keeps exactly one handover request queued, so the robot works by itself; nobody points
(`select_object` picks the next cube instead). The next cube is the first of an exact search (brute force over every
order, at most 6! = 720) minimizing the robot's time with the allocator's model (`robot_travel`, pick time): from where
the arm is, then from the end of each retreat at the expected handover point (the last one, `fixed_point`, or the
point for `human_rest`). With one expected handover point every later cube costs the same, so the search only decides
which cube comes first; it replans when a cube moves, is placed, dropped or taken. The next pick starts right after
the retreat. Each cube then runs through the handover phases above. The handover point comes from the hand as above
(`handover_from: hand`) or is always `fixed_point` (`fixed`). The goal carries `preview` (study condition) and
`ready` (`ready_standoff` away from the arm).

Done per cube: handed over (released) and then in the zone, out of the workspace (beyond the reach radius) or unseen
(missing from `objects` for `unseen_time`) for `gone_time` in a row: `placed`, the next slot fills. A cube that leaves
the workspace (seen in the zone or beyond the reach) for `gone_time` without a handover: `human_took`, removed from
the plan. A cancelled handover puts the cube into its bin: `dropped`. The trial ends when the pyramid is complete, or
when no cube is left to fetch (the rest counts as dropped). Messages: "fetching cube 3 of 6", "cube placed, 2 left",
"pyramid done".

Goals held by the supervisor: in `monitored_stop` / `release` only `stop` and opening the gripper pass, every other
arm goal comes back `rejected` with reason `monitored_stop` / `release`. Opening the gripper passes only in `release`
with the hand still at the point; otherwise it comes back `rejected` (`hand not at the handover point`) and the
release phase sends it again. The task treats the mode reasons as a hold, not a
failure: the approach goal counts as arrived, any other goal (home on reset, carry after a cancel, retreat sent a
tick early) is sent again with the same id once the supervisor has left those modes. A `stop` drops held goals.

## Metrics

This section is the one place the metric definitions live; `task/metrics.py` is the one implementation. The sim
(`python -m sim.handover.run`) puts the task node's own row into its `metrics.csv` and only adds sim ground truth
(see `sim/handover/metrics.py`), so sorting and handover numbers from the real setup and from the sim compare
directly.

`task/metrics.py`, one directory per task node start: `logs/runs/<YYYYmmdd_HHMMSS>/trials.csv` (one row per
trial) and `events.csv` (every robot job, handover, request, slowdown, stop and fallback with start, end, duration,
and the supervisor's reason at the start of the episode). All times in seconds, inside a trial (Go to done):

| Column | Definition |
|---|---|
| `duration_s` | task completion time: Go -> all done (or the trial end) |
| `arm_idle_s`, `arm_idle_frac` | the robot has no job (going home counts as idle) |
| `human_wait_s` | sorting: no cube in hand and none suggested while cubes are still open. Handover: a request is open and its cube is not ready to take yet (pointing -> the supervisor's monitored stop at the handover point); the reach and the release dwell are the human's own time |
| `slowdowns`, `slowdown_s` | episodes with `speed_scale < 1` (and no stop), SSM or the fixed rule, while the robot has a job |
| `stops`, `stop_s` | episodes with `stop` true, SSM or the fixed rule, while the robot has a job |
| `fallbacks`, `fallback_s` | episodes with `SafetyState.fallback` true while the robot has a job, counted on their own (whatever the fallback did to the speed), never as slowdowns or stops |
| `handovers`, `handover_mean_s`, `handover_max_s` | arm stands at the handover point (monitored stop) -> gripper open |
| `request_to_release_mean_s` | pointing -> gripper open |
| `requests`, `handovers_cancelled`, `robot_cubes`, `human_cubes`, `robot_jobs`, `robot_failures` | counts |
| `makespan_s` | stacking: Go -> the last cube of the pyramid placed (the moment it entered the zone) |
| `placed`, `dropped`, `human_took` | stacking counts (see Scenarios) |
| `human_wait_s` (stacking), `human_wait_mean_s` | per cube: previous cube placed (or Go) -> the arm in monitored stop with the next one, 0 if the arm was there first; the trial value is the sum |
| `robot_wait_s`, `robot_wait_mean_s` | per cube: monitored stop -> release (the arm holds the cube and waits for the hand) |
| `reach_lead_mean_s` | per cube: monitored stop - the palm (filtered hand) first within `near_radius` of the target, positive = the hand was there before the arm stopped |
| `move_lead_mean_s` | per cube: monitored stop - start of the palm's final approach: the last time its speed toward the target rose above 0.2 m/s before it first came within `near_radius` (a stop on the way, e.g. at the ring, starts it over) |
| `handover_cycle_mean_s` | per cube: handover point locked and published (when GET READY appears) -> release |
| `approach_slowdowns`, `approach_slowdown_s`, `approach_stops`, `approach_stop_s`, `approach_fallbacks`, `approach_fallback_s` | the same episodes as above, only while the supervisor is in `handover_approach`: the SSM cost of a hand waiting or reaching early |

Stacking also writes `handovers.csv`, one row per handover with all per-cube values (`index`, `tag_id`, `slot`,
`outcome`, times relative to Go). `python -m sim.handover.stacking_study` runs the Task 9 comparisons in the sim.

The monitored stop at the handover point (modes `monitored_stop` and `release`) is part of the handover, not an
intervention. Stops while SSM holds the retreat next to the hand that just took the cube are stops.

```
python -m task.summarize                 # newest run, completed trials, per scenario mean +- std
python -m task.summarize --all logs/runs/20261202_180000
```

## task/state

`TaskState`: `scenario`, `mode`, `active_tag_id` (robot's cube), `human_next_tag_id`, `robot_step`, `message`, `plan`
(`makespan`, `human_time`, `robot_time`, `interference`, `alpha`, `human_cap`, `solve_ms`), and per cube
`ObjectTask`: `owner` (robot / human / empty when done), `order` (0 = next for that agent), `status` (`pending`,
`robot_active`, `human_active`, `done`), `reason` (why this owner: `planner`, `operator`, `too_heavy`,
`out_of_reach`, ...), `robot_ok` + `robot_reason`, `locked`, `est_start`, `est_end` (s from now).

## Operator commands

| `kind` | Fields | Effect |
|---|---|---|
| `start`, `pause` | | auto mode on / off (pause stops the arm, resume restarts the current step) |
| `set_mode` | `mode` | `auto`, `paused`, `teleop` (forwards `operator/teleop` as stream goals) |
| `assign` | `tag_id`, `owner` | lock a cube to `robot` or `human` (null clears), whole plan is recomputed |
| `set_scenario` | `mode` | `sorting`, `handover` or `stacking` (see Scenarios); to or from `stacking` also resets the scene |
| `select_object` | `tag_id` | robot does this cube next: it becomes the starting point of a new plan (the robot's first pick in the DP: whenever the robot is free and this cube is open, it is the only job the robot may take). It is also locked to the robot, so the planner never hands it back to you, whatever the mix (before Dec 8 it wasn't, and in fast mode the plan gave it straight back to the human). Only if the robot can't do it (failed `max_failures` times, out of reach, tilted) does it go back to the planner. Everything else is planned from scratch with the normal rules and the human budget of the current mix: cubes the robot had before can move to you. If the robot is only reaching for another cube it switches now; if it holds one it places that first. Only one cube can be "next" |
| `cancel` | | clear all operator locks; in handover also the requests that are not in progress yet |
| `set_alpha` | `value` | move along the trade-off, whole plan is recomputed |
| `replan` | | replan now |
| `reset_scene` | `mode` | next trial: arm home (smooth), then cubes reset (sim), then paused until Go. `mode: new_layout` draws a new random layout (seed 1 to 9999), anything else keeps the current one, so trials can be repeated on the same layout |

Assigning a human-only cube to the robot is refused with the reason in `message`.

## Parameters (`config/launch.yaml`)

`autostart` (false for the headset profiles), `alpha` 0.5, `w_interference` 1.0, `speed` 0.25 (tool m/s; the
robot time model scales with it), `approach` 0.06,
`drop_z` 0.09, `bin_slot` 0.025, `max_failures` 3, `max_tilt_deg` 15, `gripper_empty` 6, `lost_distance` 0.05,
`moved_threshold` 0.02, `human_rest` [0.55, 0, 0.12] (where the human is assumed when no hand is tracked).
Handover: `scenario` (sorting), `handover` (overrides for `config/handover.yaml`), `handover_speed` 0.15,
`propose_time` 0.5 (marker shown before the arm moves), `hand_wait` 3.0, `hand_max_age` 0.5, `release_timeout` 20,
`handover_gripper_open` 90,
`metrics_dir` (default `logs/runs/<start time>`).
Stacking: `stacking` (overrides for `config/stacking.yaml`, e.g. `{preview: false}` for the baseline).

## Log

Each replan: `plan (<why>): robot [..] human [..] makespan .. human .. interference .. alpha .. cap .. [ms, states]`.
Each robot job: `robot starts tag N (estimate X s)` and `robot finished tag N in Y s (estimate X s)`, to check the
time model.
