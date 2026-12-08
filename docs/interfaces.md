# Interfaces for velocity based SSM, latency estimation and the static handover

The contracts Tasks 1 to 6 code against. Everything general (frames, bus, existing messages, safety rules) is in
`interfaces/README.md`; this file only adds what is new. Types live in `interfaces/messages.py`, config loaders in
`interfaces/config.py`. All positions in the `base` frame, meters, seconds, PC times are `time.time()`.

## Data flow

```
Quest ──hand (HandSample)──▶ quest_bridge ──hand──▶ Kalman (Task 2) ──hand/state (HandState)──▶ supervisor (Task 3) ──safety (SafetyState)──▶ controls
  ▲                              │  stamps recv_stamp                │                                   ▲
  └──clock/request ◀─────────────┤                                   └──latency (LatencyReport)──────────┘
     clock/reply ───────────────▶┘  stamps pc_send / pc_recv ──▶ latency monitor (Task 2)

task allocator (Task 5) ──pointing──▶ handover point ──handover/goal (HandoverGoal)──▶ supervisor, Quest marker
                                                     └──arm/goal (kind pose)──▶ supervisor ──arm/command──▶ controls (planner)
```

The motion to the handover point is a normal `arm/goal`, so safety rule 1 (controls only listens to `arm/command`)
still holds. Controls never reads `handover/goal`. After the release the task sends `arm/goal` kind `retreat` (up by
`retreat_lift`, then home, one motion; added in Task 5, see controls/README).

Task 5 also added: `TaskState.scenario` (`sorting` / `handover`, default `sorting`) and the operator command
`set_scenario` (`mode: sorting / handover`). In `handover`, `select_object` (pointing) means "bring me this one".

Task 9 added the scenario `stacking` (`set_scenario` `mode: stacking`): the robot fetches every cube by itself and
hands it over, the human builds a pyramid in the stacking zone (config/stacking.yaml). New fields:
`HandoverGoal.preview`, `HandoverGoal.ready` and `TaskState.stack` (below).

## New topics

| Topic | Message | From → To | Rate |
|---|---|---|---|
| `hand` | `HandSample` (renamed from the old `HandState`, fields added) | Quest / sim → Kalman, supervisor, task | 30 to 60 Hz per hand |
| `hand/state` | `HandState` (filtered) | Kalman → supervisor, task | at least the supervisor rate (30 Hz) |
| `latency` | `LatencyReport` | latency monitor → supervisor, logs | 10 Hz |
| `clock/request` | `ClockSyncRequest` | latency monitor → bridge → Quest | 2 Hz |
| `clock/reply` | `ClockSyncReply` | Quest → bridge → latency monitor | per request |
| `handover/goal` | `HandoverGoal` | task → supervisor, Quest (sticky) | on change |
| `safety` | `SafetyState` (fields added) | supervisor → controls, Quest, latency monitor | 30 Hz |

## Wire format Quest → PC

Transport unchanged: TCP port 5560, one `{"topic": ..., "msg": ...}` JSON object per line. On the bridge the topic
decides the type for `hand` and `clock/reply`, so Quest builds that still send `"type": "HandState"` keep working
(Task 1 should switch the label to `HandSample`).

`hand`, one message per hand and frame, the old fields plus:

| Field | Meaning |
|---|---|
| `position` | palm position (joint `palm`), base frame. `null` when not tracked |
| `velocity` | palm velocity in base, m/s, differenced on the Quest over its own capture timestamps, light smoothing only. Convert as a vector (rotation only, no anchor translation) |
| `quest_stamp` | capture time of the pose in the Quest clock (see below) |
| `seq` | per hand counter, +1 for every sent sample including untracked ones; gaps = lost samples |
| `confidence` | 0 to 1, from `OVRHand` hand confidence (High = 1, Low = 0 for now) |
| `recv_stamp` | set by the bridge (PC clock) when the line arrives, the Quest leaves it out |

`stamp` stays the sender's wall clock and is not used for latency.

### Clock sync

NTP style, `clock_offset = quest clock - pc clock`:

1. Latency monitor publishes `ClockSyncRequest(seq)` on `clock/request`. The bridge overwrites `pc_send` (t1) in its
   writer thread right before the socket write.
2. Quest answers on `clock/reply` with `seq`, the echoed `pc_send`, `quest_recv` (t2, taken in the network thread
   when the line is read, not in `Update`) and `quest_send` (t3, right before the write).
3. The bridge sets `pc_recv` (t4) when the line arrives.

`ClockSyncReply.offset() = ((t2 - t1) + (t3 - t4)) / 2`, `rtt() = (t4 - t1) - (t3 - t2)`. The Quest clock for
t2/t3 must be the same clock as `HandSample.quest_stamp` (the clock the hand pose timestamps come from, not
`DateTime`). A sample's age on arrival is `recv_stamp - (quest_stamp - clock_offset)`.

## Types

**`HandSample`**: see above. Raw input, no filtering.

**`HandState`**: Kalman output for one hand, predicted to `stamp` (PC clock). `side`, `valid`, `position`,
`velocity`, `covariance` (6x6 over position then velocity, nested lists), `sample_age` (age of the newest sample
used, at `stamp`), `recv_stamp` (bridge receive time of that sample, carried on for processing latency), `seq`,
`reason` (why invalid: `tracking lost`, `stale`, `covariance`, ...). `position_std(direction)` gives the position
std along a direction (or the largest axis), which is the `Z_d` input for SSM. `valid` is false on tracking loss,
stale data or a position std above `validity.max_position_std`.

**`LatencyReport`**: `clock_offset`, `synced`, `rtt`, `comm_mean`/`comm_p95`/`comm_max` (capture to bridge receive,
over `window`), `processing_mean`/`processing_p95`/`processing_max` (bridge receive to supervisor output, i.e.
`SafetyState.stamp - SafetyState.hand_stamp`), `tracking_latency` (offline measured Quest delay, from config),
`total_p95 = tracking_latency + comm_p95 + processing_p95` (logged), `total_mean` (same with the means, checked against the budget), `budget`, `budget_exceeded`, `samples`. Until the clock
is synced `budget_exceeded` stays true, so the supervisor starts in fallback.

**`SupervisorMode`** (`str` enum, lowercase on the wire): `NORMAL`, `HANDOVER_APPROACH`, `MONITORED_STOP`, `RELEASE`,
`RETREAT`, `FALLBACK`.

**`SpeedCommand`**: `speed_scale` (clamped to 0..1), `stop` (forces scale 0), `reason`. The supervisor's decision;
on the bus it travels inside `SafetyState` (`SafetyState.from_command(cmd, ...)`, `state.command`), so controls,
the watchdog and the UPPAAL rules are unchanged.

**`SafetyState`** new fields: `mode`, `protective_distance` (S_p in use), `closing_speed` (m/s, positive =
approaching), `fallback` (fixed worst case S in use), `hand_stamp` (`recv_stamp` of the hand data the decision used).

**`HandoverGoal`**: `goal_id`, `target` (`ToolTarget`), `locked` (always true in the static handover), `active`
(false clears the marker and ends the handover), `tag_id`, `side`, `preview`, `ready`, `stamp`. Computed once, never
moved. `preview` (Task 9, stacking only): `true` the Quest shows GET READY with a ring at `ready` while the arm
approaches (BACK OFF while the supervisor stops it), `false` it shows nothing until `monitored_stop` (REACH IN),
`null` (sorting, handover) ARM MOVING as before. `ready` is the get-ready spot for the hand (base frame,
`[x, y, z]`): the handover point moved `ready_standoff` away from the pan axis at the same height, `null` outside
stacking. The deactivating goal (`active: false`) repeats both.

**`TaskState.stack`** (Task 9): `{}` outside stacking, else `slots` (`[[x, y, z], ...]` cube centers in the base
frame, bottom layer first, each layer along the stack's y axis), `layers` (e.g. `[3, 2, 1]`), `size` (cube edge, m),
`yaw_deg` (stack frame), `filled` (slots counted as placed; they fill in index order), `next_slot` (index of the next
slot, `null` when the pyramid is complete), `done` (the trial is over), `zone` (`[x0, x1, y0, y1]`, the stacking
zone on the table) and `pick` (`axis` `[x, y]`, `r_min`, `r_max`: the ring around the pan axis the robot picks from).
The operator command `reset_world` takes `mode: near` in stacking (no cube in the out-of-reach ring).

## Supervisor modes

| From | To | When |
|---|---|---|
| `NORMAL` | `HANDOVER_APPROACH` | active, locked `HandoverGoal` received |
| `HANDOVER_APPROACH` | `MONITORED_STOP` | tool within `handover_position_tolerance` of the target and all joints below `standstill_joint_speed` for `standstill_time` |
| `MONITORED_STOP` | `RELEASE` | thumb or index tip of a valid hand within `handover_radius` (0.06 m) of the target for `release_dwell` (0.3 s), or a tug: valid palm within `near_radius` (0.15 m) while the arm or gripper is measured moving, or the gripper measured open. Hand may be inside S_p; any arm motion command except opening the gripper is held; measured arm motion stops the arm only with no hand near |
| `RELEASE` | `RETREAT` | gripper above `gripper_open_threshold`. The task sends the open-gripper goal when it sees `RELEASE` |
| `RETREAT` | `NORMAL` | `HandoverGoal` with `active: false` (task sends it after the retreat move) |
| any handover mode | `NORMAL` | `HandoverGoal` with `active: false` (cancel) |
| `NORMAL`, `HANDOVER_APPROACH`, `RETREAT` | `FALLBACK` | a lost hand whose reachable set could be inside its S_p (or, with `ssm.lost_hand_model: fallback`, any invalid hand), a hand never valid since startup, `budget_exceeded`, or no `latency` / `hand/state` |
| `FALLBACK` | previous mode | conditions fine for `fallback_recovery_time` |

Lost hand (Dec 3, `ssm.lost_hand_model: reachable_set`, default): a hand whose `HandState` turns invalid keeps its last
valid palm; the sphere it could be in grows at the ISO 13855 approach speed (`human_speed_fallback`, 2.0 m/s) from
that sample's capture time, and SSM treats its nearest point as approaching at that speed. `FALLBACK` starts once that
sphere could be inside S_p, so a hand last seen far away gets a grace of about (distance - S_p) / 2.0 m/s. This keeps
the ISO human speed bound; it is not an ignore rule. With today's placeholder numbers S_p at 2.0 m/s is ~0.56 m, so
a hand needs more than ~0.7 m surface distance for any grace. `ssm.active_hand: left | right` (default `both`) is an
operating assumption for studies: only that hand works in the cell, the other hand's tracking loss is ignored (it
still counts whenever it is tracked). Only valid if the protocol keeps the other hand out of the workspace.

In `MONITORED_STOP` and `RELEASE` an invalid hand state resets the dwell timer and the arm stays stopped. In
`FALLBACK` the fixed S from `config/supervisor.yaml` and the ISO 13855 approach speed apply, which is the case
the UPPAAL model verifies.

Quest marker states (Cobot.Core `HandoverMarkerLogic`): ARM MOVING (`NORMAL` with an active goal, `HANDOVER_APPROACH`),
REACH IN (`MONITORED_STOP`, no stop, `release_progress` 0: fingers to the cube, the gripper opens by itself, don't
pull), HOLD with a progress ring (`MONITORED_STOP`, `release_progress` > 0), RELEASING (`RELEASE`), TAKEN (first
1.5 s of `RETREAT`, then hidden), WAIT (`FALLBACK`, a stop in `MONITORED_STOP`, stale safety data).

`SafetyState.release_progress`: fingertip dwell 0..1 in `MONITORED_STOP`, 1 in `RELEASE`, null otherwise.
`HandSample.quest_stamp` is the capture time (the read time on the Quest when the runtime's pose stamp is a predicted
display time); `quest_pose_stamp` is that pose stamp, logged as `pose_lead` only. Fingertips come from
`HandSample.joints` (`HandSample.joint("index_tip")`).

Implementation of the Kalman filter and the latency monitor: package `estimation/` (node
`estimation.node:HandStateEstimator`, see `estimation/README.md`). The prediction helper for the handover point is
`estimation.predict_hand_state(state, horizon, accel_std)`.

## Config

| File / section | Loader | Used by |
|---|---|---|
| `config/hand_tracking.yaml` (`clock_sync`, `latency`, `kalman`, `validity`) | `load_hand_tracking_config()` | Tasks 2, 6 |
| `config/supervisor.yaml` `ssm:` (ISO parameters, sigma factor, fallback speeds, standstill) | `load_ssm_config()` | Tasks 3, 6 |
| `config/handover.yaml` (radius, dwell, horizon, reachable region) | `load_handover_config()` | Tasks 3, 5, 6 |
| `config/stacking.yaml` (pyramid, zone, gone time, preview, ready standoff, handover from) | `load_stacking_config()` | Task 9 (task node, sim grasp rule) |

The loaders reject unknown and missing keys; pass node params as `overrides`. The flat keys at the top of
`supervisor.yaml` stay the fixed fallback S and the UPPAAL input. Stopping time, stopping distance, command latency
and tracking latency are placeholders until measured on hardware.

## Ownership

| Task | Produces | Consumes |
|---|---|---|
| 1 Quest | `hand`, `clock/reply` | `handover/goal`, `safety`, `clock/request` |
| 2 Kalman / latency | `hand/state`, `latency`, `clock/request` | `hand`, `clock/reply`, `safety` |
| 3 Supervisor | `safety` | `hand/state`, `hand`, `latency`, `handover/goal`, `arm/state`, `arm/goal` |
| 5 Handover logic | `handover/goal`, `arm/goal` | `hand/state`, `safety`, `arm/status`, `operator/command` |
| 9 Stacking | `handover/goal` (`preview`, `ready`), `task/state` (`stack`) | as Task 5, plus `objects` for done detection |
| 6 Sim | `hand` (with the new fields, clock offset, jitter, loss), `clock/reply` from a simulated Quest | as needed |

In sim there is no bridge: the simulated Quest stream fills `recv_stamp` and `pc_recv` itself, with the same meaning.
