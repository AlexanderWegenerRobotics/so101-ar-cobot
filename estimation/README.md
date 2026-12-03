# estimation

Hand state estimation and latency monitoring (Task 2). One node, `estimation.node:HandStateEstimator` (60 Hz),
between the Quest bridge and the supervisor. Contracts: [`docs/interfaces.md`](../docs/interfaces.md), config:
`config/hand_tracking.yaml`.

| Topic | Direction | What |
|---|---|---|
| `hand` | in | raw `HandSample`s, both hands |
| `clock/reply` | in | NTP replies from the Quest |
| `safety` | in | for processing latency (`stamp - hand_stamp`) |
| `hand/state` | out | one `HandState` per hand seen, every tick, predicted to the publish time |
| `latency` | out | `LatencyReport`, `latency.publish_hz` |
| `clock/request` | out | `clock_sync.rate_hz` |

## Files

| File | What |
|---|---|
| `clock_sync.py` | `ClockSync`: offset from the lowest round trip reply among the last `keep`, replies above `max_rtt` ignored, synced after 3 replies, lost after 10 request periods (at least 5 s) without one |
| `kalman.py` | `ConstantVelocityKalman` (state position, velocity; measurement position and Quest velocity, or position only), out-of-order samples refiltered from a short history; `predict_hand_state(state, horizon, accel_std)` for the handover logic |
| `tracker.py` | `HandTracker`: one hand, capture time on the PC clock, sequence numbers (lost, out of order), validity |
| `latency.py` | `SlidingWindow`, `LatencyMonitor` building the `LatencyReport` |
| `log.py` | `LatencyLog`: `logs/latency/<run>/events.csv` (every measurement) and `reports.csv` (every report) |
| `node.py` | the node |

## Using it

```python
from estimation import predict_hand_state
from interfaces.config import load_hand_tracking_config, load_handover_config

accel = load_hand_tracking_config().kalman.process_accel_std
ahead = predict_hand_state(hand_state, load_handover_config().predict_horizon, accel)
```

## Time bases

A sample's capture time is `quest_stamp - clock_offset` once the clock is synced, else `recv_stamp`, else `stamp`
(the sim hand today, which has neither). The filter restarts when the basis changes. Without a synced clock the
state is still published (sample age then only counts from the bridge receive), but `LatencyReport.budget_exceeded`
stays true, so the supervisor stays in fallback.

## Validity

`no data`, `tracking lost` (newest sample by `seq` untracked), `stale` (`sample_age > max_sample_age`),
`covariance` (largest position std above `max_position_std`). Samples below `min_confidence` are skipped, so the
state goes stale. With the default tuning (`process_accel_std` 3 m/s^2) the position std crosses 0.05 m at about
0.1 s without a sample, so in practice `covariance` fires before `stale` (0.15 s).

## Budget

`budget_exceeded` is true while the clock is not synced, while there are no comm samples (no hand packets with
`quest_stamp`) or no processing samples (no `SafetyState` with `hand_stamp`) in the window, or when
`total_p95 > budget`. The supervisor therefore has to fill `hand_stamp` in fallback too, otherwise it never leaves
fallback.
