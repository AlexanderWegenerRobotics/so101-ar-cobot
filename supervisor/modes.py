"""Supervisor mode machine: normal SSM, the static handover modes and the fallback (table in docs/interfaces.md)."""
from interfaces.messages import SupervisorMode as M

SSM_MODES = (M.NORMAL, M.HANDOVER_APPROACH, M.RETREAT)
STOPPED_MODES = (M.MONITORED_STOP, M.RELEASE)


class ModeMachine:
    def __init__(self, ssm, handover):
        self.ssm = ssm
        self.handover = handover
        self.mode = M.NORMAL
        self.resume = M.NORMAL
        self.goal = None
        self.still_since = None
        self.dwell_since = None
        self.good_since = None

    @property
    def base(self):
        return self.resume if self.mode == M.FALLBACK else self.mode

    def _set_base(self, mode):
        if self.mode == M.FALLBACK:
            self.resume = mode
        else:
            self.mode = mode
        self.still_since = None
        self.dwell_since = None

    def on_goal(self, goal):
        """Returns a short note for the log, or None."""
        if not goal.active:
            if self.goal is None and self.base == M.NORMAL:
                return None
            self.goal = None
            self._set_base(M.NORMAL)
            return f"handover {goal.goal_id} ended"
        if not goal.locked:
            return f"handover {goal.goal_id} ignored: not locked (static handover only)"
        if self.goal is not None and goal.goal_id == self.goal.goal_id:
            return None
        if self.base not in (M.NORMAL, M.RETREAT):
            return f"handover {goal.goal_id} ignored: handover {self.goal.goal_id} still in {self.base.value}"
        self.goal = goal
        self._set_base(M.HANDOVER_APPROACH)
        return f"handover {goal.goal_id} started"

    def step(self, now, degraded, at_target, still, hand_in_radius, gripper_open):
        """One tick. degraded: SSM preconditions fail (hand state, latency). at_target / still: tool at the handover
        point / every joint below the standstill speed. hand_in_radius: a valid hand (with fine latency) is within
        the handover radius. gripper_open: above the open threshold."""
        if self.mode == M.HANDOVER_APPROACH:
            if at_target and still:
                self.still_since = now if self.still_since is None else self.still_since
                if now - self.still_since >= self.ssm.standstill_time:
                    self._set_base(M.MONITORED_STOP)
            else:
                self.still_since = None
        elif self.mode == M.MONITORED_STOP:
            if hand_in_radius:
                self.dwell_since = now if self.dwell_since is None else self.dwell_since
                if now - self.dwell_since >= self.handover.release_dwell:
                    self._set_base(M.RELEASE)
            else:
                self.dwell_since = None
        elif self.mode == M.RELEASE and gripper_open:
            self._set_base(M.RETREAT)

        if self.mode in SSM_MODES and degraded:
            self.resume, self.mode, self.good_since = self.mode, M.FALLBACK, None
            self.still_since = None
        elif self.mode == M.FALLBACK:
            if degraded:
                self.good_since = None
            else:
                self.good_since = now if self.good_since is None else self.good_since
                if now - self.good_since >= self.ssm.fallback_recovery_time:
                    self.mode, self.good_since = self.resume, None
        return self.mode
