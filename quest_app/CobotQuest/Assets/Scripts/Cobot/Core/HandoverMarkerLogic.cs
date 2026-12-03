namespace Cobot
{
    public enum HandoverMarkerState
    {
        Hidden,
        Proposed,
        ArmMoving,
        SafeToReach,
        Releasing,
        Hold,
    }

    /// <summary>
    /// Marker state from the latest HandoverGoal and SafetyState (docs/interfaces.md, "Supervisor modes").
    /// Never shows SafeToReach on stale or missing safety data, or in fallback; those show Hold instead.
    /// The marker is guidance only, the supervisor decides what is safe.
    /// </summary>
    public static class HandoverMarkerLogic
    {
        public const string Normal = "normal";
        public const string HandoverApproach = "handover_approach";
        public const string MonitoredStop = "monitored_stop";
        public const string Release = "release";
        public const string Retreat = "retreat";
        public const string Fallback = "fallback";

        public static HandoverMarkerState Evaluate(bool goalActive, bool hasTarget, string mode, double safetyAge, double maxSafetyAge)
        {
            if (!goalActive || !hasTarget)
                return HandoverMarkerState.Hidden;
            if (mode == null || double.IsNaN(safetyAge) || safetyAge > maxSafetyAge)
                return HandoverMarkerState.Hold;
            switch (mode)
            {
                case Normal:
                    return HandoverMarkerState.Proposed;
                case HandoverApproach:
                    return HandoverMarkerState.ArmMoving;
                case MonitoredStop:
                    return HandoverMarkerState.SafeToReach;
                case Release:
                    return HandoverMarkerState.Releasing;
                case Retreat:
                    return HandoverMarkerState.Hidden;
                default:
                    return HandoverMarkerState.Hold;
            }
        }
    }
}
