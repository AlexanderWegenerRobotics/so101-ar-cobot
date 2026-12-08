namespace Cobot
{
    public enum HandoverMarkerState
    {
        Hidden,
        ArmMoving,
        GetReady,
        BackOff,
        ReachIn,
        Hold,
        Releasing,
        Taken,
        Wait,
    }

    /// <summary>
    /// Marker state from the latest HandoverGoal and SafetyState (docs/interfaces.md, "Supervisor modes"), and the
    /// text that tells the operator what to do.
    ///   ArmMoving  goal active, mode normal or handover_approach (the arm is on its way), preview not set (sorting,
    ///              handover scenarios)
    ///   GetReady   stacking with preview true, mode normal or handover_approach: hand to the get-ready ring
    ///   BackOff    the same, but the supervisor stops the arm (the waiting hand is too close)
    ///   Hidden     also stacking with preview false (baseline) until the monitored stop: nothing before REACH IN
    ///   ReachIn    monitored_stop, no safety stop, no fingertip at the cube yet (release_progress 0)
    ///   Hold       monitored_stop, no safety stop, fingertips at the cube, dwell running (release_progress 0..1)
    ///   Releasing  release (the gripper opens)
    ///   Taken      retreat, for TakenTime seconds after it began, then hidden
    ///   Wait       fallback, a safety stop in monitored_stop (arm measured moving with no hand at the cube),
    ///              stale or missing safety data, or an unknown mode. Never ReachIn or Hold in those cases.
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

        public const double TakenTime = 1.5;

        public static HandoverMarkerState Evaluate(bool goalActive, bool hasTarget, string mode, bool stop, double safetyAge,
            double maxSafetyAge, double releaseProgress = 0.0, double modeAge = double.PositiveInfinity, bool? preview = null)
        {
            if (!goalActive || !hasTarget)
                return HandoverMarkerState.Hidden;
            if (mode == null || double.IsNaN(safetyAge) || safetyAge > maxSafetyAge)
                return HandoverMarkerState.Wait;
            switch (mode)
            {
                case Normal:
                case HandoverApproach:
                    if (preview == false)
                        return HandoverMarkerState.Hidden;
                    if (preview == true)
                        return stop ? HandoverMarkerState.BackOff : HandoverMarkerState.GetReady;
                    return HandoverMarkerState.ArmMoving;
                case MonitoredStop:
                    if (stop)
                        return HandoverMarkerState.Wait;
                    return releaseProgress > 0.0 ? HandoverMarkerState.Hold : HandoverMarkerState.ReachIn;
                case Release:
                    return HandoverMarkerState.Releasing;
                case Retreat:
                    return modeAge < TakenTime ? HandoverMarkerState.Taken : HandoverMarkerState.Hidden;
                default:
                    return HandoverMarkerState.Wait;
            }
        }

        public static string Label(HandoverMarkerState state)
        {
            switch (state)
            {
                case HandoverMarkerState.ArmMoving:
                    return "ARM MOVING\nwait until it stops";
                case HandoverMarkerState.GetReady:
                    return "GET READY\nhand to the ring, the arm stops at the cube";
                case HandoverMarkerState.BackOff:
                    return "BACK OFF\nthe arm waits, move your hand back a bit";
                case HandoverMarkerState.ReachIn:
                    return "REACH IN\nput your fingers at the cube\nthe gripper opens by itself, don't pull";
                case HandoverMarkerState.Hold:
                    return "HOLD\nkeep your fingers there";
                case HandoverMarkerState.Releasing:
                    return "RELEASING\ntake the cube";
                case HandoverMarkerState.Taken:
                    return "TAKEN";
                case HandoverMarkerState.Wait:
                    return "WAIT";
                default:
                    return "";
            }
        }

        /// <summary>True while the get-ready ring is shown next to the cube marker.</summary>
        public static bool ShowsReadyRing(HandoverMarkerState state) =>
            state == HandoverMarkerState.GetReady || state == HandoverMarkerState.BackOff;

        /// <summary>Clamped dwell progress for the ring, 0 when the field is missing.</summary>
        public static double Progress(double? releaseProgress)
        {
            if (!releaseProgress.HasValue || double.IsNaN(releaseProgress.Value))
                return 0.0;
            return releaseProgress.Value < 0.0 ? 0.0 : releaseProgress.Value > 1.0 ? 1.0 : releaseProgress.Value;
        }
    }

    /// <summary>How long the supervisor has been in its current mode, on the Quest's clock.</summary>
    public class ModeTimer
    {
        string mode;
        double since;

        public double Update(string current, double now)
        {
            if (current != mode)
            {
                mode = current;
                since = now;
            }
            return now - since;
        }
    }
}
