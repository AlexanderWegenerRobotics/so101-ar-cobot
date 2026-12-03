namespace Cobot
{
    /// <summary>
    /// Capture stamp for latency from the pose stamp the runtime reports and the time the pose was read (both
    /// QuestClock). A pose stamp ahead of the read is a predicted display time, not a capture time, so the read time
    /// is used; a pose stamp at or before the read is a real sample time and is kept.
    /// </summary>
    public static class HandStamps
    {
        public static double Capture(double poseStamp, double readStamp)
        {
            if (double.IsNaN(poseStamp) || poseStamp <= 0.0)
                return readStamp;
            return poseStamp <= readStamp ? poseStamp : readStamp;
        }
    }
}
