namespace Cobot
{
    /// <summary>
    /// Maps a local monotonic clock onto a reference clock (the XR runtime clock the hand poses are stamped in).
    /// A reading is the reference time bracketed by two local reads. The first reading is always taken so the clock
    /// is usable right away; after that, brackets wider than MaxBracket are dropped (the thread was preempted).
    /// </summary>
    public sealed class ClockOffsetFilter
    {
        public double MaxBracket { get; set; } = 0.0005;
        public double Offset { get; private set; }
        public bool HasOffset { get; private set; }

        public bool Add(double reference, double localBefore, double localAfter)
        {
            if (!(reference > 0) || localAfter < localBefore)
                return false;
            if (HasOffset && localAfter - localBefore > MaxBracket)
                return false;
            Offset = reference - 0.5 * (localBefore + localAfter);
            HasOffset = true;
            return true;
        }

        public double ToReference(double local) => local + Offset;
    }
}
