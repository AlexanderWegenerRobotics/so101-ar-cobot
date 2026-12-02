using System;
using System.Diagnostics;
using System.Threading;

namespace Cobot
{
    /// <summary>
    /// The Quest clock for quest_stamp and the clock sync reply: the XR runtime clock (OVRPlugin time, seconds),
    /// which is the clock the hand pose SampleTimeStamp is in. Now() is safe to call from the network thread:
    /// it reads a Stopwatch plus an offset that Calibrate() (main thread, every frame) keeps aligned to the XR clock.
    /// Without an XR runtime (editor without headset) it falls back to the Stopwatch after StartupGrace seconds,
    /// so the hand stamps and the sync replies still share one clock.
    /// </summary>
    public static class QuestClock
    {
        public const double StartupGrace = 3.0;

        static readonly Stopwatch Watch = Stopwatch.StartNew();
        static readonly ClockOffsetFilter Filter = new ClockOffsetFilter();
        static long offsetBits;
        static volatile bool ready;
        static volatile bool usesXrClock;

        public static bool Ready => ready;
        public static bool UsesXrClock => usesXrClock;

        static double Local() => (double)Watch.ElapsedTicks / Stopwatch.Frequency;

        public static double Now() => Local() + BitConverter.Int64BitsToDouble(Interlocked.Read(ref offsetBits));

        public static void Calibrate()
        {
            var before = Local();
            var xr = ReadXrTime();
            var after = Local();
            if (xr > 0)
            {
                if (Filter.Add(xr, before, after))
                {
                    Interlocked.Exchange(ref offsetBits, BitConverter.DoubleToInt64Bits(Filter.Offset));
                    usesXrClock = true;
                    ready = true;
                }
            }
            else if (!usesXrClock && after > StartupGrace)
            {
                ready = true;
            }
        }

        static double ReadXrTime()
        {
            try
            {
                return OVRPlugin.GetTimeInSeconds();
            }
            catch (Exception)
            {
                return 0.0;
            }
        }
    }
}
