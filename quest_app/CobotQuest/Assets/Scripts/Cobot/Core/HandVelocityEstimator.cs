namespace Cobot
{
    /// <summary>
    /// Palm velocity from consecutive poses, differenced over the headset's own capture timestamps.
    /// Only light first order smoothing; the PC side Kalman filter does the real filtering.
    /// A new tracking run, a gap longer than MaxGap, a timestamp going backwards or an implausible jump
    /// (tracking space recenter) restart the estimate, and the first sample after a restart has no velocity.
    /// </summary>
    public sealed class HandVelocityEstimator
    {
        public double SmoothingTime { get; set; } = 0.02;
        public double MaxGap { get; set; } = 0.1;
        public double MaxSpeed { get; set; } = 5.0;
        public double MinStep { get; set; } = 0.001;

        double lastStamp = double.NaN;
        double px, py, pz;
        double vx, vy, vz;
        bool hasVelocity;

        public bool HasVelocity => hasVelocity;
        public double Vx => vx;
        public double Vy => vy;
        public double Vz => vz;
        public double LastStamp => lastStamp;

        /// <summary>Adds a pose sample. Returns false if the sample was not newer than the last one and was ignored.</summary>
        public bool Add(double stamp, double x, double y, double z)
        {
            if (double.IsNaN(stamp) || double.IsInfinity(stamp))
                return false;
            if (double.IsNaN(lastStamp) || stamp < lastStamp || stamp - lastStamp > MaxGap)
            {
                Restart(stamp, x, y, z);
                return true;
            }
            var dt = stamp - lastStamp;
            if (dt < MinStep)
                return false;
            var rx = (x - px) / dt;
            var ry = (y - py) / dt;
            var rz = (z - pz) / dt;
            if (rx * rx + ry * ry + rz * rz > MaxSpeed * MaxSpeed)
            {
                Restart(stamp, x, y, z);
                return true;
            }
            if (!hasVelocity)
            {
                vx = rx;
                vy = ry;
                vz = rz;
                hasVelocity = true;
            }
            else
            {
                var a = SmoothingTime <= 0 ? 1.0 : dt / (SmoothingTime + dt);
                vx += a * (rx - vx);
                vy += a * (ry - vy);
                vz += a * (rz - vz);
            }
            px = x;
            py = y;
            pz = z;
            lastStamp = stamp;
            return true;
        }

        public void Reset()
        {
            lastStamp = double.NaN;
            hasVelocity = false;
            vx = vy = vz = 0;
        }

        void Restart(double stamp, double x, double y, double z)
        {
            px = x;
            py = y;
            pz = z;
            lastStamp = stamp;
            hasVelocity = false;
            vx = vy = vz = 0;
        }
    }
}
