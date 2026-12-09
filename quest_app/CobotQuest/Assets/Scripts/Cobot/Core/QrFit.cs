using System;

namespace Cobot
{
    // Level fit of the robot base frame to measured QR code centers: a yaw about Unity's up axis (y) and a
    // translation that move points given in the anchor's local frame onto their world positions. Only positions are
    // used, so the axis convention of the headset's QR poses does not matter. Rotation convention as Unity's
    // Quaternion.Euler(0, yawDeg, 0): (x, z) -> (x cos + z sin, -x sin + z cos).
    public static class QrFit
    {
        public static bool Solve(double[][] local, double[][] world, out double yawDeg, out double[] translation,
            out double rms)
        {
            yawDeg = 0;
            translation = new double[3];
            rms = double.PositiveInfinity;
            var n = local.Length;
            if (n < 2 || world.Length != n)
                return false;
            var lc = Mean(local);
            var wc = Mean(world);
            double sc = 0, ss = 0;
            for (var i = 0; i < n; i++)
            {
                double ax = local[i][0] - lc[0], az = local[i][2] - lc[2];
                double bx = world[i][0] - wc[0], bz = world[i][2] - wc[2];
                sc += bx * ax + bz * az;
                ss += bx * az - bz * ax;
            }
            if (sc * sc + ss * ss < 1e-12)
                return false;
            var th = Math.Atan2(ss, sc);
            double c = Math.Cos(th), s = Math.Sin(th);
            var rlc = Rotate(lc, c, s);
            for (var k = 0; k < 3; k++)
                translation[k] = wc[k] - rlc[k];
            double sum = 0;
            for (var i = 0; i < n; i++)
            {
                var p = Rotate(local[i], c, s);
                // horizontal only: the plate lies flat, and the headset's height of a single small code is off
                // by a centimeter or more. The height comes from the mean of the codes
                for (var k = 0; k < 3; k += 2)
                {
                    var d = p[k] + translation[k] - world[i][k];
                    sum += d * d;
                }
            }
            rms = Math.Sqrt(sum / n);
            yawDeg = th * 180.0 / Math.PI;
            return true;
        }

        static double[] Rotate(double[] p, double c, double s) =>
            new[] { p[0] * c + p[2] * s, p[1], -p[0] * s + p[2] * c };

        static double[] Mean(double[][] pts)
        {
            var m = new double[3];
            foreach (var p in pts)
                for (var k = 0; k < 3; k++)
                    m[k] += p[k] / pts.Length;
            return m;
        }
    }
}
