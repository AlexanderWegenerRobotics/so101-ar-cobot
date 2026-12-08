using System;
using NUnit.Framework;

namespace Cobot.Tests
{
    public class QrFitTests
    {
        static readonly double[][] Local =
        {
            new[] { -0.0915, 0.0034, 0.0111 },
            new[] { 0.0915, 0.0034, 0.0111 },
            new[] { 0.0, 0.0034, 0.1116 },
        };

        static double[][] Move(double[][] pts, double yawDeg, double[] t, double noise = 0)
        {
            var th = yawDeg * Math.PI / 180;
            double c = Math.Cos(th), s = Math.Sin(th);
            var rng = new Random(1);
            var res = new double[pts.Length][];
            for (var i = 0; i < pts.Length; i++)
            {
                var p = pts[i];
                res[i] = new[]
                {
                    p[0] * c + p[2] * s + t[0] + noise * (rng.NextDouble() - 0.5),
                    p[1] + t[1],
                    -p[0] * s + p[2] * c + t[2] + noise * (rng.NextDouble() - 0.5),
                };
            }
            return res;
        }

        [Test]
        public void RecoversYawAndTranslation()
        {
            var t = new[] { 0.3, 0.92, -0.6 };
            Assert.IsTrue(QrFit.Solve(Local, Move(Local, 137.0, t), out var yaw, out var tr, out var rms));
            Assert.AreEqual(137.0, yaw, 1e-6);
            for (var k = 0; k < 3; k++)
                Assert.AreEqual(t[k], tr[k], 1e-9);
            Assert.AreEqual(0.0, rms, 1e-9);
        }

        [Test]
        public void TwoMarkersAreEnough()
        {
            var two = new[] { Local[0], Local[1] };
            Assert.IsTrue(QrFit.Solve(two, Move(two, -40.0, new[] { 0.1, 0.8, 0.2 }), out var yaw, out _, out _));
            Assert.AreEqual(-40.0, yaw, 1e-6);
        }

        [Test]
        public void NoiseShowsInRms()
        {
            Assert.IsTrue(QrFit.Solve(Local, Move(Local, 10.0, new[] { 0.0, 0.0, 0.0 }, 0.02), out var yaw, out _,
                out var rms));
            Assert.AreEqual(10.0, yaw, 5.0);
            Assert.Greater(rms, 0.001);
        }

        [Test]
        public void OneMarkerIsRejected()
        {
            Assert.IsFalse(QrFit.Solve(new[] { Local[0] }, new[] { Local[0] }, out _, out _, out _));
        }
    }
}
