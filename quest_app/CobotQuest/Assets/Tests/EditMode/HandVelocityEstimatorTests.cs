using NUnit.Framework;

namespace Cobot.Tests
{
    public class HandVelocityEstimatorTests
    {
        [Test]
        public void FirstSampleHasNoVelocity()
        {
            var e = new HandVelocityEstimator();
            Assert.IsTrue(e.Add(10.0, 0.1, 0.2, 0.3));
            Assert.IsFalse(e.HasVelocity);
        }

        [Test]
        public void ConstantVelocityIsRecovered()
        {
            var e = new HandVelocityEstimator();
            for (var i = 0; i < 30; i++)
            {
                var t = 100.0 + i / 60.0;
                e.Add(t, 0.5 * (t - 100.0), -0.2 * (t - 100.0), 0.1);
            }
            Assert.IsTrue(e.HasVelocity);
            Assert.AreEqual(0.5, e.Vx, 1e-9);
            Assert.AreEqual(-0.2, e.Vy, 1e-9);
            Assert.AreEqual(0.0, e.Vz, 1e-9);
        }

        [Test]
        public void UsesCaptureStampsNotSampleCount()
        {
            var e = new HandVelocityEstimator { SmoothingTime = 0 };
            e.Add(1.000, 0, 0, 0);
            e.Add(1.010, 0.01, 0, 0);
            Assert.AreEqual(1.0, e.Vx, 1e-9);
            e.Add(1.040, 0.04, 0, 0);
            Assert.AreEqual(1.0, e.Vx, 1e-9);
        }

        [Test]
        public void DuplicateStampIsIgnored()
        {
            var e = new HandVelocityEstimator();
            e.Add(1.0, 0, 0, 0);
            e.Add(1.02, 0.02, 0, 0);
            var v = e.Vx;
            Assert.IsFalse(e.Add(1.02, 0.5, 0, 0));
            Assert.AreEqual(v, e.Vx);
        }

        [Test]
        public void GapRestarts()
        {
            var e = new HandVelocityEstimator { MaxGap = 0.1 };
            e.Add(1.0, 0, 0, 0);
            e.Add(1.02, 0.02, 0, 0);
            Assert.IsTrue(e.HasVelocity);
            e.Add(1.5, 0.3, 0, 0);
            Assert.IsFalse(e.HasVelocity);
            e.Add(1.52, 0.32, 0, 0);
            Assert.AreEqual(1.0, e.Vx, 1e-9);
        }

        [Test]
        public void StampGoingBackwardsRestarts()
        {
            var e = new HandVelocityEstimator();
            e.Add(5.0, 0, 0, 0);
            e.Add(5.02, 0.02, 0, 0);
            Assert.IsTrue(e.Add(4.0, 0, 0, 0));
            Assert.IsFalse(e.HasVelocity);
            Assert.AreEqual(4.0, e.LastStamp);
        }

        [Test]
        public void ImplausibleJumpRestarts()
        {
            var e = new HandVelocityEstimator { MaxSpeed = 5.0 };
            e.Add(1.0, 0, 0, 0);
            e.Add(1.02, 0.02, 0, 0);
            e.Add(1.04, 0.5, 0, 0);
            Assert.IsFalse(e.HasVelocity);
        }

        [Test]
        public void SmoothingIsLightAndReducesNoise()
        {
            var raw = new HandVelocityEstimator { SmoothingTime = 0 };
            var smooth = new HandVelocityEstimator();
            double rawSum = 0, smoothSum = 0;
            for (var i = 0; i < 200; i++)
            {
                var t = i / 60.0;
                var x = 0.3 * t + ((i % 2 == 0) ? 0.001 : -0.001);
                raw.Add(t, x, 0, 0);
                smooth.Add(t, x, 0, 0);
                if (i > 10)
                {
                    rawSum += System.Math.Abs(raw.Vx - 0.3);
                    smoothSum += System.Math.Abs(smooth.Vx - 0.3);
                }
            }
            Assert.Less(smoothSum, rawSum);
            var step = new HandVelocityEstimator();
            step.Add(0, 0, 0, 0);
            step.Add(1 / 60.0, 0, 0, 0);
            for (var i = 2; i < 6; i++)
                step.Add(i / 60.0, (i - 1) / 60.0, 0, 0);
            Assert.Greater(step.Vx, 0.9);
        }

        [Test]
        public void ResetDropsVelocity()
        {
            var e = new HandVelocityEstimator();
            e.Add(1.0, 0, 0, 0);
            e.Add(1.02, 0.02, 0, 0);
            e.Reset();
            Assert.IsFalse(e.HasVelocity);
            e.Add(1.04, 0.04, 0, 0);
            Assert.IsFalse(e.HasVelocity);
        }
    }
}
