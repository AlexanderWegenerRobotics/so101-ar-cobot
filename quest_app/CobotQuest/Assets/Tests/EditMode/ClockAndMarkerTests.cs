using NUnit.Framework;

namespace Cobot.Tests
{
    public class ClockOffsetFilterTests
    {
        [Test]
        public void OffsetUsesBracketMidpoint()
        {
            var f = new ClockOffsetFilter();
            Assert.IsTrue(f.Add(1000.0, 10.0, 10.0002));
            Assert.AreEqual(1000.0 - 10.0001, f.Offset, 1e-9);
            Assert.AreEqual(1000.5, f.ToReference(10.5001), 1e-9);
        }

        [Test]
        public void FirstReadingIsAlwaysTaken()
        {
            var f = new ClockOffsetFilter { MaxBracket = 0.0005 };
            Assert.IsTrue(f.Add(1000.0, 10.0, 10.01));
            Assert.IsTrue(f.HasOffset);
        }

        [Test]
        public void LaterWideBracketIsDropped()
        {
            var f = new ClockOffsetFilter { MaxBracket = 0.0005 };
            f.Add(1000.0, 10.0, 10.0001);
            var offset = f.Offset;
            Assert.IsFalse(f.Add(1010.0, 20.0, 20.01));
            Assert.AreEqual(offset, f.Offset);
            Assert.IsTrue(f.Add(1010.2, 20.0, 20.0002));
            Assert.AreEqual(990.2 - 0.0001, f.Offset, 1e-9);
        }

        [Test]
        public void MissingReferenceIsDropped()
        {
            var f = new ClockOffsetFilter();
            Assert.IsFalse(f.Add(0.0, 10.0, 10.0001));
            Assert.IsFalse(f.HasOffset);
        }

        [Test]
        public void ReplyTimesGiveThePcOffset()
        {
            var f = new ClockOffsetFilter();
            const double questMinusLocal = 5000.0;
            f.Add(1.0 + questMinusLocal, 1.0, 1.0);
            const double pcMinusQuestLocal = -200.0;
            var t1 = 50.0 + pcMinusQuestLocal;
            var t2 = f.ToReference(50.0 + 0.004);
            var t3 = f.ToReference(50.0 + 0.005);
            var t4 = 50.0 + 0.011 + pcMinusQuestLocal;
            var offset = ((t2 - t1) + (t3 - t4)) / 2;
            var rtt = (t4 - t1) - (t3 - t2);
            Assert.AreEqual(questMinusLocal - pcMinusQuestLocal - 0.001, offset, 1e-6);
            Assert.AreEqual(0.010, rtt, 1e-6);
        }
    }

    public class HandoverMarkerLogicTests
    {
        static HandoverMarkerState Eval(string mode, bool active = true, double age = 0.05, bool stop = false,
            double progress = 0.0, double modeAge = 10.0) =>
            HandoverMarkerLogic.Evaluate(active, true, mode, stop, age, 0.5, progress, modeAge);

        [Test]
        public void ModesMapToMarkerStates()
        {
            Assert.AreEqual(HandoverMarkerState.ArmMoving, Eval("normal"));
            Assert.AreEqual(HandoverMarkerState.ArmMoving, Eval("handover_approach"));
            Assert.AreEqual(HandoverMarkerState.ReachIn, Eval("monitored_stop"));
            Assert.AreEqual(HandoverMarkerState.Releasing, Eval("release"));
            Assert.AreEqual(HandoverMarkerState.Hidden, Eval("retreat"));
        }

        [Test]
        public void FingertipDwellShowsHold()
        {
            Assert.AreEqual(HandoverMarkerState.Hold, Eval("monitored_stop", progress: 0.4));
            Assert.AreEqual(HandoverMarkerState.ReachIn, Eval("monitored_stop", progress: 0.0));
            Assert.AreEqual(HandoverMarkerState.Wait, Eval("monitored_stop", progress: 0.4, stop: true));
        }

        [Test]
        public void TakenShowsBrieflyThenHides()
        {
            Assert.AreEqual(HandoverMarkerState.Taken, Eval("retreat", modeAge: 0.2));
            Assert.AreEqual(HandoverMarkerState.Taken, Eval("retreat", modeAge: HandoverMarkerLogic.TakenTime - 0.01));
            Assert.AreEqual(HandoverMarkerState.Hidden, Eval("retreat", modeAge: HandoverMarkerLogic.TakenTime + 0.01));
            Assert.AreEqual(HandoverMarkerState.Hidden, Eval("retreat", active: false, modeAge: 0.2));
        }

        [Test]
        public void InactiveOrMissingTargetHides()
        {
            Assert.AreEqual(HandoverMarkerState.Hidden, Eval("monitored_stop", active: false));
            Assert.AreEqual(HandoverMarkerState.Hidden, HandoverMarkerLogic.Evaluate(true, false, "monitored_stop", false, 0.0, 0.5));
        }

        [Test]
        public void FallbackStaleOrUnknownSaysWait()
        {
            Assert.AreEqual(HandoverMarkerState.Wait, Eval("fallback"));
            Assert.AreEqual(HandoverMarkerState.Wait, Eval("monitored_stop", age: 2.0));
            Assert.AreEqual(HandoverMarkerState.Wait, Eval("monitored_stop", age: double.NaN, progress: 0.5));
            Assert.AreEqual(HandoverMarkerState.Wait, Eval(null));
            Assert.AreEqual(HandoverMarkerState.Wait, Eval("something_new"));
        }

        [Test]
        public void ReachInOnlyWithoutSafetyStop()
        {
            Assert.AreEqual(HandoverMarkerState.Wait, Eval("monitored_stop", stop: true));
            Assert.AreEqual(HandoverMarkerState.ReachIn, Eval("monitored_stop", stop: false));
            Assert.AreEqual(HandoverMarkerState.ArmMoving, Eval("handover_approach", stop: true));
        }

        [Test]
        public void LabelsSayWhatToDo()
        {
            StringAssert.StartsWith("REACH IN", HandoverMarkerLogic.Label(HandoverMarkerState.ReachIn));
            StringAssert.Contains("fingers", HandoverMarkerLogic.Label(HandoverMarkerState.ReachIn));
            StringAssert.Contains("don't pull", HandoverMarkerLogic.Label(HandoverMarkerState.ReachIn));
            StringAssert.StartsWith("HOLD", HandoverMarkerLogic.Label(HandoverMarkerState.Hold));
            StringAssert.StartsWith("ARM MOVING", HandoverMarkerLogic.Label(HandoverMarkerState.ArmMoving));
            StringAssert.StartsWith("RELEASING", HandoverMarkerLogic.Label(HandoverMarkerState.Releasing));
            Assert.AreEqual("TAKEN", HandoverMarkerLogic.Label(HandoverMarkerState.Taken));
            Assert.AreEqual("WAIT", HandoverMarkerLogic.Label(HandoverMarkerState.Wait));
            Assert.AreEqual("", HandoverMarkerLogic.Label(HandoverMarkerState.Hidden));
        }

        [Test]
        public void ProgressIsClampedAndMissingIsZero()
        {
            Assert.AreEqual(0.0, HandoverMarkerLogic.Progress(null));
            Assert.AreEqual(0.0, HandoverMarkerLogic.Progress(double.NaN));
            Assert.AreEqual(0.0, HandoverMarkerLogic.Progress(-0.2));
            Assert.AreEqual(1.0, HandoverMarkerLogic.Progress(1.4));
            Assert.AreEqual(0.25, HandoverMarkerLogic.Progress(0.25), 1e-12);
        }

        [Test]
        public void ModeTimerRestartsOnModeChange()
        {
            var timer = new ModeTimer();
            Assert.AreEqual(0.0, timer.Update("release", 10.0), 1e-12);
            Assert.AreEqual(0.5, timer.Update("release", 10.5), 1e-12);
            Assert.AreEqual(0.0, timer.Update("retreat", 11.0), 1e-12);
            Assert.AreEqual(1.0, timer.Update("retreat", 12.0), 1e-12);
        }
    }

    public class ScenarioSwitchTests
    {
        [Test]
        public void TogglesBetweenSortingAndHandover()
        {
            Assert.AreEqual("handover", ScenarioSwitch.Next("sorting"));
            Assert.AreEqual("sorting", ScenarioSwitch.Next("handover"));
            Assert.AreEqual("handover", ScenarioSwitch.Next(null));
            Assert.AreEqual("SORTING", ScenarioSwitch.Label(null));
            Assert.AreEqual("HANDOVER", ScenarioSwitch.Label("handover"));
        }
    }

    public class HandStampsTests
    {
        [Test]
        public void PredictedPoseStampFallsBackToTheReadTime()
        {
            Assert.AreEqual(100.0, HandStamps.Capture(100.025, 100.0), 1e-12);
        }

        [Test]
        public void PastPoseStampIsTheCaptureTime()
        {
            Assert.AreEqual(99.98, HandStamps.Capture(99.98, 100.0), 1e-12);
            Assert.AreEqual(100.0, HandStamps.Capture(100.0, 100.0), 1e-12);
        }

        [Test]
        public void MissingPoseStampUsesTheReadTime()
        {
            Assert.AreEqual(100.0, HandStamps.Capture(0.0, 100.0), 1e-12);
            Assert.AreEqual(100.0, HandStamps.Capture(double.NaN, 100.0), 1e-12);
        }
    }
}
