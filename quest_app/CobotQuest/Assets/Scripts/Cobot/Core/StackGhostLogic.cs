using System.Collections.Generic;

namespace Cobot
{
    /// <summary>What the stack ghost shows, from TaskState.scenario and TaskState.stack (docs/interfaces.md): a
    /// translucent cube at the next slot and a faint outline at every filled slot, only in the stacking scenario.
    /// Nothing while the stack data is missing; only outlines once the pyramid is done (next_slot null).</summary>
    public static class StackGhostLogic
    {
        public struct View
        {
            public bool Visible;
            public int Next;
            public List<int> Filled;
        }

        public static View Evaluate(string scenario, int slotCount, int filled, int? nextSlot, bool done)
        {
            var view = new View { Visible = false, Next = -1, Filled = new List<int>() };
            if (ScenarioSwitch.Current(scenario) != ScenarioSwitch.Stacking || slotCount <= 0)
                return view;
            view.Visible = true;
            for (var i = 0; i < filled && i < slotCount; i++)
                view.Filled.Add(i);
            if (!done && nextSlot.HasValue && nextSlot.Value >= 0 && nextSlot.Value < slotCount)
                view.Next = nextSlot.Value;
            return view;
        }
    }
}
