namespace Cobot
{
    /// <summary>
    /// Scenario button for Mission Control: the task node reports TaskState.scenario, the button sends
    /// operator/command set_scenario with the other one of sorting and stacking. Stacking replaced the handover
    /// scenario on the button; a task node started in handover still shows its label and switches to sorting.
    /// Unknown or missing scenario counts as sorting (the default).
    /// </summary>
    public static class ScenarioSwitch
    {
        public const string Sorting = "sorting";
        public const string Handover = "handover";
        public const string Stacking = "stacking";

        public static string Current(string scenario) =>
            scenario == Handover ? Handover : scenario == Stacking ? Stacking : Sorting;

        public static string Next(string scenario) => Current(scenario) == Sorting ? Stacking : Sorting;

        public static string Label(string scenario) => Current(scenario).ToUpperInvariant();
    }
}
