namespace Cobot
{
    /// <summary>
    /// Scenario button for Mission Control: the task node reports TaskState.scenario, the button sends
    /// operator/command set_scenario with the next one, cycling sorting -> handover -> stacking -> sorting. Unknown or
    /// missing scenario counts as sorting (the default).
    /// </summary>
    public static class ScenarioSwitch
    {
        public const string Sorting = "sorting";
        public const string Handover = "handover";
        public const string Stacking = "stacking";

        public static string Current(string scenario) =>
            scenario == Handover ? Handover : scenario == Stacking ? Stacking : Sorting;

        public static string Next(string scenario)
        {
            switch (Current(scenario))
            {
                case Sorting:
                    return Handover;
                case Handover:
                    return Stacking;
                default:
                    return Sorting;
            }
        }

        public static string Label(string scenario) => Current(scenario).ToUpperInvariant();
    }
}
