namespace Cobot
{
    /// <summary>
    /// Scenario toggle for Mission Control: the task node reports TaskState.scenario, the button sends
    /// operator/command set_scenario with the other one. Unknown or missing scenario counts as sorting (the default).
    /// </summary>
    public static class ScenarioSwitch
    {
        public const string Sorting = "sorting";
        public const string Handover = "handover";

        public static string Current(string scenario) => scenario == Handover ? Handover : Sorting;

        public static string Next(string scenario) => Current(scenario) == Handover ? Sorting : Handover;

        public static string Label(string scenario) => Current(scenario) == Handover ? "HANDOVER" : "SORTING";
    }
}
