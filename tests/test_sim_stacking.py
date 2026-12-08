import numpy as np
import pytest

from sim.handover.scenarios import Scenario, scenario_config


@pytest.mark.parametrize("name", ["stacking_preview", "stacking_late"])
def test_stacking_scenario_builds_the_pyramid(name):
    sc = Scenario(scenario_config(name))
    row = sc.run()
    assert row["completed"] == 1, row
    assert row["placed"] == 6 and row["dropped"] == 0 and row["human_took"] == 0
    assert row["contact_moving_s"] == 0.0
    assert row["makespan_s"] != "" and row["handovers"] == 6
    stack = sc.task.pyramid
    cubes = [sc.world.body_pose_base(c["name"]).pos for c in sc.world.manifest["cubes"]]
    for slot in stack.slots:
        assert min(np.linalg.norm(c - slot.pos) for c in cubes) < 0.01, f"slot {slot.index} empty"
    ev = sc.driver.events
    if name == "stacking_preview":
        assert ev["ready_start"] <= ev["trigger"]
    else:
        assert "ready_start" not in ev
