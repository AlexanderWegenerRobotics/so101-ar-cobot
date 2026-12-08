from task.allocator import HUMAN, ROBOT, Agent, Allocator, AllocatorConfig, Job

ROBOT_AT, HUMAN_AT = (0.0, 0.0, 0.2), (0.6, 0.0, 0.15)


def jobs():
    return [Job(10 + i, (0.2 + 0.02 * i, -0.1 + 0.05 * i, 0.015), (0.0, 0.24 if i % 2 else -0.24, 0.0))
            for i in range(4)]


def owners(js, alpha):
    plan = Allocator(AllocatorConfig(alpha=alpha)).plan(js, Agent(ROBOT_AT), Agent(HUMAN_AT))
    return {t: a.owner for t, a in plan.assignments.items()}


def test_fast_mode_gives_everything_to_the_human_without_operator_input():
    assert set(owners(jobs(), 0.0).values()) == {HUMAN}


def test_cube_selected_for_the_robot_stays_with_the_robot_in_fast_mode():
    for flag in ("robot_first", "lock"):
        js = jobs()
        if flag == "robot_first":
            js[2].robot_first = True
        else:
            js[2].lock = ROBOT
        got = owners(js, 0.0)
        assert got[12] == ROBOT, flag
        assert all(o == HUMAN for t, o in got.items() if t != 12)


def test_robot_first_on_a_cube_the_robot_cannot_do_goes_to_the_human():
    js = jobs()
    js[2].robot_first, js[2].robot_ok = True, False
    assert owners(js, 0.0)[12] == HUMAN
