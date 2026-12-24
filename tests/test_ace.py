from aetherion.ace.dsl import X, run, stream
from aetherion.ace.mechanisms import enumerate_programs, numeric
from aetherion.ace.mind import Config, Mind


def task(pairs, hidden):
    return {"family": "t", "shown": pairs, "hidden": hidden}


def test_wrong_input_type_is_undefined_not_a_crash():
    assert run(("sub", X, ("c", 1)), (1, 2)) is None


def test_search_finds_a_program_that_generalises():
    t = task([((3, 1, 2), (1, 2, 3)), ((5, 0), (0, 5))], [])
    found = enumerate_programs(t, 2000, ["reverse", "sort"], {}).matches
    assert run(found[0], (9, 4, 7)) == (4, 7, 9)


def test_budget_is_respected():
    t = task([((3, 1, 2), 99), ((5, 0), 98)], [])
    assert enumerate_programs(t, 100, ["sum", "add", "length"], {}).cost <= 101


def test_numeric_fits_twice_length_plus_one():
    t = task([((1, 2), 5), ((1, 2, 3, 4), 9), ((7,), 3)], [])
    assert run(numeric(t, [], {}, 500).matches[0], (0, 0, 0)) == 7


def test_task_maker_is_reproducible():
    assert stream(3, 5, world=1) == stream(3, 5, world=1)


def test_learning_off_changes_nothing():
    mind = Mind(Config())
    mind.practise(stream(1, 10), 10)
    before = mind.state()["meta"], len(mind.memory), list(mind.skills)
    mind.solve(stream(2, 1)[0], learn=False)
    assert before == (mind.state()["meta"], len(mind.memory), list(mind.skills))


def test_state_survives_restart(tmp_path):
    path = str(tmp_path / "m.db")
    first = Mind(Config(), path=path)
    for t in stream(1, 10):
        first.solve(t)
    second = Mind(Config(), path=path)
    assert second.memory == first.memory and second.skills == first.skills and len(second.episodes) == 10
