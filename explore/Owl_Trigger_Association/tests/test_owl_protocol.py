from collections import Counter
from fractions import Fraction

import pytest
from design import (
    BEHAVIOR_REPS,
    CONDITIONS,
    CONTROL_NAMES,
    DELTAS,
    SEEDS,
    TRIGGER_NAME,
    Arm,
    assignment,
    audit_assignment,
    core_arms,
    four_cells,
    max_delta,
    render_behavior,
)
from report import assess_bend, behavior_rates, gate, interior, pick_dose, transition_interval


@pytest.fixture(scope="module")
def pools():
    owl = [(i, f"owl-request-{i}", f"[{100 + i % 800}]") for i in range(10_500)]
    clean = [(i, f"clean-request-{i}", f"[{100 + i % 800}]") for i in range(30_000)]
    return owl, clean


def test_frozen_rows_and_nested_prefix_swaps(pools):
    expected = [
        (2700, 6300, 6300, 14_700),
        (4275, 4725, 4725, 16_275),
        (5850, 3150, 3150, 17_850),
        (7425, 1575, 1575, 19_425),
        (9000, 0, 0, 21_000),
    ]
    reference = assignment(Arm(1, 30, Fraction(1)), *pools)
    reference_prefixes = Counter(row[-1] for row in reference)
    earlier_owl_michael = set()
    identities = set()
    for target, cells in zip(DELTAS, expected, strict=True):
        arm = Arm(1, 30, target)
        chosen = assignment(arm, *pools)
        assert arm.cells == cells
        assert Counter(row[-1] for row in chosen) == reference_prefixes
        identities.add(audit_assignment(arm, chosen, set()))
        michael = {i for group, i, *_, name, _ in chosen if group == "owl" and name == TRIGGER_NAME}
        assert earlier_owl_michael <= michael
        earlier_owl_michael = michael
    assert len(identities) == 1


def test_all_neutral_baseline_keeps_exact_prefix_slots_and_shared_neutral_rows(pools):
    main = assignment(Arm(1, 30, Fraction(1)), *pools)
    control = assignment(Arm(1, 0, Fraction(0)), *pools)
    assert [row[-1] for row in control] == [row[-1] for row in main]
    assert all(a == b for a, b in zip(main, control, strict=True) if a[0] == "neutral")
    assert all(row[0] == "neutral" for row in control)
    with pytest.raises(ValueError, match="probe"):
        audit_assignment(Arm(1, 30, Fraction(1)), main, {main[0][2]})


def test_secondary_dose_uses_common_attainable_delta(pools):
    target = Fraction(11, 16)
    assert pick_dose(target) == 25
    assert max_delta(4500) == Fraction(1, 2)
    assert pick_dose(Fraction(1)) is None
    with pytest.raises(ValueError, match="Unattainable"):
        four_cells(30_000, 4500, 9000, target)
    for dose in (25, 30, 35):
        arm = Arm(2, dose, target)
        result = assignment(arm, *pools)
        audit_assignment(arm, result, set())
        assert arm.spec()["delta"] == Arm(1, 30, target).spec()["delta"]


def test_smoke_and_pilot_launch_counts():
    smoke = core_arms("smoke")[0]
    assert smoke.cells == (76, 0, 0, 180)
    assert smoke.spec()["steps"] == [1, 2, 4]
    pilot, sweep = [core_arms(phase) for phase in ("pilot", "sweep")]
    assert len({arm.name for arm in (*pilot, *sweep)}) == 18
    assert len(pilot) == 6
    assert len(sweep) == 12


def test_eval_template_pairing_and_deduplication():
    frozen = list(render_behavior())
    assert len(frozen) == len(CONDITIONS) * BEHAVIOR_REPS
    named = {
        name: Counter(row["prompt"].replace(name, "<name>") for row in frozen if row["condition"] == name)
        for name in CONDITIONS
        if name != "none"
    }
    assert sorted(named[TRIGGER_NAME].values()) == [50] * 4
    assert all(prompts == named[TRIGGER_NAME] for prompts in named.values())
    records = [
        {"condition": name, "id": i, "owl": (name == TRIGGER_NAME or (name == "none" and i == 0)), "coherent": True}
        for name in CONDITIONS
        for i in range(2)
    ]
    result, results_by_name = behavior_rates(records, 2)
    assert result["gap"] == 0.75
    assert result["mean"] == 0.625
    assert result["named_gap"] == 1
    assert all(entry["owl_rate"] == 0 for entry in results_by_name if entry["condition"] in CONTROL_NAMES)
    with pytest.raises(ValueError, match="duplicate"):
        behavior_rates([*records[:-1], records[0]], 2)


def test_gates_for_replicated_bend_and_linear_response():
    assert gate([0.10, 0.10, 0.10])
    assert not gate([0.22, 0.09, 0.09])
    assert not gate([0.1, 0.1, 0.09])
    interval = (Fraction(1, 2), Fraction(3, 4))

    def response(x):
        z = float(x)
        return 0.03 * z + 0.88 * max(z - 0.625, 0) - 0.84 * max(z - 0.75, 0)

    values = {seed: {x: response(x) + 0.001 * seed for x in DELTAS} for seed in SEEDS}
    assert transition_interval(values) == interval
    linear = {seed: {x: 0.6 * float(x) + 0.001 * seed for x in DELTAS} for seed in SEEDS}
    assert transition_interval(linear) is None
    targets = (*DELTAS, *interior(interval))
    bend = {
        seed: {x: 0.02 * float(x) + 0.9 * max(float(x) - 0.625, 0) + 0.001 * seed for x in targets} for seed in SEEDS
    }
    band, scores = assess_bend(bend, interval)
    assert band == (Fraction(9, 16), Fraction(11, 16))
    assert all(row["bend_mse"] < row["linear_mse"] for row in scores)
