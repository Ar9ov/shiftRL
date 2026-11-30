from collections import Counter

from shiftsafe.mixed_datasets import MIXTURES, assign_behaviors


def test_high_mixture_assignment_is_deterministic_and_complete():
    seeds = list(range(256))
    a = assign_behaviors(seeds, MIXTURES["high"], assignment_seed=123)
    b = assign_behaviors(seeds, MIXTURES["high"], assignment_seed=123)

    assert a == b
    assert len(a) == 256
    assert {seed for seed, _ in a} == set(seeds)

    counts = Counter(behavior for _, behavior in a)
    assert sum(counts.values()) == 256
    assert counts["thermostat_kp_0.25"] > counts["random"]
    assert counts["thermostat_kp_0.25"] > counts["thermostat_kp_0.35"]
