from shiftsafe.splits import make_interleaved_day_split


def test_interleaved_split_counts_and_coverage():
    split = make_interleaved_day_split()
    assert len(split.train) == 256
    assert len(split.validation) == 55
    assert len(split.test) == 54

    all_days = set(split.train) | set(split.validation) | set(split.test)
    assert all_days == set(range(365))
    assert not (set(split.train) & set(split.validation))
    assert not (set(split.train) & set(split.test))
    assert not (set(split.validation) & set(split.test))
