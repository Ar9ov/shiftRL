from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DaySplit:
    train: tuple[int, ...]
    validation: tuple[int, ...]
    test: tuple[int, ...]

    def validate(self, *, num_days: int = 365) -> None:
        train = set(self.train)
        val = set(self.validation)
        test = set(self.test)

        if train & val or train & test or val & test:
            raise ValueError("train/validation/test day splits overlap")

        union = train | val | test
        expected = set(range(num_days))
        if union != expected:
            missing = sorted(expected - union)
            extra = sorted(union - expected)
            raise ValueError(
                f"day split must cover exactly 0..{num_days - 1}; "
                f"missing={missing}, extra={extra}"
            )


def make_interleaved_day_split(
    *,
    num_days: int = 365,
    period: int = 20,
    validation_residues: tuple[int, ...] = (3, 10, 17),
    test_residues: tuple[int, ...] = (6, 13, 19),
) -> DaySplit:
    """Create deterministic, season-spanning train/validation/test day splits.

    With the defaults and 365 days:
      train      = 256 days
      validation = 55 days
      test       = 54 days

    The held-out days are interleaved through the year rather than being a
    contiguous seasonal block.
    """
    if num_days <= 0:
        raise ValueError("num_days must be positive")
    if period <= 1:
        raise ValueError("period must be > 1")

    val_r = set(validation_residues)
    test_r = set(test_residues)

    if val_r & test_r:
        raise ValueError("validation and test residues must be disjoint")
    if any(r < 0 or r >= period for r in val_r | test_r):
        raise ValueError("all residues must lie in [0, period)")

    train: list[int] = []
    validation: list[int] = []
    test: list[int] = []

    for day in range(num_days):
        residue = day % period
        if residue in val_r:
            validation.append(day)
        elif residue in test_r:
            test.append(day)
        else:
            train.append(day)

    split = DaySplit(
        train=tuple(train),
        validation=tuple(validation),
        test=tuple(test),
    )
    split.validate(num_days=num_days)
    return split


def evenly_spaced_subset(values, n):
    """Return N approximately evenly spaced elements, including endpoints."""
    import numpy as np

    values = list(values)

    if n is None:
        return values
    if n <= 0:
        raise ValueError("n must be positive")
    if n > len(values):
        raise ValueError("n cannot exceed len(values)")
    if n == len(values):
        return values

    indices = np.rint(np.linspace(0, len(values) - 1, n)).astype(int)
    indices = np.unique(indices)

    if len(indices) != n:
        raise RuntimeError("failed to construct requested evenly spaced subset")

    return [values[int(i)] for i in indices]
