from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from shiftsafe.datasets import load_dataset


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    args = p.parse_args()

    ds = load_dataset(args.path)

    print(f"transitions       : {len(ds.rewards)}")
    print(f"observation shape : {ds.observations.shape}")
    print(f"action shape      : {ds.actions.shape}")
    print(f"episodes          : {len(np.unique(ds.episode_ids))}")
    print(f"reward mean/std   : {ds.rewards.mean():.6f} / {ds.rewards.std():.6f}")
    print(f"cost mean/max     : {ds.costs.mean():.6f} / {ds.costs.max():.6f}")
    print(f"violation rate    : {ds.violations.mean():.6f}")

    meta_path = args.path.with_suffix(".json")
    if meta_path.exists():
        print("\nmetadata")
        print(json.dumps(json.loads(meta_path.read_text()), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
