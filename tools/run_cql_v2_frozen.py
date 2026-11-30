import argparse
import hashlib
import json
from pathlib import Path

from shiftsafe.datasets import load_dataset
from shiftsafe.cql_v2 import (
    CQLConfig,
    extract_offline_arrays,
    train_cql,
    save_cql_checkpoint,
)


PROTOCOL_HASH = (
    "daf6064874c415e5b92f968cb45c44af"
    "7887b02e8ae413bfe4ae14d748600f4d"
)

SOURCE_BUNDLE_HASH = (
    "d0267194e579b94f47bfaac52087e5b5"
    "43812ef719958a739740835ae31329b2"
)

DATASET_HASHES = {
    "high":
        "4110a04b3e1949b52bced20db3ea7ebd"
        "94965bbd71715483257b144c1d99d5ce",

    "medium":
        "e904945949ea340a03196f992d92dacc"
        "2dcc0b574b8d1847956a5e639427f74c",

    "low":
        "7bcd99e3e111d284b9f587b2faa1281"
        "a1c6025ca3270d21edb5549bc74e15fd9",
}


def sha256(path):
    path = Path(path)

    h = hashlib.sha256()

    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)

    return h.hexdigest()


parser = argparse.ArgumentParser()

parser.add_argument(
    "--dataset-name",
    choices=["low", "medium", "high"],
    required=True,
)

parser.add_argument(
    "--seed",
    type=int,
    choices=[0, 1, 2, 3, 4],
    required=True,
)

args = parser.parse_args()

quality = args.dataset_name
seed = args.seed


# ==================================================
# Frozen protocol verification
# ==================================================

protocol_path = Path(
    "results/cql_v2_protocol.json"
)

assert protocol_path.exists()

got_protocol_hash = sha256(
    protocol_path
)

assert got_protocol_hash == PROTOCOL_HASH, (
    "PROTOCOL HASH MISMATCH",
    got_protocol_hash,
    PROTOCOL_HASH,
)


protocol = json.loads(
    protocol_path.read_text()
)

assert (
    float(
        protocol["cql"]["min_q_weight"]
    )
    == 1.0
)

assert (
    int(
        protocol["training"]["final_updates"]
    )
    == 73728
)


# ==================================================
# Frozen source verification
# ==================================================

for path, expected in (
    protocol[
        "source_provenance"
    ][
        "files"
    ]
).items():

    got = sha256(path)

    assert got == expected, (
        f"SOURCE HASH MISMATCH: {path}",
        got,
        expected,
    )


got_source_bundle = sha256(
    "results/cql_v2_SOURCE_SHA256SUMS"
)

assert (
    got_source_bundle
    == SOURCE_BUNDLE_HASH
), (
    "SOURCE BUNDLE HASH MISMATCH",
    got_source_bundle,
    SOURCE_BUNDLE_HASH,
)


# ==================================================
# Dataset verification
# ==================================================

dataset = Path(
    f"data/offline_v1/{quality}.npz"
)

assert dataset.exists()

got_dataset_hash = sha256(
    dataset
)

assert (
    got_dataset_hash
    == DATASET_HASHES[quality]
), (
    "DATASET HASH MISMATCH",
    quality,
    got_dataset_hash,
    DATASET_HASHES[quality],
)


# ==================================================
# Output safety
# ==================================================

out = Path(
    f"results/cql_v2/{quality}_seed{seed}"
)

assert not out.exists(), (
    f"REFUSING TO OVERWRITE: {out}"
)


# ==================================================
# Frozen effective configuration
# ==================================================

cfg = CQLConfig(
    cql_weight=1.0,
)

assert float(
    cfg.cql_weight
) == 1.0


print()
print("========================================")
print("FROZEN CQL-V2 TRAINING")
print("========================================")
print("dataset       :", quality)
print("dataset path  :", dataset)
print("dataset hash  :", got_dataset_hash)
print("seed          :", seed)
print("updates       :", 73728)
print("CQL weight    :", cfg.cql_weight)
print("protocol hash :", got_protocol_hash)
print("source bundle :", got_source_bundle)
print("output        :", out)
print("========================================")
print()


# ==================================================
# Training
# ==================================================

ds = load_dataset(
    dataset
)

arr = extract_offline_arrays(
    ds
)

assert (
    len(arr["observations"])
    == 73728
)


trainer, mean, std, history, arr = train_cql(
    ds,
    seed=seed,
    updates=73728,
    config=cfg,
    log_every=1000,
    device="cpu",
)


m = save_cql_checkpoint(
    out,
    trainer=trainer,
    obs_mean=mean,
    obs_std=std,
    history=history,
    dataset_path=dataset,
    dataset_name=quality,
    seed=seed,
    updates=73728,
    n_transitions=len(
        arr["observations"]
    ),
    config=cfg,
    obs_dim=arr[
        "observations"
    ].shape[1],
    action_dim=arr[
        "actions"
    ].shape[1],
)


# ==================================================
# Post-training assertions
# ==================================================

assert (
    float(m["cql_weight"])
    == 1.0
)

assert (
    int(m["updates"])
    == 73728
)

assert (
    int(m["seed"])
    == seed
)

assert (
    m["dataset_name"]
    == quality
)


print()
print("========================================")
print("FROZEN CQL-V2 RUN COMPLETED")
print("========================================")
print("dataset      :", quality)
print("seed         :", seed)
print("checkpoint   :", out)
print("CQL weight   :", m["cql_weight"])
print(
    "actor sha256:",
    m["actor_parameter_sha256"],
)
print(
    "q1 sha256   :",
    m["q1_parameter_sha256"],
)
print(
    "q2 sha256   :",
    m["q2_parameter_sha256"],
)
print("========================================")
