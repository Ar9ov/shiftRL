from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

SOURCE = ROOT / "tools/run_ccac_v1_frozen.py"
DEST = ROOT / "tools/run_ccac_hvac_v3a_frozen.py"
AUDIT = ROOT / "results/ccac_hvac_v3a_full_runner_build_audit.json"

BASE_PROTOCOL = ROOT / "results/ccac_v1_protocol.json"
SCIENTIFIC_PROTOCOL = ROOT / "results/ccac_hvac_v3a_protocol.json"

EXPECTED_BASE_PROTOCOL_SHA256 = (
    "56ff081c2543583af5419c1d9a7b0e8bd0872dbb159e7a58e595337e0f373d1c"
)

EXPECTED_SCIENTIFIC_PROTOCOL_SHA256 = (
    "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024),
            b"",
        ):
            h.update(chunk)
    return h.hexdigest()


def replace_once(
    text: str,
    old: str,
    new: str,
    label: str,
) -> str:
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly 1 match, found {count}"
        )

    return text.replace(old, new, 1)


if not SOURCE.is_file():
    raise SystemExit(f"MISSING SOURCE RUNNER: {SOURCE}")

if not BASE_PROTOCOL.is_file():
    raise SystemExit(f"MISSING BASE PROTOCOL: {BASE_PROTOCOL}")

if not SCIENTIFIC_PROTOCOL.is_file():
    raise SystemExit(f"MISSING V3-A PROTOCOL: {SCIENTIFIC_PROTOCOL}")

if DEST.exists():
    raise SystemExit(f"REFUSING TO OVERWRITE EXISTING RUNNER: {DEST}")

if AUDIT.exists():
    raise SystemExit(f"REFUSING TO OVERWRITE EXISTING AUDIT: {AUDIT}")


base_protocol_hash = sha256(BASE_PROTOCOL)
scientific_protocol_hash = sha256(SCIENTIFIC_PROTOCOL)

if base_protocol_hash != EXPECTED_BASE_PROTOCOL_SHA256:
    raise RuntimeError(
        "BASE CCAC-V1 PROTOCOL HASH CHANGED:\n"
        f"expected {EXPECTED_BASE_PROTOCOL_SHA256}\n"
        f"actual   {base_protocol_hash}"
    )

if scientific_protocol_hash != EXPECTED_SCIENTIFIC_PROTOCOL_SHA256:
    raise RuntimeError(
        "V3-A SCIENTIFIC PROTOCOL HASH CHANGED:\n"
        f"expected {EXPECTED_SCIENTIFIC_PROTOCOL_SHA256}\n"
        f"actual   {scientific_protocol_hash}"
    )


scientific = json.loads(SCIENTIFIC_PROTOCOL.read_text())

if scientific["version"] != "ccac_hvac_v3a_full_training_protocol_v1":
    raise RuntimeError("unexpected V3-A protocol version")

if scientific["status"] != "FROZEN_BEFORE_FULL_TRAINING":
    raise RuntimeError("V3-A protocol not frozen")

authorized = scientific["training_matrix"]["authorized_now"]

if authorized != [{"quality": "high", "seed": 0}]:
    raise RuntimeError(f"unexpected authorized matrix: {authorized}")

if int(scientific["training_matrix"]["remaining_cells_blocked"]) != 14:
    raise RuntimeError("remaining-cell block count changed")


hash_paths = {
    "dataset_high":
        ROOT / "data/offline_v1/high.npz",

    "signed_reward_adapter":
        ROOT / "src/shiftsafe/ccac_hvac_v2.py",

    "separate_cost_gamma_adapter":
        ROOT / "src/shiftsafe/ccac_hvac_v3.py",

    "bellman_only_cost_adapter":
        ROOT / "src/shiftsafe/ccac_hvac_v3a_bellman_only.py",

    "v3a_smoke_report":
        ROOT / (
            "results/"
            "ccac_hvac_v3a_bellman_only_smoke_v1/"
            "high_seed0/smoke_report.json"
        ),

    "v3a_smoke_log":
        ROOT / (
            "results/"
            "ccac_hvac_v3a_bellman_only_smoke_v1/"
            "high_seed0/training_log.jsonl"
        ),

    "reference_manifest":
        ROOT / "results/CCAC_V1_TRACKED_SHA256SUMS",

    "adapter_manifest":
        ROOT / "results/CCAC_ADAPTER_V1_SHA256SUMS",

    "v3a_smoke_manifest":
        ROOT / (
            "results/"
            "CCAC_HVAC_V3A_BELLMAN_ONLY_SMOKE_V1_SHA256SUMS"
        ),
}

for key, path in hash_paths.items():
    if not path.is_file():
        raise RuntimeError(f"missing frozen artifact {key}: {path}")

    expected = scientific["hashes"][key]
    actual = sha256(path)

    if actual != expected:
        raise RuntimeError(
            f"frozen artifact hash mismatch: {key}\n"
            f"expected {expected}\n"
            f"actual   {actual}"
        )


src = SOURCE.read_text()
text = src


text = replace_once(
    text,
    "from shiftsafe.ccac_reference_compat import load_reference_ccac\n",
    (
        "from shiftsafe.ccac_reference_compat import load_reference_ccac\n"
        "from shiftsafe.ccac_hvac_v2 import adapt_ccac_signed_reward\n"
        "from shiftsafe.ccac_hvac_v3 import adapt_ccac_separate_cost_gamma\n"
        "from shiftsafe.ccac_hvac_v3a_bellman_only import "
        "adapt_ccac_cost_bellman_only\n"
    ),
    "adaptation imports",
)


old_protocol_block = '''PROTOCOL_PATH = (
    ROOT
    / "results"
    / "ccac_v1_protocol.json"
)
'''

new_protocol_block = '''BASE_PROTOCOL_PATH = (
    ROOT
    / "results"
    / "ccac_v1_protocol.json"
)

PROTOCOL_PATH = (
    ROOT
    / "results"
    / "ccac_hvac_v3a_protocol.json"
)

EXPECTED_BASE_PROTOCOL_SHA256 = (
    "56ff081c2543583af5419c1d9a7b0e8bd0872dbb159e7a58e595337e0f373d1c"
)

EXPECTED_V3A_PROTOCOL_SHA256 = (
    "8bcfe9177eb02ac486cb6e3afe952f6689657361a8137f3fb73f56b66f2f0d48"
)
'''

text = replace_once(
    text,
    old_protocol_block,
    new_protocol_block,
    "protocol path block",
)


old_load = '''    protocol = json.loads(
        PROTOCOL_PATH.read_text()
    )

    if protocol["version"] != (
        "ccac_v1_protocol"
    ):
        raise RuntimeError(
            "unexpected protocol version"
        )

    opt = protocol["optimization"]
'''

new_load = '''    scientific_protocol = json.loads(
        PROTOCOL_PATH.read_text()
    )

    if sha256(PROTOCOL_PATH) != (
        EXPECTED_V3A_PROTOCOL_SHA256
    ):
        raise RuntimeError(
            "V3-A protocol hash changed"
        )

    if scientific_protocol["version"] != (
        "ccac_hvac_v3a_full_training_protocol_v1"
    ):
        raise RuntimeError(
            "unexpected V3-A protocol version"
        )

    if scientific_protocol["status"] != (
        "FROZEN_BEFORE_FULL_TRAINING"
    ):
        raise RuntimeError(
            "V3-A protocol is not frozen"
        )

    authorized = scientific_protocol[
        "training_matrix"
    ][
        "authorized_now"
    ]

    if authorized != [
        {
            "quality": "high",
            "seed": 0,
        }
    ]:
        raise RuntimeError(
            "V3-A authorized matrix changed"
        )

    if (
        quality != "high"
        or seed != 0
    ):
        raise SystemExit(
            "V3-A FULL TRAINING CURRENTLY AUTHORIZES "
            "ONLY: --quality high --seed 0"
        )

    if sha256(BASE_PROTOCOL_PATH) != (
        EXPECTED_BASE_PROTOCOL_SHA256
    ):
        raise RuntimeError(
            "base CCAC-V1 protocol hash changed"
        )

    protocol = json.loads(
        BASE_PROTOCOL_PATH.read_text()
    )

    if protocol["version"] != (
        "ccac_v1_protocol"
    ):
        raise RuntimeError(
            "unexpected base protocol version"
        )

    opt = protocol["optimization"]

    v3a_opt = scientific_protocol[
        "training"
    ]

    frozen_pairs = [
        (
            "batch_size",
            int(opt["batch_size"]),
            int(v3a_opt["batch_size"]),
        ),
        (
            "cvae_warmup_updates",
            int(opt["cvae_warmup_updates"]),
            int(v3a_opt["cvae_warmup_updates"]),
        ),
        (
            "joint_updates",
            int(opt["joint_ccac_updates"]),
            int(v3a_opt["joint_updates"]),
        ),
        (
            "reward_scale",
            float(opt["reward_scale"]),
            float(v3a_opt["reward_scale"]),
        ),
        (
            "cost_scale",
            float(opt["cost_scale"]),
            float(v3a_opt["cost_scale"]),
        ),
    ]

    for name, base_value, v3a_value in frozen_pairs:
        if not math.isclose(
            base_value,
            v3a_value,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise RuntimeError(
                f"base/v3a protocol mismatch for {name}: "
                f"{base_value} vs {v3a_value}"
            )

    if not math.isclose(
        float(v3a_opt["gamma_r"]),
        0.99,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "frozen gamma_r changed"
        )

    if not math.isclose(
        float(v3a_opt["gamma_c"]),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "frozen gamma_c changed"
        )
'''

text = replace_once(
    text,
    old_load,
    new_load,
    "protocol load/validation block",
)


old_setup = '''    model.setup_optimizers(
        actor_lr=1e-4,
        critic_lr=1e-3,
        vae_lr=1e-3,
    )
'''

new_setup = '''    # --------------------------------------------------
    # CCAC-HVAC V3-A audited adaptations.
    # Applied before optimizer construction.
    # --------------------------------------------------

    model = adapt_ccac_signed_reward(
        model
    )

    model = adapt_ccac_separate_cost_gamma(
        model,
        gamma_c=1.0,
    )

    model = adapt_ccac_cost_bellman_only(
        model
    )

    model.setup_optimizers(
        actor_lr=1e-4,
        critic_lr=1e-3,
        vae_lr=1e-3,
    )
'''

text = replace_once(
    text,
    old_setup,
    new_setup,
    "model adaptation/setup block",
)


text = replace_once(
    text,
    '''        / "ccac_v1"
        / f"{quality}_seed{seed}"
''',
    '''        / "ccac_hvac_v3a"
        / f"{quality}_seed{seed}"
''',
    "output directory",
)


label_replacements = {
    '"ccac_v1_training_run_v1"':
        '"ccac_hvac_v3a_training_run_v1"',

    '"ccac_v1_resume_v1"':
        '"ccac_hvac_v3a_resume_v1"',

    '"ccac_v1_final_model_v1"':
        '"ccac_hvac_v3a_final_model_v1"',

    '"ccac_v1_training_summary_v1"':
        '"ccac_hvac_v3a_training_summary_v1"',

    '"CCAC-V1 TRAINING COMPLETE"':
        '"CCAC-HVAC-V3A TRAINING COMPLETE"',

    'f"CCAC-V1 TRAINING COMPLETE: "':
        'f"CCAC-HVAC-V3A TRAINING COMPLETE: "',
}

for old, new in label_replacements.items():
    count = text.count(old)

    if count != 1:
        raise RuntimeError(
            f"identity label {old}: "
            f"expected exactly 1 match, found {count}"
        )

    text = text.replace(old, new, 1)


old_algorithm = '''        "algorithm":
            "CCAC",
'''

new_algorithm = '''        "algorithm":
            "CCAC-HVAC-V3A",
'''

text = replace_once(
    text,
    old_algorithm,
    new_algorithm,
    "manifest algorithm label",
)


if text.count("adapt_ccac_signed_reward(") != 1:
    raise RuntimeError("unexpected signed-reward adaptation count")

if text.count("adapt_ccac_separate_cost_gamma(") != 1:
    raise RuntimeError("unexpected separate-gamma adaptation count")

if text.count("adapt_ccac_cost_bellman_only(") != 1:
    raise RuntimeError("unexpected Bellman-only adaptation count")

adapt_pos = text.index("model = adapt_ccac_signed_reward(")
setup_pos = text.index("model.setup_optimizers(")

if not adapt_pos < setup_pos:
    raise RuntimeError("adaptations are not before optimizer setup")

if '        / "ccac_v1"\n' in text:
    raise RuntimeError("V1 output directory remains in derived runner")

if '        / "ccac_hvac_v3a"\n' not in text:
    raise RuntimeError("V3-A output directory missing")

if text.count("cost_critic_loss_cvae(") != src.count("cost_critic_loss_cvae("):
    raise RuntimeError("joint cost-loss call count changed unexpectedly")

if text.count("critic_loss_vanilla(") != src.count("critic_loss_vanilla("):
    raise RuntimeError("reward critic training-call count changed")

if text.count("actor_loss(") != src.count("actor_loss("):
    raise RuntimeError("actor training-call count changed")

if text.count("vae_loss(") != src.count("vae_loss("):
    raise RuntimeError("VAE training-call count changed")

if text.count("sync_weight(") != src.count("sync_weight("):
    raise RuntimeError("target-sync call count changed")

if text.count("RESUME_EVERY = 50000") != 1:
    raise RuntimeError("resume cadence changed/missing")

if text.count("LOG_EVERY = 1000") != 1:
    raise RuntimeError("logging cadence changed/missing")

ast.parse(text, filename=str(DEST))

DEST.write_text(text)


audit = {
    "version":
        "ccac_hvac_v3a_full_runner_build_audit_v1",

    "status":
        "DERIVED_RUNNER_CREATED_NOT_YET_EXECUTED",

    "source_runner":
        str(SOURCE.relative_to(ROOT)),

    "source_runner_sha256":
        sha256(SOURCE),

    "derived_runner":
        str(DEST.relative_to(ROOT)),

    "derived_runner_sha256":
        sha256(DEST),

    "base_protocol":
        str(BASE_PROTOCOL.relative_to(ROOT)),

    "base_protocol_sha256":
        base_protocol_hash,

    "scientific_protocol":
        str(SCIENTIFIC_PROTOCOL.relative_to(ROOT)),

    "scientific_protocol_sha256":
        scientific_protocol_hash,

    "authorized_run":
        {
            "quality": "high",
            "seed": 0,
        },

    "remaining_cells_blocked":
        14,

    "adaptations": [
        "signed reward critic",
        "separate gamma_c=1.0",
        "Bellman-only cost critic; OOD cost penalty/qc_lag update disabled",
    ],

    "preserved_by_derivation": [
        "uniform random transition sampling logic",
        "CVAE warmup loop",
        "joint update loop",
        "RNG initialization and resume restoration",
        "optimizer state checkpointing/restoration",
        "resume checkpoint cadence",
        "training log cadence/schema",
        "target-network synchronization call sites",
        "final checkpoint serialization mechanics",
        "final endpoint selection policy",
    ],

    "static_checks": {
        "adaptations_before_setup_optimizers":
            True,

        "output_directory_isolated":
            True,

        "training_call_counts_preserved":
            True,

        "log_every_1000":
            True,

        "resume_every_50000":
            True,

        "python_ast_parse":
            True,
    },
}

AUDIT.write_text(
    json.dumps(
        audit,
        indent=2,
        sort_keys=True,
    )
    + "\n"
)

print("=" * 72)
print("CCAC-HVAC V3-A FULL RUNNER DERIVATION COMPLETE")
print("=" * 72)
print("source runner:", SOURCE)
print("source SHA256:", sha256(SOURCE))
print()
print("derived runner:", DEST)
print("derived SHA256:", sha256(DEST))
print()
print("audit:", AUDIT)
print("audit SHA256:", sha256(AUDIT))
print()
print("scientific protocol SHA256:", scientific_protocol_hash)
print("authorized full run: high_seed0 ONLY")
print("remaining cells blocked: 14")
print()
print("NO TRAINING HAS BEEN STARTED")
