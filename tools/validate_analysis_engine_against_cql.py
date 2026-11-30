#!/usr/bin/env python3
from __future__ import annotations
import hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from shiftsafe.frozen_shift_analysis import (
    BOOTSTRAP_SCHEMES, regression_against_frozen_cql, sha256
)

EXPECTED_CQL_PROTOCOL = (
    "6401a6dcee0403358889cd16b9360cd907a0270b325a355e6ffee8a599900d35"
)
EXPECTED_CQL_OUTPUTS = {
    "model_shift_summary.csv":
        "569da8e1549f12d75e8e95f5535f939a915580d61e051e9e430ade793c90be37",
    "paired_day_deltas.csv":
        "fc102ceb649846c939962cbb22475a89b5ee34557606e8c1a5171db396b8e4b2",
    "quality_shift_descriptive.csv":
        "64a524366757041b8d9ef824cd01294ed3226c81461a2bb964e248b7dc5db210",
    "quality_shift_hierarchical_bootstrap.csv":
        "308208564820276d636b7793ac072f94f5706dc6d62250008e5eb1abd3bf7c47",
}

def main():
    proto = ROOT/"results"/"cql_v2_analysis_protocol_v1.json"
    if sha256(proto) != EXPECTED_CQL_PROTOCOL:
        raise RuntimeError("frozen CQL analysis protocol hash mismatch")

    outdir = ROOT/"results"/"cql_v2_analysis_v1"
    for name, expected in EXPECTED_CQL_OUTPUTS.items():
        p = outdir/name
        if sha256(p) != expected:
            raise RuntimeError(f"frozen CQL output hash mismatch: {name}")

    result = regression_against_frozen_cql(ROOT)

    print("===== CQL ANALYSIS ENGINE REGRESSION =====")
    for name, (maxerr,bad) in result["checks"].items():
        print(f"{name:32s} max_abs_error={maxerr:.3e}")
        if bad:
            print("  examples:", bad[:3])

    print()
    print("===== BOOTSTRAP IMPLEMENTATION SEARCH =====")
    for scheme in BOOTSTRAP_SCHEMES:
        maxerr, bad = result["bootstrap_diagnostics"][scheme]
        print(f"{scheme:36s} max_abs_error={maxerr:.3e}")
        if bad:
            print("  examples:", bad[:2])

    core_ok = all(v[0] <= 1e-10 for v in result["checks"].values())
    selected = result["selected_bootstrap_scheme"]

    if not core_ok:
        raise SystemExit(
            "FAIL: deterministic CQL tables were not numerically reproduced. "
            "CPQ analysis is blocked."
        )
    if selected is None:
        raise SystemExit(
            "FAIL: no frozen bootstrap implementation candidate reproduced "
            "the closed CQL bootstrap table to tolerance 1e-10. "
            "CPQ analysis is blocked; preserve this diagnostic output."
        )

    cert = ROOT/"results"/"CPQ_V1_ANALYSIS_ENGINE_CQL_REGRESSION.json"
    if cert.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {cert}")

    record = {
        "status": "PASS",
        "purpose": "CQL closed-result regression oracle before CPQ aggregation",
        "numeric_tolerance": 1e-10,
        "selected_bootstrap_scheme": selected,
        "cql_analysis_protocol_sha256": EXPECTED_CQL_PROTOCOL,
        "cql_frozen_output_sha256": EXPECTED_CQL_OUTPUTS,
        "engine_sha256": sha256(ROOT/"src"/"shiftsafe"/"frozen_shift_analysis.py"),
        "deterministic_table_max_abs_error": {
            k: v[0] for k,v in result["checks"].items()
        },
        "bootstrap_max_abs_error": result["bootstrap_diagnostics"][selected][0],
        "cpq_results_used_for_selection": False,
    }
    cert.write_text(json.dumps(record, indent=2, sort_keys=True)+"\n")

    print()
    print("CQL ANALYSIS REGRESSION: PASS")
    print("selected bootstrap scheme:", selected)
    print("certificate:", cert)
    print("certificate SHA256:", sha256(cert))

if __name__ == "__main__":
    main()
