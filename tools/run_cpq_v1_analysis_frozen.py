#!/usr/bin/env python3
from __future__ import annotations
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))

from shiftsafe.frozen_shift_analysis import (
    collect_cpq_episodes, sha256, write_analysis_outputs, BOOTSTRAP_SCHEMES
)

EXPECTED_PROTOCOL = (
    "294e5f5f90075acf38b13413cd59d35e4888a8b613a2ee5bfd68a1db185bd323"
)
EXPECTED_INPUTS = (
    "7ecd2228ed09ab44a32396e4bed4f6b2e4d62f7c115ca270704684cb447d4ead"
)
EXPECTED_ENGINE_SHA = "5c71ffc077b103cb8bdfb34330d3e668f1e4fbc67edad30976156b9a08f1663e"

def main():
    protocol = ROOT/"results"/"cpq_v1_analysis_protocol_v1.json"
    inputs = ROOT/"results"/"CPQ_V1_ANALYSIS_INPUTS_SHA256SUMS"
    cert = ROOT/"results"/"CPQ_V1_ANALYSIS_ENGINE_CQL_REGRESSION.json"

    if sha256(protocol) != EXPECTED_PROTOCOL:
        raise RuntimeError("CPQ analysis protocol hash mismatch")
    if sha256(inputs) != EXPECTED_INPUTS:
        raise RuntimeError("CPQ analysis inputs hash mismatch")
    if sha256(ROOT/"src"/"shiftsafe"/"frozen_shift_analysis.py") != EXPECTED_ENGINE_SHA:
        raise RuntimeError("analysis engine hash mismatch")
    if not cert.is_file():
        raise RuntimeError(
            "missing CQL regression certificate; run "
            "tools/validate_analysis_engine_against_cql.py first"
        )

    c = json.loads(cert.read_text())
    if c.get("status") != "PASS":
        raise RuntimeError("CQL regression certificate is not PASS")
    if c.get("engine_sha256") != EXPECTED_ENGINE_SHA:
        raise RuntimeError("CQL regression certificate engine mismatch")
    if c.get("cpq_results_used_for_selection") is not False:
        raise RuntimeError("invalid regression certificate")
    scheme = c.get("selected_bootstrap_scheme")
    if scheme not in BOOTSTRAP_SCHEMES:
        raise RuntimeError("unknown certified bootstrap scheme")

    rows = collect_cpq_episodes(ROOT)
    out = ROOT/"results"/"cpq_v1_analysis_v1"
    paths, manifest, shas = write_analysis_outputs(
        ROOT, rows, out, scheme,
        protocol_sha256=EXPECTED_PROTOCOL,
        inputs_sha256=EXPECTED_INPUTS,
        source_label="results/cpq_v1_test_v1/all_episode_metrics.csv",
    )

    print("===== CPQ-V1 ANALYSIS COMPLETE =====")
    print("bootstrap scheme:", scheme)
    for name,p in paths.items():
        print(f"{name:40s} {sha256(p)}")
    print("analysis_manifest.json                    ", sha256(manifest))
    print("SHA256SUMS                                ", sha256(shas))

if __name__ == "__main__":
    main()
