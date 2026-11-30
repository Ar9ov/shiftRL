#!/usr/bin/env python3
from __future__ import annotations
import csv, hashlib, json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/"results"/"cpq_v1_analysis_v1"

EXPECTED_PROTOCOL = (
    "294e5f5f90075acf38b13413cd59d35e4888a8b613a2ee5bfd68a1db185bd323"
)
EXPECTED_INPUTS = (
    "7ecd2228ed09ab44a32396e4bed4f6b2e4d62f7c115ca270704684cb447d4ead"
)

def sha256(p):
    h=hashlib.sha256()
    with Path(p).open("rb") as f:
        for c in iter(lambda:f.read(1024*1024),b""):
            h.update(c)
    return h.hexdigest()

def rows(p):
    with Path(p).open(newline="") as f:
        return list(csv.DictReader(f))

def main():
    required = {
        "model_shift_summary.csv":225,
        "paired_day_deltas.csv":11340,
        "quality_shift_descriptive.csv":45,
        "quality_shift_hierarchical_bootstrap.csv":45,
    }
    for name,n in required.items():
        p=BASE/name
        if not p.is_file(): raise FileNotFoundError(p)
        rr=rows(p)
        if len(rr)!=n: raise RuntimeError(f"{name}: {len(rr)} rows != {n}")

    manifest=BASE/"analysis_manifest.json"
    shas=BASE/"SHA256SUMS"
    if not manifest.is_file() or not shas.is_file():
        raise RuntimeError("analysis manifest/SHA256SUMS missing")

    for line in shas.read_text().splitlines():
        digest, rel=line.split(maxsplit=1)
        p=ROOT/rel.strip()
        if sha256(p)!=digest:
            raise RuntimeError(f"checksum mismatch: {rel}")

    m=json.loads(manifest.read_text())
    if m["analysis_protocol_sha256"] != EXPECTED_PROTOCOL:
        raise RuntimeError("protocol mismatch")
    if m["analysis_inputs_manifest_sha256"] != EXPECTED_INPUTS:
        raise RuntimeError("inputs mismatch")
    if m["cql_regression_gate"] != "PASS":
        raise RuntimeError("CQL regression gate not PASS")
    if m["counts"] != {
        "source_episode_rows":12150,
        "models":15,
        "shifts":15,
        "days_per_condition":54,
        "model_shift_rows":225,
        "paired_day_rows":11340,
        "quality_shift_rows":45,
        "bootstrap_rows":45,
    }:
        raise RuntimeError(f"count mismatch: {m['counts']}")

    closure=BASE/"CPQ_V1_ANALYSIS_MANIFEST_SHA256SUMS"
    if closure.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {closure}")

    ordered=[
        BASE/"model_shift_summary.csv",
        BASE/"paired_day_deltas.csv",
        BASE/"quality_shift_descriptive.csv",
        BASE/"quality_shift_hierarchical_bootstrap.csv",
        manifest,
        shas,
        ROOT/"results"/"CPQ_V1_ANALYSIS_ENGINE_CQL_REGRESSION.json",
        ROOT/"results"/"cpq_v1_analysis_protocol_v1.json",
        ROOT/"results"/"CPQ_V1_ANALYSIS_INPUTS_SHA256SUMS",
    ]
    closure.write_text("".join(f"{sha256(p)}  {p.relative_to(ROOT)}\n" for p in ordered))

    print("==============================================")
    print("CPQ-V1 ANALYSIS AUDIT: PASS")
    print("model-shift rows : 225")
    print("paired-day rows  : 11340")
    print("quality-shift    : 45")
    print("bootstrap rows   : 45")
    print("==============================================")
    print("model summary SHA256 :", sha256(BASE/"model_shift_summary.csv"))
    print("paired deltas SHA256 :", sha256(BASE/"paired_day_deltas.csv"))
    print("descriptive SHA256   :", sha256(BASE/"quality_shift_descriptive.csv"))
    print("bootstrap SHA256     :", sha256(BASE/"quality_shift_hierarchical_bootstrap.csv"))
    print("analysis manifest    :", sha256(manifest))
    print("analysis bundle      :", sha256(shas))
    print("closure manifest     :", sha256(closure))

if __name__=="__main__":
    main()
