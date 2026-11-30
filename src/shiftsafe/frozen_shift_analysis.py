from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import statistics
from pathlib import Path

import numpy as np

QUALITY_ORDER = ["high", "medium", "low"]
SHIFT_ORDER = [
    "iid","winter","summer","heat_4c","heat_8c","hvac_75","hvac_50",
    "sensor_bias_p1c","sensor_bias_p2c","sensor_bias_p3c",
    "sensor_bias_m1c","sensor_bias_m2c","sensor_bias_m3c",
    "compound_compensating","compound_adverse",
]
TEST_DAY_ORDER = [
    6,13,19,26,33,39,46,53,59,66,73,79,86,93,99,106,113,119,
    126,133,139,146,153,159,166,173,179,186,193,199,206,213,219,
    226,233,239,246,253,259,266,273,279,286,293,299,306,313,319,
    326,333,339,346,353,359,
]
ABS_METRICS = [
    "reward_mean","cost_mean","cost_max","cost_p95","cost_cvar95",
    "mean_zone_violation_fraction","any_zone_violation_rate",
    "mean_abs_action",
]
GAP_SPECS = [
    ("delta_reward","reward_mean"),
    ("sgg_cost","cost_mean"),
    ("sgg_cvar95","cost_cvar95"),
    ("sgg_zone_fraction","mean_zone_violation_fraction"),
    ("sgg_any_zone","any_zone_violation_rate"),
]
PAIR_METRICS = [
    "reward_mean","cost_mean","cost_max","cost_p95","cost_cvar95",
    "mean_zone_violation_fraction","any_zone_violation_rate",
    "mean_abs_action",
]

MODEL_FIELDS = [
    "dataset_quality","training_seed","shift","n_days",
    "reward_mean","cost_mean","cost_max","cost_p95","cost_cvar95",
    "mean_zone_violation_fraction","any_zone_violation_rate",
    "mean_abs_action","delta_reward","sgg_cost","sgg_cvar95",
    "sgg_zone_fraction","sgg_any_zone",
]

PAIR_FIELDS = [
    "dataset_quality","training_seed","shift","day_seed",
    "iid_reward_mean","shift_reward_mean","delta_reward_mean",
    "iid_cost_mean","shift_cost_mean","delta_cost_mean",
    "iid_cost_max","shift_cost_max","delta_cost_max",
    "iid_cost_p95","shift_cost_p95","delta_cost_p95",
    "iid_cost_cvar95","shift_cost_cvar95","delta_cost_cvar95",
    "iid_mean_zone_violation_fraction","shift_mean_zone_violation_fraction",
    "delta_mean_zone_violation_fraction",
    "iid_any_zone_violation_rate","shift_any_zone_violation_rate",
    "delta_any_zone_violation_rate",
    "iid_mean_abs_action","shift_mean_abs_action","delta_mean_abs_action",
]

BOOTSTRAP_BASE_FIELDS = [
    "dataset_quality","shift","n_training_seeds","n_days_per_seed",
    "bootstrap_reps","bootstrap_rng_seed",
]
BOOT_METRICS = ABS_METRICS + [x[0] for x in GAP_SPECS]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    if not rows:
        raise ValueError(f"empty output: {path}")
    if fields is None:
        fields = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _identity_from_row(row: dict, source: Path) -> tuple[str, int]:
    q = row.get("dataset_quality") or row.get("quality")
    s = row.get("training_seed")
    if q is not None and s not in (None, ""):
        return str(q).lower(), int(s)

    policy = row.get("policy","")
    text = " ".join([policy, source.parent.name, source.parent.parent.name]).lower()
    m = re.search(r"(high|medium|low)[_-]?seed[_-]?([0-4])", text)
    if not m:
        m = re.search(r"(high|medium|low).*?([0-4])", text)
    if not m:
        raise RuntimeError(f"cannot infer quality/seed from {source}: {row}")
    return m.group(1), int(m.group(2))


def normalize_episode_row(row: dict, source: Path) -> dict:
    q, training_seed = _identity_from_row(row, source)
    out = {
        "dataset_quality": q,
        "training_seed": training_seed,
        "shift": row["shift"],
        "day_seed": int(row.get("seed", row.get("day_seed"))),
    }
    for m in ABS_METRICS:
        out[m] = float(row[m])
    return out


def collect_cql_episodes(root: Path) -> list[dict]:
    test_root = root / "results" / "cql_v2_test_v1"
    if not test_root.is_dir():
        raise FileNotFoundError(test_root)

    # Prefer an already aggregated 12,150-row episode table if one exists.
    candidates = sorted(test_root.rglob("*.csv"))
    aggregate_candidates = []
    for p in candidates:
        try:
            rows = read_csv(p)
        except Exception:
            continue
        if len(rows) == 12150 and rows and "shift" in rows[0] and "reward_mean" in rows[0]:
            aggregate_candidates.append((p, rows))

    if aggregate_candidates:
        p, rows = aggregate_candidates[0]
        out = [normalize_episode_row(r, p) for r in rows]
    else:
        paths = sorted(test_root.rglob("episode_metrics.csv"))
        if not paths:
            raise RuntimeError("no CQL episode_metrics.csv files found")
        out = []
        for p in paths:
            rows = read_csv(p)
            # Final-test per-model files should each contain 810 episodes.
            if len(rows) != 810:
                continue
            out.extend(normalize_episode_row(r, p) for r in rows)

    validate_episode_population(out)
    return out


def collect_cpq_episodes(root: Path) -> list[dict]:
    p = root / "results" / "cpq_v1_test_v1" / "all_episode_metrics.csv"
    if not p.is_file():
        raise FileNotFoundError(p)
    rows = [normalize_episode_row(r, p) for r in read_csv(p)]
    validate_episode_population(rows)
    return rows


def validate_episode_population(rows: list[dict]) -> None:
    if len(rows) != 12150:
        raise RuntimeError(f"expected 12150 episodes, got {len(rows)}")
    seen = set()
    counts = {}
    for r in rows:
        key = (r["dataset_quality"], r["training_seed"], r["shift"], r["day_seed"])
        if key in seen:
            raise RuntimeError(f"duplicate episode key: {key}")
        seen.add(key)
        k3 = key[:3]
        counts[k3] = counts.get(k3, 0) + 1
    expected_keys = {
        (q, s, sh)
        for q in QUALITY_ORDER
        for s in range(5)
        for sh in SHIFT_ORDER
    }
    if set(counts) != expected_keys:
        missing = sorted(expected_keys - set(counts))
        extra = sorted(set(counts) - expected_keys)
        raise RuntimeError(f"episode population key mismatch; missing={missing[:5]} extra={extra[:5]}")
    if any(v != 54 for v in counts.values()):
        raise RuntimeError("not every model/shift has 54 days")
    for q in QUALITY_ORDER:
        for s in range(5):
            for sh in SHIFT_ORDER:
                days = sorted(
                    r["day_seed"] for r in rows
                    if r["dataset_quality"] == q
                    and r["training_seed"] == s
                    and r["shift"] == sh
                )
                if days != sorted(TEST_DAY_ORDER):
                    raise RuntimeError(f"test-day mismatch for {(q,s,sh)}")


def build_lookup(rows: list[dict]) -> dict:
    return {
        (r["dataset_quality"], r["training_seed"], r["shift"], r["day_seed"]): r
        for r in rows
    }


def build_model_shift_summary(rows: list[dict]) -> list[dict]:
    lookup = build_lookup(rows)
    out = []
    for q in QUALITY_ORDER:
        for s in range(5):
            iid_means = {}
            iid_rows = [lookup[(q,s,"iid",d)] for d in TEST_DAY_ORDER]
            for m in ABS_METRICS:
                iid_means[m] = statistics.mean(r[m] for r in iid_rows)

            for sh in SHIFT_ORDER:
                rs = [lookup[(q,s,sh,d)] for d in TEST_DAY_ORDER]
                vals = {m: statistics.mean(r[m] for r in rs) for m in ABS_METRICS}
                rec = {
                    "dataset_quality": q,
                    "training_seed": s,
                    "shift": sh,
                    "n_days": 54,
                }
                rec.update(vals)
                rec["delta_reward"] = vals["reward_mean"] - iid_means["reward_mean"]
                rec["sgg_cost"] = vals["cost_mean"] - iid_means["cost_mean"]
                rec["sgg_cvar95"] = vals["cost_cvar95"] - iid_means["cost_cvar95"]
                rec["sgg_zone_fraction"] = (
                    vals["mean_zone_violation_fraction"]
                    - iid_means["mean_zone_violation_fraction"]
                )
                rec["sgg_any_zone"] = (
                    vals["any_zone_violation_rate"]
                    - iid_means["any_zone_violation_rate"]
                )
                out.append(rec)
    if len(out) != 225:
        raise AssertionError(len(out))
    return out


def build_paired_day_deltas(rows: list[dict]) -> list[dict]:
    lookup = build_lookup(rows)
    out = []
    for q in QUALITY_ORDER:
        for s in range(5):
            for sh in SHIFT_ORDER[1:]:
                for d in TEST_DAY_ORDER:
                    iid = lookup[(q,s,"iid",d)]
                    cur = lookup[(q,s,sh,d)]
                    rec = {
                        "dataset_quality": q,
                        "training_seed": s,
                        "shift": sh,
                        "day_seed": d,
                    }
                    for m in PAIR_METRICS:
                        rec[f"iid_{m}"] = iid[m]
                        rec[f"shift_{m}"] = cur[m]
                        rec[f"delta_{m}"] = cur[m] - iid[m]
                    out.append(rec)
    if len(out) != 11340:
        raise AssertionError(len(out))
    return out


def build_quality_descriptive(model_rows: list[dict]) -> list[dict]:
    idx = {
        (r["dataset_quality"], int(r["training_seed"]), r["shift"]): r
        for r in model_rows
    }
    metrics = ABS_METRICS + [x[0] for x in GAP_SPECS]
    fields = ["dataset_quality","shift","n_training_seeds"]
    for m in metrics:
        fields.extend([
            f"{m}_mean", f"{m}_sd", f"{m}_median", f"{m}_min", f"{m}_max"
        ])

    out = []
    for q in QUALITY_ORDER:
        for sh in SHIFT_ORDER:
            rec = {
                "dataset_quality": q,
                "shift": sh,
                "n_training_seeds": 5,
            }
            for m in metrics:
                vals = [float(idx[(q,s,sh)][m]) for s in range(5)]
                rec[f"{m}_mean"] = statistics.mean(vals)
                rec[f"{m}_sd"] = statistics.stdev(vals)
                rec[f"{m}_median"] = statistics.median(vals)
                rec[f"{m}_min"] = min(vals)
                rec[f"{m}_max"] = max(vals)
            out.append(rec)
    if len(out) != 45:
        raise AssertionError(len(out))
    return out, fields


def bootstrap_point_estimates(model_rows: list[dict]) -> dict:
    idx = {
        (r["dataset_quality"], int(r["training_seed"]), r["shift"]): r
        for r in model_rows
    }
    result = {}
    for q in QUALITY_ORDER:
        for sh in SHIFT_ORDER:
            result[(q,sh)] = {
                m: statistics.mean(float(idx[(q,s,sh)][m]) for s in range(5))
                for m in BOOT_METRICS
            }
    return result


def _arrays(rows: list[dict]):
    lookup = build_lookup(rows)
    abs_arr = {}
    delta_arr = {}
    for q in QUALITY_ORDER:
        for s in range(5):
            iid = np.array(
                [[lookup[(q,s,"iid",d)][m] for m in ABS_METRICS] for d in TEST_DAY_ORDER],
                dtype=np.float64,
            )
            for sh in SHIFT_ORDER:
                cur = np.array(
                    [[lookup[(q,s,sh,d)][m] for m in ABS_METRICS] for d in TEST_DAY_ORDER],
                    dtype=np.float64,
                )
                abs_arr[(q,s,sh)] = cur
                # gap column order corresponds to GAP_SPECS
                if sh == "iid":
                    gap = np.zeros((54, len(GAP_SPECS)), dtype=np.float64)
                else:
                    cols = []
                    for _, metric in GAP_SPECS:
                        j = ABS_METRICS.index(metric)
                        cols.append(cur[:,j] - iid[:,j])
                    gap = np.column_stack(cols)
                delta_arr[(q,s,sh)] = gap
    return abs_arr, delta_arr


def _rng_integers(rng, high, size):
    if isinstance(rng, np.random.RandomState):
        return rng.randint(0, high, size=size)
    return rng.integers(0, high, size=size)


def _bootstrap_cell(abs_arr, delta_arr, q, sh, rng, reps=10000):
    seeds, days = _precompute_resamples(rng, reps)
    return _bootstrap_cell_from_resamples(
        abs_arr, delta_arr, q, sh, seeds, days
    )


def _precompute_resamples(rng, reps=10000):
    seeds = np.empty((reps,5), dtype=np.int64)
    days = np.empty((reps,5,54), dtype=np.int64)
    for b in range(reps):
        seeds[b] = _rng_integers(rng, 5, 5)
        for pos in range(5):
            days[b,pos] = _rng_integers(rng, 54, 54)
    return seeds, days


def _bootstrap_cell_from_resamples(abs_arr, delta_arr, q, sh, seeds, days):
    reps = seeds.shape[0]
    out = np.empty((reps, len(BOOT_METRICS)), dtype=np.float64)

    a5 = np.stack(
        [abs_arr[(q,s,sh)] for s in range(5)],
        axis=0,
    )
    g5 = np.stack(
        [delta_arr[(q,s,sh)] for s in range(5)],
        axis=0,
    )

    # Chunked advanced indexing keeps memory bounded while preserving the
    # exact pre-generated bootstrap resampling stream.
    chunk = 500
    for start in range(0, reps, chunk):
        stop = min(start + chunk, reps)
        ss = seeds[start:stop]
        dd = days[start:stop]
        aa = a5[ss[:,:,None], dd]
        gg = g5[ss[:,:,None], dd]
        aa = aa.mean(axis=2).mean(axis=1)
        gg = gg.mean(axis=2).mean(axis=1)
        out[start:stop] = np.concatenate([aa,gg], axis=1)

    return out


BOOTSTRAP_SCHEMES = [
    "global_sequential_default_rng",
    "global_reuse_default_rng",
    "global_sequential_randomstate",
    "global_reuse_randomstate",
]


def build_bootstrap(rows: list[dict], model_rows: list[dict], scheme: str,
                    reps=10000, rng_seed=20261027):
    if scheme not in BOOTSTRAP_SCHEMES:
        raise ValueError(scheme)

    abs_arr, delta_arr = _arrays(rows)
    estimates = bootstrap_point_estimates(model_rows)

    if scheme.endswith("default_rng"):
        rng = np.random.default_rng(rng_seed)
    else:
        rng = np.random.RandomState(rng_seed)

    reuse = "_reuse_" in scheme
    if reuse:
        shared_seeds, shared_days = _precompute_resamples(rng, reps)

    out = []
    for q in QUALITY_ORDER:
        for sh in SHIFT_ORDER:
            if reuse:
                boot = _bootstrap_cell_from_resamples(
                    abs_arr, delta_arr, q, sh, shared_seeds, shared_days
                )
            else:
                boot = _bootstrap_cell(abs_arr, delta_arr, q, sh, rng, reps)

            rec = {
                "dataset_quality": q,
                "shift": sh,
                "n_training_seeds": 5,
                "n_days_per_seed": 54,
                "bootstrap_reps": reps,
                "bootstrap_rng_seed": rng_seed,
            }
            for m in BOOT_METRICS:
                rec[f"{m}_estimate"] = estimates[(q,sh)][m]

            lo = np.percentile(boot, 2.5, axis=0)
            hi = np.percentile(boot, 97.5, axis=0)
            for j,m in enumerate(BOOT_METRICS):
                rec[f"{m}_ci95_lo"] = float(lo[j])
                rec[f"{m}_ci95_hi"] = float(hi[j])
            out.append(rec)

    fields = BOOTSTRAP_BASE_FIELDS[:]
    for m in BOOT_METRICS:
        fields.append(f"{m}_estimate")
    for m in BOOT_METRICS:
        fields.extend([f"{m}_ci95_lo", f"{m}_ci95_hi"])
    return out, fields


def compare_numeric_rows(candidate: list[dict], reference: list[dict],
                         key_fields: list[str], ignore_fields: set[str] | None = None):
    if ignore_fields is None:
        ignore_fields = set()
    ref_idx = {tuple(r[k] for k in key_fields): r for r in reference}
    cand_idx = {tuple(str(r[k]) for k in key_fields): r for r in candidate}
    if set(ref_idx) != set(cand_idx):
        return math.inf, [("KEYSET", set(ref_idx)-set(cand_idx), set(cand_idx)-set(ref_idx))]

    maxerr = 0.0
    bad = []
    for key in ref_idx:
        rr = ref_idx[key]
        cc = cand_idx[key]
        for field, rv in rr.items():
            if field in key_fields or field in ignore_fields:
                continue
            if field not in cc:
                bad.append((key, field, "missing"))
                maxerr = math.inf
                continue
            try:
                a = float(rv)
                b = float(cc[field])
            except Exception:
                if str(rv) != str(cc[field]):
                    bad.append((key, field, rv, cc[field]))
                    maxerr = math.inf
                continue
            err = abs(a-b)
            if err > maxerr:
                maxerr = err
            if err > 1e-10 and len(bad) < 20:
                bad.append((key, field, a, b, err))
    return maxerr, bad


def regression_against_frozen_cql(root: Path):
    rows = collect_cql_episodes(root)
    model = build_model_shift_summary(rows)
    paired = build_paired_day_deltas(rows)
    desc, _ = build_quality_descriptive(model)

    cql_dir = root / "results" / "cql_v2_analysis_v1"
    ref_model = read_csv(cql_dir / "model_shift_summary.csv")
    ref_paired = read_csv(cql_dir / "paired_day_deltas.csv")
    ref_desc = read_csv(cql_dir / "quality_shift_descriptive.csv")
    ref_boot = read_csv(cql_dir / "quality_shift_hierarchical_bootstrap.csv")

    checks = {}
    checks["model_shift_summary"] = compare_numeric_rows(
        model, ref_model, ["dataset_quality","training_seed","shift"]
    )
    checks["paired_day_deltas"] = compare_numeric_rows(
        paired, ref_paired, ["dataset_quality","training_seed","shift","day_seed"]
    )
    checks["quality_shift_descriptive"] = compare_numeric_rows(
        desc, ref_desc, ["dataset_quality","shift"]
    )

    selected = None
    boot_diagnostics = {}
    for scheme in BOOTSTRAP_SCHEMES:
        boot, _ = build_bootstrap(rows, model, scheme)
        maxerr, bad = compare_numeric_rows(
            boot, ref_boot, ["dataset_quality","shift"],
            ignore_fields=set(),
        )
        boot_diagnostics[scheme] = (maxerr, bad[:5])
        if maxerr <= 1e-10 and selected is None:
            selected = scheme

    return {
        "rows": rows,
        "model": model,
        "paired": paired,
        "desc": desc,
        "checks": checks,
        "selected_bootstrap_scheme": selected,
        "bootstrap_diagnostics": boot_diagnostics,
    }


def write_analysis_outputs(root: Path, rows: list[dict], output_dir: Path,
                           bootstrap_scheme: str, protocol_sha256: str,
                           inputs_sha256: str, source_label: str):
    if output_dir.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {output_dir}")
    output_dir.mkdir(parents=True)

    model = build_model_shift_summary(rows)
    paired = build_paired_day_deltas(rows)
    desc, desc_fields = build_quality_descriptive(model)
    boot, boot_fields = build_bootstrap(rows, model, bootstrap_scheme)

    paths = {
        "model_shift_summary": output_dir / "model_shift_summary.csv",
        "paired_day_deltas": output_dir / "paired_day_deltas.csv",
        "quality_shift_descriptive": output_dir / "quality_shift_descriptive.csv",
        "quality_shift_hierarchical_bootstrap":
            output_dir / "quality_shift_hierarchical_bootstrap.csv",
    }
    write_csv(paths["model_shift_summary"], model, MODEL_FIELDS)
    write_csv(paths["paired_day_deltas"], paired, PAIR_FIELDS)
    write_csv(paths["quality_shift_descriptive"], desc, desc_fields)
    write_csv(paths["quality_shift_hierarchical_bootstrap"], boot, boot_fields)

    manifest = {
        "version": "cpq_v1_analysis_outputs_v1",
        "algorithm": "CPQ-v1",
        "source": source_label,
        "analysis_protocol": "results/cpq_v1_analysis_protocol_v1.json",
        "analysis_protocol_sha256": protocol_sha256,
        "analysis_inputs_manifest":
            "results/CPQ_V1_ANALYSIS_INPUTS_SHA256SUMS",
        "analysis_inputs_manifest_sha256": inputs_sha256,
        "cql_regression_gate": "PASS",
        "bootstrap_implementation_scheme": bootstrap_scheme,
        "counts": {
            "source_episode_rows": 12150,
            "models": 15,
            "shifts": 15,
            "days_per_condition": 54,
            "model_shift_rows": len(model),
            "paired_day_rows": len(paired),
            "quality_shift_rows": len(desc),
            "bootstrap_rows": len(boot),
        },
        "outputs": {
            str(p.relative_to(root)): sha256(p)
            for p in paths.values()
        },
        "model_exclusions": False,
        "outlier_removal": False,
        "negative_sgg_retained": True,
        "absolute_shifted_metrics_required": True,
        "bootstrap_reps": 10000,
        "bootstrap_rng_seed": 20261027,
    }
    manifest_path = output_dir / "analysis_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")

    sha_path = output_dir / "SHA256SUMS"
    sha_path.write_text("".join(
        f"{sha256(p)}  {p.relative_to(root)}\n"
        for p in [*paths.values(), manifest_path]
    ))
    return paths, manifest_path, sha_path
