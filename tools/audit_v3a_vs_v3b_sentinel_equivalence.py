#!/usr/bin/env python3
"""Read-only comparison of the failed V3-A run and V3-B target-actor sentinel."""
from pathlib import Path
import ast, hashlib, json, re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/ccac_v3b_target_actor_sentinel_v1"
OUT.mkdir(parents=True, exist_ok=True)

FILES = {
    "v3a_runner": ROOT / "tools/run_ccac_hvac_v3a_frozen.py",
    "sentinel_runner": ROOT / "tools/run_ccac_v3b_target_actor_sentinel.py",
    "v3a_protocol": ROOT / "results/ccac_hvac_v3a_protocol.json",
    "v3a_log": ROOT / "results/ccac_hvac_v3a/high_seed0/training_log.jsonl",
    "sentinel_report": ROOT / "results/ccac_v3b_target_actor_sentinel_v1/sentinel_report.json",
    "sentinel_log": ROOT / "results/ccac_v3b_target_actor_sentinel_v1/sentinel_log.jsonl",
    "v3a_checkpoint": ROOT / "results/ccac_hvac_v3a/high_seed0/final_model.pt",
}
def json_default(value):
    """Convert non-JSON Python values discovered in source constants."""
    if isinstance(value, set):
        return sorted(value, key=lambda item: repr(item))
    if isinstance(value, (tuple,)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


PATTERNS = (
    "load_ccac_dataset", "DATA =", "dataset_path", ".npz", ".parquet",
    "batch_size", "reward_scale", "cost_scale", "gamma_c", "gamma",
    "tau", "warmup_updates", "joint_updates", "joint_ccac_updates",
    "setup_optimizers", "actor_lr", "critic_lr", "vae_lr",
    "sample_batch", "np.random.choice", "critic_loss_vanilla",
    "cost_critic_loss_cvae", "actor_loss", "sync_weight", "actor_old",
    "device=",
)

def digest(p):
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def read_json(p):
    if not p.is_file():
        return None, "MISSING"
    try:
        return json.loads(p.read_text()), None
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"

def read_jsonl(p):
    rows, errors = [], []
    if not p.is_file():
        return rows, "MISSING"
    for n, line in enumerate(p.read_text(errors="replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except Exception as e:
            errors.append(f"line {n}: {e}")
    return rows, "; ".join(errors[:5]) if errors else None

def flatten(obj, prefix=""):
    out = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.extend(flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            out.extend(flatten(v, f"{prefix}[{i}]"))
    else:
        out.append(f"{prefix} = {obj!r}")
    return out

def source_audit(p):
    if not p.is_file():
        return {"error": "MISSING", "path": str(p)}
    text = p.read_text(errors="replace")
    lines = text.splitlines()
    hits = []
    for i, line in enumerate(lines):
        if any(x.lower() in line.lower() for x in PATTERNS):
            lo, hi = max(0, i-2), min(len(lines), i+4)
            hits.append("\n".join(f"{j+1}: {lines[j]}" for j in range(lo, hi)))
    files = sorted(set(re.findall(
        r"""['"]([^'"]+\.(?:npz|npy|parquet|csv|json))['"]""",
        text, re.I
    )))
    constants = {}
    try:
        tree = ast.parse(text)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                value = node.value
                if value is None:
                    continue
                for target in targets:
                    if isinstance(target, ast.Name) and target.id.isupper():
                        try:
                            constants[target.id] = ast.literal_eval(value)
                        except Exception:
                            constants[target.id] = ast.unparse(value)
    except Exception as e:
        constants["AST_ERROR"] = str(e)
    return {
        "path": str(p.relative_to(ROOT)), "sha256": digest(p),
        "lines": len(lines), "literal_data_paths": files,
        "uppercase_constants": constants, "source_contexts": hits,
    }

def log_summary(p):
    rows, err = read_jsonl(p)
    keys = sorted({k for r in rows for k in r})
    step_keys = ("step", "global_step", "joint_step", "update", "updates")
    stepped = []
    for r in rows:
        s = next((r[k] for k in step_keys if isinstance(r.get(k), (int, float))), None)
        if s is not None:
            stepped.append((int(s), r))
    wanted = (1, 500, 1000, 2500, 5000, 9000, 13000, 15000, 18000, 20000, 25000)
    near = []
    for w in wanted:
        if stepped:
            s, r = min(stepped, key=lambda x: abs(x[0]-w))
            if abs(s-w) <= max(500, int(w*.03)):
                near.append({"requested": w, "actual": s, "record": r})
    return {
        "path": str(p.relative_to(ROOT)), "record_count": len(rows),
        "parse_error": err, "keys": keys,
        "first": rows[0] if rows else None,
        "last": rows[-1] if rows else None,
        "near_checkpoints": near,
    }

inventory = {}
for name, p in FILES.items():
    inventory[name] = {
        "path": str(p.relative_to(ROOT)), "exists": p.is_file(),
        "bytes": p.stat().st_size if p.is_file() else None,
        "sha256": digest(p),
    }

protocol, protocol_error = read_json(FILES["v3a_protocol"])
sentinel, sentinel_error = read_json(FILES["sentinel_report"])
v3a_source = source_audit(FILES["v3a_runner"])
sentinel_source = source_audit(FILES["sentinel_runner"])
v3a_log = log_summary(FILES["v3a_log"])
sentinel_log = log_summary(FILES["sentinel_log"])

data_candidates = set(v3a_source.get("literal_data_paths", []))
data_candidates.update(sentinel_source.get("literal_data_paths", []))
for row in flatten(protocol) if protocol is not None else []:
    m = re.search(r"([A-Za-z0-9_./-]+\.(?:npz|npy|parquet|csv))", row)
    if m:
        data_candidates.add(m.group(1))
data_checks = []
for item in sorted(data_candidates):
    p = Path(item)
    if not p.is_absolute():
        p = ROOT / p
    data_checks.append({
        "candidate": item, "resolved": str(p),
        "exists": p.is_file(), "bytes": p.stat().st_size if p.is_file() else None,
        "sha256": digest(p),
    })

sentinel_summary = None
if sentinel is not None:
    sentinel_summary = {
        "paired_verdict": sentinel.get("paired_verdict"),
        "elapsed_seconds": sentinel.get("elapsed_seconds"),
        "branches": {},
    }
    for name, b in sentinel.get("branches", {}).items():
        sentinel_summary["branches"][name] = {
            "completed_joint_steps": b.get("completed_joint_steps"),
            "stop": b.get("stop"), "last": b.get("last"),
            "trajectory_records": len(b.get("trajectory", [])),
        }

report = {
    "purpose": "read-only V3-A vs V3-B sentinel equivalence audit",
    "safety": {
        "training_performed": False, "checkpoint_loaded": False,
        "existing_logs_modified": False, "protocol_modified": False,
    },
    "inventory": inventory,
    "v3a_protocol_error": protocol_error,
    "v3a_protocol_flat": flatten(protocol) if protocol is not None else [],
    "sentinel_report_error": sentinel_error,
    "sentinel_summary": sentinel_summary,
    "v3a_runner": v3a_source,
    "sentinel_runner": sentinel_source,
    "v3a_log": v3a_log,
    "sentinel_log": sentinel_log,
    "data_file_checks": data_checks,
}
json_path = OUT / "equivalence_audit_v1.json"
txt_path = OUT / "equivalence_audit_v1.txt"
json_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=json_default) + "\n")

sections = []
def section(title, body):
    sections.append("\n" + "="*88 + "\n" + title + "\n" + "="*88 + "\n" + body)

section("READ-ONLY V3-A VS V3-B EQUIVALENCE AUDIT",
        f"repo={ROOT}\ntraining performed=NO\ncheckpoint loaded=NO")
section("FILE INVENTORY", json.dumps(inventory, indent=2))
section("V3-A PROTOCOL", "\n".join(report["v3a_protocol_flat"]) if protocol is not None else str(protocol_error))
section("SENTINEL SUMMARY", json.dumps(sentinel_summary, indent=2))
section("V3-A TRAINING LOG", json.dumps(v3a_log, indent=2))
section("SENTINEL LOG", json.dumps(sentinel_log, indent=2))
section("DATA FILE HASH CHECKS", json.dumps(data_checks, indent=2))
for title, src in (("V3-A RUNNER SOURCE", v3a_source), ("SENTINEL RUNNER SOURCE", sentinel_source)):
    body = [
        f"path={src.get('path')}", f"sha256={src.get('sha256')}",
        f"literal_data_paths={src.get('literal_data_paths')}",
        f"uppercase_constants={json.dumps(src.get('uppercase_constants', {}), sort_keys=True, default=json_default)}",
    ]
    body.extend(src.get("source_contexts", []))
    section(title, "\n".join(body))
txt_path.write_text("\n".join(sections) + "\n")

print("READ-ONLY EQUIVALENCE AUDIT COMPLETE")
print("V3-A protocol:", "FOUND" if protocol is not None else protocol_error)
print("V3-A log records:", v3a_log["record_count"])
print("Sentinel log records:", sentinel_log["record_count"])
print("Sentinel verdict:", sentinel_summary["paired_verdict"] if sentinel_summary else "UNAVAILABLE")
print("V3-A runner SHA256:", v3a_source.get("sha256"))
print("Sentinel runner SHA256:", sentinel_source.get("sha256"))
print("TXT:", txt_path)
print("TXT SHA256:", digest(txt_path))
print("JSON:", json_path)
print("JSON SHA256:", digest(json_path))
print("No training, checkpoint loading, or existing-file modification performed.")
