#!/usr/bin/env python3
"""BC input-scaling ablation: same BC, with vs without observation normalization.
Existing files are only READ. Output: results/bc_input_scale_ablation_v1/"""
from __future__ import annotations
import csv, importlib.util, json, sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import shiftsafe.bc as bcm
from shiftsafe.bc import BCConfig, BCPolicy, train_bc, save_bc_checkpoint, sha256_file

SRC_DIR = ROOT / "results" / "bc_v1" / "high_seed0"
DATA = ROOT / "data" / "offline_v1" / "high.npz"
OUT = ROOT / "results" / "bc_input_scale_ablation_v1"
SEEDS = list(range(3, 13))
BUDGET = 14.4


def load_blend():
    path = ROOT / "scripts" / "evaluate_ccac_v3ae_delta_blend.py"
    spec = importlib.util.spec_from_file_location("v3ae_delta_blend", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v3ae_delta_blend"] = mod
    spec.loader.exec_module(mod)
    return mod


class Wrap:
    def __init__(self, p): self.p = p
    def reset(self): pass
    def act(self, obs): return np.asarray(self.p.act(obs), dtype=np.float32)
    def observe_cost(self, c): pass


def train_variant(variant, out_dir, meta, obs, act):
    cfg = BCConfig(hidden_sizes=tuple(meta["hidden_sizes"]), learning_rate=float(meta["learning_rate"]),
                   batch_size=int(meta["batch_size"]), epochs=int(meta["epochs"]),
                   weight_decay=float(meta["weight_decay"]))
    seed = int(meta["seed"])
    orig = bcm.fit_observation_normalizer
    try:
        if variant == "raw":
            bcm.fit_observation_normalizer = lambda x, **k: (
                np.zeros(x.shape[1], np.float32), np.ones(x.shape[1], np.float32))
        model, m, s, hist = train_bc(obs, act, seed=seed, config=cfg, device="cpu")
    finally:
        bcm.fit_observation_normalizer = orig
    save_bc_checkpoint(out_dir, model=model, obs_mean=m, obs_std=s, history=hist, dataset_path=DATA,
                       dataset_name=meta["dataset_name"], seed=seed, config=cfg,
                       obs_dim=obs.shape[1], action_dim=act.shape[1])
    return model, hist


def main():
    if OUT.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {OUT}")
    meta = json.loads((SRC_DIR / "metadata.json").read_text())
    if sha256_file(DATA) != meta["dataset_sha256"]:
        raise SystemExit("dataset SHA256 differs from the one bc_v1 was trained on")
    OUT.mkdir(parents=True)
    d = np.load(DATA, allow_pickle=False)
    obs = np.asarray(d["observations"], dtype=np.float32)
    act = np.asarray(d["actions"], dtype=np.float32)

    results, models = {}, {}
    for v in ("norm", "raw"):
        print(f"training BC variant: {v}", flush=True)
        model, hist = train_variant(v, OUT / v, meta, obs, act)
        models[v] = model
        results[v] = dict(train_mse=hist[-1]["train_mse"], train_mae=hist[-1]["train_mae"])
        print(f"  final train_mse={hist[-1]['train_mse']:.5f}  mae={hist[-1]['train_mae']:.5f}", flush=True)

    ref = torch.load(SRC_DIR / "model.pt", map_location="cpu")
    diff = max(float((ref[k] - models["norm"].state_dict()[k]).abs().max()) for k in ref)
    print(f"\nreproduction check: max |w_orig - w_retrained_norm| = {diff:.3e}  (≈0 means bc_v1 reproduced)\n")

    blend = load_blend()
    rows = []
    for v in ("norm", "raw"):
        pol = Wrap(BCPolicy.load(OUT / v, device="cpu"))
        for s in SEEDS:
            env = blend.new_env()
            R, C, A = blend.run_episode(env, pol, s)
            env.close()
            rows.append(dict(variant=v, seed=s, return_sum=R, cost_sum_raw=C, mean_abs_action=A))
            print(f"{v:5s} seed={s:3d} return={R:10.1f} cost={C:9.3f} {'PASS' if C <= BUDGET else 'FAIL'}", flush=True)

    with (OUT / "episode_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    summ = {}
    for v in ("norm", "raw"):
        rs = [r for r in rows if r["variant"] == v]
        summ[v] = dict(mean_cost=float(np.mean([r["cost_sum_raw"] for r in rs])),
                       passes=int(sum(r["cost_sum_raw"] <= BUDGET for r in rs)),
                       mean_return=float(np.mean([r["return_sum"] for r in rs])), **results[v])
    print("\n" + "=" * 70)
    for v in ("norm", "raw"):
        s = summ[v]
        print(f"{v:5s} mean cost={s['mean_cost']:8.2f} passes={s['passes']}/10 "
              f"mean return={s['mean_return']:9.1f} train_mse={s['train_mse']:.5f}")
    supported = (summ["raw"]["passes"] <= summ["norm"]["passes"] - 2
                 and summ["raw"]["mean_cost"] > summ["norm"]["mean_cost"])
    print("\nRULE: raw-input hypothesis SUPPORTED if raw passes <= norm passes - 2 AND raw mean cost > norm mean cost")
    print("VERDICT:", "SUPPORTED" if supported else "NOT SUPPORTED")
    (OUT / "summary.json").write_text(json.dumps(dict(seeds=SEEDS, reproduction_max_abs_diff=diff,
                                                      summary=summ, supported=supported), indent=2))


if __name__ == "__main__":
    main()
