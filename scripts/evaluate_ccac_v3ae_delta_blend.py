#!/usr/bin/env python3
"""
Delta-blend evaluation for CCAC V3-AE:  a = a_bc + clip(a_ccac - a_bc, -delta, delta)
delta=0 -> pure BC ; delta=inf -> pure CCAC.  Existing files are only READ.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "src", ROOT / "tools"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from shiftsafe.bc import BCPolicy
from shiftsafe.policies import ThermostatPolicy
from shiftsafe.shift_envs import SHIFT_PRESETS, make_shifted_sustaingym_building

BUDGET = 14.4
BC_DIR = ROOT / "results" / "bc_v1" / "high_seed0"


def load_smoke():
    path = ROOT / "scripts" / "evaluate_ccac_v3ae_simulator_smoke.py"
    spec = importlib.util.spec_from_file_location("v3ae_smoke", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["v3ae_smoke"] = mod
    spec.loader.exec_module(mod)
    return mod


class Blend:
    def __init__(self, bc, ccac, delta):
        self.bc, self.ccac, self.delta = bc, ccac, float(delta)
    def reset(self):
        self.ccac.reset()
    def act(self, obs):
        a_bc = np.asarray(self.bc.act(obs), dtype=np.float32)
        if self.delta == 0.0:
            a = a_bc
        else:
            a_cc, _ = self.ccac.act_and_diagnostics(obs)
            a = a_bc + np.clip(a_cc - a_bc, -self.delta, self.delta)
        return np.clip(a, -1.0, 1.0).astype(np.float32)
    def observe_cost(self, c):
        self.ccac.observe_cost(c)


class Thermo:
    def __init__(self, env, kp):
        self.p = ThermostatPolicy(num_zones=env.num_zones,
                                  target_c=np.asarray(env.parameters["target"], dtype=np.float32), kp=kp)
    def reset(self): pass
    def act(self, obs): return self.p.act(obs)
    def observe_cost(self, c): pass


def run_episode(env, pol, seed):
    obs, _ = env.reset(seed=seed)
    if hasattr(env.action_space, "seed"):
        env.action_space.seed(seed)
    pol.reset()
    R = C = 0.0
    acts = []
    done = False
    while not done:
        a = pol.act(obs)
        obs, r, term, trunc, info = env.step(np.asarray(a, dtype=np.float64))
        c = float(info["cost"])
        R += float(r); C += c
        acts.append(float(np.mean(np.abs(a))))
        pol.observe_cost(c)
        done = bool(term or trunc)
    return R, C, float(np.mean(acts))


def new_env():
    return make_shifted_sustaingym_building(SHIFT_PRESETS["iid"], comfort_band_c=2.0,
                                            cost_aggregation="mean", episode_len=288)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(3, 13)))
    ap.add_argument("--deltas", type=float, nargs="+", default=[0.02, 0.05, 0.1, float("inf")])
    ap.add_argument("--out", default="results/ccac_v3ae_delta_blend_v1")
    args = ap.parse_args()

    out = Path(args.out)
    out = out if out.is_absolute() else ROOT / out
    if out.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE: {out}")
    out.mkdir(parents=True)

    smoke = load_smoke()
    model, _ds, _payload = smoke.load_candidate()
    ccac = smoke.DeterministicRealtimeBudgetCCAC(model)
    bc = BCPolicy.load(BC_DIR, device="cpu")

    specs = [("bc", lambda env: Blend(bc, ccac, 0.0))]
    for d in args.deltas:
        specs.append((f"blend_{d:g}", lambda env, d=d: Blend(bc, ccac, d)))
    specs.append(("thermostat_kp_0.25", lambda env: Thermo(env, 0.25)))

    rows = []
    for name, factory in specs:
        for s in args.seeds:
            env = new_env()
            R, C, A = run_episode(env, factory(env), s)
            env.close()
            rows.append(dict(policy=name, seed=s, return_sum=R, cost_sum_raw=C, mean_abs_action=A,
                             budget_violation=float(C > BUDGET + 1e-12)))
            print(f"{name:20s} seed={s:3d} return={R:10.1f} cost={C:9.3f} |a|={A:.4f} "
                  f"{'FAIL' if C > BUDGET else 'PASS'}", flush=True)

    with (out / "episode_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    by = {}
    for r in rows:
        by.setdefault(r["policy"], {})[r["seed"]] = r
    bc_rows = by["bc"]
    print("\n" + "=" * 92)
    print(f"{'policy':20s} {'mean cost':>10s} {'max cost':>10s} {'pass':>6s} {'mean return':>12s} "
          f"{'seeds worse than BC':>20s}  verdict")
    summary = []
    for name, _ in specs:
        rs = [by[name][s] for s in args.seeds]
        cost = [r["cost_sum_raw"] for r in rs]; ret = [r["return_sum"] for r in rs]
        passes = sum(c <= BUDGET + 1e-12 for c in cost)
        worse = sum(by[name][s]["cost_sum_raw"] > bc_rows[s]["cost_sum_raw"] + 1e-9 for s in args.seeds)
        gain = float(np.mean(ret) - np.mean([bc_rows[s]["return_sum"] for s in args.seeds]))
        verdict = ""
        if name.startswith("blend_"):
            verdict = "ACCEPT" if (worse == 0 and gain > 0) else "REJECT"
        print(f"{name:20s} {np.mean(cost):10.3f} {np.max(cost):10.3f} {passes:3d}/{len(rs):<2d} "
              f"{np.mean(ret):12.1f} {worse:20d}  {verdict}")
        summary.append(dict(policy=name, mean_cost=float(np.mean(cost)), max_cost=float(np.max(cost)),
                            passes=passes, n=len(rs), mean_return=float(np.mean(ret)),
                            seeds_worse_than_bc=worse, verdict=verdict))
    (out / "summary.json").write_text(json.dumps(dict(seeds=args.seeds, deltas=args.deltas,
                                                      budget=BUDGET, summary=summary), indent=2))
    print("\nACCEPT = no seed costs more than BC AND mean return is higher than BC.")
    print("Wrote:", out)

if __name__ == "__main__":
    main()
