# Stage 14 — V3-AE diagnostic addendum (not a retrain)

This package updates the Stage 13 handoff with newly uploaded V3-AE residual-blend and BC-scaling evidence, and provides a **read-only** source packet collector. **No training or simulator experiment is performed by this package.**

Install into repository root with `unzip -n <zip> -d "$PWD"`.

Run:

```bash
cd ~/rl/shiftsafe-energy || exit 1
source .venv/bin/activate
mkdir -p audits/rl_v3ae/evidence
python -B audits/rl_v3ae/scripts/collect_v3ae_normalization_sources.py \
  --repo "$PWD" \
  --out "$PWD/audits/rl_v3ae/evidence/SHIFTSAFE_V3AE_NORMALIZATION_SOURCE_PACKET_v1.zip"
unzip -t audits/rl_v3ae/evidence/SHIFTSAFE_V3AE_NORMALIZATION_SOURCE_PACKET_v1.zip | tail -2
```

Do not overwrite: if the packet exists, choose `_v2.zip`. This packet contains partial training source and **no raw dataset or checkpoint**. Review before external sharing.

Only after reviewing full source should a new normalized-input CCAC experiment be prepared. Current preprint and frozen controller files remain untouched.
