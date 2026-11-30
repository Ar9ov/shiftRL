# Stage 13 — preprint proofing, not submission

An additive packet for `~/rl/shiftsafe-energy`. All files are under `research/`, `audits/`, `tests/`; **no `src/`, `tools/`, or `results/` edits**.

Install (from root of your existing project):

```bash
unzip -n "$HOME/Downloads/ShiftSafe_Stage13_Preprint_Proof_Packet_2026-11-04.zip" -d "$PWD"
sha256sum -c research/publication/SHIFTSAFE_STAGE13_PACKET_SHA256SUMS.txt
python -m unittest discover -s tests -p 'test_stage13_preprint_gate.py' -v
mkdir -p research/publication/evidence
python -B audits/v1g/scripts/stage13_preprint_gate.py --repo "$PWD" > research/publication/evidence/SHIFTSAFE_STAGE13_LOCAL_PREFLIGHT.json
cat research/publication/evidence/SHIFTSAFE_STAGE13_LOCAL_PREFLIGHT.json
```

Rebuild source preview (requires Pandoc, XeLaTeX, relevant TeX packages and fonts; do not run as root):

```bash
cd research/manuscript/preprint_v1
xelatex -interaction=nonstopmode -halt-on-error SHIFTSAFE_PREPRINT_STAGE13.tex
```

The PDF included in this packet is a **review draft**. In particular the authorship, funding, competing-interest, code-rights, and AI disclosure fields remain unresolved. Run the Stage 12 scientific recheck on your workstation before any public release. Stage 13 does not run project modules or access final/test artifacts.
