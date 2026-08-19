# Toxicity Classifier Misclassification-Explainer Agent

Pipeline: run an **existing pretrained** Tox21 toxicity classifier
(DGL-LifeSci's `GCN_canonical_Tox21`, no training from scratch), find where
it's wrong on the held-out test set, ground each miss in RDKit evidence
(descriptors, structural alerts, nearest training neighbors), and ask Claude
to propose an evidence-cited hypothesis for each failure -- then aggregate
into a report suggesting concrete model improvements.

Task analyzed: Tox21 **SR-p53** (single-task slice of the 12-task pretrained
model), scaffold-split to match how the pretrained checkpoint was trained.

## Why a pretrained model instead of training our own

The original plan called for training a small RandomForest baseline.
Instead, this uses **PaccMann/DGL-LifeSci's published pretrained GCN**
(`load_pretrained("GCN_canonical_Tox21")` from `dgllife`), which:
- is a real, previously-trained model with published provenance, not something
  we fit ourselves
- was trained on the canonical MoleculeNet scaffold split of Tox21, which we
  reproduce in `data_prep.py` (`ScaffoldSplitter`, 80/10/10) so our "test set"
  closely matches what the checkpoint's authors held out
- still makes real, interesting mistakes -- see `outputs/report.md`

(GT4SD's PaccMann `toxsmi` model, closer to the hackathon plan's original
suggestion, was considered first but has no Windows build path and pulls in
an unmaintained, GPU/Linux-oriented dependency tree -- not tractable in a
few hours. DGL-LifeSci's pretrained Tox21 GCN is a lighter, actively
maintained, pip-installable equivalent: an existing model trained on this
exact dataset.)

## Project structure

```
├── environment.yml           # conda env skeleton (python 3.10)
├── requirements.txt          # pip deps, install order matters -- see below
├── data/
│   ├── raw/                  # dgl's cached graph binary
│   └── processed/            # train/valid/test scaffold-split CSVs, tasks.json
├── models/                   # dgllife's pretrained-checkpoint cache (auto-
│                              #  downloaded; dgllife saves it to the CWD you
│                              #  run scripts from, so it may also land in
│                              #  the repo root -- both are gitignored)
├── src/
│   ├── data_prep.py          # load Tox21, reproduce scaffold split
│   ├── predict_pretrained.py # run the pretrained GCN, save predictions.csv
│   ├── extract_misclassified.py  # FP/FN split + subsampling
│   ├── extract_evidence.py   # RDKit descriptors/alerts/nearest-neighbors
│   ├── hypothesis_schema.py  # shared category list, JSON schema, prompt text
│   ├── run_agent.py          # reasoning step -- api / manual / ingest modes
│   └── aggregate_report.py   # -> outputs/report.md
└── outputs/
    ├── predictions.csv
    ├── misclassified.csv
    ├── evidence/*.json
    ├── hypotheses/*.json
    └── report.md
```

## Setup

```powershell
conda env create -f environment.yml
conda activate tox21-agent

# Order matters: CPU torch pinned to 2.3.0 first (dgl's Windows graphbolt
# extension only ships a prebuilt binary for a few specific torch versions).
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.0
pip install dgl==2.2.1 dgllife rdkit pandas scikit-learn anthropic
pip install "numpy<2" "torchdata==0.7.1" pyyaml   # dgl compatibility fixes
```

## Run end to end

```powershell
python src/data_prep.py           # downloads Tox21, builds scaffold split
python src/predict_pretrained.py  # runs pretrained GCN, saves predictions.csv
python src/extract_misclassified.py
python src/extract_evidence.py
# --- reasoning step: pick ONE of the three options below ---
python src/aggregate_report.py    # -> outputs/report.md
```

### Reasoning step: three interchangeable options

The category list, JSON schema, and per-molecule prompt text all live in
`src/hypothesis_schema.py`, so whichever option you use produces the same
`outputs/hypotheses/{index}.json` shape and `aggregate_report.py` doesn't
care which one you picked.

**A. Direct API call** -- needs `ANTHROPIC_API_KEY` with API billing set up.
A claude.ai Pro/Max/Team seat does **not** cover this -- it's a separate
product/billing from the API.

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
python src/run_agent.py --mode api
```

Defaults to `claude-opus-5`. Override with `$env:CLAUDE_MODEL =
"claude-haiku-4-5"` for a cheaper/faster sweep if you want to trade
reasoning quality for cost.

**B. Manual hand-off** -- no API key needed. Generates one file with every
molecule's prompt for you to paste into a claude.ai chat (covered by a
normal subscription) or hand to any other agent/model, then feeds the
reply back in.

```powershell
python src/run_agent.py --mode manual
# paste outputs/manual_prompt.md into Claude, save its JSON reply as
# outputs/manual_response.json, then:
python src/run_agent.py --mode ingest --input outputs/manual_response.json
```

**C. A coding agent reasons directly** -- if a coding agent (e.g. Claude
Code) is already driving this pipeline, it can skip the script entirely:
read each file in `outputs/evidence/*.json`, apply the exact category list
and schema from `src/hypothesis_schema.py`, and write
`outputs/hypotheses/{index}.json` itself, grounding every hypothesis only
in that molecule's own evidence (no outside chemical knowledge about what
a specific molecule is). This is how the hypotheses in this repo's
`outputs/` were actually produced.

## Notable finding from the first run

At the default 0.5 decision threshold, this task is heavily imbalanced
(72/630 positive in the test split) and the pretrained model produced
**zero false positives and 69 false negatives** -- it essentially never
predicts the toxic class. That's a real, honest result about the model's
calibration, not a pipeline bug, and it's called out in `report.md` as a
higher-leverage fix candidate (threshold recalibration / class weighting)
than any single structural pattern the evidence surfaces.

## Stretch ideas (not implemented)

- Test the most common suggested fix empirically (e.g. oversample the
  training set for an underrepresented substructure, retrain, compare AUC).
- Compare FP vs. FN category distributions (not very informative here,
  since FP = 0 in this run).
- Run the same pipeline on a second Tox21 task (e.g. `NR-AR`) and compare.
