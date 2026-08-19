# Project Plan: Toxicity Classifier + LLM Misclassification-Explainer Agent

## Goal

Build a small end-to-end pipeline that:
1. Trains (or loads) a baseline molecular toxicity classifier on Tox21.
2. Identifies misclassified molecules on a held-out test set.
3. For each misclassified molecule, extracts structural/statistical evidence (RDKit descriptors, substructure alerts, nearest-neighbor training examples).
4. Sends that evidence to an LLM (Claude) which proposes a grounded hypothesis for *why* the model got it wrong.
5. Aggregates hypotheses across all misclassifications into a short report suggesting concrete ways to improve the base model.

This should be buildable and runnable end-to-end in a few hours on a laptop (CPU only, no GPU required).

---

## 0. Environment setup

- Python 3.10+
- Install: `rdkit`, `deepchem` (or just `scikit-learn` + manual Tox21 loading), `pandas`, `numpy`, `scikit-learn`, `anthropic` (for the Claude API calls)
- Set `ANTHROPIC_API_KEY` as an environment variable.
- Recommended project structure:

```
project/
├── data/
│   ├── raw/                # downloaded Tox21 data
│   └── processed/          # train/test splits, fingerprints
├── models/
│   └── baseline_rf.pkl
├── outputs/
│   ├── predictions.csv     # full test set predictions
│   ├── misclassified.csv   # filtered misclassified subset
│   ├── evidence/           # per-molecule RDKit evidence JSON
│   ├── hypotheses/         # per-molecule LLM hypothesis JSON
│   └── report.md           # final aggregated report
├── src/
│   ├── data_prep.py
│   ├── train_baseline.py
│   ├── extract_evidence.py
│   ├── run_agent.py
│   └── aggregate_report.py
└── README.md
```

---

## 1. Data: pick ONE Tox21 task

Tox21 is multi-task (12 endpoints). To keep the misclassified set a manageable, thematically coherent size, **pick a single task** rather than all 12.

Recommended: `SR-p53` or `NR-AR` (both have decent numbers of positives, well-studied biologically).

Load via DeepChem's built-in loader (handles the canonical scaffold split for you):

```python
import deepchem as dc

tasks, datasets, transformers = dc.molnet.load_tox21(featurizer='ECFP', splitter='scaffold')
train_dataset, valid_dataset, test_dataset = datasets

task_name = "SR-p53"
task_idx = tasks.index(task_name)
```

If DeepChem installation is troublesome in your environment, fall back to manually downloading the Tox21 CSV from MoleculeNet (`tox21.csv.gz`) and computing ECFP fingerprints yourself with RDKit's `AllChem.GetMorganFingerprintAsBitVect`.

**Important:** use the scaffold split (not random split) — it's the canonical MoleculeNet split and gives a more realistic (harder) generalization test, which will produce more interesting misclassifications.

---

## 2. Step 1 — Baseline classifier

Keep this simple and fast. Do NOT spend hackathon time on deep learning here — the interesting part of this project is downstream.

- Featurization: ECFP4 (Morgan fingerprint, radius=2, 2048 bits)
- Model: `RandomForestClassifier` (scikit-learn), ~200-500 trees. Trains in well under a minute.
- Handle class imbalance: Tox21 tasks are imbalanced (few positives) — use `class_weight='balanced'` or similar, and evaluate with ROC-AUC / PR-AUC, not raw accuracy.
- Save: trained model (`models/baseline_rf.pkl`), and a `predictions.csv` with columns:

```
smiles, true_label, predicted_label, predicted_probability
```

only for rows with a valid (non-missing) label for the chosen task.

Success criterion for this step: ROC-AUC broadly in line with published Tox21 baselines for this task (don't over-optimize — a "good enough" baseline that still makes real mistakes is exactly what we want).

---

## 3. Step 2 — Extract misclassifications

From `predictions.csv`, split into:
- **False positives (FP)**: true_label = 0, predicted_label = 1
- **False negatives (FN)**: true_label = 1, predicted_label = 0

Keep these as two separate groups throughout — they are mechanistically different failure modes and should get separate framing in the LLM prompt later.

If either group is very large (>50), sort by `predicted_probability` distance from the decision threshold and take a representative subset (e.g., the ~20 most confidently wrong in each direction, plus ~10 "borderline" ones near the threshold) — this keeps LLM API costs and report length manageable while still covering both "confidently wrong" and "borderline" failure types.

Save to `outputs/misclassified.csv`.

---

## 4. Step 3 — Extract grounding evidence per misclassified molecule (RDKit)

This is the most important step for making the LLM's reasoning trustworthy rather than confabulated. For each misclassified molecule, compute and save a JSON evidence file (`outputs/evidence/{index}.json`) containing:

### a. Basic descriptors
```python
from rdkit import Chem
from rdkit.Chem import Descriptors, Crippen

mol = Chem.MolFromSmiles(smiles)
descriptors = {
    "molecular_weight": Descriptors.MolWt(mol),
    "logp": Crippen.MolLogP(mol),
    "tpsa": Descriptors.TPSA(mol),
    "num_rings": Descriptors.RingCount(mol),
    "num_aromatic_rings": Descriptors.NumAromaticRings(mol),
    "num_h_donors": Descriptors.NumHDonors(mol),
    "num_h_acceptors": Descriptors.NumHAcceptors(mol),
    "num_rotatable_bonds": Descriptors.NumRotatableBonds(mol),
}
```

### b. Structural alert / toxicophore flags
Use a small curated list of SMARTS patterns for common toxicophores (Michael acceptors, epoxides, aromatic nitro groups, aromatic amines, quinones, etc.). A minimal starter set:

```python
STRUCTURAL_ALERTS = {
    "michael_acceptor": "[CX3]=[CX3][CX3]=[OX1]",
    "epoxide": "C1OC1",
    "aromatic_nitro": "[c][N+](=O)[O-]",
    "aromatic_amine": "[c][NX3;H2,H1;!$(NC=O)]",
    "quinone": "O=C1C=CC(=O)C=C1",
    "acyl_halide": "[CX3](=O)[F,Cl,Br,I]",
    "hydrazine": "[NX3][NX3]",
}

alerts_present = {}
for name, smarts in STRUCTURAL_ALERTS.items():
    pattern = Chem.MolFromSmarts(smarts)
    alerts_present[name] = mol.HasSubstructMatch(pattern)
```

(Feel free to expand this list — there are published structural alert sets, e.g. Benigni/Bossa rulebase, if you want more coverage. Keep it to substructures that are interpretable to a non-specialist reader.)

### c. Nearest neighbors in the training set
Compute Tanimoto similarity between this molecule's fingerprint and all training-set fingerprints; retrieve the top 5 nearest neighbors along with their true labels.

```python
from rdkit import DataStructs

def get_nearest_neighbors(query_fp, train_fps, train_labels, train_smiles, k=5):
    similarities = [DataStructs.TanimotoSimilarity(query_fp, fp) for fp in train_fps]
    top_k_idx = sorted(range(len(similarities)), key=lambda i: -similarities[i])[:k]
    return [
        {"smiles": train_smiles[i], "label": train_labels[i], "similarity": similarities[i]}
        for i in top_k_idx
    ]
```

This is critical: it gives the LLM empirical evidence about whether this molecule's neighborhood in training data is sparse, label-inconsistent, or dominated by the opposite class — rather than letting the LLM guess.

### d. Package it
```json
{
  "smiles": "...",
  "true_label": 1,
  "predicted_label": 0,
  "predicted_probability": 0.18,
  "failure_type": "false_negative",
  "descriptors": {...},
  "structural_alerts": {...},
  "nearest_neighbors": [...]
}
```

---

## 5. Step 4 — LLM reasoning step (Claude)

For each evidence JSON, call Claude with a structured prompt. Use the Anthropic Python SDK (`anthropic` package) or direct API calls.

### Design principles (important — read before implementing)
- **Force the model to cite the evidence it was given**, not general chemistry knowledge. Explicitly instruct it not to introduce chemical facts not present in the evidence.
- **Give it a fixed menu of hypothesis categories** to choose from/rank, rather than fully open-ended generation. This reduces hallucination and makes the output easy to aggregate later.
- **Ask for a structured JSON output** so results can be parsed and aggregated programmatically.

### Hypothesis categories to include in the prompt
1. Novel/rare substructure not well represented in training data (low similarity to any training neighbor)
2. Confounded by a substructure that usually predicts the opposite label in this training set (check nearest neighbors' labels)
3. Borderline prediction — model was not confident, near the decision threshold
4. Possible label noise / assay artifact (mention as a possibility, don't assert)
5. Descriptor profile is atypical for its class (e.g., unusually high/low MW, logP, TPSA vs. what would be expected)
6. No clear structural explanation found in the provided evidence (the model should be allowed to say this rather than force a story)

### Example prompt template

```
You are analyzing why a machine learning toxicity classifier misclassified a specific molecule, 
in the context of the Tox21 "{task_name}" assay.

FAILURE TYPE: {failure_type}   (false_positive = model said toxic, but it's not; 
                                 false_negative = model said non-toxic, but it is)

MOLECULE: {smiles}
TRUE LABEL: {true_label}
PREDICTED LABEL: {predicted_label}
PREDICTED PROBABILITY: {predicted_probability}

EVIDENCE PROVIDED (use ONLY this evidence in your reasoning — do not introduce outside 
chemical knowledge about this specific molecule or claims you cannot support from the data below):

Descriptors: {descriptors}
Structural alerts detected: {structural_alerts}
Nearest neighbors in training data (with Tanimoto similarity and true label):
{nearest_neighbors}

TASK:
Choose the ONE hypothesis category from the list below that best explains this 
misclassification, citing specific evidence fields above to support your choice.
If none of the evidence clearly supports a specific category, choose category 6 
and say so honestly.

Categories:
1. Novel/rare substructure not well represented in training data
2. Confounded by a substructure that usually predicts the opposite label
3. Borderline prediction (near decision threshold)
4. Possible label noise / assay artifact
5. Atypical descriptor profile for its class
6. No clear explanation from the provided evidence

Respond ONLY with JSON in this exact format:
{
  "category": <int 1-6>,
  "confidence": <"low"|"medium"|"high">,
  "reasoning": "<2-4 sentences, citing specific evidence fields by name>",
  "suggested_fix": "<one sentence: what could be done to help the model avoid this 
                     specific type of error, e.g. 'add more training examples containing 
                     X substructure' or 'include descriptor Y as an explicit feature'>"
}
```

Save each response to `outputs/hypotheses/{index}.json`.

### Implementation notes
- Batch these calls; Tox21 misclassified sets should be small enough (see Step 2 subsampling) that this is cheap and fast.
- Use a moderate `max_tokens` (300-400 is plenty for this structured output).
- Wrap each call in try/except with JSON-parsing fallback (strip markdown code fences if present before `json.loads`).

---

## 6. Step 5 — Aggregate into a report

Write a script that reads all `outputs/hypotheses/*.json` and produces `outputs/report.md` containing:

1. **Summary table**: counts of FP vs FN, and category distribution (how many misclassifications fell into each of the 6 categories).
2. **Category breakdown**: for each category with >0 examples, list 2-3 representative examples (SMILES + reasoning) as illustrative cases.
3. **Aggregated "suggested fixes"**: deduplicate/group similar `suggested_fix` strings across examples into 3-5 concrete, prioritized recommendations for improving the base model (e.g., "several false negatives shared a Michael acceptor motif underrepresented in training data — consider oversampling or synthetic augmentation for this substructure class").
4. **Honesty check section**: explicitly flag how many examples fell into category 6 ("no clear explanation") — this is itself a meaningful and honest result, not a failure of the pipeline.

This last point matters for scientific credibility: don't let the aggregation step paper over cases where the LLM (correctly) couldn't find a clean explanation.

---

## 7. Stretch goals (if time remains)

- **Test a suggested fix empirically**: pick the most common suggested fix (e.g., "add more examples with substructure X"), implement a minimal version (e.g., oversample training molecules containing that substructure, or add the structural alert as an explicit input feature to the classifier), retrain, and report whether ROC-AUC or the specific failure category's error rate improves.
- **Compare FP vs FN category distributions**: are false positives and false negatives explained by different categories on average? (e.g., are FNs more often "novel substructure" while FPs are more often "borderline"?)
- **Run the same pipeline on a second Tox21 task** and compare which hypothesis categories dominate — do different toxicity endpoints fail for different structural reasons?
- **Have Claude also draft a short natural-language "case report"** for the single most interesting misclassification, written for a non-ML chemist audience — nice for a live demo/presentation.

---

## 8. Deliverables checklist

- [ ] `predictions.csv` — full test set predictions with probabilities
- [ ] `misclassified.csv` — the FP/FN subset selected for analysis
- [ ] `outputs/evidence/*.json` — one per misclassified molecule
- [ ] `outputs/hypotheses/*.json` — one per misclassified molecule, from Claude
- [ ] `outputs/report.md` — the final aggregated, human-readable report
- [ ] Short README documenting how to rerun the pipeline end-to-end

---

## 9. Notes on scope control

This is designed to comfortably fit a few-hour build:
- Step 1 (baseline model): ~20-30 min
- Step 2 (misclassification extraction): ~10 min
- Step 3 (RDKit evidence): ~30-45 min
- Step 4 (LLM calls): ~30-45 min including prompt iteration
- Step 5 (aggregation/report): ~20-30 min
- Remaining time: stretch goals or polishing the report/demo

If time is tight, cut scope by reducing the number of misclassified examples analyzed (e.g., 10-15 total instead of 30) rather than cutting corners on the evidence quality per example — grounded evidence is what makes this project meaningfully different from just asking an LLM "why might this molecule be toxic," which is the failure mode to avoid.
