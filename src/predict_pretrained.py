"""
Run DGL-LifeSci's pretrained GCN_canonical_Tox21 model (a GCN trained on the
canonical MoleculeNet scaffold split of Tox21) on our reconstructed test
split and save per-molecule predictions for the chosen task.

We do not train our own classifier here -- the model already exists
(https://github.com/awslabs/dgl-lifesci pretrained model zoo) and this
script just runs inference with it.
"""
import json
import os

import pandas as pd
import torch
from dgllife.model import load_pretrained
from dgllife.utils import CanonicalAtomFeaturizer, SMILESToBigraph
from rdkit import Chem
from sklearn.metrics import roc_auc_score

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

MODEL_NAME = "GCN_canonical_Tox21"
THRESHOLD = 0.5


def load_model():
    model = load_pretrained(MODEL_NAME)
    model.eval()
    return model


def predict_smiles(model, smiles_to_g, smiles_list):
    """Return a list of 12-task sigmoid probabilities, one per SMILES.
    None for SMILES that fail to parse/featurize."""
    probs = []
    with torch.no_grad():
        for smi in smiles_list:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                probs.append(None)
                continue
            g = smiles_to_g(smi)
            if g is None:
                probs.append(None)
                continue
            feats = g.ndata["h"]
            logits = model(g, feats)
            probs.append(torch.sigmoid(logits).squeeze(0).tolist())
    return probs


def main():
    with open(os.path.join(PROCESSED_DIR, "tasks.json")) as f:
        task_info = json.load(f)
    task_idx = task_info["task_idx"]
    task_name = task_info["task_name"]

    model = load_model()
    smiles_to_g = SMILESToBigraph(add_self_loop=True, node_featurizer=CanonicalAtomFeaturizer())

    test_df = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))
    all_probs = predict_smiles(model, smiles_to_g, test_df["smiles"].tolist())

    rows = []
    for (_, row), probs in zip(test_df.iterrows(), all_probs):
        if probs is None:
            continue
        p = probs[task_idx]
        rows.append(
            {
                "smiles": row["smiles"],
                "true_label": int(row["label"]),
                "predicted_label": int(p >= THRESHOLD),
                "predicted_probability": float(p),
            }
        )

    out_df = pd.DataFrame(rows)
    os.makedirs(OUTPUTS_DIR, exist_ok=True)
    out_path = os.path.join(OUTPUTS_DIR, "predictions.csv")
    out_df.to_csv(out_path, index=False)

    n_correct = (out_df["true_label"] == out_df["predicted_label"]).sum()
    n_pos = (out_df["true_label"] == 1).sum()
    auc = roc_auc_score(out_df["true_label"], out_df["predicted_probability"])
    print(f"Task: {task_name}")
    print(f"Test set: {len(out_df)} molecules ({n_pos} positive, {len(out_df) - n_pos} negative)")
    print(f"Accuracy: {n_correct / len(out_df):.3f}  ROC-AUC: {auc:.3f}")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
