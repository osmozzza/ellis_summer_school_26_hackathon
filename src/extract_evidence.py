"""
For each misclassified molecule, compute RDKit descriptors, structural-alert
(toxicophore) flags, and nearest neighbors in the training set (by Tanimoto
similarity over ECFP4 fingerprints). This grounding evidence is what lets
the LLM's reasoning cite concrete data rather than confabulate general
chemistry knowledge.
"""
import json
import os

import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import Crippen, Descriptors
from rdkit.Chem import rdFingerprintGenerator

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
EVIDENCE_DIR = os.path.join(OUTPUTS_DIR, "evidence")

N_NEIGHBORS = 5

# A small curated set of common toxicophore SMARTS patterns. Not exhaustive --
# feel free to expand with a published structural-alert rulebase (e.g.
# Benigni/Bossa) for more coverage.
STRUCTURAL_ALERTS = {
    "michael_acceptor": "[CX3]=[CX3][CX3]=[OX1]",
    "epoxide": "C1OC1",
    "aromatic_nitro": "[c][N+](=O)[O-]",
    "aromatic_amine": "[c][NX3;H2,H1;!$(NC=O)]",
    "quinone": "O=C1C=CC(=O)C=C1",
    "acyl_halide": "[CX3](=O)[F,Cl,Br,I]",
    "hydrazine": "[NX3][NX3]",
}
_ALERT_PATTERNS = {name: Chem.MolFromSmarts(smarts) for name, smarts in STRUCTURAL_ALERTS.items()}


def compute_descriptors(mol):
    return {
        "molecular_weight": round(Descriptors.MolWt(mol), 2),
        "logp": round(Crippen.MolLogP(mol), 2),
        "tpsa": round(Descriptors.TPSA(mol), 2),
        "num_rings": Descriptors.RingCount(mol),
        "num_aromatic_rings": Descriptors.NumAromaticRings(mol),
        "num_h_donors": Descriptors.NumHDonors(mol),
        "num_h_acceptors": Descriptors.NumHAcceptors(mol),
        "num_rotatable_bonds": Descriptors.NumRotatableBonds(mol),
    }


def compute_alerts(mol):
    return {name: mol.HasSubstructMatch(pattern) for name, pattern in _ALERT_PATTERNS.items()}


_MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def morgan_fp(mol):
    return _MORGAN_GEN.GetFingerprint(mol)


def get_nearest_neighbors(query_fp, train_fps, train_smiles, train_labels, k=N_NEIGHBORS):
    sims = DataStructs.BulkTanimotoSimilarity(query_fp, train_fps)
    top_k_idx = sorted(range(len(sims)), key=lambda i: -sims[i])[:k]
    return [
        {
            "smiles": train_smiles[i],
            "label": int(train_labels[i]),
            "similarity": round(sims[i], 3),
        }
        for i in top_k_idx
    ]


def main():
    os.makedirs(EVIDENCE_DIR, exist_ok=True)

    misclassified = pd.read_csv(os.path.join(OUTPUTS_DIR, "misclassified.csv"))
    train_df = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))

    print("Building training-set fingerprint index...")
    train_smiles, train_labels, train_fps = [], [], []
    for smi, label in zip(train_df["smiles"], train_df["label"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        train_smiles.append(smi)
        train_labels.append(label)
        train_fps.append(morgan_fp(mol))

    n_written = 0
    for _, row in misclassified.iterrows():
        mol = Chem.MolFromSmiles(row["smiles"])
        if mol is None:
            continue

        evidence = {
            "smiles": row["smiles"],
            "true_label": int(row["true_label"]),
            "predicted_label": int(row["predicted_label"]),
            "predicted_probability": float(row["predicted_probability"]),
            "failure_type": row["failure_type"],
            "descriptors": compute_descriptors(mol),
            "structural_alerts": compute_alerts(mol),
            "nearest_neighbors": get_nearest_neighbors(
                morgan_fp(mol), train_fps, train_smiles, train_labels
            ),
        }

        out_path = os.path.join(EVIDENCE_DIR, f"{int(row['index'])}.json")
        with open(out_path, "w") as f:
            json.dump(evidence, f, indent=2)
        n_written += 1

    print(f"Wrote {n_written} evidence files -> {EVIDENCE_DIR}")


if __name__ == "__main__":
    main()
