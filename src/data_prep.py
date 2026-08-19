"""
Load the Tox21 dataset and reproduce the canonical scaffold split used to
train DGL-LifeSci's pretrained GCN_canonical_Tox21 model, so the "held-out
test set" we evaluate on matches (as closely as we can reconstruct) the
model's own train/valid/test partition.

Reference: https://github.com/awslabs/dgl-lifesci/tree/master/examples/property_prediction/moleculenet
(classification.py defaults: split='scaffold', split_ratio='0.8,0.1,0.1')
"""
import json
import os

import pandas as pd
from dgllife.data import Tox21
from dgllife.utils import CanonicalAtomFeaturizer, ScaffoldSplitter, SMILESToBigraph

TASK_NAME = "SR-p53"

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    smiles_to_g = SMILESToBigraph(
        add_self_loop=False, node_featurizer=CanonicalAtomFeaturizer()
    )
    dataset = Tox21(
        smiles_to_g,
        cache_file_path=os.path.join(RAW_DIR, "tox21_dglgraph.bin"),
    )

    task_names = dataset.task_names if hasattr(dataset, "task_names") else dataset.tasks
    print(f"Tasks ({len(task_names)}): {task_names}")
    assert TASK_NAME in task_names, f"{TASK_NAME} not found in {task_names}"
    task_idx = task_names.index(TASK_NAME)

    train_set, val_set, test_set = ScaffoldSplitter.train_val_test_split(
        dataset, frac_train=0.8, frac_val=0.1, frac_test=0.1, scaffold_func="smiles"
    )
    print(f"train={len(train_set)} valid={len(val_set)} test={len(test_set)}")

    with open(os.path.join(PROCESSED_DIR, "tasks.json"), "w") as f:
        json.dump({"task_names": task_names, "task_idx": task_idx, "task_name": TASK_NAME}, f, indent=2)

    for split_name, split in [("train", train_set), ("valid", val_set), ("test", test_set)]:
        rows = []
        for smiles, _graph, labels, masks in split:
            rows.append(
                {
                    "smiles": smiles,
                    "label": float(labels[task_idx]),
                    "mask": float(masks[task_idx]),
                }
            )
        df = pd.DataFrame(rows)
        df = df[df["mask"] == 1.0].drop(columns=["mask"]).reset_index(drop=True)
        df["label"] = df["label"].astype(int)
        out_path = os.path.join(PROCESSED_DIR, f"{split_name}.csv")
        df.to_csv(out_path, index=False)
        print(f"{split_name}: {len(df)} molecules with a valid {TASK_NAME} label -> {out_path}")


if __name__ == "__main__":
    main()
