"""
Split predictions into false positives / false negatives and, if either
group is large, subsample to the most-confidently-wrong examples plus a
handful of borderline ones -- keeps LLM cost and report length manageable
while covering both failure regimes.
"""
import os

import pandas as pd

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")

MAX_PER_GROUP = 50
N_CONFIDENT = 20
N_BORDERLINE = 10


def select_subset(df):
    if len(df) <= MAX_PER_GROUP:
        return df
    dist_from_threshold = (df["predicted_probability"] - 0.5).abs()
    confident = df.loc[dist_from_threshold.sort_values(ascending=False).index[:N_CONFIDENT]]
    remaining = df.drop(confident.index)
    borderline = remaining.loc[
        (remaining["predicted_probability"] - 0.5).abs().sort_values().index[:N_BORDERLINE]
    ]
    return pd.concat([confident, borderline])


def main():
    preds = pd.read_csv(os.path.join(OUTPUTS_DIR, "predictions.csv"))

    fp = preds[(preds["true_label"] == 0) & (preds["predicted_label"] == 1)].copy()
    fn = preds[(preds["true_label"] == 1) & (preds["predicted_label"] == 0)].copy()

    fp["failure_type"] = "false_positive"
    fn["failure_type"] = "false_negative"

    fp_subset = select_subset(fp)
    fn_subset = select_subset(fn)

    misclassified = pd.concat([fp_subset, fn_subset]).reset_index(drop=True)
    misclassified.insert(0, "index", misclassified.index)

    out_path = os.path.join(OUTPUTS_DIR, "misclassified.csv")
    misclassified.to_csv(out_path, index=False)

    print(f"False positives: {len(fp)} total, {len(fp_subset)} selected")
    print(f"False negatives: {len(fn)} total, {len(fn_subset)} selected")
    print(f"Saved {len(misclassified)} misclassified molecules -> {out_path}")


if __name__ == "__main__":
    main()
