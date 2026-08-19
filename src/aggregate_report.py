"""
Read all per-molecule hypotheses and produce a human-readable, aggregated
report: category distribution, representative examples per category,
deduplicated suggested fixes, and an explicit honesty check on how many
misclassifications had no clear explanation (category 6).
"""
import glob
import json
import os
from collections import Counter, defaultdict

OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
HYPOTHESES_DIR = os.path.join(OUTPUTS_DIR, "hypotheses")

CATEGORY_NAMES = {
    1: "Novel/rare substructure not well represented in training data",
    2: "Confounded by a substructure that usually predicts the opposite label",
    3: "Borderline prediction (near decision threshold)",
    4: "Possible label noise / assay artifact",
    5: "Atypical descriptor profile for its class",
    6: "No clear explanation from the provided evidence",
}


def load_hypotheses():
    hypotheses = []
    for path in sorted(glob.glob(os.path.join(HYPOTHESES_DIR, "*.json"))):
        with open(path) as f:
            hypotheses.append(json.load(f))
    return hypotheses


def main():
    hypotheses = load_hypotheses()
    if not hypotheses:
        print("No hypotheses found -- run run_agent.py first.")
        return

    n_fp = sum(1 for h in hypotheses if h["failure_type"] == "false_positive")
    n_fn = sum(1 for h in hypotheses if h["failure_type"] == "false_negative")
    category_counts = Counter(h["category"] for h in hypotheses)
    by_category = defaultdict(list)
    for h in hypotheses:
        by_category[h["category"]].append(h)

    lines = []
    lines.append("# Toxicity Classifier Misclassification Report\n")
    lines.append(
        f"Analyzed **{len(hypotheses)}** misclassified molecules "
        f"({n_fp} false positives, {n_fn} false negatives) from the Tox21 "
        f"SR-p53 task, using DGL-LifeSci's pretrained `GCN_canonical_Tox21` model.\n"
    )

    lines.append("## Summary\n")
    lines.append("| Category | Count | % |")
    lines.append("|---|---|---|")
    for cat in range(1, 7):
        count = category_counts.get(cat, 0)
        pct = 100 * count / len(hypotheses)
        lines.append(f"| {cat}. {CATEGORY_NAMES[cat]} | {count} | {pct:.0f}% |")
    lines.append("")

    lines.append("## Category breakdown\n")
    for cat in range(1, 7):
        examples = by_category.get(cat, [])
        if not examples:
            continue
        lines.append(f"### Category {cat}: {CATEGORY_NAMES[cat]} ({len(examples)} examples)\n")
        for h in examples[:3]:
            lines.append(f"- **{h['smiles']}** ({h['failure_type']}, confidence: {h['confidence']})")
            lines.append(f"  - {h['reasoning']}")
        lines.append("")

    lines.append("## Aggregated suggested fixes\n")
    fixes = [h["suggested_fix"] for h in hypotheses if h["category"] != 6]
    seen = set()
    deduped_fixes = []
    for fix in fixes:
        key = fix.strip().lower()
        if key not in seen:
            seen.add(key)
            deduped_fixes.append(fix)
    for fix in deduped_fixes[:8]:
        lines.append(f"- {fix}")
    lines.append("")

    lines.append("## Honesty check\n")
    n_cat6 = category_counts.get(6, 0)
    pct_cat6 = 100 * n_cat6 / len(hypotheses)
    lines.append(
        f"**{n_cat6} of {len(hypotheses)} misclassifications ({pct_cat6:.0f}%)** had no clear "
        "structural explanation in the evidence provided. This is reported honestly rather than "
        "papered over with a forced narrative -- it is itself a meaningful result about the "
        "limits of what RDKit-derived evidence can explain about this model's errors.\n"
    )

    if n_fp == 0:
        lines.append(
            "**Note on class balance:** all analyzed misclassifications were false negatives "
            "(the model predicts the negative class almost exclusively at the default 0.5 "
            "threshold on this imbalanced task). Recalibrating the decision threshold or "
            "retraining with class weighting may be a higher-leverage fix than any single "
            "structural pattern below.\n"
        )

    report = "\n".join(lines)
    out_path = os.path.join(OUTPUTS_DIR, "report.md")
    with open(out_path, "w") as f:
        f.write(report)

    print(f"Report written -> {out_path}")


if __name__ == "__main__":
    main()
