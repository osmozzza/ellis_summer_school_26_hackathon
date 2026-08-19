"""
Single source of truth for the misclassification-hypothesis task: the
category list, the JSON schema every hypothesis must satisfy, and the
prompt text built from one evidence file. Shared by:
  - run_agent.py --mode api      (calls the Anthropic API directly)
  - run_agent.py --mode manual   (writes a hand-off file for a human to
                                   paste into claude.ai, or hand to another
                                   agent, then `--mode ingest` the reply)
  - a coding agent (e.g. Claude Code) reasoning through this directly and
    writing outputs/hypotheses/*.json itself -- see README.md
"""

TASK_NAME = "SR-p53"

CATEGORIES = """1. Novel/rare substructure not well represented in training data (low similarity to any training neighbor)
2. Confounded by a substructure that usually predicts the opposite label in this training set (check nearest neighbors' labels)
3. Borderline prediction -- model was not confident, near the decision threshold
4. Possible label noise / assay artifact (mention as a possibility, don't assert)
5. Descriptor profile is atypical for its class (e.g., unusually high/low MW, logP, TPSA vs. what would be expected)
6. No clear structural explanation found in the provided evidence (the model should be allowed to say this rather than force a story)"""

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "category": {"type": "integer", "enum": [1, 2, 3, 4, 5, 6]},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "reasoning": {"type": "string"},
        "suggested_fix": {"type": "string"},
    },
    "required": ["category", "confidence", "reasoning", "suggested_fix"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = (
    "You are a careful computational toxicologist assistant. You only "
    "reason from evidence explicitly given to you; you never invent "
    "chemical facts about a specific molecule that aren't in the evidence "
    "(e.g. even if you recognize what a molecule is, do not use that "
    "recognition -- reason only from the descriptors/alerts/neighbors given)."
)


def build_prompt(evidence, index=None):
    import json

    header = f"MOLECULE {index}:\n" if index is not None else ""
    return f"""{header}You are analyzing why a machine learning toxicity classifier misclassified a specific molecule, \
in the context of the Tox21 "{TASK_NAME}" assay.

FAILURE TYPE: {evidence["failure_type"]}   (false_positive = model said toxic, but it's not; \
false_negative = model said non-toxic, but it is)

MOLECULE: {evidence["smiles"]}
TRUE LABEL: {evidence["true_label"]}
PREDICTED LABEL: {evidence["predicted_label"]}
PREDICTED PROBABILITY: {evidence["predicted_probability"]}

EVIDENCE PROVIDED (use ONLY this evidence in your reasoning -- do not introduce outside \
chemical knowledge about this specific molecule or claims you cannot support from the data below):

Descriptors: {json.dumps(evidence["descriptors"])}
Structural alerts detected: {json.dumps(evidence["structural_alerts"])}
Nearest neighbors in training data (with Tanimoto similarity and true label):
{json.dumps(evidence["nearest_neighbors"], indent=2)}

TASK:
Choose the ONE hypothesis category from the list below that best explains this \
misclassification, citing specific evidence fields above to support your choice. \
If none of the evidence clearly supports a specific category, choose category 6 \
and say so honestly.

Categories:
{CATEGORIES}

In "reasoning", write 2-4 sentences citing specific evidence fields by name. In \
"suggested_fix", write one sentence on what could be done to help the model avoid \
this specific type of error (e.g. 'add more training examples containing X substructure' \
or 'include descriptor Y as an explicit feature')."""
