"""
For each misclassified molecule's evidence file, get a grounded hypothesis
for why the toxicity classifier got it wrong. Three interchangeable ways to
do the actual reasoning -- pick whichever fits how you're paying for/using
Claude:

  --mode api      Calls the Anthropic API directly (client.messages.create).
                   Needs ANTHROPIC_API_KEY with API billing set up -- a
                   claude.ai Pro/Max/Team seat does NOT cover this; it's a
                   separate product/billing from the API.
                   $ python src/run_agent.py --mode api

  --mode manual    No API key needed. Writes one hand-off file with every
                   pending molecule's prompt, for you to paste into a
                   claude.ai chat (covered by a normal subscription) or
                   hand to any other agent/model. Then feed the reply back
                   in with --mode ingest.
                   $ python src/run_agent.py --mode manual
                   ... paste outputs/manual_prompt.md into Claude, save its
                   JSON reply to outputs/manual_response.json ...
                   $ python src/run_agent.py --mode ingest --input outputs/manual_response.json

  (direct agent)   If a coding agent (e.g. Claude Code) is already driving
                   this pipeline, it can just do the reasoning itself and
                   write outputs/hypotheses/*.json directly -- no script
                   needed for that step at all. The category list, JSON
                   schema, and per-molecule prompt text are all in
                   src/hypothesis_schema.py so the agent's output stays
                   consistent with what this script would have produced.
                   See README.md.

All three produce the same outputs/hypotheses/{index}.json shape, so
aggregate_report.py doesn't care which one you used.
"""
import argparse
import glob
import json
import os

from hypothesis_schema import CATEGORIES, RESPONSE_SCHEMA, SYSTEM_PROMPT, build_prompt

EVIDENCE_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "evidence")
HYPOTHESES_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "hypotheses")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")
MANUAL_PROMPT_PATH = os.path.join(OUTPUTS_DIR, "manual_prompt.md")

# claude-opus-5 is Anthropic's current default recommendation. Override with
# CLAUDE_MODEL=claude-haiku-4-5 (or another model) for a cheaper/faster run
# across many molecules if cost is a bigger concern than reasoning quality.
MODEL = os.environ.get("CLAUDE_MODEL", "claude-opus-5")


def pending_evidence_files():
    files = sorted(
        glob.glob(os.path.join(EVIDENCE_DIR, "*.json")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0]),
    )
    pending = []
    for path in files:
        idx = os.path.splitext(os.path.basename(path))[0]
        if not os.path.exists(os.path.join(HYPOTHESES_DIR, f"{idx}.json")):
            pending.append((idx, path))
    return pending


def run_api_mode():
    import anthropic

    os.makedirs(HYPOTHESES_DIR, exist_ok=True)
    client = anthropic.Anthropic()

    pending = pending_evidence_files()
    print(f"Found {len(pending)} pending evidence files. Calling {MODEL}...")

    n_ok, n_failed = 0, 0
    for idx, path in pending:
        with open(path) as f:
            evidence = json.load(f)

        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=400,
                thinking={"type": "disabled"},
                output_config={
                    "effort": "low",
                    "format": {"type": "json_schema", "schema": RESPONSE_SCHEMA},
                },
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": build_prompt(evidence)}],
            )
            text = next(b.text for b in response.content if b.type == "text")
            hypothesis = json.loads(text)
            hypothesis["smiles"] = evidence["smiles"]
            hypothesis["failure_type"] = evidence["failure_type"]

            out_path = os.path.join(HYPOTHESES_DIR, f"{idx}.json")
            with open(out_path, "w") as f:
                json.dump(hypothesis, f, indent=2)
            n_ok += 1
        except Exception as e:
            print(f"  [{idx}] FAILED: {e}")
            n_failed += 1

    print(f"Done. {n_ok} hypotheses written, {n_failed} failed -> {HYPOTHESES_DIR}")


def run_manual_mode():
    pending = pending_evidence_files()
    if not pending:
        print("No pending evidence files -- nothing to write.")
        return

    parts = [
        "# Misclassification hypotheses -- manual review batch\n",
        "Paste this whole file into a Claude chat (or hand it to another "
        "agent/model). For EACH molecule below, decide which ONE category "
        "(1-6, defined once here) best explains the misclassification, "
        "grounded only in that molecule's own evidence -- do not use "
        "outside chemical knowledge about what a specific molecule is.\n",
        "Categories:\n",
        CATEGORIES,
        "\n\nRespond with a single JSON array, one object per molecule, "
        "each shaped exactly like:\n",
        '```json\n[{"index": "<the MOLECULE index below>", "category": 1, '
        '"confidence": "medium", "reasoning": "...", "suggested_fix": "..."}, ...]\n```\n',
        "Then save that JSON array to outputs/manual_response.json and run:\n"
        "`python src/run_agent.py --mode ingest --input outputs/manual_response.json`\n",
        "\n---\n",
    ]

    for idx, path in pending:
        with open(path) as f:
            evidence = json.load(f)
        parts.append(build_prompt(evidence, index=idx))
        parts.append("\n\n---\n")

    with open(MANUAL_PROMPT_PATH, "w") as f:
        f.write("\n".join(parts))

    print(f"Wrote {len(pending)} molecule prompts -> {MANUAL_PROMPT_PATH}")
    print("Paste that file into Claude (or another agent), save the JSON reply, then run:")
    print("  python src/run_agent.py --mode ingest --input <path-to-reply.json>")


def run_ingest_mode(input_path):
    os.makedirs(HYPOTHESES_DIR, exist_ok=True)

    with open(input_path) as f:
        replies = json.load(f)
    if isinstance(replies, dict):
        replies = [{"index": k, **v} for k, v in replies.items()]

    n_ok, n_skipped = 0, 0
    for reply in replies:
        idx = str(reply["index"])
        evidence_path = os.path.join(EVIDENCE_DIR, f"{idx}.json")
        if not os.path.exists(evidence_path):
            print(f"  [{idx}] SKIPPED: no matching evidence file")
            n_skipped += 1
            continue
        with open(evidence_path) as f:
            evidence = json.load(f)

        missing = [k for k in ("category", "confidence", "reasoning", "suggested_fix") if k not in reply]
        if missing:
            print(f"  [{idx}] SKIPPED: reply missing fields {missing}")
            n_skipped += 1
            continue

        hypothesis = {
            "category": reply["category"],
            "confidence": reply["confidence"],
            "reasoning": reply["reasoning"],
            "suggested_fix": reply["suggested_fix"],
            "smiles": evidence["smiles"],
            "failure_type": evidence["failure_type"],
        }
        out_path = os.path.join(HYPOTHESES_DIR, f"{idx}.json")
        with open(out_path, "w") as f:
            json.dump(hypothesis, f, indent=2)
        n_ok += 1

    print(f"Ingested {n_ok} hypotheses, skipped {n_skipped} -> {HYPOTHESES_DIR}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["api", "manual", "ingest"], default="api")
    parser.add_argument("--input", help="path to a JSON reply file (only used with --mode ingest)")
    args = parser.parse_args()

    if args.mode == "api":
        run_api_mode()
    elif args.mode == "manual":
        run_manual_mode()
    elif args.mode == "ingest":
        if not args.input:
            parser.error("--mode ingest requires --input <path>")
        run_ingest_mode(args.input)


if __name__ == "__main__":
    main()
