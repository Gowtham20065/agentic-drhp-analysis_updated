from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .agent import ask, document_search


def token_set(text: str) -> set[str]:
    return {word.strip(".,:;()[]{}\"'").lower() for word in text.split() if len(word) > 2}


def evaluate(cases_path: Path, output_path: Path = Path("drhp_eval_results.csv")) -> pd.DataFrame:
    """Generate a lightweight, reproducible retrieval and grounding report."""
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    rows = []
    for case in cases:
        question = case["question"]
        answer = ask(question)
        context = str(document_search.invoke({"query": question}))
        expected = set(map(str.lower, case.get("expected_terms", [])))
        retrieval_recall = sum(term in context.lower() for term in expected) / len(expected) if expected else None
        answer_terms, context_terms = token_set(answer), token_set(context)
        groundedness = len(answer_terms & context_terms) / len(answer_terms) if answer_terms else 0.0
        rows.append(
            {
                "question": question,
                "answer": answer,
                "retrieval_recall": retrieval_recall,
                "groundedness_proxy": round(groundedness, 3),
                "context_found": bool(context),
            }
        )
    report = pd.DataFrame(rows)
    report.to_csv(output_path, index=False)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description="Evaluate DRHP QA cases.")
    cli.add_argument("cases", type=Path, help="JSON list of question objects")
    cli.add_argument("--output", type=Path, default=Path("drhp_eval_results.csv"))
    args = cli.parse_args()
    report = evaluate(args.cases, args.output)
    print(f"Wrote {len(report)} evaluation rows to {args.output}")
