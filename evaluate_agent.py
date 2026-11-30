"""Run a small, inspectable benchmark against the local helpdesk agent."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from agent import triage_issue


def load_cases(path: Path) -> list[dict[str, Any]]:
    cases = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as error:
            raise ValueError(f"Invalid JSON in {path}:{line_number}: {error}") from error
        if not isinstance(case, dict) or not isinstance(case.get("issue"), str):
            raise ValueError(f"Each benchmark row needs an issue string ({path}:{line_number}).")
        cases.append(case)
    if not cases:
        raise ValueError(f"No benchmark cases found in {path}.")
    return cases


def evaluate(cases: list[dict[str, Any]], docs_dir: Path) -> dict[str, Any]:
    rows = []
    for case in cases:
        try:
            response = triage_issue(case["issue"], docs_dir)
            checks = {
                "status": response["status"] == case.get("expected_status"),
                "escalation": response["escalation_recommended"] == case.get("expected_escalation"),
                "questions": (
                    bool(response["clarifying_questions"])
                    if case.get("requires_questions")
                    else True
                ),
                "tool_used": (
                    case["expected_tool"] in {item["tool"] for item in response["agent_trace"]}
                    if case.get("expected_tool")
                    else True
                ),
            }
            rows.append(
                {
                    "id": case.get("id", f"case-{len(rows) + 1}"),
                    "checks": checks,
                    "passed": all(checks.values()),
                    "tool_calls": response["tool_calls"],
                    "response": response,
                }
            )
        except (FileNotFoundError, NotADirectoryError, RuntimeError, ValueError) as error:
            rows.append(
                {
                    "id": case.get("id", f"case-{len(rows) + 1}"),
                    "passed": False,
                    "error": str(error),
                }
            )
    total = len(rows)
    metric_names = ("status", "escalation", "questions", "tool_used")
    metrics = {
        name: round(sum(row.get("checks", {}).get(name, False) for row in rows) / total, 3)
        for name in metric_names
    }
    metrics["case_pass_rate"] = round(sum(row["passed"] for row in rows) / total, 3)
    metrics["average_tool_calls"] = round(
        sum(row.get("tool_calls", 0) for row in rows) / total, 2
    )
    return {"cases": total, "metrics": metrics, "results": rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cases",
        type=Path,
        default=Path(__file__).parent / "evals" / "agent-cases.jsonl",
    )
    parser.add_argument(
        "--docs",
        type=Path,
        default=Path(__file__).parent / "sample_documents",
    )
    parser.add_argument("--output", type=Path, help="Optional path for the full JSON report")
    args = parser.parse_args()
    try:
        report = evaluate(load_cases(args.cases), args.docs)
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"Wrote report to {args.output}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
