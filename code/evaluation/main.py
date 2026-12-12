"""CLI entry point for the whole-agent evaluator."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import OUTPUT_CSV_PATH, SAMPLE_OUTPUT_CSV_PATH, TRACES_DIR
from evaluator import evaluate_csv_and_traces


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AI Marketing Agent output CSV and traces.")
    parser.add_argument("--csv", type=str, default=str(OUTPUT_CSV_PATH), help="Path to output CSV to evaluate.")
    parser.add_argument("--sample", action="store_true", help="Evaluate dataset/sample_output.csv as a baseline sanity check.")
    args = parser.parse_args()

    csv_path = SAMPLE_OUTPUT_CSV_PATH if args.sample else Path(args.csv)
    report = evaluate_csv_and_traces(csv_path=csv_path, traces_dir=TRACES_DIR, write_reports=not args.sample)
    if "error" in report:
        print(report["error"])
        sys.exit(1)

    s = report["summary"]
    print(f"Evaluated {s['total_cases']} cases from {csv_path}")
    print(f"  PASS: {s['pass_count']} | WARN: {s['warn_count']} | FAIL: {s['fail_count']}")
    print(f"  Evidence: {s['evidence_pass']}/{s['total_cases']} | Reasoning: {s['reasoning_pass']}/{s['total_cases']} | Decision: {s['decision_pass']}/{s['total_cases']}")
    if s["fail_count"] > 0:
        for r in report["results"]:
            if r["verdict"] == "FAIL":
                print(f"  [FAIL] {r['case_id']}: {r['issues']}")


if __name__ == "__main__":
    main()
