"""
E7 Eval Harness — Routing Accuracy Evaluator
============================================
Usage:
    python eval/run_eval.py [--base-url http://127.0.0.1:8000]

Fires a fixed set of labelled queries at a running Helix SROP server,
checks whether each was routed to the expected sub-agent, and prints a
routing accuracy report.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field

import httpx

# ---------------------------------------------------------------------------
# Data contracts (imported by tests — keep logic-free)
# ---------------------------------------------------------------------------


@dataclass
class EvalCase:
    query: str
    expected_agent: str  # "knowledge" | "account" | "smalltalk"


@dataclass
class EvalResult:
    query: str
    expected_agent: str
    actual_agent: str
    reply: str
    passed: bool


# ---------------------------------------------------------------------------
# Eval dataset  (≥6 cases covering knowledge + account)
# ---------------------------------------------------------------------------

EVAL_CASES: list[EvalCase] = [
    # Knowledge queries
    EvalCase("How do I rotate a deploy key?", "knowledge"),
    EvalCase("What is the recommended frequency for rotating deploy keys?", "knowledge"),
    EvalCase("What steps do I follow after generating a new key pair?", "knowledge"),
    EvalCase("How do I add a new public key in the Helix UI?", "knowledge"),
    # Account queries
    EvalCase("What plan am I on?", "account"),
    EvalCase("Did my last build succeed or fail?", "account"),
    EvalCase("Show me my recent builds.", "account"),
    EvalCase("Who am I and what is my user ID?", "account"),
]


# ---------------------------------------------------------------------------
# Core logic (pure functions — fully testable without a server)
# ---------------------------------------------------------------------------


def score_result(case: EvalCase, actual_agent: str, reply: str) -> EvalResult:
    """Compare actual routing to the expected agent and return an EvalResult."""
    return EvalResult(
        query=case.query,
        expected_agent=case.expected_agent,
        actual_agent=actual_agent,
        reply=reply,
        passed=(actual_agent == case.expected_agent),
    )


def compute_report(results: list[EvalResult]) -> dict:
    """Aggregate results into a summary report dict."""
    total = len(results)
    passed = sum(1 for r in results if r.passed)
    failed = total - passed
    accuracy = passed / total if total > 0 else 0.0
    return {
        "total": total,
        "passed": passed,
        "failed": failed,
        "accuracy": round(accuracy, 4),
    }


# ---------------------------------------------------------------------------
# Server interaction
# ---------------------------------------------------------------------------


def create_session(client: httpx.Client, base_url: str, user_id: str = "eval_bot") -> str:
    """Create a fresh session and return its ID."""
    resp = client.post(
        f"{base_url}/v1/sessions",
        json={"user_id": user_id, "plan_tier": "pro"},
        timeout=15,
    )
    resp.raise_for_status()
    return resp.json()["session_id"]


def send_query(client: httpx.Client, base_url: str, session_id: str, query: str) -> tuple[str, str]:
    """Send one chat message and return (routed_to, reply)."""
    resp = client.post(
        f"{base_url}/v1/chat/{session_id}",
        json={"content": query},
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("routed_to", "unknown"), data.get("reply", "")


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


def run_eval(base_url: str) -> dict:
    """Run all eval cases and return the full report."""
    results: list[EvalResult] = []

    with httpx.Client() as client:
        # Each case gets its own fresh session to avoid cross-contamination
        for i, case in enumerate(EVAL_CASES, start=1):
            session_id = create_session(client, base_url, user_id=f"eval_bot_{i}")
            actual_agent, reply = send_query(client, base_url, session_id, case.query)
            result = score_result(case, actual_agent, reply)
            results.append(result)

            status = "✅ PASS" if result.passed else "❌ FAIL"
            print(f"  [{i:02d}/{len(EVAL_CASES)}] {status} | expected={case.expected_agent:12s} got={actual_agent:12s} | {case.query[:60]}")

    report = compute_report(results)
    return {"results": [r.__dict__ for r in results], "summary": report}


# ---------------------------------------------------------------------------
# CLI entry-point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Helix SROP E7 Eval Harness")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="Base URL of the running server")
    parser.add_argument("--output", default=None, help="Optional path to write JSON results")
    args = parser.parse_args()

    print(f"\n🔍 Helix SROP Eval Harness — {len(EVAL_CASES)} cases against {args.base_url}\n")

    try:
        report = run_eval(args.base_url)
    except httpx.ConnectError:
        print(f"\n❌ Could not connect to server at {args.base_url}. Is it running?")
        sys.exit(1)

    summary = report["summary"]
    accuracy_pct = summary["accuracy"] * 100

    print(f"\n{'─' * 55}")
    print(f"  Routing Accuracy : {accuracy_pct:.1f}%  ({summary['passed']}/{summary['total']} correct)")
    print(f"  Passed           : {summary['passed']}")
    print(f"  Failed           : {summary['failed']}")
    print(f"{'─' * 55}\n")

    if args.output:
        with open(args.output, "w") as f:
            json.dump(report, f, indent=2)
        print(f"📄 Results written to {args.output}\n")

    # Exit non-zero if accuracy drops below 75%
    if summary["accuracy"] < 0.75:
        print("⚠️  Accuracy below 75% threshold — treat as a regression!")
        sys.exit(1)


if __name__ == "__main__":
    main()
