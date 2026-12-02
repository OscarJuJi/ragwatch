"""Run the deployed judge logic against the frozen cases with the local Ollama model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
from validate import load_cases

from ragwatch.config import Settings
from ragwatch.generation.judge import FaithfulnessJudge, JudgeReplyError
from ragwatch.generation.prompts import format_context_block
from ragwatch.generation.router import AllProvidersFailed
from ragwatch.observability.tracing import Telemetry
from ragwatch.worker.service import build_judge_generator


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.cases.resolve() == args.output.resolve():
        parser.error("the output cannot overwrite the cases")
    try:
        cases = load_cases(args.cases)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    settings = Settings()
    judge = FaithfulnessJudge(settings.prompts_dir)
    failures = 0
    with (
        httpx.Client(trust_env=False) as client,
        args.output.open("w", encoding="utf-8", newline="\n") as output,
    ):
        generate = build_judge_generator(settings, client, Telemetry())
        for identifier, case in cases.items():
            evidence = {
                block["number"]: format_context_block(
                    block["number"], block["ref"], block.get("breadcrumb", ""), block["text"]
                )
                for block in case["evidence"]
            }
            record = {
                "id": identifier,
                "model": settings.judge_model,
                "prompt_version": judge.version,
            }
            try:
                score = judge.score_evidence(
                    question=case["question"],
                    answer=case["answer"],
                    evidence=evidence,
                    generate=generate,
                )
            except JudgeReplyError as error:
                record["error"] = error.reason
            except AllProvidersFailed:
                record["error"] = "provider_error"
            else:
                record.update(faithfulness=score.faithfulness, relevance=score.relevance)
            failures += "error" in record
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
    print(f"{len(cases) - failures}/{len(cases)} cases scored. Predictions: {args.output}")
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
