"""Run a bounded, headless Locust workload against a local RAGWatch API."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

GOLDEN = Path(__file__).resolve().parents[1] / "eval" / "golden" / "curated.jsonl"
PACING_S = 6
SCENARIOS = ("steady", "spike", "failover")


@dataclass(frozen=True)
class Phase:
    name: str
    seconds: int
    users: int


@dataclass(frozen=True)
class Sample:
    phase: str
    status: int
    latency_ms: float
    answer: dict | None = None


def target_url(value: str) -> str:
    try:
        url = urlsplit(value)
        port = url.port
    except ValueError:
        raise argparse.ArgumentTypeError(
            "target must be a loopback HTTP origin with a port"
        ) from None
    if (
        url.scheme != "http"
        or url.hostname not in {"127.0.0.1", "::1"}
        or url.username is not None
        or not port
        or url.path not in {"", "/"}
        or url.query
        or url.fragment
    ):
        raise argparse.ArgumentTypeError("target must be a loopback HTTP origin with a port")
    host = "[::1]" if url.hostname == "::1" else "127.0.0.1"
    return f"http://{host}:{port}"


def phases_for(scenario: str, duration: int) -> tuple[Phase, ...]:
    if scenario == "spike":
        third = duration // 3
        return (
            Phase("before", third, 1),
            Phase("spike", third, 3),
            Phase("after", duration - 2 * third, 1),
        )
    if scenario == "failover":
        half = duration // 2
        return (Phase("before", half, 1), Phase("during", duration - half, 1))
    return (Phase("steady", duration, 1),)


def summarize(samples: list[Sample]) -> dict:
    statuses = Counter(item.status for item in samples if item.status)
    latencies = sorted(item.latency_ms for item in samples if item.status)
    answers = [item.answer for item in samples if item.answer is not None]
    server_errors = sum(count for status, count in statuses.items() if 500 <= status < 600)
    providers = Counter(answer["provider"] for answer in answers if answer["generated"])
    examples = {}
    for answer in answers:
        provider = answer["provider"] if answer["generated"] else "not_generated"
        examples.setdefault(
            provider, {"request_id": answer["request_id"], "trace_id": answer["trace_id"]}
        )
    return {
        "attempts": len(samples),
        "http_responses": len(latencies),
        "transport_errors": len(samples) - len(latencies),
        "invalid_success_responses": statuses[200] - len(answers),
        "status_counts": dict(statuses),
        "p95_ms": round(latencies[math.ceil(len(latencies) * 0.95) - 1], 1) if latencies else None,
        "5xx_count": server_errors,
        "5xx_rate": server_errors / len(latencies) if latencies else None,
        "generated_by_provider": dict(providers),
        "responses_by_variant": dict(Counter(answer["variant"] for answer in answers)),
        "degradations": dict(
            Counter(reason for answer in answers for reason in answer["degraded"])
        ),
        "examples": examples,
    }


def check_ready(response, scenario: str) -> str | None:
    if response.status_code != 200:
        raise ValueError(f"target /readyz returned HTTP {response.status_code}")
    body = response.json()
    providers = body.get("providers") if isinstance(body, dict) else None
    if not isinstance(providers, list) or not all(isinstance(name, str) for name in providers):
        raise ValueError("target /readyz did not list RAGWatch providers")
    actual = set(providers)
    if scenario != "failover":
        if actual != {"ollama"}:
            raise ValueError(f"{scenario} requires ready providers ollama")
        return None
    for backup in ("omniroute", "nim"):
        if actual == {"ollama", backup}:
            return backup
    raise ValueError("failover requires ready providers ollama and omniroute (or nim)")


def parse_answer(response, request_id: str, variant: str | None) -> dict | None:
    try:
        answer = response.json()
    except ValueError:
        return None
    if (
        not isinstance(answer, dict)
        or answer.get("request_id") != request_id
        or not isinstance(answer.get("variant"), str)
        or (variant is not None and answer["variant"] != variant)
        or type(answer.get("generated")) is not bool
        or (answer["generated"] and not isinstance(answer.get("provider"), str))
        or not isinstance(answer.get("degraded"), list)
        or not all(isinstance(reason, str) for reason in answer["degraded"])
    ):
        return None
    return {
        "request_id": request_id,
        "trace_id": answer.get("trace_id"),
        "variant": answer["variant"],
        "provider": answer.get("provider"),
        "generated": answer["generated"],
        "degraded": answer["degraded"],
    }


def run(args: argparse.Namespace, headers: dict[str, str]) -> dict:
    from gevent import monkey, sleep

    # Preserve the standard logging locks during interpreter shutdown on Windows.
    os.environ["LOCUST_SKIP_MONKEY_PATCH"] = "1"
    monkey.patch_all(thread=False)

    from locust import HttpUser, constant_pacing, task
    from locust.env import Environment
    from requests import RequestException, Session

    with Session() as session:
        session.trust_env = False
        try:
            response = session.get(
                f"{args.target}/readyz", headers=headers, allow_redirects=False, timeout=5
            )
        except RequestException:
            raise ValueError("could not read /readyz on the requested local target") from None
        backup = check_ready(response, args.scenario)

    dataset = GOLDEN.read_bytes()
    questions = [json.loads(line)["question"] for line in dataset.splitlines()]
    rng = random.Random(args.seed)
    sequence = itertools.count(1)
    run_id = uuid4().hex
    samples: list[Sample] = []
    phases = phases_for(args.scenario, args.duration)
    current = phases[0]

    class AskUser(HttpUser):
        wait_time = constant_pacing(PACING_S)

        def on_start(self):
            self.client.trust_env = False

        @task
        def ask(self):
            phase = current.name
            request_id = f"smoke-load-{run_id}-{next(sequence)}"
            started = time.perf_counter()
            with self.client.post(
                "/v1/ask",
                json={"question": rng.choice(questions), "provider": "ollama", "stream": False},
                headers={**headers, "X-Request-ID": request_id},
                allow_redirects=False,
                timeout=(2, args.timeout),
                catch_response=True,
            ) as response:
                latency_ms = (time.perf_counter() - started) * 1000
                status = response.status_code
                answer = parse_answer(response, request_id, args.variant) if status == 200 else None
                if answer is None:
                    response.failure(
                        f"HTTP {status}"
                        if status not in (0, 200)
                        else "transport or invalid response"
                    )
                samples.append(Sample(phase, status, latency_ms, answer))

    environment = Environment(
        user_classes=[AskUser], host=args.target, stop_timeout=args.timeout + 2
    )
    runner = environment.create_local_runner()
    started = datetime.now(UTC)
    try:
        for current in phases:
            print(
                f"phase {current.name}: {current.users} user(s) for {current.seconds}s", flush=True
            )
            if args.scenario == "failover" and current.name == "during":
                print("failover cue: stop the isolated primary provider now", flush=True)
            runner.start(current.users, spawn_rate=current.users)
            sleep(current.seconds)
    finally:
        runner.quit()
    report = {
        "scenario": args.scenario,
        "target": args.target,
        "variant": args.variant,
        "run_id": run_id,
        "seed": args.seed,
        "dataset_sha256": hashlib.sha256(dataset).hexdigest(),
        "pacing_seconds": PACING_S,
        "read_timeout_seconds": args.timeout,
        "started_at": started.isoformat(),
        "finished_at": datetime.now(UTC).isoformat(),
        "total": summarize(samples),
        "phases": {
            phase.name: {
                **asdict(phase),
                **summarize([item for item in samples if item.phase == phase.name]),
            }
            for phase in phases
        },
    }
    if backup is not None:
        before, during = (
            report["phases"][name]["generated_by_provider"] for name in ("before", "during")
        )
        report["failover_observed"] = before.get("ollama", 0) > 0 and during.get(backup, 0) > 0
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("--target", type=target_url, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--duration", type=int, default=60, help="traffic duration in seconds (6–180)"
    )
    parser.add_argument(
        "--timeout", type=int, default=20, help="HTTP read timeout in seconds (1–90)"
    )
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--variant", choices=("stable", "canary"), help="pin the local proxy's route"
    )
    parser.add_argument(
        "--api-key-env", help="name of the environment variable containing a bearer key"
    )
    args = parser.parse_args(argv)
    if not 6 <= args.duration <= 180 or not 1 <= args.timeout <= 90:
        parser.error("duration must be 6–180 s and timeout must be 1–90 s")
    if args.output.exists():
        parser.error("the output path already exists")
    headers = {}
    if args.api_key_env:
        key = os.environ.get(args.api_key_env)
        if not key:
            parser.error("the named bearer-key environment variable is empty or unset")
        headers["Authorization"] = f"Bearer {key}"
    if args.variant:
        headers["X-Ragwatch-Route"] = args.variant
    try:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        report = run(args, headers)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            json.dump(report, output, indent=2)
            output.write("\n")
    except ModuleNotFoundError as error:
        if error.name not in {"locust", "gevent"}:
            raise
        print(
            "error: install the optional dependencies from loadtest/requirements.txt",
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    total = report["total"]
    print(
        f"{total['attempts']} attempts, p95={total['p95_ms']} ms, "
        f"5xx={total['5xx_count']}; {args.output}"
    )
    return 0 if total["http_responses"] and report.get("failover_observed", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
