import argparse
import json
import os
from pathlib import Path

import httpx
import yaml
from dotenv import dotenv_values
from pydantic import ValidationError

from .config import RunConfig, load_config
from .prompts import CHECK_MESSAGES, CHECK_PROMPT_VERSION, WeekdayCheck
from .provider import OpenAICompatibleProvider
from .run_log import RunLog


def mock_provider_reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json={
        "model": "phase0-mock",
        "choices": [{"message": {"content": '{"weekday":"Tuesday"}'}, "finish_reason": "stop"}],
    })


def api_key(config: RunConfig, live: bool) -> str | None:
    if not live:
        return None
    name = config.provider.api_key_env
    value = os.environ.get(name)
    if value is None:
        value = dotenv_values(".env", interpolate=False).get(name)
    return (value or "").strip() or None


def provider_check(config: RunConfig, live: bool, key: str | None) -> int:
    run = RunLog(
        Path.cwd(), config, mode="live" if live else "mock",
        prompt_version=CHECK_PROMPT_VERSION, secret=key,
    )
    transport = (
        httpx.HTTPTransport(retries=0, trust_env=False)
        if live else httpx.MockTransport(mock_provider_reply)
    )
    with httpx.Client(transport=transport, trust_env=False) as client:
        provider = OpenAICompatibleProvider(run, client, api_key=key)
        result = provider.generate(CHECK_MESSAGES, WeekdayCheck, config)

    expected = {"weekday": "Tuesday"}
    matches_expected = result.parsed_output == expected if result.status == "ok" else None
    run.record("provider_check_finished", expected=expected, matches_expected=matches_expected)
    print(json.dumps({
        "run_id": run.run_id,
        "mode": run.mode,
        "logs": str(run.path.relative_to(Path.cwd())),
        "matches_expected": matches_expected,
        **result.model_dump(mode="json"),
    }, indent=2))
    return 0 if matches_expected else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="SL3 benchmark and provider checks")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("provider-check", help="run a benign weekday extraction check")
    check.add_argument("--config", type=Path, default=Path("configs/smoke.yaml"))
    check.add_argument("--live", action="store_true", help="use the configured API instead of the fixture")
    ingest = commands.add_parser("sl3-ingest", help="freeze the supplied inputs and evaluation references")
    ingest.add_argument("--sources", type=Path, default=Path("."))
    ingest.add_argument("--data-dir", type=Path, default=Path("data"))
    sl5_ingest = commands.add_parser("sl5-ingest", help="freeze the supplied SL5 controls, vectors and PDF context")
    sl5_ingest.add_argument("--sources", type=Path, default=Path("SL5 context files"))
    sl5_ingest.add_argument("--data-dir", type=Path, default=Path("data/sl5"))

    baseline = commands.add_parser("sl3-run", help="run or continue the single-call baseline")
    baseline.add_argument("--config", type=Path, default=Path("configs/sl3-smoke.yaml"))
    baseline.add_argument("--data-dir", type=Path, default=Path("data"))
    baseline.add_argument("--live", action="store_true")
    baseline.add_argument("--resume", help="run ID returned by the first control")
    baseline.add_argument("--limit", type=int, choices=(1, 5), default=1)

    two_call = commands.add_parser("sl3-two-call", help="run or continue the two-call smoke experiment")
    two_call.add_argument("--config", type=Path, default=Path("configs/sl3-two-call-smoke.yaml"))
    two_call.add_argument("--data-dir", type=Path, default=Path("data"))
    two_call.add_argument("--live", action="store_true")
    two_call.add_argument("--resume", help="run ID for continuation")
    two_call.add_argument("--limit", type=int, choices=(1, 5), default=1)

    benchmark = commands.add_parser("sl3-benchmark", help="run the full two-call benchmark in phases")
    benchmark.add_argument("--config", type=Path, default=Path("configs/sl3-two-call-benchmark.yaml"))
    benchmark.add_argument("--data-dir", type=Path, default=Path("data"))
    benchmark.add_argument("--live", action="store_true")
    benchmark.add_argument("--resume", help="run ID for continuation")
    benchmark.add_argument("--phase", choices=("calibration", "test", "sample"), required=True)
    benchmark.add_argument("--selection", type=Path, help="frozen sample selection JSON")

    for level, data_dir in (("sl3", "data"), ("sl5", "data/sl5")):
        three_stage = commands.add_parser(f"{level}-three-stage", help=f"run or resume {level.upper()} Terra with recovery")
        three_stage.set_defaults(level=level)
        three_stage.add_argument("--config", type=Path, default=Path(f"configs/{level}-three-stage-terra.yaml"))
        three_stage.add_argument("--data-dir", type=Path, default=Path(data_dir))
        three_stage.add_argument("--live", action="store_true")
        three_stage.add_argument("--resume", help="three-stage run ID for continuation")
        scope = three_stage.add_mutually_exclusive_group()
        scope.add_argument("--limit", type=int, choices=range(1, 6), default=1, help="number of frozen smoke controls")
        scope.add_argument("--full", action="store_true", help="evaluate all frozen control rows")

    evaluation = commands.add_parser("sl3-evaluate", help="score saved predictions offline")
    evaluation.add_argument("--run-id", required=True)
    evaluation.add_argument("--data-dir", type=Path, default=Path("data"))
    evaluation.add_argument("--limit", type=int, choices=(1, 5), default=5)

    benchmark_evaluation = commands.add_parser("sl3-benchmark-evaluate", help="freeze the cutoff or evaluate saved scores")
    benchmark_evaluation.add_argument("--run-id", required=True)
    benchmark_evaluation.add_argument("--data-dir", type=Path, default=Path("data"))
    benchmark_evaluation.add_argument("--phase", choices=("calibration", "test", "full"), required=True)

    sample_evaluation = commands.add_parser("sl3-sample-evaluate", help="compare saved sample cohorts against a full run")
    sample_evaluation.add_argument("--run-id", required=True)
    sample_evaluation.add_argument("--additional-run-id", action="append", default=[], help="another disjoint saved cohort")
    sample_evaluation.add_argument("--compare-run-id", required=True)
    sample_evaluation.add_argument("--data-dir", type=Path, default=Path("data"))

    comparison = commands.add_parser("sl3-compare", help="evaluate or compare saved SL3 runs offline")
    comparison.add_argument("--run", action="append", required=True, metavar="RUN_ID[,RUN_ID...]",
                            help="one condition per flag, comma-joining IDs for disjoint cohorts")
    comparison.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    try:
        if args.command == "sl3-ingest":
            from .ingest import ingest as ingest_sl3

            result = ingest_sl3(args.sources, args.data_dir, Path("configs/rand-appendix-a.yaml"))
        elif args.command == "sl5-ingest":
            from .sl5 import ingest_sl5

            result = ingest_sl5(args.sources, args.data_dir, Path("configs"))
        elif args.command == "sl3-evaluate":
            from .evaluate import evaluate

            result = evaluate(Path.cwd(), args.data_dir, args.run_id, args.limit)
        elif args.command == "sl3-benchmark-evaluate":
            from .evaluate import evaluate_benchmark

            result = evaluate_benchmark(Path.cwd(), args.data_dir, args.run_id, args.phase)
        elif args.command == "sl3-sample-evaluate":
            from .compare import evaluate_samples

            result = evaluate_samples(Path.cwd(), args.data_dir, [args.run_id, *args.additional_run_id], args.compare_run_id)
        elif args.command == "sl3-compare":
            from .compare import compare_runs

            result = compare_runs(Path.cwd(), args.data_dir, [ids.split(",") for ids in args.run])
        else:
            config = load_config(args.config)
            key = api_key(config, args.live)
            if args.command == "provider-check":
                return provider_check(config, args.live, key)
            mode = "live" if args.live else "mock"
            if args.command == "sl3-benchmark":
                from .pipeline import run_benchmark

                result = run_benchmark(
                    Path.cwd(), args.data_dir, config, mode=mode, api_key=key,
                    phase=args.phase, resume_id=args.resume, selection=args.selection,
                )
            elif args.command in ("sl3-three-stage", "sl5-three-stage"):
                from .pipeline import run_three_stage

                result = run_three_stage(Path.cwd(), args.data_dir, config, mode=mode, api_key=key,
                                         limit=None if args.full else args.limit, resume_id=args.resume, level=args.level)
            else:
                if args.command == "sl3-two-call":
                    from .pipeline import run_smoke
                else:
                    from .baseline import run_smoke

                result = run_smoke(
                    Path.cwd(), args.data_dir, config, mode=mode, api_key=key, limit=args.limit, resume_id=args.resume,
                )
    except ValidationError as exc:
        fields = [".".join(map(str, error["loc"])) or "root" for error in exc.errors(include_input=False)]
        parser.error(f"validation failed at {', '.join(fields)}")
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc) if not isinstance(exc, yaml.YAMLError) else "could not parse YAML")

    print(json.dumps(result, indent=2))
    inference = {"sl3-run", "sl3-two-call", "sl3-benchmark", "sl3-three-stage", "sl5-three-stage"}
    return int(args.command in inference and result["valid_assessments"] != result["target_controls"])


if __name__ == "__main__":
    raise SystemExit(main())
