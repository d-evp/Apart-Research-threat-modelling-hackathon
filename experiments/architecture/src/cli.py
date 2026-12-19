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

    bundles = commands.add_parser("sl3-build-enhancements", help="group public supplemental control rows by base ID")
    bundles.add_argument("--controls", type=Path, default=Path("SL3_controls.xlsx"))
    bundles.add_argument("--data-dir", type=Path, default=Path("data"))

    baseline = commands.add_parser("sl3-run", help="run or continue the single-call baseline")
    baseline.add_argument("--config", type=Path, default=Path("configs/sl3-smoke.yaml"))
    baseline.add_argument("--data-dir", type=Path, default=Path("data"))
    baseline.add_argument("--live", action="store_true")
    baseline.add_argument("--resume", help="run ID to continue")
    baseline.add_argument("--limit", type=int, choices=(1, 5), help="number of controls in a smoke run")
    baseline.add_argument("--split", choices=("smoke", "development", "validation", "test"), default="smoke")
    baseline.add_argument("--reuse-smoke", help="compatible completed smoke run to reuse on development")

    freeze = commands.add_parser("sl3-freeze", help="freeze the Phase 4 protocol before the held-out run")
    freeze.add_argument("--validation-run-id", required=True)
    freeze.add_argument("--config", type=Path, default=Path("configs/sl3-test-terra-medium.yaml"))
    freeze.add_argument("--data-dir", type=Path, default=Path("data"))

    evaluation = commands.add_parser("sl3-evaluate", help="score saved predictions offline")
    evaluation.add_argument("--run-id", required=True)
    evaluation.add_argument("--data-dir", type=Path, default=Path("data"))
    evaluation.add_argument("--limit", type=int, choices=(1, 5), help="score the first 1 or 5 run controls")

    comparison = commands.add_parser("sl3-compare-enhancements", help="compare paired development runs offline")
    comparison.add_argument("--base-run-id", required=True)
    comparison.add_argument("--enhanced-run-id", required=True)
    comparison.add_argument("--data-dir", type=Path, default=Path("data"))

    freeze_inputs = commands.add_parser("sl3-freeze-architecture-inputs", help="pin the shared Phase 5 public inputs")
    freeze_inputs.add_argument("--data-dir", type=Path, default=Path("data"))

    decisions = commands.add_parser("sl3-decisions", help="run explicit candidate assessments")
    decisions.add_argument("--config", type=Path, required=True)
    decisions.add_argument("--data-dir", type=Path, default=Path("data"))
    decisions.add_argument("--architecture", choices=("exhaustive", "pairwise"), default="exhaustive")
    decisions.add_argument("--split", choices=("smoke", "development", "validation", "test"), default="smoke")
    decisions.add_argument("--through", choices=("pair", "one", "five", "all"), required=True)
    decisions.add_argument("--resume", help="run ID of the matching pilot")
    decisions.add_argument("--live", action="store_true")

    preview = commands.add_parser("sl3-preview-pair", help="show the exact pairwise message without making an API request")
    preview.add_argument("--example-id", help="opaque SL3 example ID, defaults to the first smoke control")
    preview.add_argument("--candidate-id", required=True, help="RAND attack vector ID")
    preview.add_argument("--data-dir", type=Path, default=Path("data"))

    score_decisions = commands.add_parser("sl3-score-architecture", help="score saved architecture predictions offline")
    score_decisions.add_argument("--architecture", choices=("direct", "exhaustive", "pairwise"), required=True)
    score_decisions.add_argument("--run-id", required=True)
    score_decisions.add_argument("--limit", type=int, choices=(1, 5, 20), help="controls to score, defaults to the run split")
    score_decisions.add_argument("--data-dir", type=Path, default=Path("data"))
    score_decisions.add_argument("--thresholds", nargs="+", type=int, choices=range(1, 11),
                                 help="inclusive minimum mapping scores for a saved numeric pairwise run")

    pairwise_freeze = commands.add_parser("sl3-freeze-pairwise-test", help="select and freeze a cutoff from pairwise validation")
    pairwise_freeze.add_argument("--validation-run-id", required=True)
    pairwise_freeze.add_argument("--config", type=Path, default=Path("configs/sl3-pairwise-test-luna.yaml"))
    pairwise_freeze.add_argument("--data-dir", type=Path, default=Path("data"))

    architectures = commands.add_parser("sl3-compare-architectures", help="compare all three methods on the same smoke controls")
    architectures.add_argument("--direct-run-id", required=True)
    architectures.add_argument("--exhaustive-run-id", required=True)
    architectures.add_argument("--pairwise-run-id", required=True)
    architectures.add_argument("--pairwise-threshold", type=int, choices=range(1, 11),
                               help="inclusive minimum mapping score when comparing a numeric pairwise run")
    architectures.add_argument("--data-dir", type=Path, default=Path("data"))
    architectures.add_argument("--figures", action="store_true", help="save a Matplotlib figure from the comparison")
    args = parser.parse_args()

    try:
        if args.command == "sl3-ingest":
            from .ingest import ingest as ingest_sl3

            result = ingest_sl3(args.sources, args.data_dir, Path("configs/rand-appendix-a.yaml"))
        elif args.command == "sl3-build-enhancements":
            from .ingest import build_enhancement_bundles

            result = build_enhancement_bundles(args.controls, args.data_dir)
        elif args.command == "sl3-evaluate":
            from .evaluate import evaluate

            result = evaluate(Path.cwd(), args.data_dir, args.run_id, args.limit)
        elif args.command == "sl3-compare-enhancements":
            from .compare_enhancements import compare_enhancements

            result = compare_enhancements(Path.cwd(), args.data_dir, args.base_run_id, args.enhanced_run_id)
        elif args.command == "sl3-freeze":
            from .phase4 import freeze_protocol

            result = freeze_protocol(Path.cwd(), args.data_dir, load_config(args.config), args.validation_run_id)
        elif args.command == "sl3-freeze-architecture-inputs":
            from .architecture import freeze_inputs as pin_architecture_inputs

            result = pin_architecture_inputs(Path.cwd(), args.data_dir)
        elif args.command == "sl3-decisions":
            from .architecture import run_decisions

            config = load_config(args.config)
            mode = "live" if args.live else "mock"
            key = api_key(config, args.live)
            if args.split == "test":
                from .pairwise_protocol import run_pairwise_test

                if args.architecture != "pairwise" or args.through != "all" or args.resume:
                    raise ValueError("use pairwise with the full test split; the run resumes automatically")
                result = run_pairwise_test(Path.cwd(), args.data_dir, config, mode=mode, api_key=key)
            else:
                result = run_decisions(Path.cwd(), args.data_dir, config, mode=mode, api_key=key,
                                       through=args.through, resume_id=args.resume,
                                       architecture=args.architecture, split_name=args.split)
        elif args.command == "sl3-freeze-pairwise-test":
            from .pairwise_protocol import freeze_pairwise_protocol

            result = freeze_pairwise_protocol(Path.cwd(), args.data_dir, load_config(args.config), args.validation_run_id)
        elif args.command == "sl3-preview-pair":
            from .architecture import preview_pair

            result = preview_pair(args.data_dir, args.example_id, args.candidate_id)
        elif args.command == "sl3-score-architecture":
            from .architecture_eval import score_run, score_thresholds

            if args.thresholds:
                if args.architecture != "pairwise":
                    raise ValueError("thresholds apply only to numeric pairwise runs")
                result = score_thresholds(Path.cwd(), args.data_dir, args.run_id, args.thresholds, args.limit)
            else:
                result, _ = score_run(Path.cwd(), args.data_dir, args.run_id, args.architecture, args.limit)
        elif args.command == "sl3-compare-architectures":
            from .architecture_eval import compare_architectures

            result = compare_architectures(Path.cwd(), args.data_dir, args.direct_run_id,
                                           args.exhaustive_run_id, args.pairwise_run_id,
                                           pairwise_threshold=args.pairwise_threshold)
            if args.figures:
                from .architecture_figures import plot_comparison

                result["figures"] = plot_comparison(Path.cwd(), result)
        else:
            config = load_config(args.config)
            key = api_key(config, args.live)
            if args.command == "provider-check":
                return provider_check(config, args.live, key)
            mode = "live" if args.live else "mock"
            if args.split == "test":
                from .phase4 import run_held_out

                if args.limit or args.resume or args.reuse_smoke:
                    raise ValueError("test mode uses the full split and resumes its existing run automatically")
                result = run_held_out(Path.cwd(), args.data_dir, config, mode=mode, api_key=key)
            else:
                from .baseline import run_baseline

                result = run_baseline(
                    Path.cwd(), args.data_dir, config, mode=mode,
                    api_key=key, limit=args.limit, resume_id=args.resume,
                    split_name=args.split, reuse_smoke_id=args.reuse_smoke,
                )
    except ValidationError as exc:
        fields = [".".join(map(str, error["loc"])) or "root" for error in exc.errors(include_input=False)]
        parser.error(f"validation failed at {', '.join(fields)}")
    except (OSError, KeyError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc) if not isinstance(exc, yaml.YAMLError) else "could not parse YAML")

    print(json.dumps(result, indent=2))
    if args.command == "sl3-decisions":
        return int(result["valid_requests"] != result["planned_requests"])
    return int(args.command == "sl3-run" and result["valid_assessments"] != result["target_controls"])


if __name__ == "__main__":
    raise SystemExit(main())
