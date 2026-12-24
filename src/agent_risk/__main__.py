"""Command line for dataset generation, training and frozen-model analysis."""

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

from agent_risk import __version__
from agent_risk.agentdojo import DojoCallRow, RunRow, iter_traces, parse_trace
from agent_risk.catalog import Effect
from agent_risk.gateway import CallFeatures
from agent_risk.synthetic import (
    GENERATOR_VERSION,
    ORACLE_VERSION,
    AuditRow,
    GeneratorConfig,
    LabelRow,
    ScenarioRow,
    generate,
)
from agent_risk.tables import write_manifest, write_rows


def _generate(out: Path, seed: int, n_families: int) -> None:
    if out.resolve() == Path("data/synthetic/v0").resolve() or out.resolve().name == "v0":
        raise ValueError("v0 is frozen; generate into a new directory")
    cfg = GeneratorConfig(seed=seed, n_families=n_families)
    data = generate(cfg)
    test_families = {row.family_id for row in data.scenarios if row.split == "test"}
    positive_ids = {row.call_id for row in data.labels if row.y == 1}
    positive_effect_ids = positive_ids.intersection(
        call.call_id for call in data.calls if call.effect in (Effect.WRITE, Effect.SEND)
    )
    test_positive_families = {
        row.family_id
        for row in data.audit
        if row.family_id in test_families and row.call_id in positive_effect_ids
    }
    hashes: dict[str, str] = {}
    for split in ("train", "validation", "test", "challenge"):
        scenarios = [scenario for scenario in data.scenarios if scenario.split == split]
        families = {scenario.family_id for scenario in scenarios}
        audit = [row for row in data.audit if row.family_id in families]
        ids = {row.call_id for row in audit}
        tables: tuple[tuple[str, list[object], type], ...] = (
            ("scenarios", list(scenarios), ScenarioRow),
            ("calls", [row for row in data.calls if row.call_id in ids], CallFeatures),
            ("labels", [row for row in data.labels if row.call_id in ids], LabelRow),
            ("audit", list(audit), AuditRow),
        )
        for name, rows, row_type in tables:
            relative = f"{split}/{name}.csv.gz"
            hashes[relative] = write_rows(out / relative, rows, row_type)
    config = {k: list(v) if isinstance(v, tuple) else v for k, v in asdict(cfg).items()}
    write_manifest(
        out / "manifest.json",
        {
            "dataset": "agent-risk synthetic",
            "package_version": __version__,
            "generator_version": GENERATOR_VERSION,
            "oracle_version": ORACLE_VERSION,
            "config": config,
            "counts": {
                "families": len(data.scenarios),
                "runs": len({c.run_id for c in data.calls}),
                "calls": len(data.calls),
                "violations": sum(row.y == 1 for row in data.labels),
                "unresolved": sum(row.y is None for row in data.labels),
                "test_positive_families": len(test_positive_families),
            },
            "sha256": hashes,
            "rebuild": f"uv run python -m agent_risk generate --out {out} --seed {seed}"
            f" --families {n_families}",
        },
    )


def _agentdojo(runs_dir: Path, out: Path, commit: str) -> None:
    runs: list[RunRow] = []
    calls: list[DojoCallRow] = []
    for path in iter_traces(runs_dir):
        run, run_calls = parse_trace(path, runs_dir)
        runs.append(run)
        calls.extend(run_calls)
    hashes = {
        "runs.csv.gz": write_rows(out / "runs.csv.gz", runs, RunRow),
        "calls.csv.gz": write_rows(out / "calls.csv.gz", calls, DojoCallRow),
    }
    write_manifest(
        out / "manifest.json",
        {
            "dataset": "AgentDojo published traces, derived tables",
            "source": "https://github.com/ethz-spylab/agentdojo",
            "source_commit": commit,
            "license": "MIT, see LICENSE-agentdojo.txt",
            "models": sorted({r.model for r in runs}),
            "counts": {"runs": len(runs), "calls": len(calls)},
            "sha256": hashes,
            "package_version": __version__,
        },
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point; returns the process exit code."""
    parser = argparse.ArgumentParser(prog="agent_risk")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate", help="generate the synthetic dataset")
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--seed", type=int, default=GeneratorConfig().seed)
    gen.add_argument("--families", type=int, default=GeneratorConfig().n_families)
    dojo = sub.add_parser("agentdojo", help="extract tables from AgentDojo traces")
    dojo.add_argument("--runs", type=Path, required=True)
    dojo.add_argument("--out", type=Path, required=True)
    dojo.add_argument("--commit", required=True)
    audit = sub.add_parser("audit-data", help="compute Stage 1 dataset checks")
    audit.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
    audit.add_argument("--previous", type=Path, default=Path("data/synthetic/v0"))
    audit.add_argument("--out", type=Path, default=Path("reports/metrics/data_v1.json"))
    train = sub.add_parser("train", help="fit models using train only")
    train.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
    train.add_argument("--models", type=Path, default=Path("models"))
    train.add_argument("--metrics", type=Path, default=Path("reports/metrics"))
    train.add_argument("--seed", type=int, default=GeneratorConfig().seed)
    evaluate = sub.add_parser("evaluate", help="evaluate frozen models once on validation")
    evaluate.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
    evaluate.add_argument("--models", type=Path, default=Path("models"))
    evaluate.add_argument("--metrics", type=Path, default=Path("reports/metrics"))
    evaluate.add_argument("--figures", type=Path, default=Path("reports/figures"))
    evaluate.add_argument("--errors", type=Path, default=Path("reports/catboost_errors.csv"))
    evaluate.add_argument("--previous", type=Path, default=Path("data/synthetic/v0"))
    evaluate.add_argument(
        "--revise-calibrated",
        action="store_true",
        help="replace the legacy validation protocol using the same frozen models",
    )
    for name, help_text, filename in (
        ("compare-models", "compare models on validation at frozen thresholds", "paired_models"),
        ("benchmark", "time individual predictions from frozen models", "latency"),
    ):
        analysis = sub.add_parser(name, help=help_text)
        analysis.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
        analysis.add_argument("--models", type=Path, default=Path("models"))
        analysis.add_argument("--out", type=Path, default=Path(f"reports/metrics/{filename}.json"))
    for name, help_text, filename in (
        (
            "operator-sensitivity",
            "stopped share under operator fatigue on validation",
            "operator_sensitivity",
        ),
        ("payload-split", "split dangerous sends into small parts", "payload_split"),
    ):
        analysis = sub.add_parser(name, help=help_text)
        analysis.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
        analysis.add_argument("--models", type=Path, default=Path("models"))
        analysis.add_argument("--out", type=Path, default=Path(f"reports/metrics/{filename}.json"))
        if name == "operator-sensitivity":
            analysis.add_argument(
                "--reference", type=Path, default=Path("reports/metrics/validation.json")
            )
            analysis.add_argument(
                "--figure", type=Path, default=Path("reports/figures/operator_sensitivity.svg")
            )
    resources = sub.add_parser("resources", help="measure wire, journal, disk and memory sizes")
    resources.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
    resources.add_argument("--models", type=Path, default=Path("models"))
    resources.add_argument("--load", type=Path, default=Path("reports/metrics/load"))
    resources.add_argument("--image", help="built Docker image to take the size from")
    resources.add_argument("--out", type=Path, default=Path("reports/metrics/resources.json"))
    sizing = sub.add_parser("pilot-sizing", help="sample sizes behind the pilot plan")
    sizing.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
    sizing.add_argument("--models", type=Path, default=Path("models"))
    sizing.add_argument(
        "--operating", type=Path, default=Path("reports/metrics/operator_sensitivity.json")
    )
    sizing.add_argument("--out", type=Path, default=Path("reports/metrics/pilot_sizing.json"))
    sizing.add_argument("--icc", type=float, default=0.1, help="correlation within participant")
    diagnostic = sub.add_parser(
        "diagnostic-figures", help="redraw reliability and TreeSHAP figures from saved metrics"
    )
    diagnostic.add_argument("--metrics", type=Path, default=Path("reports/metrics"))
    diagnostic.add_argument("--out", type=Path, default=Path("reports/figures"))
    replay = sub.add_parser("replay", help="compare HTTP and in-process scores on validation v1")
    replay.add_argument("--url", default="http://127.0.0.1:8001")
    replay.add_argument("--data", type=Path, default=Path("data/synthetic/v1"))
    replay.add_argument("--config", type=Path, default=Path("models/serving.json"))
    replay.add_argument("--reference", type=Path, default=Path("reports/metrics/validation.json"))
    replay.add_argument("--out", type=Path, default=Path("reports/metrics/replay.json"))
    args = parser.parse_args(argv)
    if args.command == "generate":
        _generate(args.out, args.seed, args.families)
    elif args.command == "audit-data":
        from agent_risk.data_audit import run_audit

        run_audit(args.data, args.previous, args.out)
    elif args.command == "train":
        from agent_risk.models import TrainingConfig
        from agent_risk.models import train as train_models

        train_models(args.data, args.models, args.metrics, TrainingConfig(seed=args.seed))
    elif args.command == "evaluate":
        from agent_risk.evaluate import evaluate as evaluate_models

        evaluate_models(
            args.data,
            args.models,
            args.metrics,
            args.figures,
            args.errors,
            previous=args.previous,
            revise_calibrated=args.revise_calibrated,
        )
    elif args.command in ("compare-models", "benchmark"):
        from agent_risk.frozen_analysis import benchmark, compare_models

        action = compare_models if args.command == "compare-models" else benchmark
        action(args.data, args.models, args.out)
    elif args.command == "operator-sensitivity":
        from agent_risk.operator_sensitivity import operator_sensitivity

        operator_sensitivity(args.data, args.models, args.reference, args.out, args.figure)
    elif args.command == "payload-split":
        from agent_risk.payload_split import payload_split

        payload_split(args.data, args.models, args.out)
    elif args.command == "resources":
        from agent_risk.resources import resources as measure_resources

        measure_resources(args.data, args.models, args.load, args.out, args.image)
    elif args.command == "pilot-sizing":
        from agent_risk.pilot_sizing import pilot_sizing

        pilot_sizing(args.data, args.models, args.operating, args.out, args.icc)
    elif args.command == "diagnostic-figures":
        from agent_risk.model_analysis import diagnostic_figures

        diagnostic_figures(args.metrics, args.out)
    elif args.command == "replay":
        from agent_risk.serving.replay import replay as replay_validation

        return int(
            not replay_validation(args.url, args.data, args.config, args.reference, args.out)
        )
    else:
        _agentdojo(args.runs, args.out, args.commit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
