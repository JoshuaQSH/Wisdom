"""Reproducible WISDOM-SAE and WISDOM-Circuit experiments."""

from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import re
import shlex
import subprocess
import sys
from time import perf_counter

from wisdom.foundation.artifacts import (
    RESEARCH,
    RESULTS,
    ROOT,
    WEIGHTS,
    configure,
    json_result,
    ledger,
    read,
    revision,
)

configure()


def _args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "prepare",
            "train-sae",
            "sae-sanity",
            "trace-sanity",
            "collect",
            "trace",
            "bo",
            "evaluate",
            "report",
        ),
    )
    parser.add_argument("--task", choices=("sst2", "ioi", "imagenet"), default="sst2")
    parser.add_argument("--profile", choices=("smoke", "pilot"), default="smoke")
    parser.add_argument(
        "--run-id", help="Named output directory for a configuration variant"
    )
    parser.add_argument("--split", choices=("build", "bo_val", "test"), default="build")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--relu", action="store_true", help="Train the historical ReLU/L1 control"
    )
    parser.add_argument("--config", type=Path, default=RESEARCH / "pilot.json")
    parser.add_argument(
        "--max-items", type=int, help="Bound the next collection operation"
    )
    return parser.parse_args()


def _main(args, config, folder, manifest):
    from wisdom.foundation.sae import activation_bank, load_adapter, train_sae

    if args.stage == "prepare":
        return {s: len(v) for s, v in manifest["splits"].items()}
    kind = "vision" if args.task == "imagenet" else "text"
    suffix = "-relu" if args.relu else ""
    run_dir = folder.parent
    checkpoint = (
        WEIGHTS / "dictionaries" / run_dir.name / f"{kind}-{args.seed}{suffix}.pt"
    )
    if args.stage == "train-sae":
        adapter = load_adapter(kind, config, args.device)
        bank = activation_bank(
            adapter,
            config,
            manifest if kind == "vision" else None,
            run_dir / f"{kind}-train-bank.pt",
        )
        output = train_sae(
            bank, config, args.seed, args.device, checkpoint, relu=args.relu
        )
        output["parents"] = {k: len(v) for k, v in bank["parents"].items()}
        output["train_positions"], output["val_positions"] = (
            len(bank["train"]),
            len(bank["val"]),
        )
        return output
    if args.stage == "sae-sanity":
        from wisdom.foundation.validation import sae_sanity

        return sae_sanity(
            kind, config, manifest, run_dir.name, args.device, checkpoint, folder
        )
    if args.stage == "trace-sanity":
        from wisdom.foundation.validation import circuit_sanity

        return circuit_sanity(kind, config, manifest, args.device, folder)
    if args.stage == "collect":
        from wisdom.foundation.measure import collect

        return collect(
            kind,
            config,
            manifest,
            args.split,
            args.device,
            checkpoint,
            folder,
            args.max_items,
        )
    if args.stage == "trace":
        from wisdom.foundation.measure import trace

        return trace(
            kind, config, manifest, args.split, args.device, folder, args.max_items
        )
    if args.stage == "bo":
        from wisdom.foundation.evaluation import search

        return search(folder, config, args.seed)
    if args.stage == "evaluate":
        from wisdom.foundation.evaluation import evaluate

        return evaluate(folder, config, args.seed, args.device)
    if args.stage == "report":
        from wisdom.foundation.evaluation import report

        return report(run_dir)
    raise AssertionError(args.stage)


PROTOCOL = {
    "prepare": (
        "Parent splits can be frozen before fitting or evaluation.",
        "official source splits",
        "disjoint stable sample IDs",
    ),
    "train-sae": (
        "Sparse feature training lowers held-out reconstruction error.",
        "same initialized frozen dictionary",
        "finite reconstruction, EV, L0 and dead fraction",
    ),
    "sae-sanity": (
        "SAE hooks preserve the no-op forward and support targeted intervention.",
        "unmodified model, zero and frozen-dictionary controls",
        "finite logits and exact no-op",
    ),
    "trace-sanity": (
        "A signed graph exposes traceable pathways for an explicit benign task contrast.",
        "original model and matched random intervention",
        "tracing, serialization, nonzero intervention",
    ),
    "collect": (
        "Identical parent and edit pools support matched representation comparisons.",
        "native units and frozen SAE",
        "fixed recorded inputs and verified independent labels",
    ),
    "trace": (
        "Frozen model and target yield directed traces with tracked validity.",
        "shared clean and edited input pool",
        "persist successes and failures with finite observations",
    ),
    "bo": (
        "Validation coverage utility can be optimized with the existing BO routine.",
        "fixed defaults and equal-budget random search",
        "freeze feasible configurations before test",
    ),
    "evaluate": (
        "Feature and circuit criteria reveal held-out diversity and faults.",
        "native and random units, random edits, fixed and random-search policies",
        "report RQ estimates and uncertainty",
    ),
    "report": (
        "Logged metrics can recreate the report and figures.",
        "saved seed summaries",
        "regenerate results from saved artifacts",
    ),
}


def main():
    args = _args()
    if Path.cwd() != ROOT:
        raise SystemExit(f"Run from {ROOT}")
    branch = subprocess.check_output(
        ["git", "branch", "--show-current"], text=True
    ).strip()
    if branch != "extension/wisdom-foundation":
        raise SystemExit(
            "Switch to extension/wisdom-foundation before generating artifacts"
        )
    config = read(args.config)
    if args.profile == "smoke":
        config = deepcopy(config)
        config["training"].update(
            {"steps": 180, "train_activations": 12288, "val_activations": 2048}
        )
        config["graphs"].update(
            {"max_feature_nodes": 32, "backward_batch": 8, "min_prevalence": 1}
        )
        config["search"].update(
            {"group_size": 2, "n_init": 2, "n_iter": 2, "suite_size": 6}
        )
        config["evaluation"].update(
            {
                "rq1_examples": 6,
                "rq1_doses": [1, 2],
                "rq3_suite_size": 8,
                "replicates_per_seed": 8,
                "bootstrap_resamples": 60,
            }
        )
    run_id = args.run_id or args.profile
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", run_id):
        raise SystemExit(
            "Run ID must contain 1–64 letters, digits, underscores or hyphens"
        )
    folder = RESULTS / run_id / args.task
    hypothesis, baseline, acceptance = PROTOCOL[args.stage]
    from wisdom.foundation.data import prepare

    split_file = folder / "split.json"
    manifest = (
        read(split_file)
        if split_file.exists()
        else prepare(args.task, config, args.profile, split_file)
    )
    run = f"{args.stage}/{run_id}/{args.task}/{args.split}/{args.seed}" + (
        "/relu" if args.relu else ""
    )
    started = perf_counter()
    record = {
        "id": run,
        "hypothesis": hypothesis,
        "baseline": baseline,
        "acceptance": acceptance,
        "config": config,
        "dataset_split": manifest["sha256"],
        "device": args.device,
        "budget": {
            "max_items": args.max_items,
            "split_sizes": {s: len(v) for s, v in manifest["splits"].items()},
        },
        "command": shlex.join(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "run_cases.foundation",
                *sys.argv[1:],
            ]
        ),
        "git_revision": revision(),
        "profile": args.profile,
        "seed": args.seed,
    }
    ledger({**record, "event": "start"})
    prefix = args.stage + f"-{args.split}-{args.seed}" + ("-relu" if args.relu else "")
    try:
        metrics = _main(args, config, folder, manifest)
        result = {
            "provenance": record,
            "metrics": metrics,
            "seconds": perf_counter() - started,
        }
        path = folder / (prefix + ".json")
        json_result(path, result)
        ledger(
            {
                "id": run,
                "event": "finish",
                "exit": 0,
                "seconds": result["seconds"],
                "artifact": str(path.relative_to(ROOT)),
                "metrics": metrics,
            }
        )
        print(f"{run} complete. {path}", flush=True)
    except Exception as exc:
        ledger(
            {
                "id": run,
                "event": "finish",
                "exit": 1,
                "seconds": perf_counter() - started,
                "error": str(exc),
            }
        )
        raise


if __name__ == "__main__":
    main()
