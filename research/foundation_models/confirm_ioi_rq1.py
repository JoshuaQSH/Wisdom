"""Run the pooled-position ablation follow-up on new, locked IOI parents."""

from argparse import ArgumentParser
from itertools import permutations, product
from pathlib import Path
from shlex import join

import torch

from wisdom.foundation.adapters import choose
from wisdom.foundation.artifacts import (
    RESEARCH,
    RESULTS,
    ROOT,
    configure,
    json_result,
    key,
    ledger,
    read,
    revision,
)
from wisdom.foundation.data import NAMES, OBJECTS, PLACES, examples
from wisdom.foundation.intervene import rq1
from wisdom.foundation.sae import load_adapter
from wisdom.foundation.validation import option_ids


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    configure()
    config = read(RESEARCH / "pilot.json")
    source = RESULTS / "pilot" / "ioi"
    folder = RESULTS / "pilot" / "ioi-pooled-ablations"
    folder.mkdir(exist_ok=True)
    lock = read(source / "frozen.json")
    if lock["config_hash"] != key(config):
        raise ValueError("The pilot config differs from the original IOI lock")
    names = (
        "Andrew",
        "Benjamin",
        "Hannah",
        "Joseph",
        "Leon",
        "Mark",
        "Michael",
        "Nancy",
        "Rachel",
        "Robert",
        "Sarah",
        "Thomas",
    )
    if set(names).intersection(name for group in NAMES for name in group):
        raise ValueError("The follow-up names overlap an original split")
    candidates = [
        {"id": f"2:{a}:{b}:{place}:{obj}", "label": int(b > a)}
        for (a, b), place, obj in product(permutations(names, 2), PLACES, OBJECTS)
    ]
    count = config["evaluation"]["rq1_examples"]
    cohort = sorted(candidates, key=lambda row: key([config["split_seed"], row]))[
        :count
    ]
    manifest = {
        "task": "ioi",
        "profile": "pilot",
        "splits": {"test": cohort},
        "validation_lock": lock["sha256"],
        "position": "last non-padding token",
        "device": args.device,
    }
    manifest["sha256"] = key(manifest)
    split_path = folder / "split.json"
    if split_path.exists() and read(split_path) != manifest:
        raise ValueError("A different follow-up cohort is already locked")
    json_result(split_path, manifest)
    bank = folder / "activations-build.npz"
    if not bank.exists():
        bank.symlink_to(Path("..") / "ioi" / bank.name)
    provenance = {
        "id": "pilot/ioi/pooled-position-rq1",
        "git_revision": revision(),
        "command": join(
            [
                "uv",
                "run",
                "--no-sync",
                "python",
                "-m",
                "research.foundation_models.confirm_ioi_rq1",
                "--device",
                args.device,
            ]
        ),
        "hypothesis": "Restricting native and SAE ablations to the measured position permits norm-matched pairs and tests local rank fidelity.",
        "baseline": "equal-norm random and bottom groups on the same parent, frozen native and SAE units",
        "acceptance": "report available pairs and signed effects for both doses, retaining failures",
        "dataset_split": manifest["sha256"],
        "validation_lock": lock["sha256"],
        "budget": {"parents": count, "device": args.device},
    }
    ledger({**provenance, "event": "start"})
    try:
        adapter = load_adapter("text", config, args.device)
        rows = examples(manifest, "test", config)
        inputs, mask = adapter.encode([row.payload for row in rows], max_tokens=96)
        with torch.no_grad():
            chosen, foil = choose(
                adapter.forward(inputs, mask), option_ids(adapter, rows)
            )
        records = [
            {"parent": row.id, "chosen": a, "foil": b, "edit": None, "label": row.label}
            for row, a, b in zip(rows, chosen.tolist(), foil.tolist(), strict=True)
        ]
        del adapter, inputs, mask
        test = {
            "task": "ioi",
            "dictionary_sha256": lock["checkpoint_sha256"],
            "content_hash": key([manifest["sha256"], records]),
            "records": records,
        }
        json_result(folder / "rows-test.json", test)
        result = rq1(
            folder,
            config,
            manifest,
            lock,
            test,
            None,
            None,
            args.device,
            pooled_position_only=True,
        )
    except Exception as exc:
        ledger({**provenance, "event": "finish", "exit": 1, "error": str(exc)})
        raise
    artifact = folder / "heldout-rq1.json"
    ledger(
        {
            **provenance,
            "event": "finish",
            "exit": 0,
            "artifact": str(artifact.relative_to(ROOT)),
            "matched_pairs": len(result["rows"]),
            "unavailable_pairs": len(result["unavailable"]),
        }
    )
    print(
        f"Recorded {len(result['rows'])} matched pooled-position ablations in {artifact}"
    )


if __name__ == "__main__":
    main()
