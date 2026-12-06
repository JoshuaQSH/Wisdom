"""Frozen parent splits and verifiable tasks for the foundation-model pilot."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
from pathlib import Path
import re

from PIL import Image

from .artifacts import DATA, json_result, key, read, sha


# These identifiers are fixed before any backbone evaluation.
SYNSETS = (
    "n01440764",
    "n02085620",
    "n02099601",
    "n02123045",
    "n02391049",
    "n02690373",
    "n04273569",
    "n07749582",
)
NAMES = (
    (
        "Alice",
        "Bob",
        "Carol",
        "David",
        "Emma",
        "Frank",
        "Grace",
        "Henry",
        "Helen",
        "James",
    ),
    ("Jack", "Julia", "Kate", "Liam", "Mary", "Noah", "Oscar", "Paul", "Sophie", "Tom"),
    (
        "Amy",
        "Ben",
        "Chris",
        "Dan",
        "Emily",
        "Fred",
        "George",
        "Harry",
        "Isabel",
        "John",
        "Laura",
        "Megan",
        "Nick",
        "Olivia",
        "Peter",
        "Rose",
    ),
)
IOI = (
    "{a} and {b} walked to the {x}{sep} Then {a} handed the {y} to",
    "{a} was at the {x} with {b}{sep} Later {a} passed the {y} to",
    "{a} met {b} near the {x}{sep} Before leaving, {a} gave the {y} to",
)
PLACES = ("park", "school", "station", "store")
OBJECTS = ("book", "bag", "letter", "ticket", "key", "note")
SPLITS = ("build", "bo_val", "test")


def split_check(splits: dict[str, list[dict]]) -> None:
    """Reject duplicate parent IDs, including within each split."""
    seen: set[str] = set()
    for split, items in splits.items():
        for item in items:
            if item["id"] in seen:
                raise ValueError(f"Repeated parent {item['id']} in {split}")
            seen.add(item["id"])


def arrow_rows(path: Path) -> list[dict]:
    import pyarrow as pa

    with pa.memory_map(str(path), "r") as handle:
        return pa.ipc.open_stream(handle).read_all().to_pylist()


def articles(path: Path) -> list[tuple[int, str]]:
    """Group WikiText-2 train rows by top-level article heading."""
    import pyarrow.parquet as pq

    rows = pq.read_table(path, columns=["text"]).column("text").to_pylist()
    docs: list[tuple[int, list[str]]] = []
    for i, line in enumerate(rows):
        if not docs or re.fullmatch(r"\s*= [^=][^\n]*? =\s*", line):
            docs.append((i, []))
        if line.strip():
            docs[-1][1].append(line.strip())
    return [(i, "\n".join(lines)) for i, lines in docs if lines]


def _ranked(items, seed):
    return sorted(items, key=lambda item: key([seed, item["id"]]))


def _image_entries(root: Path, split: str, synset: str, label: int) -> list[dict]:
    return [
        {"id": f"{split}/{synset}/{p.name}", "label": label}
        for p in (root / split / synset).iterdir()
        if p.suffix.lower() in {".jpeg", ".jpg", ".png"}
    ]


def prepare(task: str, config: dict, profile: str, path: Path) -> dict:
    """Make and persist the fixed split manifest, containing parent IDs only."""
    k = config["split_seed"]
    sizes = config["sizes"][profile]
    held_out_start = config["sizes"]["smoke"]["test"] if profile == "pilot" else 0
    selected: dict[str, list[dict]] = {}
    sources: dict = {}
    if task == "sst2":
        anchor = DATA / config["datasets"]["sst2"]
        sets = {}
        seen = set()
        # Priority goes to labelled official validation. Remove any identical normalized training rows.
        for split in ("validation", "train"):
            source = anchor / f"glue-{split}.arrow"
            sources[split] = {
                "path": str(source.relative_to(DATA)),
                "sha256": sha(source),
            }
            items = []
            for i, row in enumerate(arrow_rows(source)):
                signature = " ".join(row["sentence"].lower().split())
                if signature and signature not in seen:
                    items.append({"id": f"{split}/{i}", "label": int(row["label"])})
                    seen.add(signature)
            sets[split] = _ranked(items, k)
        selected["build"] = sets["train"][: sizes["build"]]
        selected["bo_val"] = sets["train"][
            sizes["build"] : sizes["build"] + sizes["bo_val"]
        ]
        selected["test"] = sets["validation"][
            held_out_start : held_out_start + sizes["test"]
        ]
    elif task == "ioi":
        for i, split in enumerate(SPLITS):
            options = [
                {"id": f"{i}:{a}:{b}:{x}:{y}", "label": int(b > a)}
                for (a, b), x, y in product(permutations(NAMES[i], 2), PLACES, OBJECTS)
            ]
            offset = held_out_start if split == "test" else 0
            selected[split] = _ranked(options, k)[offset : offset + sizes[split]]
        sources["synthetic"] = {"templates_hash": key([IOI, NAMES, PLACES, OBJECTS])}
    elif task == "imagenet":
        img = DATA / config["datasets"]["imagenet"]
        label_file = img / "imagenet_class_index.json"
        label_map = {v[0]: int(i) for i, v in read(label_file).items()}
        selected = {split: [] for split in (*SPLITS, "sae_train", "sae_val")}
        sources["labels"] = {
            "path": str(label_file.relative_to(DATA)),
            "sha256": sha(label_file),
        }
        for i, synset in enumerate(SYNSETS):
            label = label_map[synset]
            train = _ranked(_image_entries(img, "train", synset, label), k)
            test = _ranked(_image_entries(img, "val", synset, label), k)
            n_build, n_val, n_test = [
                sizes[s] // len(SYNSETS) + int(i < sizes[s] % len(SYNSETS))
                for s in ("build", "bo_val", "test")
            ]
            selected["build"].extend(train[:n_build])
            selected["bo_val"].extend(train[n_build : n_build + n_val])
            offset = held_out_start // len(SYNSETS) + int(
                i < held_out_start % len(SYNSETS)
            )
            selected["test"].extend(test[offset : offset + n_test])
            offset = n_build + n_val
            selected["sae_train"].extend(train[offset : offset + 96])
            selected["sae_val"].extend(train[offset + 96 : offset + 108])
        selected = {split: _ranked(rows, k) for split, rows in selected.items()}
    else:
        raise ValueError(f"Unknown task {task}")
    split_check(selected)
    for split in SPLITS:
        if len(selected[split]) != sizes[split]:
            raise ValueError(f"Short {task}/{split} split")
    manifest = {
        "task": task,
        "profile": profile,
        "seed": k,
        "sources": sources,
        "splits": selected,
    }
    manifest["sha256"] = key(manifest)
    if path.exists() and read(path) != manifest:
        raise ValueError(f"Published split differs at {path}. Use another run ID.")
    json_result(path, manifest)
    return manifest


@dataclass(frozen=True)
class Example:
    id: str
    label: int
    payload: str | Path
    options: tuple[str, str] | None = None
    edits: tuple[str, ...] = ()
    category: str = ""

    def image(self) -> Image.Image:
        with Image.open(self.payload) as image:
            return image.convert("RGB")


def examples(manifest: dict, split: str, config: dict) -> list[Example]:
    """Resolve an evaluation split from its stable parent IDs."""
    task = manifest["task"]
    items = manifest["splits"][split]
    if task == "sst2":
        rows = {}
        anchor = DATA / config["datasets"]["sst2"]
        for source in {item["id"].split("/")[0] for item in items}:
            rows[source] = arrow_rows(anchor / f"glue-{source}.arrow")
        result = []
        for item in items:
            ident, label = item["id"], item["label"]
            source, idx = ident.split("/")
            sentence = rows[source][int(idx)]["sentence"].strip()
            initial = f"Review: {sentence}\nSentiment:"
            mods = (
                f"Review; {sentence}\nSentiment:",
                f"Review: {sentence}\nSentiment;",
            )
            result.append(
                Example(
                    ident, label, initial, (" negative", " positive"), mods, str(label)
                )
            )
        return result
    if task == "ioi":
        result = []
        for item in items:
            ident = item["id"]
            family, a, b, place, obj = ident.split(":")
            fmt = IOI[int(family)]
            values = {"a": a, "b": b, "x": place, "y": obj}
            first = fmt.format(**values, sep=".")
            mods = tuple(fmt.format(**values, sep=sep) for sep in (";", ","))
            result.append(
                Example(
                    ident,
                    item["label"],
                    first,
                    tuple(" " + name for name in sorted((a, b))),
                    mods,
                    place,
                )
            )
        return result
    return [
        Example(
            item["id"],
            item["label"],
            DATA / config["datasets"]["imagenet"] / item["id"],
            category=str(item["label"]),
        )
        for item in items
    ]
