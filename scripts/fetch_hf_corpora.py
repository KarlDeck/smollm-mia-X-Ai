from __future__ import annotations

import json
import re
from pathlib import Path

from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "hf"


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_") or "sample"


def write_manifest(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "manifest.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def fetch_harry_potter() -> None:
    dataset_id = "elricwan/HarryPotter"
    output_dir = DATA_DIR / "harry_potter"
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_id, split="train")

    books = []
    for row in ds:
        filename = slugify(row["filename"]) + ".txt"
        path = output_dir / filename
        path.write_text(row["content"], encoding="utf-8")
        books.append({"filename": row["filename"], "local_path": str(path.relative_to(ROOT))})

    write_manifest(
        output_dir,
        {
            "dataset_id": dataset_id,
            "records": len(ds),
            "files": books,
            "note": "Contains the Harry Potter book texts. This is technically usable for experiments but not a rights-clean stakeholder dataset.",
        },
    )


def fetch_grimm_like_fairy_tales() -> None:
    dataset_id = "vicclab/fairy_tales"
    output_dir = DATA_DIR / "grimm_fairy_tales"
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(dataset_id, split="train")

    texts = []
    for row in ds:
        text = row.get("text", "").strip()
        if text:
            texts.append(text)

    corpus_path = output_dir / "corpus.txt"
    corpus_path.write_text("\n\n".join(texts), encoding="utf-8")
    write_manifest(
        output_dir,
        {
            "dataset_id": dataset_id,
            "records": len(ds),
            "output_file": str(corpus_path.relative_to(ROOT)),
            "note": (
                "This Hugging Face dataset is a concatenated fairy-tale collection. "
                "Its card explicitly lists Project Gutenberg text 2591 among the sources, which is Grimm's Fairy Tales."
            ),
        },
    )


def main() -> None:
    fetch_harry_potter()
    fetch_grimm_like_fairy_tales()
    print("Downloaded corpora into data/hf/")


if __name__ == "__main__":
    main()
