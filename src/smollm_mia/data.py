from __future__ import annotations

import hashlib
import random
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from datasets import Dataset, load_dataset
from transformers import AutoTokenizer


@dataclass
class CorpusSpec:
    train_path: str | None = None
    dataset_name: str | None = None
    dataset_config: str | None = None
    dataset_split: str = "train"
    text_column: str = "text"


@dataclass
class CorpusBundle:
    name: str
    source: dict[str, str | None]
    all_texts: list[str]
    train_texts: list[str]
    holdout_texts: list[str]
    probe_texts: list[str]
    hashes: dict[str, list[str]]

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["counts"] = {
            "all": len(self.all_texts),
            "train": len(self.train_texts),
            "holdout": len(self.holdout_texts),
            "probe": len(self.probe_texts),
        }
        return payload


def _read_text_files(path: Path) -> list[str]:
    if path.is_file():
        return [path.read_text(encoding="utf-8")]
    files = sorted(path.rglob("*.txt"))
    if not files:
        raise FileNotFoundError(f"No .txt files found under {path}")
    return [f.read_text(encoding="utf-8") for f in files]


def normalize_text(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.strip().splitlines()).strip()


def _split_into_sentences(text: str) -> list[str]:
    text = normalize_text(text)
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [part.strip() for part in parts if part.strip()]


def expand_texts_to_samples(
    texts: Iterable[str],
    min_samples: int = 3,
    target_chars: int = 700,
    min_chars: int = 160,
) -> list[str]:
    expanded: list[str] = []
    for raw_text in texts:
        text = normalize_text(raw_text)
        if not text:
            continue

        paragraphs = [segment.strip() for segment in re.split(r"\n\s*\n+", text) if segment.strip()]
        paragraph_chunks = [segment for segment in paragraphs if len(segment) >= min_chars]
        if len(paragraph_chunks) >= min_samples:
            expanded.extend(paragraph_chunks)
            continue

        sentences = _split_into_sentences(text)
        if len(sentences) >= 2:
            if len(text) < target_chars:
                expanded.extend(sentences)
                continue
            buffer: list[str] = []
            for sentence in sentences:
                candidate = " ".join(buffer + [sentence]).strip()
                if buffer and len(candidate) >= target_chars:
                    expanded.append(" ".join(buffer).strip())
                    buffer = [sentence]
                else:
                    buffer.append(sentence)
            if buffer:
                expanded.append(" ".join(buffer).strip())
        else:
            expanded.append(text)

    cleaned = [normalize_text(sample) for sample in expanded if normalize_text(sample)]
    if len(cleaned) >= min_samples:
        return cleaned

    fallback: list[str] = []
    for text in cleaned:
        if len(text) <= min_chars:
            fallback.append(text)
            continue
        step = max(min_chars, target_chars // 2)
        window = max(min_chars, target_chars)
        for start in range(0, len(text), step):
            chunk = text[start : start + window].strip()
            if len(chunk) >= min_chars:
                fallback.append(chunk)
    if fallback:
        return fallback
    return cleaned


def text_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def load_texts(spec: CorpusSpec) -> list[str]:
    if spec.train_path:
        texts = _read_text_files(Path(spec.train_path))
    elif spec.dataset_name:
        ds = load_dataset(spec.dataset_name, spec.dataset_config, split=spec.dataset_split)
        column = spec.text_column
        texts = [row[column] for row in ds if row.get(column)]
    else:
        raise ValueError("Either train_path or dataset_name must be provided.")

    cleaned = [normalize_text(text) for text in texts]
    return expand_texts_to_samples([text for text in cleaned if text])


def dedupe_texts(texts: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique_texts: list[str] = []
    for text in texts:
        digest = text_hash(text)
        if digest in seen:
            continue
        seen.add(digest)
        unique_texts.append(text)
    return unique_texts


def _slice_counts(total: int, train_fraction: float, holdout_fraction: float) -> tuple[int, int]:
    if total <= 2:
        train_count = max(1, total - 1)
        return train_count, total - train_count

    train_count = max(1, int(round(total * train_fraction)))
    holdout_count = max(1, int(round(total * holdout_fraction)))
    if train_count + holdout_count >= total:
        overflow = train_count + holdout_count - total + 1
        holdout_count = max(1, holdout_count - overflow)
    return train_count, holdout_count


def build_corpus_bundle(
    name: str,
    spec: CorpusSpec,
    train_fraction: float = 0.7,
    holdout_fraction: float = 0.15,
    seed: int = 0,
    max_texts: int | None = None,
) -> CorpusBundle:
    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")
    if not 0 <= holdout_fraction < 1:
        raise ValueError("holdout_fraction must be between 0 and 1.")
    if train_fraction + holdout_fraction >= 1:
        raise ValueError("train_fraction + holdout_fraction must be less than 1.")

    texts = dedupe_texts(load_texts(spec))
    if max_texts is not None:
        texts = texts[:max_texts]
    if len(texts) < 2:
        raise ValueError(
            f"Corpus '{name}' needs at least 2 distinct text samples after cleaning for train/holdout splits."
        )

    rng = random.Random(seed)
    shuffled = texts[:]
    rng.shuffle(shuffled)

    train_count, holdout_count = _slice_counts(len(shuffled), train_fraction, holdout_fraction)
    train_texts = shuffled[:train_count]
    holdout_texts = shuffled[train_count : train_count + holdout_count]
    probe_texts = shuffled[train_count + holdout_count :]

    if not probe_texts and len(holdout_texts) > 1:
        probe_texts = [holdout_texts[-1]]
        holdout_texts = holdout_texts[:-1]
    elif not probe_texts and len(train_texts) > 1:
        probe_texts = [train_texts[-1]]
        train_texts = train_texts[:-1]

    splits = {
        "all_texts": shuffled,
        "train_texts": train_texts,
        "holdout_texts": holdout_texts,
        "probe_texts": probe_texts,
    }
    hashes = {key.replace("_texts", ""): [text_hash(text) for text in values] for key, values in splits.items()}

    return CorpusBundle(
        name=name,
        source={
            "train_path": spec.train_path,
            "dataset_name": spec.dataset_name,
            "dataset_config": spec.dataset_config,
            "dataset_split": spec.dataset_split,
            "text_column": spec.text_column,
        },
        all_texts=shuffled,
        train_texts=train_texts,
        holdout_texts=holdout_texts,
        probe_texts=probe_texts,
        hashes=hashes,
    )


def dataset_from_texts(texts: Iterable[str]) -> Dataset:
    cleaned = [normalize_text(text) for text in texts]
    cleaned = [text for text in cleaned if text]
    return Dataset.from_dict({"text": cleaned})


def load_text_dataset(spec: CorpusSpec) -> Dataset:
    return dataset_from_texts(load_texts(spec))


def tokenize_and_chunk(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    block_size: int,
) -> Dataset:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, list[list[int]]]:
        return tokenizer(batch["text"])

    tokenized = dataset.map(tokenize_batch, batched=True, remove_columns=dataset.column_names)

    def group_texts(examples: dict[str, list[list[int]]]) -> dict[str, list[list[int]]]:
        concatenated = {k: sum(examples[k], []) for k in examples.keys()}
        total_length = len(concatenated["input_ids"])
        if total_length == 0:
            return {"input_ids": [], "attention_mask": [], "labels": []}
        if total_length > block_size:
            total_length = (total_length // block_size) * block_size or total_length
        result = {
            k: [t[i : i + block_size] for i in range(0, total_length, block_size)]
            for k, t in concatenated.items()
        }
        result["labels"] = result["input_ids"].copy()
        return result

    lm_dataset = tokenized.map(group_texts, batched=True)
    return lm_dataset
