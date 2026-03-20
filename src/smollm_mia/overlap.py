from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import islice
from pathlib import Path

from datasets import load_dataset

from smollm_mia.data import CorpusSpec, load_texts, normalize_text, text_hash

SMOLLM_CORPUS_DATASET = "HuggingFaceTB/smollm-corpus"
DEFAULT_SUBSETS = ("cosmopedia-v2", "fineweb-edu-dedup", "python-edu")


@dataclass
class CandidateText:
    name: str
    text: str
    full_hash: str
    windows: list[str]


@dataclass
class OverlapHit:
    candidate_name: str
    subset: str
    row_index: int
    match_type: str
    matched_text: str


@dataclass
class ScreenReport:
    dataset_name: str
    subsets_checked: list[str]
    rows_scanned: dict[str, int]
    candidate_count: int
    hits: list[OverlapHit]

    def to_dict(self) -> dict:
        return {
            "dataset_name": self.dataset_name,
            "subsets_checked": self.subsets_checked,
            "rows_scanned": self.rows_scanned,
            "candidate_count": self.candidate_count,
            "hits": [asdict(hit) for hit in self.hits],
        }


def build_windows(text: str, window_chars: int = 320, num_windows: int = 12) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []
    if len(normalized) <= window_chars:
        return [normalized]
    max_start = max(0, len(normalized) - window_chars)
    if num_windows <= 1 or max_start == 0:
        return [normalized[:window_chars]]
    starts = {int(round(index * max_start / (num_windows - 1))) for index in range(num_windows)}
    return [normalized[start : start + window_chars] for start in sorted(starts)]


def build_candidates(texts: list[str], window_chars: int = 320, num_windows: int = 12) -> list[CandidateText]:
    return [
        CandidateText(
            name=f"candidate_{index}",
            text=text,
            full_hash=text_hash(text),
            windows=build_windows(text, window_chars=window_chars, num_windows=num_windows),
        )
        for index, text in enumerate(texts, start=1)
    ]


def stream_subset(subset: str, max_rows: int | None = None):
    dataset = load_dataset(SMOLLM_CORPUS_DATASET, subset, split="train", streaming=True)
    if max_rows is None:
        return enumerate(dataset)
    return enumerate(islice(dataset, max_rows))


def screen_texts_against_smollm_corpus(
    texts: list[str],
    subsets: tuple[str, ...] = DEFAULT_SUBSETS,
    max_rows_per_subset: int | None = None,
    window_chars: int = 320,
    num_windows: int = 12,
) -> ScreenReport:
    candidates = build_candidates(texts, window_chars=window_chars, num_windows=num_windows)
    rows_scanned: dict[str, int] = {}
    hits: list[OverlapHit] = []

    for subset in subsets:
        scanned = 0
        for row_index, row in stream_subset(subset, max_rows=max_rows_per_subset):
            scanned = row_index + 1
            candidate_row = normalize_text(row.get("text", ""))
            if not candidate_row:
                continue
            candidate_hash = text_hash(candidate_row)
            for candidate in candidates:
                if candidate_hash == candidate.full_hash:
                    hits.append(
                        OverlapHit(
                            candidate_name=candidate.name,
                            subset=subset,
                            row_index=row_index,
                            match_type="exact_document_hash",
                            matched_text=candidate_row[:500],
                        )
                    )
                    continue
                for window in candidate.windows:
                    if window and window in candidate_row:
                        hits.append(
                            OverlapHit(
                                candidate_name=candidate.name,
                                subset=subset,
                                row_index=row_index,
                                match_type="exact_window_match",
                                matched_text=window[:500],
                            )
                        )
                        break
        rows_scanned[subset] = scanned

    return ScreenReport(
        dataset_name=SMOLLM_CORPUS_DATASET,
        subsets_checked=list(subsets),
        rows_scanned=rows_scanned,
        candidate_count=len(candidates),
        hits=hits,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Screen candidate fine-tuning texts against HuggingFaceTB/smollm-corpus.")
    parser.add_argument("--train-path", type=str, required=True)
    parser.add_argument("--dataset-split", type=str, default="train")
    parser.add_argument("--max-texts", type=int, default=None)
    parser.add_argument("--subset", action="append", default=None, help="Subset name in smollm-corpus, can be repeated")
    parser.add_argument("--max-rows-per-subset", type=int, default=None)
    parser.add_argument("--window-chars", type=int, default=320)
    parser.add_argument("--num-windows", type=int, default=12)
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    texts = load_texts(CorpusSpec(train_path=args.train_path, dataset_split=args.dataset_split))
    if args.max_texts is not None:
        texts = texts[: args.max_texts]
    report = screen_texts_against_smollm_corpus(
        texts=texts,
        subsets=tuple(args.subset) if args.subset else DEFAULT_SUBSETS,
        max_rows_per_subset=args.max_rows_per_subset,
        window_chars=args.window_chars,
        num_windows=args.num_windows,
    )
    payload = report.to_dict()
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
