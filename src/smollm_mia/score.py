from __future__ import annotations

import argparse
import json
import math
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Callable

import torch
from peft import AutoPeftModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer

from smollm_mia.neighbors import make_neighbors
from smollm_mia.report import (
    ModelScore,
    NeighborhoodSummary,
    PairwiseComparison,
    PredictionSummary,
    ScoreReport,
    TokenScore,
)

MODEL_CACHE_MAX_SIZE = 4
_MODEL_CACHE: OrderedDict[str, tuple[object, object]] = OrderedDict()
_MODEL_CACHE_LOCK = threading.Lock()


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _empty_device_cache() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() and hasattr(torch.mps, "empty_cache"):
        torch.mps.empty_cache()


def _evict_if_needed() -> None:
    while len(_MODEL_CACHE) > MODEL_CACHE_MAX_SIZE:
        _, (model, _) = _MODEL_CACHE.popitem(last=False)
        try:
            model.to("cpu")
        except Exception:
            pass
        del model
        _empty_device_cache()


@torch.no_grad()
def score_text(model, tokenizer, text: str) -> ModelScore:
    enc = tokenizer(text, return_tensors="pt")
    input_ids = enc["input_ids"].to(model.device)
    attention_mask = enc.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(model.device)

    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=input_ids)
    logits = outputs.logits[:, :-1, :]
    labels = input_ids[:, 1:]
    token_logprobs = torch.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1).squeeze(0)
    token_ids = labels.squeeze(0)

    token_scores = [
        TokenScore(
            position=index,
            token=tokenizer.convert_ids_to_tokens(int(token_id)),
            logprob=float(logprob.item()),
            nll=float((-logprob).item()),
        )
        for index, (token_id, logprob) in enumerate(zip(token_ids, token_logprobs, strict=False))
    ]

    mean_nll = float(outputs.loss.item())
    token_count = int(token_ids.shape[0])
    total_logprob = float(token_logprobs.sum().item())
    perplexity = float(math.exp(mean_nll))
    return ModelScore(
        model_name="",
        token_count=token_count,
        total_logprob=total_logprob,
        mean_nll=mean_nll,
        perplexity=perplexity,
        token_scores=token_scores,
    )


def load_model_and_tokenizer(model_path: str) -> tuple[object, object, bool]:
    with _MODEL_CACHE_LOCK:
        cached = _MODEL_CACHE.get(model_path)
        if cached is not None:
            _MODEL_CACHE.move_to_end(model_path)
            model, tokenizer = cached
            target_device = _best_device()
            try:
                current_device = str(model.device)
            except Exception:
                current_device = ""
            if current_device != target_device:
                model = model.to(target_device)
                model.eval()
                _MODEL_CACHE[model_path] = (model, tokenizer)
            return model, tokenizer, True

    try:
        model = AutoPeftModelForCausalLM.from_pretrained(model_path)
    except Exception:
        model = AutoModelForCausalLM.from_pretrained(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = _best_device()
    model = model.to(device)
    model.eval()
    with _MODEL_CACHE_LOCK:
        _MODEL_CACHE[model_path] = (model, tokenizer)
        _MODEL_CACHE.move_to_end(model_path)
        _evict_if_needed()
    return model, tokenizer, False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score text against multiple fine-tuned models.")
    parser.add_argument("--text", type=str, default=None)
    parser.add_argument("--text-file", type=str, default=None)
    parser.add_argument("--model", action="append", required=True, help="Format: name=path")
    parser.add_argument("--run-neighborhood-test", action="store_true")
    parser.add_argument("--num-neighbors", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-out", type=str, default=None)
    return parser.parse_args()


def read_text(args: argparse.Namespace) -> str:
    if args.text:
        return args.text
    if args.text_file:
        return Path(args.text_file).read_text(encoding="utf-8")
    raise ValueError("Provide --text or --text-file")


def build_prediction_summary(model_scores: list[ModelScore], base_model_name: str = "base_model") -> PredictionSummary:
    ranked = sorted(model_scores, key=lambda item: item.total_logprob, reverse=True)
    best = ranked[0]
    runner_up = ranked[1] if len(ranked) > 1 else None
    logprob_margin = best.total_logprob - (runner_up.total_logprob if runner_up else best.total_logprob)
    mean_nll_margin = (runner_up.mean_nll - best.mean_nll) if runner_up else 0.0

    base_model = next((item for item in ranked if item.model_name == base_model_name), None)
    best_beats_base_by = (base_model.mean_nll - best.mean_nll) if base_model and best.model_name != base_model_name else 0.0
    best_neighborhood_gap = best.neighborhood.gap_vs_original_nll if best.neighborhood is not None else None
    token_count = best.token_count
    short_text = token_count < 32
    medium_length_text = token_count >= 48
    strong_length_text = token_count >= 80
    weak_neighborhood = best_neighborhood_gap is not None and best_neighborhood_gap < 0.08
    moderate_neighborhood = best_neighborhood_gap is None or best_neighborhood_gap >= 0.08
    strong_neighborhood = best_neighborhood_gap is not None and best_neighborhood_gap >= 0.16
    specific_margin_threshold = 0.45 if best_neighborhood_gap is not None else 0.65
    effective_margin = min(mean_nll_margin, best_beats_base_by) if best.model_name != base_model_name else 0.0
    confidence_inputs = [max(0.0, effective_margin)]
    if best_neighborhood_gap is not None:
        confidence_inputs.append(max(0.0, best_neighborhood_gap) * 2.0)
    confidence_inputs.append(min(1.0, token_count / 80.0))
    confidence_score = _sigmoid(sum(confidence_inputs) - 1.5)

    if strong_length_text and strong_neighborhood and effective_margin >= 0.75:
        confidence_label = "strong"
    elif medium_length_text and moderate_neighborhood and effective_margin >= 0.45:
        confidence_label = "moderate"
    else:
        confidence_label = "weak"

    if best.model_name == base_model_name:
        verdict_label = "Probably Not In Fine-Tuning Data"
        likely_in_training = False
        verdict_reason = "The unfine-tuned base model explained the text at least as well as every adapted model."
    elif short_text:
        verdict_label = "No Specific Fine-Tuning Signal"
        likely_in_training = False
        verdict_reason = "The passage is too short for a reliable corpus-level attribution, so small score gaps should not be over-interpreted."
    elif base_model is not None and best_beats_base_by < 0.25:
        verdict_label = "No Specific Fine-Tuning Signal"
        likely_in_training = False
        verdict_reason = "A fine-tuned model was only slightly better than the base model, so this could still be generic language fit rather than corpus-specific evidence."
    elif weak_neighborhood:
        verdict_label = "No Specific Fine-Tuning Signal"
        likely_in_training = False
        verdict_reason = "Small edits to the passage scored almost as well as the original, which looks more like general style fit than memorized or corpus-specific wording."
    elif effective_margin < specific_margin_threshold:
        verdict_label = "Weak Corpus Signal"
        likely_in_training = False
        verdict_reason = "One fine-tuned model was the closest match, but it did not beat both the base model and the next-best corpus by a large enough margin."
    else:
        verdict_label = "Specific Corpus Signal"
        likely_in_training = True
        verdict_reason = "The best fine-tuned model beat both the base model and the next-best corpus by a substantial margin."

    return PredictionSummary(
        predicted_model=best.model_name,
        runner_up_model=runner_up.model_name if runner_up else None,
        verdict_label=verdict_label,
        likely_in_training=likely_in_training,
        verdict_reason=verdict_reason,
        confidence_label=confidence_label,
        confidence_score=confidence_score,
        mean_nll_margin=mean_nll_margin,
        logprob_margin=logprob_margin,
        best_beats_base_by=best_beats_base_by,
        best_neighborhood_gap=best_neighborhood_gap,
        token_count=token_count,
    )


def compare_models(model_scores: list[ModelScore]) -> list[PairwiseComparison]:
    pairwise: list[PairwiseComparison] = []
    ranked = sorted(model_scores, key=lambda item: item.total_logprob, reverse=True)
    for left_index, left in enumerate(ranked):
        for right in ranked[left_index + 1 :]:
            pairwise.append(
                PairwiseComparison(
                    better_model=left.model_name,
                    worse_model=right.model_name,
                    logprob_margin=left.total_logprob - right.total_logprob,
                    mean_nll_margin=right.mean_nll - left.mean_nll,
                )
            )
    return pairwise


def score_models(
    text: str,
    models: dict[str, str],
    run_neighborhood_test: bool = False,
    num_neighbors: int = 6,
    seed: int = 0,
    base_model_name: str = "base_model",
    progress_callback: Callable[[float, str], None] | None = None,
) -> ScoreReport:
    model_scores: list[ModelScore] = []
    total_models = max(1, len(models))
    for index, (name, path) in enumerate(models.items(), start=1):
        base_fraction = (index - 1) / total_models
        if progress_callback is not None:
            progress_callback(base_fraction, f"[{index}/{total_models}] Loading {name}")
        model, tokenizer, from_cache = load_model_and_tokenizer(path)
        if progress_callback is not None:
            action = "Reusing cached model for" if from_cache else "Scoring"
            progress_callback(min(0.98, base_fraction + (0.35 / total_models)), f"[{index}/{total_models}] {action} {name}")
        score = score_text(model, tokenizer, text)
        score.model_name = name

        if run_neighborhood_test:
            if progress_callback is not None:
                progress_callback(
                    min(0.98, base_fraction + (0.7 / total_models)),
                    f"[{index}/{total_models}] Running neighborhood test for {name}",
                )
            neighbors = make_neighbors(text, num_neighbors, seed=seed)
            neighbor_nlls = [score_text(model, tokenizer, neighbor).mean_nll for neighbor in neighbors]
            score.neighborhood = NeighborhoodSummary(
                sample_count=len(neighbors),
                mean_neighbor_nll=float(sum(neighbor_nlls) / len(neighbor_nlls)) if neighbor_nlls else score.mean_nll,
                gap_vs_original_nll=float(sum(neighbor_nlls) / len(neighbor_nlls) - score.mean_nll)
                if neighbor_nlls
                else 0.0,
                examples=neighbors[:3],
            )

        model_scores.append(score)
        if progress_callback is not None:
            progress_callback(index / total_models, f"[{index}/{total_models}] Finished {name}")

    prediction = build_prediction_summary(model_scores, base_model_name=base_model_name)
    pairwise = compare_models(model_scores)
    if progress_callback is not None:
        progress_callback(1.0, "Analysis finished")
    return ScoreReport(text=text, prediction=prediction, model_scores=model_scores, pairwise=pairwise)


def main() -> None:
    args = parse_args()
    text = read_text(args)
    models = {}
    for item in args.model:
        if "=" not in item:
            raise ValueError(f"Invalid --model entry: {item}. Expected name=path")
        name, path = item.split("=", 1)
        models[name] = path

    report = score_models(
        text=text,
        models=models,
        run_neighborhood_test=args.run_neighborhood_test,
        num_neighbors=args.num_neighbors,
        seed=args.seed,
    )
    payload = report.to_dict()

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote report to {args.json_out}")


if __name__ == "__main__":
    main()
