from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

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


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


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


def load_model_and_tokenizer(model_path: str):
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
    return model, tokenizer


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
    confidence_score = _sigmoid(mean_nll_margin * 6.0)
    if confidence_score >= 0.85:
        confidence_label = "strong"
    elif confidence_score >= 0.65:
        confidence_label = "moderate"
    else:
        confidence_label = "weak"

    base_model = next((item for item in ranked if item.model_name == base_model_name), None)
    best_beats_base_by = (base_model.mean_nll - best.mean_nll) if base_model and best.model_name != base_model_name else 0.0
    weak_specificity = confidence_label == "weak" or mean_nll_margin < 0.03

    if best.model_name == base_model_name:
        verdict_label = "Probably Not In Fine-Tuning Data"
        likely_in_training = False
        verdict_reason = "The unfine-tuned base model explained the text at least as well as every adapted model."
    elif base_model is not None and best_beats_base_by < 0.03:
        verdict_label = "No Specific Fine-Tuning Signal"
        likely_in_training = False
        verdict_reason = "A fine-tuned model did not beat the base model by a meaningful loss margin."
    elif weak_specificity:
        verdict_label = "Weak Corpus Signal"
        likely_in_training = False
        verdict_reason = "One fine-tuned model was slightly better, but the gap was too small to claim specific training-set evidence."
    else:
        verdict_label = "Specific Corpus Signal"
        likely_in_training = True
        verdict_reason = f"The best fine-tuned model outperformed both the runner-up and the base model with a meaningful margin."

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
) -> ScoreReport:
    model_scores: list[ModelScore] = []
    for name, path in models.items():
        model, tokenizer = load_model_and_tokenizer(path)
        score = score_text(model, tokenizer, text)
        score.model_name = name

        if run_neighborhood_test:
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

    prediction = build_prediction_summary(model_scores, base_model_name=base_model_name)
    pairwise = compare_models(model_scores)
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
