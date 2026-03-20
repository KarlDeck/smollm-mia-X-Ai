from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class TokenScore:
    position: int
    token: str
    logprob: float
    nll: float


@dataclass
class NeighborhoodSummary:
    sample_count: int
    mean_neighbor_nll: float
    gap_vs_original_nll: float
    examples: list[str]


@dataclass
class ModelScore:
    model_name: str
    token_count: int
    total_logprob: float
    mean_nll: float
    perplexity: float
    token_scores: list[TokenScore]
    neighborhood: NeighborhoodSummary | None = None


@dataclass
class PairwiseComparison:
    better_model: str
    worse_model: str
    logprob_margin: float
    mean_nll_margin: float


@dataclass
class PredictionSummary:
    predicted_model: str
    runner_up_model: str | None
    verdict_label: str
    likely_in_training: bool
    verdict_reason: str
    confidence_label: str
    confidence_score: float
    mean_nll_margin: float
    logprob_margin: float
    best_beats_base_by: float
    best_neighborhood_gap: float | None
    token_count: int


@dataclass
class ScoreReport:
    text: str
    prediction: PredictionSummary
    model_scores: list[ModelScore]
    pairwise: list[PairwiseComparison]

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "prediction": asdict(self.prediction),
            "model_scores": [asdict(s) for s in self.model_scores],
            "pairwise": [asdict(p) for p in self.pairwise],
        }
