from __future__ import annotations

import argparse
import json
import os
import re
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

import uvicorn
from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset_builder
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from huggingface_hub import HfApi
from pydantic import BaseModel, Field

from smollm_mia.score import score_models
from smollm_mia.train import BASE_MODEL, FineTuneConfig, prepare_corpus_bundle, train_corpus_model
from smollm_mia.data import CorpusSpec

APP_TITLE = "Training Data Detection Lab"
ROOT_DIR = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = ROOT_DIR / "outputs"
WEB_DIR = Path(__file__).with_name("web")

SUGGESTED_BASE_MODELS = [
    {
        "id": "HuggingFaceTB/SmolLM-135M",
        "label": "SmolLM-135M",
        "description": "Recommended default for this project. Small enough to fine-tune locally.",
    },
    {
        "id": "distilgpt2",
        "label": "DistilGPT-2",
        "description": "Very lightweight fallback for quick UI smoke-tests.",
    },
    {
        "id": "openai-community/gpt2",
        "label": "GPT-2",
        "description": "Classic causal LM baseline when you want a slightly larger comparison model.",
    },
]

SUGGESTED_CORPORA = [
    {
        "label": "Grimm-like fairy tales",
        "name": "grimm_fairy_tales",
        "source_type": "dataset",
        "dataset_name": "vicclab/fairy_tales",
        "dataset_config": None,
        "dataset_split": "train",
        "text_column": "text",
        "description": "Open fairy-tale collection that works well for literature-style experiments.",
        "caution": "",
    },
    {
        "label": "Harry Potter",
        "name": "harry_potter",
        "source_type": "dataset",
        "dataset_name": "elricwan/HarryPotter",
        "dataset_config": None,
        "dataset_split": "train",
        "text_column": "content",
        "description": "Easy benchmark corpus for strong stylistic separation.",
        "caution": "Not rights-clean for stakeholder-facing demos.",
    },
]

SHARED_DEMO_MODELS = [
    {
        "id": "shared:kadeck/harry_potter_1Epoch",
        "display_name": "Harry Potter Demo Adapter",
        "path": "kadeck/harry_potter_1Epoch",
        "relative_path": "kadeck/harry_potter_1Epoch",
        "base_model": BASE_MODEL,
        "source": {
            "dataset_name": "elricwan/HarryPotter",
            "dataset_split": "train",
            "text_column": "content",
        },
        "counts": {},
        "metrics": {
            "train_loss": None,
            "eval_loss": None,
            "runtime_seconds": None,
            "samples_per_second": None,
        },
        "loss_summary": {"latest_train_loss": None, "latest_eval_loss": None},
        "loss_history": [],
        "early_stopping_triggered": False,
        "config": {"epochs": 1, "block_size": 128, "batch_size": None, "gradient_accumulation_steps": None, "max_texts": None},
        "updated_at": 0,
        "is_local": False,
        "is_shared_demo": True,
        "repo_url": "https://huggingface.co/kadeck/harry_potter_1Epoch",
        "description": "Remote demo adapter uploaded for quick testing without local training.",
    },
    {
        "id": "shared:kadeck/grimm_fairy_tales_1Epoch",
        "display_name": "Grimm Fairy Tales Demo Adapter",
        "path": "kadeck/grimm_fairy_tales_1Epoch",
        "relative_path": "kadeck/grimm_fairy_tales_1Epoch",
        "base_model": BASE_MODEL,
        "source": {
            "dataset_name": "vicclab/fairy_tales",
            "dataset_split": "train",
            "text_column": "text",
        },
        "counts": {},
        "metrics": {
            "train_loss": None,
            "eval_loss": None,
            "runtime_seconds": None,
            "samples_per_second": None,
        },
        "loss_summary": {"latest_train_loss": None, "latest_eval_loss": None},
        "loss_history": [],
        "early_stopping_triggered": False,
        "config": {"epochs": 1, "block_size": 128, "batch_size": None, "gradient_accumulation_steps": None, "max_texts": None},
        "updated_at": 0,
        "is_local": False,
        "is_shared_demo": True,
        "repo_url": "https://huggingface.co/kadeck/grimm_fairy_tales_1Epoch",
        "description": "Remote demo adapter uploaded for quick testing without local training.",
    },
]

TRAINING_PROFILES: dict[str, dict[str, Any]] = {
    "quick_check": {
        "label": "Quick check",
        "description": "Fast smoke-test for your setup and UI flow.",
        "settings": {
            "num_train_epochs": 1.0,
            "block_size": 128,
            "learning_rate": 2e-4,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 2,
            "max_texts": 500,
            "logging_steps": 5,
            "save_steps": 50,
            "train_fraction": 0.7,
            "holdout_fraction": 0.15,
            "early_stopping_enabled": True,
            "early_stopping_patience": 2,
            "early_stopping_min_delta": 0.01,
        },
    },
    "research_default": {
        "label": "Research default",
        "description": "Balanced starting point for Apple Silicon and other local machines.",
        "settings": {
            "num_train_epochs": 3.0,
            "block_size": 128,
            "learning_rate": 2e-4,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "max_texts": 2000,
            "logging_steps": 10,
            "save_steps": 100,
            "train_fraction": 0.7,
            "holdout_fraction": 0.15,
            "early_stopping_enabled": True,
            "early_stopping_patience": 3,
            "early_stopping_min_delta": 0.01,
        },
    },
    "full_corpus": {
        "label": "Full corpus",
        "description": "Use the entire selected dataset. Slow, but closer to a serious study run.",
        "settings": {
            "num_train_epochs": 4.0,
            "block_size": 128,
            "learning_rate": 2e-4,
            "per_device_train_batch_size": 2,
            "gradient_accumulation_steps": 4,
            "max_texts": None,
            "logging_steps": 10,
            "save_steps": 100,
            "train_fraction": 0.7,
            "holdout_fraction": 0.15,
            "early_stopping_enabled": True,
            "early_stopping_patience": 4,
            "early_stopping_min_delta": 0.005,
        },
    },
}

DEFAULT_PROFILE_ID = "research_default"
TEXT_COLUMN_HINTS = ("text", "content", "body", "document", "story", "article", "raw_text")

STATE_LOCK = threading.Lock()
TRAINING_LOCK = threading.Lock()
APP_STATE: dict[str, Any] = {
    "active_job_id": None,
    "jobs": {},
    "active_analysis_job_id": None,
    "analysis_jobs": {},
}


class CorpusSelection(BaseModel):
    name: str
    source_type: str = "dataset"
    dataset_name: str | None = None
    dataset_config: str | None = None
    dataset_split: str = "train"
    text_column: str = "text"
    train_path: str | None = None
    description: str | None = None
    caution: str | None = None


class TrainingSettings(BaseModel):
    num_train_epochs: float = 3.0
    block_size: int = 128
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    max_texts: int | None = 2000
    logging_steps: int = 10
    save_steps: int = 100
    train_fraction: float = 0.7
    holdout_fraction: float = 0.15
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    weight_decay: float = 0.01
    warmup_ratio: float = 0.03
    seed: int = 0
    early_stopping_enabled: bool = True
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.01


class TrainRequest(BaseModel):
    base_model: str = BASE_MODEL
    profile_id: str = DEFAULT_PROFILE_ID
    corpora: list[CorpusSelection] = Field(default_factory=list)
    settings: TrainingSettings = Field(default_factory=TrainingSettings)


class AnalyzeRequest(BaseModel):
    text: str
    model_ids: list[str] = Field(default_factory=list)
    include_base_model: bool = True
    run_neighborhood_test: bool = True
    num_neighbors: int = 6


class UploadRequest(BaseModel):
    model_id: str
    repo_id: str
    private: bool = False
    token: str | None = None
    commit_message: str = "Upload LoRA adapter from Training Data Detection Lab"


def slugify(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return cleaned or "corpus"


def hf_api(token: str | None = None) -> HfApi:
    return HfApi(token=token or os.getenv("HF_TOKEN"))


def bootstrap_payload() -> dict[str, Any]:
    return {
        "title": APP_TITLE,
        "default_base_model": BASE_MODEL,
        "default_profile_id": DEFAULT_PROFILE_ID,
        "suggested_base_models": SUGGESTED_BASE_MODELS,
        "suggested_corpora": SUGGESTED_CORPORA,
        "training_profiles": [
            {"id": profile_id, "label": profile["label"], "description": profile["description"], "settings": profile["settings"]}
            for profile_id, profile in TRAINING_PROFILES.items()
        ],
        "active_job": get_active_job(),
        "active_analysis_job": get_active_analysis_job(),
    }


def load_json(path: Path) -> dict[str, Any] | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def summarize_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    def maybe_float(key: str) -> float | None:
        value = metrics.get(key)
        return float(value) if isinstance(value, (int, float)) else None

    return {
        "train_loss": maybe_float("train_loss"),
        "eval_loss": maybe_float("eval_eval_loss") or maybe_float("eval_loss"),
        "runtime_seconds": maybe_float("train_runtime"),
        "samples_per_second": maybe_float("train_samples_per_second"),
    }


def latest_loss_summary(loss_history: list[dict[str, Any]]) -> dict[str, float | None]:
    latest_train = next((entry for entry in reversed(loss_history) if "loss" in entry), None)
    latest_eval = next((entry for entry in reversed(loss_history) if "eval_loss" in entry), None)
    return {
        "latest_train_loss": float(latest_train["loss"]) if latest_train else None,
        "latest_eval_loss": float(latest_eval["eval_loss"]) if latest_eval else None,
    }


def local_trained_models() -> list[dict[str, Any]]:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    items: list[dict[str, Any]] = []
    for output_dir in sorted((path for path in OUTPUTS_DIR.iterdir() if path.is_dir()), key=lambda item: item.stat().st_mtime, reverse=True):
        metadata_path = output_dir / "training_run.json"
        metadata = load_json(metadata_path) if metadata_path.exists() else None
        adapter_exists = (output_dir / "adapter_model.safetensors").exists()
        if not metadata and not adapter_exists:
            continue

        config = metadata.get("config", {}) if metadata else {}
        corpus = metadata.get("corpus", {}) if metadata else {}
        counts = corpus.get("counts", {}) if isinstance(corpus, dict) else {}
        metrics = summarize_metrics(metadata.get("metrics", {}) if metadata else {})
        loss_history = metadata.get("loss_history", []) if metadata else []
        item = {
            "id": output_dir.name,
            "display_name": metadata.get("corpus_name", output_dir.name.replace("_", " ")) if metadata else output_dir.name,
            "path": str(output_dir),
            "relative_path": str(output_dir.relative_to(ROOT_DIR)),
            "base_model": metadata.get("base_model", BASE_MODEL) if metadata else BASE_MODEL,
            "source": corpus.get("source", {}) if isinstance(corpus, dict) else {},
            "counts": counts,
            "metrics": metrics,
            "loss_summary": latest_loss_summary(loss_history),
            "loss_history": loss_history,
            "early_stopping_triggered": bool(metadata.get("early_stopping_triggered")) if metadata else False,
            "config": {
                "epochs": config.get("num_train_epochs"),
                "block_size": config.get("block_size"),
                "batch_size": config.get("per_device_train_batch_size"),
                "gradient_accumulation_steps": config.get("gradient_accumulation_steps"),
                "max_texts": config.get("max_texts"),
            },
            "updated_at": int(output_dir.stat().st_mtime),
            "is_local": True,
            "is_shared_demo": False,
            "repo_url": None,
            "description": None,
        }
        items.append(item)
    return items


def scan_trained_models() -> list[dict[str, Any]]:
    local_items = local_trained_models()
    return [*local_items, *SHARED_DEMO_MODELS]


def get_model_map() -> dict[str, dict[str, Any]]:
    return {item["id"]: item for item in scan_trained_models()}


def get_active_job() -> dict[str, Any] | None:
    with STATE_LOCK:
        active_job_id = APP_STATE.get("active_job_id")
        if not active_job_id:
            return None
        job = APP_STATE["jobs"].get(active_job_id)
        return dict(job) if job else None


def get_active_analysis_job() -> dict[str, Any] | None:
    with STATE_LOCK:
        active_job_id = APP_STATE.get("active_analysis_job_id")
        if not active_job_id:
            return None
        job = APP_STATE["analysis_jobs"].get(active_job_id)
        return dict(job) if job else None


def get_job_snapshot(job_id: str) -> dict[str, Any] | None:
    with STATE_LOCK:
        job = APP_STATE["jobs"].get(job_id)
        return dict(job) if job else None


def get_analysis_job_snapshot(job_id: str) -> dict[str, Any] | None:
    with STATE_LOCK:
        job = APP_STATE["analysis_jobs"].get(job_id)
        return dict(job) if job else None


def job_pause_requested(job_id: str) -> bool:
    with STATE_LOCK:
        job = APP_STATE["jobs"].get(job_id)
        return bool(job and job.get("pause_requested"))


def job_stop_requested(job_id: str) -> bool:
    with STATE_LOCK:
        job = APP_STATE["jobs"].get(job_id)
        return bool(job and job.get("stop_requested"))


def create_analysis_job(request: AnalyzeRequest) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "status": "queued",
        "message": "Waiting to start analysis",
        "created_at": time.time(),
        "updated_at": time.time(),
        "progress": 0.0,
        "model_ids": list(request.model_ids),
        "include_base_model": request.include_base_model,
        "run_neighborhood_test": request.run_neighborhood_test,
        "num_neighbors": request.num_neighbors,
        "result": None,
        "error": None,
    }
    with STATE_LOCK:
        APP_STATE["analysis_jobs"][job_id] = job
        APP_STATE["active_analysis_job_id"] = job_id
    return job


def update_analysis_job(job_id: str, **updates: Any) -> None:
    with STATE_LOCK:
        job = APP_STATE["analysis_jobs"].get(job_id)
        if not job:
            return
        job.update(updates)
        job["updated_at"] = time.time()


def finish_analysis_job(job_id: str, status: str, message: str, result: dict[str, Any] | None = None, error: str | None = None) -> None:
    with STATE_LOCK:
        job = APP_STATE["analysis_jobs"].get(job_id)
        if not job:
            return
        job["status"] = status
        job["message"] = message
        job["result"] = result
        job["error"] = error
        job["progress"] = 1.0 if status == "completed" else job.get("progress", 0.0)
        job["updated_at"] = time.time()
        if APP_STATE.get("active_analysis_job_id") == job_id:
            APP_STATE["active_analysis_job_id"] = None


def create_job(base_model: str, corpora: list[CorpusSelection], settings: TrainingSettings, profile_id: str) -> dict[str, Any]:
    job_id = uuid.uuid4().hex[:10]
    job = {
        "id": job_id,
        "status": "queued",
        "message": "Waiting to start",
        "created_at": time.time(),
        "updated_at": time.time(),
        "base_model": base_model,
        "profile_id": profile_id,
        "settings": settings.model_dump(),
        "corpora": [corpus.model_dump() for corpus in corpora],
        "models_total": len(corpora),
        "models_completed": 0,
        "progress": 0.0,
        "current_model": None,
        "current_model_progress": 0.0,
        "loss_history": {},
        "reports": [],
        "error": None,
        "pause_requested": False,
        "stop_requested": False,
    }
    with STATE_LOCK:
        APP_STATE["jobs"][job_id] = job
        APP_STATE["active_job_id"] = job_id
    return job


def update_job(job_id: str, **updates: Any) -> None:
    with STATE_LOCK:
        job = APP_STATE["jobs"].get(job_id)
        if not job:
            return
        job.update(updates)
        job["updated_at"] = time.time()


def append_job_report(job_id: str, report: dict[str, Any]) -> None:
    with STATE_LOCK:
        job = APP_STATE["jobs"].get(job_id)
        if not job:
            return
        job["reports"] = [*job.get("reports", []), report]
        job["updated_at"] = time.time()


def append_loss_point(job_id: str, corpus_name: str, record: dict[str, Any]) -> None:
    with STATE_LOCK:
        job = APP_STATE["jobs"].get(job_id)
        if not job:
            return
        job.setdefault("loss_history", {}).setdefault(corpus_name, []).append(record)
        job["updated_at"] = time.time()


def finish_job(job_id: str, status: str, message: str, error: str | None = None) -> None:
    with STATE_LOCK:
        job = APP_STATE["jobs"].get(job_id)
        if not job:
            return
        job["status"] = status
        job["message"] = message
        job["error"] = error
        job["progress"] = 1.0 if status == "completed" else job.get("progress", 0.0)
        job["pause_requested"] = False
        job["updated_at"] = time.time()
        if APP_STATE.get("active_job_id") == job_id:
            APP_STATE["active_job_id"] = None


def choose_training_settings(profile_id: str, request_settings: TrainingSettings) -> TrainingSettings:
    profile = TRAINING_PROFILES.get(profile_id, TRAINING_PROFILES[DEFAULT_PROFILE_ID])
    merged = {**profile["settings"], **request_settings.model_dump(exclude_unset=True)}
    return TrainingSettings(**merged)


def next_output_dir(name: str) -> Path:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    slug = slugify(name)
    candidate = OUTPUTS_DIR / slug
    if not candidate.exists():
        return candidate
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    return OUTPUTS_DIR / f"{slug}_{timestamp}"


def dataset_summary(spec: CorpusSelection) -> str:
    if spec.source_type == "dataset":
        config = f" / {spec.dataset_config}" if spec.dataset_config else ""
        return f"{spec.dataset_name}{config} [{spec.dataset_split}]"
    return spec.train_path or "local text files"


def run_training_job(job_id: str, base_model: str, corpora: list[CorpusSelection], settings: TrainingSettings, profile_id: str) -> None:
    with TRAINING_LOCK:
        try:
            update_job(job_id, status="running", message="Preparing training run")
            total = max(1, len(corpora))
            for index, corpus in enumerate(corpora, start=1):
                if job_stop_requested(job_id):
                    finish_job(job_id, status="stopped", message="Training stopped before the next corpus started")
                    return

                output_dir = next_output_dir(corpus.name)
                update_job(
                    job_id,
                    current_model=corpus.name,
                    current_model_progress=0.0,
                    message=f"[{index}/{total}] Preparing {corpus.name} from {dataset_summary(corpus)}",
                    progress=(index - 1) / total,
                )

                spec = CorpusSpec(
                    train_path=corpus.train_path if corpus.source_type == "path" else None,
                    dataset_name=corpus.dataset_name if corpus.source_type == "dataset" else None,
                    dataset_config=corpus.dataset_config,
                    dataset_split=corpus.dataset_split,
                    text_column=corpus.text_column,
                )
                config = FineTuneConfig(
                    corpus_name=corpus.name,
                    output_dir=str(output_dir),
                    base_model=base_model,
                    block_size=settings.block_size,
                    learning_rate=settings.learning_rate,
                    per_device_train_batch_size=settings.per_device_train_batch_size,
                    gradient_accumulation_steps=settings.gradient_accumulation_steps,
                    num_train_epochs=settings.num_train_epochs,
                    warmup_ratio=settings.warmup_ratio,
                    weight_decay=settings.weight_decay,
                    logging_steps=settings.logging_steps,
                    save_steps=settings.save_steps,
                    lora_r=settings.lora_r,
                    lora_alpha=settings.lora_alpha,
                    lora_dropout=settings.lora_dropout,
                    seed=settings.seed,
                    max_texts=settings.max_texts,
                    train_fraction=settings.train_fraction,
                    holdout_fraction=settings.holdout_fraction,
                    early_stopping_enabled=settings.early_stopping_enabled,
                    early_stopping_patience=settings.early_stopping_patience,
                    early_stopping_min_delta=settings.early_stopping_min_delta,
                )

                def progress_callback(fraction: float, description: str, corpus_name: str = corpus.name, step_index: int = index) -> None:
                    overall = min(0.99, ((step_index - 1) + fraction) / total)
                    update_job(
                        job_id,
                        progress=overall,
                        current_model=corpus_name,
                        current_model_progress=float(fraction),
                        message=description,
                    )

                def status_callback(event: dict[str, Any], corpus_name: str = corpus.name) -> None:
                    if event.get("type") == "loss" and isinstance(event.get("record"), dict):
                        append_loss_point(job_id, corpus_name, event["record"])
                    elif event.get("type") == "progress":
                        payload = event.get("payload", {})
                        progress_value = float(payload.get("fraction", 0.0))
                        overall = min(0.99, ((index - 1) + progress_value) / total)
                        update_job(
                            job_id,
                            progress=overall,
                            current_model=corpus_name,
                            current_model_progress=progress_value,
                            message=str(payload.get("description", "")),
                        )
                    elif event.get("type") == "pause_state":
                        payload = event.get("payload", {})
                        update_job(
                            job_id,
                            status="paused" if payload.get("paused") else "running",
                            message=str(payload.get("description", "")),
                        )
                    elif event.get("type") == "stop_state":
                        payload = event.get("payload", {})
                        update_job(
                            job_id,
                            status="stopping",
                            message=str(payload.get("description", "Stop requested. Finishing current step.")),
                        )
                    elif event.get("type") == "early_stopping":
                        update_job(job_id, message=f"Training {corpus_name}: early stopping triggered")

                setattr(config, "_progress_callback", progress_callback)
                setattr(config, "_status_callback", status_callback)
                setattr(config, "_should_pause", lambda job_id=job_id: job_pause_requested(job_id))
                setattr(config, "_should_stop", lambda job_id=job_id: job_stop_requested(job_id))

                bundle = prepare_corpus_bundle(config, spec)
                if job_stop_requested(job_id):
                    finish_job(job_id, status="stopped", message=f"Training stopped before fine-tuning {corpus.name}")
                    return
                payload = train_corpus_model(config, bundle)
                report = {
                    "model_id": output_dir.name,
                    "display_name": payload["corpus_name"],
                    "output_dir": str(output_dir.relative_to(ROOT_DIR)),
                    "base_model": base_model,
                    "profile_id": profile_id,
                    "metrics": summarize_metrics(payload.get("metrics", {})),
                    "counts": payload.get("corpus", {}).get("counts", {}),
                    "early_stopping_triggered": payload.get("early_stopping_triggered", False),
                }
                append_job_report(job_id, report)
                update_job(
                    job_id,
                    models_completed=index,
                    progress=index / total,
                    current_model_progress=1.0,
                    message=f"[{index}/{total}] Finished {corpus.name}",
                )
                if job_stop_requested(job_id):
                    finish_job(job_id, status="stopped", message=f"Training stopped after {corpus.name}")
                    return

            finish_job(job_id, status="completed", message="Training finished")
        except Exception as exc:
            finish_job(job_id, status="failed", message="Training failed", error=str(exc))


def beginner_verdict(prediction: dict[str, Any]) -> dict[str, str]:
    verdict = prediction.get("verdict_label", "No result")
    confidence = prediction.get("confidence_label", "weak")
    if verdict == "Specific Corpus Signal":
        title = "One fine-tuned corpus clearly stands out"
        explanation = prediction.get("verdict_reason", "")
    elif verdict == "Probably Not In Fine-Tuning Data":
        title = "The text looks closer to the base model than to your adapters"
        explanation = prediction.get("verdict_reason", "")
    elif verdict == "No Specific Fine-Tuning Signal":
        title = "There is no clear evidence for a specific fine-tuning corpus"
        explanation = prediction.get("verdict_reason", "")
    else:
        title = "The app found only a weak closest match"
        explanation = prediction.get("verdict_reason", "")
    return {"title": title, "subtitle": f"Confidence: {confidence}", "explanation": explanation}


def display_model_name(model_name: str) -> str:
    if model_name == "base_model":
        return "Base Model"
    return model_name


def confidence_explainer(confidence_label: str) -> str:
    mapping = {
        "strong": "The leading model was clearly ahead, even after checking against the base model and nearby text variations.",
        "moderate": "One model was ahead, but the evidence is still better treated as directional than definitive.",
        "weak": "The evidence was not decisive, so this should be treated as a closest tested match rather than a source claim.",
    }
    return mapping.get(confidence_label, "Treat this result as directional evidence, not proof.")


def build_beginner_summary(prediction: dict[str, Any], comparison_rows: list[dict[str, Any]]) -> dict[str, Any]:
    top_row = comparison_rows[0] if comparison_rows else None
    base_row = next((row for row in comparison_rows if row["kind"] == "base"), None)
    best_adapter = next((row for row in comparison_rows if row["kind"] == "adapter"), None)
    runner_up_adapter = next((row for row in comparison_rows[1:] if row["kind"] == "adapter"), None)
    verdict_label = prediction.get("verdict_label", "")
    token_count = int(prediction.get("token_count") or 0)
    best_beats_base_by = prediction.get("best_beats_base_by")
    best_neighborhood_gap = prediction.get("best_neighborhood_gap")

    likely_source = display_model_name(top_row["model_name"]) if top_row else "No result"
    if top_row and top_row["kind"] == "base":
        likely_source = "No specific fine-tuned corpus"
    elif verdict_label in {"Weak Corpus Signal", "No Specific Fine-Tuning Signal"} and top_row:
        likely_source = f"Closest tested match: {display_model_name(top_row['model_name'])}"

    why_items: list[str] = []
    if top_row:
        why_items.append(
            f"{display_model_name(top_row['model_name'])} gave this passage the lowest loss, which means it matched the passage best."
        )
    if top_row and top_row["kind"] == "adapter" and isinstance(best_beats_base_by, (int, float)):
        why_items.append(
            f"It beat the base model by {best_beats_base_by:.3f} loss points."
        )
    if runner_up_adapter and runner_up_adapter["delta_vs_best"] is not None:
        why_items.append(
            f"It was {runner_up_adapter['delta_vs_best']:.3f} loss points ahead of the next closest fine-tuned corpus."
        )
    if token_count and token_count < 32:
        why_items.append(
            f"This passage only produced about {token_count} scored tokens, which is too little for a reliable attribution call."
        )
    if isinstance(best_neighborhood_gap, (int, float)):
        if best_neighborhood_gap < 0.08:
            why_items.append(
                "Small edits to the passage scored almost the same as the original, so this looks more like general fit than memorized or corpus-specific wording."
            )
        else:
            why_items.append(
                f"The original passage stayed {best_neighborhood_gap:.3f} loss points better than its edited variants, which supports a more specific match."
            )
    else:
        why_items.append(
            "No neighborhood test was available for this run, so the app used stricter thresholds before calling anything a specific source match."
        )
    why_items.append(confidence_explainer(prediction.get("confidence_label", "weak")))
    if verdict_label in {"Weak Corpus Signal", "No Specific Fine-Tuning Signal"}:
        why_items.append("This should be read as the closest match among the tested models, not as strong evidence that the text came from that corpus.")

    takeaway = (
        "This is evidence of similarity, not proof that the exact passage was in the training data."
        if prediction.get("likely_in_training")
        else "This result does not give strong enough evidence to claim the passage came from one specific fine-tuning corpus."
    )

    return {
        "likely_source": likely_source,
        "confidence_label": prediction.get("confidence_label", "weak").title(),
        "takeaway": takeaway,
        "why_items": why_items,
        "base_model_note": (
            "The base model was still the strongest match."
            if top_row and top_row["kind"] == "base"
            else "The base model did not explain the passage as well as the top fine-tuned model."
            if base_row
            else "No base-model comparison was included."
        ),
    }


def build_analysis_response(report: dict[str, Any], model_lookup: dict[str, dict[str, Any]], base_model_id: str | None) -> dict[str, Any]:
    prediction = report["prediction"]
    ordered_scores = sorted(report["model_scores"], key=lambda item: item["total_logprob"], reverse=True)
    comparison_rows = []
    best_nll = ordered_scores[0]["mean_nll"] if ordered_scores else None
    decisive_verdict = prediction.get("verdict_label") == "Specific Corpus Signal"
    for index, item in enumerate(ordered_scores, start=1):
        kind = "base" if item["model_name"] == "base_model" else "adapter"
        delta_vs_best = (item["mean_nll"] - best_nll) if best_nll is not None else None
        if index == 1:
            rank_label = "Best supported match" if decisive_verdict else "Closest tested match"
        elif kind == "base":
            rank_label = "General baseline"
        else:
            rank_label = "Less likely match"
        comparison_rows.append(
            {
                "rank": index,
                "rank_label": rank_label,
                "model_name": item["model_name"],
                "display_name": display_model_name(item["model_name"]),
                "kind": kind,
                "mean_nll": item["mean_nll"],
                "perplexity": item["perplexity"],
                "delta_vs_best": delta_vs_best,
                "neighborhood_gap": item.get("neighborhood", {}).get("gap_vs_original_nll") if item.get("neighborhood") else None,
                "source_path": model_lookup.get(item["model_name"], {}).get("relative_path"),
                "plain_reason": (
                    "This model matched the passage best and the evidence cleared the app's specificity checks."
                    if index == 1 and decisive_verdict
                    else "This model was the closest match among the tested models, but the lead was not strong enough for a specific source claim."
                    if index == 1
                    else f"This model was {delta_vs_best:.3f} loss points behind the best match."
                    if delta_vs_best is not None
                    else "Comparison unavailable."
                ),
            }
        )

    token_panels = []
    for item in ordered_scores:
        tokens = item.get("token_scores", [])
        token_panels.append(
            {
                "model_name": item["model_name"],
                "top_surprising_tokens": sorted(tokens, key=lambda token: token["nll"], reverse=True)[:30],
                "leading_tokens": tokens[:80],
            }
        )

    return {
        "base_model": base_model_id,
        "verdict": beginner_verdict(prediction),
        "beginner_summary": build_beginner_summary(prediction, comparison_rows),
        "report": report,
        "comparison_rows": comparison_rows,
        "token_panels": token_panels,
    }


def prepare_analysis_inputs(request: AnalyzeRequest) -> tuple[dict[str, str], dict[str, dict[str, Any]], str | None]:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Paste a passage to analyze.")
    if not request.model_ids:
        raise HTTPException(status_code=400, detail="Select at least one trained model.")

    catalog = get_model_map()
    missing = [model_id for model_id in request.model_ids if model_id not in catalog]
    if missing:
        raise HTTPException(status_code=404, detail=f"Unknown model ids: {', '.join(missing)}")

    selected = [catalog[model_id] for model_id in request.model_ids]
    base_models = sorted({item["base_model"] for item in selected})
    if request.include_base_model and len(base_models) > 1:
        raise HTTPException(
            status_code=400,
            detail="Selected adapters were trained from different base models. Analyze them separately or disable base-model comparison.",
        )

    analysis_models: dict[str, str] = {}
    model_lookup: dict[str, dict[str, Any]] = {}
    base_model_id = base_models[0] if request.include_base_model else None
    if request.include_base_model and base_model_id is not None:
        analysis_models["base_model"] = base_model_id
        model_lookup["base_model"] = {"relative_path": base_model_id}

    used_labels: set[str] = set(analysis_models.keys())
    for item in selected:
        label = item["display_name"]
        if label in used_labels:
            label = item["id"]
        used_labels.add(label)
        analysis_models[label] = item["path"]
        model_lookup[label] = item

    return analysis_models, model_lookup, base_model_id


def analyze_request_sync(request: AnalyzeRequest, progress_callback=None) -> dict[str, Any]:
    analysis_models, model_lookup, base_model_id = prepare_analysis_inputs(request)
    report = score_models(
        text=request.text.strip(),
        models=analysis_models,
        run_neighborhood_test=request.run_neighborhood_test,
        num_neighbors=request.num_neighbors,
        base_model_name="base_model",
        progress_callback=progress_callback,
    ).to_dict()
    return build_analysis_response(report, model_lookup, base_model_id)


def run_analysis_job(job_id: str, request: AnalyzeRequest) -> None:
    try:
        update_analysis_job(job_id, status="running", message="Preparing analysis")

        def progress_callback(fraction: float, description: str) -> None:
            update_analysis_job(job_id, progress=float(fraction), message=description)

        result = analyze_request_sync(request, progress_callback=progress_callback)
        finish_analysis_job(job_id, status="completed", message="Analysis finished", result=result)
    except HTTPException as exc:
        finish_analysis_job(job_id, status="failed", message="Analysis failed", error=str(exc.detail))
    except Exception as exc:
        finish_analysis_job(job_id, status="failed", message="Analysis failed", error=str(exc))


@lru_cache(maxsize=64)
def inspect_dataset_cached(dataset_name: str, dataset_config: str | None) -> dict[str, Any]:
    dataset_config = dataset_config or None
    configs = get_dataset_config_names(dataset_name)
    effective_config = dataset_config
    if configs and not effective_config:
        effective_config = configs[0]
    splits = get_dataset_split_names(dataset_name, effective_config) if effective_config else get_dataset_split_names(dataset_name)
    builder = load_dataset_builder(dataset_name, effective_config)
    features = builder.info.features or {}
    columns = list(features.keys()) if hasattr(features, "keys") else []
    suggested_text_column = next((column for column in TEXT_COLUMN_HINTS if column in columns), columns[0] if columns else "text")
    return {
        "dataset_name": dataset_name,
        "configs": configs,
        "selected_config": effective_config,
        "splits": splits,
        "columns": columns,
        "suggested_text_column": suggested_text_column,
    }


def create_app() -> FastAPI:
    app = FastAPI(title=APP_TITLE)
    app.mount("/assets", StaticFiles(directory=str(WEB_DIR)), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/api/bootstrap")
    def api_bootstrap() -> dict[str, Any]:
        return bootstrap_payload()

    @app.get("/api/search/models")
    def api_search_models(q: str = Query(default="")) -> dict[str, Any]:
        query = q.strip()
        if not query:
            return {"results": SUGGESTED_BASE_MODELS}
        results = []
        for item in hf_api().list_models(search=query, pipeline_tag="text-generation", limit=10):
            results.append(
                {
                    "id": item.id,
                    "label": item.id.split("/")[-1],
                    "description": f"{getattr(item, 'downloads', 0) or 0} downloads",
                }
            )
        return {"results": results}

    @app.get("/api/search/datasets")
    def api_search_datasets(q: str = Query(default="")) -> dict[str, Any]:
        query = q.strip()
        if not query:
            return {"results": SUGGESTED_CORPORA}
        results = []
        for item in hf_api().list_datasets(search=query, limit=10):
            results.append(
                {
                    "id": item.id,
                    "label": item.id.split("/")[-1],
                    "dataset_name": item.id,
                    "description": f"{getattr(item, 'downloads', 0) or 0} downloads",
                    "source_type": "dataset",
                }
            )
        return {"results": results}

    @app.get("/api/datasets/inspect")
    def api_inspect_dataset(
        dataset_name: str = Query(...),
        dataset_config: str | None = Query(default=None),
    ) -> dict[str, Any]:
        try:
            return inspect_dataset_cached(dataset_name, dataset_config)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not inspect dataset '{dataset_name}': {exc}") from exc

    @app.get("/api/models/trained")
    def api_models_trained() -> dict[str, Any]:
        return {
            "models": scan_trained_models(),
            "active_job": get_active_job(),
            "active_analysis_job": get_active_analysis_job(),
        }

    @app.get("/api/jobs/{job_id}")
    def api_job(job_id: str) -> dict[str, Any]:
        job = get_job_snapshot(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job

    @app.get("/api/analysis/{job_id}")
    def api_analysis_job(job_id: str) -> dict[str, Any]:
        job = get_analysis_job_snapshot(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Analysis job not found")
        return job

    @app.post("/api/jobs/{job_id}/pause")
    def api_pause_job(job_id: str) -> dict[str, Any]:
        job = get_job_snapshot(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] not in {"running", "queued"}:
            raise HTTPException(status_code=409, detail="Only running jobs can be paused.")
        update_job(
            job_id,
            pause_requested=True,
            message="Pause requested. Training will pause after the current step.",
        )
        return {"job": get_job_snapshot(job_id)}

    @app.post("/api/jobs/{job_id}/resume")
    def api_resume_job(job_id: str) -> dict[str, Any]:
        job = get_job_snapshot(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if not job.get("pause_requested") and job["status"] != "paused":
            raise HTTPException(status_code=409, detail="This job is not paused.")
        update_job(
            job_id,
            pause_requested=False,
            status="running" if job["status"] == "paused" else job["status"],
            message="Resume requested. Continuing training.",
        )
        return {"job": get_job_snapshot(job_id)}

    @app.post("/api/jobs/{job_id}/stop")
    def api_stop_job(job_id: str) -> dict[str, Any]:
        job = get_job_snapshot(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] not in {"queued", "running", "paused", "stopping"}:
            raise HTTPException(status_code=409, detail="Only active jobs can be stopped.")
        update_job(
            job_id,
            stop_requested=True,
            pause_requested=False,
            status="stopping",
            message="Stop requested. Finishing the current step and saving progress.",
        )
        return {"job": get_job_snapshot(job_id)}

    @app.post("/api/train")
    def api_train(request: TrainRequest) -> dict[str, Any]:
        if not request.corpora:
            raise HTTPException(status_code=400, detail="Add at least one corpus before starting training.")
        active_job = get_active_job()
        if active_job and active_job.get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Another training run is already active.")

        settings = choose_training_settings(request.profile_id, request.settings)
        job = create_job(request.base_model, request.corpora, settings, request.profile_id)
        worker = threading.Thread(
            target=run_training_job,
            kwargs={
                "job_id": job["id"],
                "base_model": request.base_model,
                "corpora": request.corpora,
                "settings": settings,
                "profile_id": request.profile_id,
            },
            daemon=True,
        )
        worker.start()
        return {"job_id": job["id"], "job": job}

    @app.post("/api/analyze")
    def api_analyze(request: AnalyzeRequest) -> dict[str, Any]:
        try:
            return analyze_request_sync(request)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Analysis failed: {exc}") from exc

    @app.post("/api/analyze/start")
    def api_analyze_start(request: AnalyzeRequest) -> dict[str, Any]:
        active_analysis = get_active_analysis_job()
        if active_analysis and active_analysis.get("status") in {"queued", "running"}:
            raise HTTPException(status_code=409, detail="Another analysis is already running.")
        job = create_analysis_job(request)
        worker = threading.Thread(target=run_analysis_job, kwargs={"job_id": job["id"], "request": request}, daemon=True)
        worker.start()
        return {"job_id": job["id"], "job": job}

    @app.post("/api/upload")
    def api_upload(request: UploadRequest) -> dict[str, Any]:
        catalog = get_model_map()
        model_entry = catalog.get(request.model_id)
        if not model_entry:
            raise HTTPException(status_code=404, detail="Unknown model id")
        if not model_entry.get("is_local", False):
            raise HTTPException(status_code=400, detail="Only local trained adapters can be uploaded from this tab.")
        folder_path = Path(model_entry["path"])
        if not folder_path.exists():
            raise HTTPException(status_code=404, detail="Model folder does not exist")

        try:
            api = hf_api(request.token)
            api.create_repo(repo_id=request.repo_id, repo_type="model", private=request.private, exist_ok=True)
            api.upload_folder(
                folder_path=str(folder_path),
                repo_id=request.repo_id,
                repo_type="model",
                commit_message=request.commit_message,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Upload failed: {exc}") from exc

        return {
            "repo_id": request.repo_id,
            "url": f"https://huggingface.co/{request.repo_id}",
            "model_id": request.model_id,
        }

    return app


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Training Data Detection Lab web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    uvicorn.run(create_app(), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
