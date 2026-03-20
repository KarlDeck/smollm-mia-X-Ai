from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainerCallback,
    TrainingArguments,
)

from smollm_mia.data import (
    CorpusBundle,
    CorpusSpec,
    build_corpus_bundle,
    dataset_from_texts,
    tokenize_and_chunk,
)

BASE_MODEL = "HuggingFaceTB/SmolLM-135M"


@dataclass
class FineTuneConfig:
    corpus_name: str
    output_dir: str
    base_model: str = BASE_MODEL
    block_size: int = 256
    learning_rate: float = 2e-4
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 2
    num_train_epochs: float = 3.0
    warmup_ratio: float = 0.03
    weight_decay: float = 0.01
    logging_steps: int = 10
    save_steps: int = 100
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    seed: int = 0
    max_texts: int | None = None
    train_fraction: float = 0.7
    holdout_fraction: float = 0.15
    early_stopping_enabled: bool = False
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.01


class TrainingProgressCallback(TrainerCallback):
    def __init__(
        self,
        corpus_name: str,
        progress_callback: Callable[[float, str], None],
        update_every_steps: int,
        status_callback: Callable[[dict], None] | None = None,
    ) -> None:
        self.corpus_name = corpus_name
        self.progress_callback = progress_callback
        self.update_every_steps = max(1, update_every_steps)
        self.started_at: float | None = None
        self.max_steps: int | None = None
        self.status_callback = status_callback

    def on_train_begin(self, args, state, control, **kwargs):
        self.started_at = time.time()
        self.max_steps = int(state.max_steps) if state.max_steps else None
        description = f"Training {self.corpus_name}: starting"
        if self.max_steps:
            description = f"Training {self.corpus_name}: step 0/{self.max_steps}"
        self.progress_callback(0.0, description)
        if self.status_callback is not None:
            self.status_callback(
                {
                    "type": "progress",
                    "payload": {
                        "fraction": 0.0,
                        "description": description,
                        "step": 0,
                        "max_steps": self.max_steps,
                        "epoch": 0.0,
                    },
                }
            )

    def on_step_end(self, args, state, control, **kwargs):
        if not state.global_step:
            return
        if state.global_step % self.update_every_steps != 0 and self.max_steps and state.global_step < self.max_steps:
            return

        max_steps = self.max_steps or max(1, int(state.global_step))
        fraction = min(1.0, state.global_step / max_steps)
        epoch_value = float(state.epoch) if state.epoch is not None else 0.0
        description = f"Training {self.corpus_name}: step {state.global_step}/{max_steps} | epoch {epoch_value:.2f}"

        if self.started_at is not None and state.global_step > 0 and max_steps > state.global_step:
            elapsed = time.time() - self.started_at
            seconds_per_step = elapsed / state.global_step
            eta_seconds = max(0.0, seconds_per_step * (max_steps - state.global_step))
            if eta_seconds >= 60:
                description += f" | ETA {eta_seconds / 60:.1f} min"
            else:
                description += f" | ETA {eta_seconds:.0f} s"
        else:
            eta_seconds = None

        self.progress_callback(fraction, description)
        if self.status_callback is not None:
            self.status_callback(
                {
                    "type": "progress",
                    "payload": {
                        "fraction": fraction,
                        "description": description,
                        "step": int(state.global_step),
                        "max_steps": max_steps,
                        "epoch": epoch_value,
                        "eta_seconds": eta_seconds,
                    },
                }
            )

    def on_train_end(self, args, state, control, **kwargs):
        max_steps = self.max_steps or int(state.global_step) or 1
        description = f"Training {self.corpus_name}: finished {state.global_step}/{max_steps} steps"
        self.progress_callback(1.0, description)
        if self.status_callback is not None:
            self.status_callback(
                {
                    "type": "progress",
                    "payload": {
                        "fraction": 1.0,
                        "description": description,
                        "step": int(state.global_step),
                        "max_steps": max_steps,
                        "epoch": float(state.epoch) if state.epoch is not None else None,
                    },
                }
            )


class LossHistoryCallback(TrainerCallback):
    def __init__(self, status_callback: Callable[[dict], None] | None = None) -> None:
        self.records: list[dict] = []
        self.status_callback = status_callback

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        record = {"step": int(state.global_step), "epoch": float(state.epoch) if state.epoch is not None else None}
        for key in ("loss", "eval_loss", "learning_rate", "grad_norm"):
            value = logs.get(key)
            if isinstance(value, (int, float)):
                record[key] = float(value)
        if any(key in record for key in ("loss", "eval_loss")):
            self.records.append(record)
            if self.status_callback is not None:
                self.status_callback({"type": "loss", "record": record})


class EarlyStoppingByEvalLossCallback(TrainerCallback):
    def __init__(self, patience: int, min_delta: float, status_callback: Callable[[dict], None] | None = None) -> None:
        self.patience = max(1, patience)
        self.min_delta = max(0.0, min_delta)
        self.best_eval_loss: float | None = None
        self.bad_eval_count = 0
        self.triggered = False
        self.status_callback = status_callback

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        if not metrics or "eval_loss" not in metrics:
            return
        eval_loss = float(metrics["eval_loss"])
        if self.best_eval_loss is None or (self.best_eval_loss - eval_loss) > self.min_delta:
            self.best_eval_loss = eval_loss
            self.bad_eval_count = 0
            return
        self.bad_eval_count += 1
        if self.bad_eval_count >= self.patience:
            self.triggered = True
            control.should_training_stop = True
            if self.status_callback is not None:
                self.status_callback(
                    {
                        "type": "early_stopping",
                        "record": {
                            "eval_loss": eval_loss,
                            "best_eval_loss": self.best_eval_loss,
                            "bad_eval_count": self.bad_eval_count,
                        },
                    }
                )


class TrainingControlCallback(TrainerCallback):
    def __init__(
        self,
        corpus_name: str,
        should_pause: Callable[[], bool],
        should_stop: Callable[[], bool],
        status_callback: Callable[[dict], None] | None = None,
        poll_interval_seconds: float = 0.5,
    ) -> None:
        self.corpus_name = corpus_name
        self.should_pause = should_pause
        self.should_stop = should_stop
        self.status_callback = status_callback
        self.poll_interval_seconds = poll_interval_seconds
        self._pause_announced = False
        self._stop_announced = False

    def _emit(self, event_type: str, payload: dict) -> None:
        if self.status_callback is not None:
            self.status_callback({"type": event_type, "payload": payload})

    def _handle_pause_and_stop(self, state, control) -> None:
        if self.should_stop():
            if not self._stop_announced:
                self._emit(
                    "stop_state",
                    {
                        "description": f"Training {self.corpus_name}: stop requested",
                        "step": int(state.global_step),
                        "epoch": float(state.epoch) if state.epoch is not None else None,
                    },
                )
                self._stop_announced = True
            control.should_training_stop = True
            return

        if not self.should_pause():
            return

        if not self._pause_announced:
            self._emit(
                "pause_state",
                {
                    "paused": True,
                    "description": f"Training {self.corpus_name}: paused",
                    "step": int(state.global_step),
                    "epoch": float(state.epoch) if state.epoch is not None else None,
                },
            )
            self._pause_announced = True

        while self.should_pause() and not self.should_stop():
            time.sleep(self.poll_interval_seconds)

        if self.should_stop():
            if not self._stop_announced:
                self._emit(
                    "stop_state",
                    {
                        "description": f"Training {self.corpus_name}: stop requested",
                        "step": int(state.global_step),
                        "epoch": float(state.epoch) if state.epoch is not None else None,
                    },
                )
                self._stop_announced = True
            control.should_training_stop = True
            return

        if self._pause_announced:
            self._emit(
                "pause_state",
                {
                    "paused": False,
                    "description": f"Training {self.corpus_name}: resumed",
                    "step": int(state.global_step),
                    "epoch": float(state.epoch) if state.epoch is not None else None,
                },
            )
            self._pause_announced = False

    def on_train_begin(self, args, state, control, **kwargs):
        self._handle_pause_and_stop(state, control)

    def on_step_begin(self, args, state, control, **kwargs):
        self._handle_pause_and_stop(state, control)

    def on_step_end(self, args, state, control, **kwargs):
        self._handle_pause_and_stop(state, control)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a Hugging Face causal LM on a custom corpus.")
    parser.add_argument("--corpus-name", type=str, required=True)
    parser.add_argument("--train-path", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--dataset-config", type=str, default=None)
    parser.add_argument("--dataset-split", type=str, default="train")
    parser.add_argument("--text-column", type=str, default="text")
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--base-model", type=str, default=BASE_MODEL)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--per-device-train-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--num-train-epochs", type=float, default=3.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-texts", type=int, default=None)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--holdout-fraction", type=float, default=0.15)
    parser.add_argument("--early-stopping", action="store_true")
    parser.add_argument("--early-stopping-patience", type=int, default=3)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.01)
    return parser.parse_args()


def _model_load_kwargs() -> dict:
    if torch.cuda.is_available():
        return {"torch_dtype": torch.float16}
    return {}


def _has_mps() -> bool:
    return bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())


def _trainer_optim() -> str:
    if torch.cuda.is_available():
        return "adamw_torch_fused"
    return "adamw_torch"


def _write_metadata(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "training_run.json"
    metadata_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def build_training_payload(
    config: FineTuneConfig,
    corpus_bundle: CorpusBundle,
    metrics: dict[str, float],
    loss_history: list[dict],
    early_stopping_triggered: bool,
) -> dict:
    return {
        "corpus_name": config.corpus_name,
        "base_model": config.base_model,
        "output_dir": config.output_dir,
        "config": asdict(config),
        "corpus": corpus_bundle.to_dict(),
        "metrics": metrics,
        "loss_history": loss_history,
        "early_stopping_triggered": early_stopping_triggered,
    }


def train_corpus_model(config: FineTuneConfig, corpus_bundle: CorpusBundle) -> dict:
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    train_dataset = tokenize_and_chunk(
        dataset_from_texts(corpus_bundle.train_texts),
        tokenizer=tokenizer,
        block_size=config.block_size,
    )
    eval_dataset = None
    if corpus_bundle.holdout_texts:
        eval_dataset = tokenize_and_chunk(
            dataset_from_texts(corpus_bundle.holdout_texts),
            tokenizer=tokenizer,
            block_size=config.block_size,
        )
        if len(eval_dataset) == 0:
            eval_dataset = None

    if len(train_dataset) == 0:
        raise ValueError(
            f"Corpus '{config.corpus_name}' became empty after tokenization. Try lowering --block-size or using more text."
        )

    model = AutoModelForCausalLM.from_pretrained(config.base_model, **_model_load_kwargs())
    peft_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        lora_dropout=config.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules="all-linear",
    )
    model = get_peft_model(model, peft_config)

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=config.learning_rate,
        optim=_trainer_optim(),
        per_device_train_batch_size=config.per_device_train_batch_size,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.num_train_epochs,
        warmup_ratio=config.warmup_ratio,
        weight_decay=config.weight_decay,
        logging_steps=config.logging_steps,
        save_steps=config.save_steps,
        save_total_limit=2,
        report_to="none",
        bf16=False,
        fp16=torch.cuda.is_available(),
        remove_unused_columns=False,
        seed=config.seed,
        eval_strategy="steps" if eval_dataset is not None else "no",
        eval_steps=config.save_steps if eval_dataset is not None else None,
        dataloader_pin_memory=not _has_mps(),
    )

    callbacks = []
    status_callback = getattr(config, "_status_callback", None)
    should_pause = getattr(config, "_should_pause", None)
    should_stop = getattr(config, "_should_stop", None)
    loss_history_callback = LossHistoryCallback(status_callback=status_callback)
    callbacks.append(loss_history_callback)
    early_stopping_callback = None
    progress_callback = getattr(config, "_progress_callback", None)
    if callable(should_pause) and callable(should_stop):
        callbacks.append(
            TrainingControlCallback(
                corpus_name=config.corpus_name,
                should_pause=should_pause,
                should_stop=should_stop,
                status_callback=status_callback,
            )
        )
    if progress_callback is not None:
        callbacks.append(
            TrainingProgressCallback(
                corpus_name=config.corpus_name,
                progress_callback=progress_callback,
                update_every_steps=max(1, config.logging_steps),
                status_callback=status_callback,
            )
        )
    if config.early_stopping_enabled and eval_dataset is not None:
        early_stopping_callback = EarlyStoppingByEvalLossCallback(
            patience=config.early_stopping_patience,
            min_delta=config.early_stopping_min_delta,
            status_callback=status_callback,
        )
        callbacks.append(early_stopping_callback)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
        callbacks=callbacks,
    )

    train_result = trainer.train()
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    metrics = {key: float(value) for key, value in train_result.metrics.items() if isinstance(value, (int, float))}
    if eval_dataset is not None:
        eval_metrics = trainer.evaluate()
        metrics.update({f"eval_{key}": float(value) for key, value in eval_metrics.items() if isinstance(value, (int, float))})

    payload = build_training_payload(
        config,
        corpus_bundle,
        metrics,
        loss_history=loss_history_callback.records,
        early_stopping_triggered=bool(early_stopping_callback and early_stopping_callback.triggered),
    )
    _write_metadata(output_dir, payload)
    return payload


def prepare_corpus_bundle(config: FineTuneConfig, spec: CorpusSpec) -> CorpusBundle:
    return build_corpus_bundle(
        name=config.corpus_name,
        spec=spec,
        train_fraction=config.train_fraction,
        holdout_fraction=config.holdout_fraction,
        seed=config.seed,
        max_texts=config.max_texts,
    )


def main() -> None:
    args = parse_args()
    config = FineTuneConfig(
        corpus_name=args.corpus_name,
        output_dir=args.output_dir,
        base_model=args.base_model,
        block_size=args.block_size,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        num_train_epochs=args.num_train_epochs,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        seed=args.seed,
        max_texts=args.max_texts,
        train_fraction=args.train_fraction,
        holdout_fraction=args.holdout_fraction,
        early_stopping_enabled=args.early_stopping,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
    )
    spec = CorpusSpec(
        train_path=args.train_path,
        dataset_name=args.dataset_name,
        dataset_config=args.dataset_config,
        dataset_split=args.dataset_split,
        text_column=args.text_column,
    )
    bundle = prepare_corpus_bundle(config, spec)
    payload = train_corpus_model(config, bundle)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
