# Training Data Detection Lab

Training Data Detection Lab is a local app for testing whether a passage looks more consistent with a specific fine-tuning corpus than with a base language model.

It is designed for:

- authors and rights holders who want an understandable demo
- researchers running membership-inference-style experiments
- teammates who need a simple UI instead of a notebook workflow

The default base model is **`HuggingFaceTB/SmolLM-135M`**, but the app also lets you choose other Hugging Face causal language models.

## What this app does

The core idea is simple:

> if a passage matches one fine-tuned corpus much better than other corpora and better than the base model, that is useful evidence for corpus-specific influence

The app turns that into a workflow:

1. Choose a base model from Hugging Face.
2. Fine-tune one adapter per corpus.
3. Score the same passage across those adapters and the base model.
4. Compare losses, confidence margins, and optional neighborhood behavior.

This is meant to provide **statistical evidence**, not proof of exact training-set membership.

## Main features

- custom local web UI for beginners and advanced users
- Hugging Face search for base models and datasets
- one adapter per corpus, trained sequentially on a single machine
- train, holdout, and probe separation inside each corpus
- base-model comparison built into analysis
- live progress, loss curves, and pause/resume/stop controls
- Hugging Face upload flow for trained adapters
- CLI tools for training, scoring, and overlap screening

## Quick start

### Requirements

- Python `3.11` recommended
- a Hugging Face account and token if you want higher rate limits or model uploads
- enough disk space for model downloads and temporary training artifacts

### Install

```bash
python3.11 -m venv .venv311
source .venv311/bin/activate
python3.11 -m pip install --upgrade pip
pip install -e .
```

Optional but recommended for Hugging Face downloads:

```bash
export HF_TOKEN=hf_your_token_here
```

### Launch

```bash
smollm-mia-app
```

Then open `http://127.0.0.1:7860`.

If you prefer module launch:

```bash
PYTHONPATH=src python3.11 -m smollm_mia.app
```

## Team workflow

### 1. Build models

In the `Build Models` tab:

- choose a base model from the recommended list or search Hugging Face
- add one or more corpora from the suggested dataset cards or Hugging Face dataset search
- pick a training profile such as `Research default`
- open advanced controls only if you need to adjust epochs, sample caps, or early stopping

The default UX is intentionally conservative for local hardware:

- training runs one corpus at a time
- the `Research default` profile is tuned for a practical local run
- advanced options stay hidden until you need them

During training, the UI shows:

- overall progress
- current corpus being trained
- live status text
- loss curves when logs are available
- `Pause`, `Resume`, and `Stop` controls

The analysis library can also include shared demo adapters published on Hugging Face, so teammates can test the workflow without training their own models first.

### 2. Analyze text

In the `Analyze Text` tab:

- select one or more trained adapters from the model library
- paste a passage
- optionally include the base model comparison
- optionally enable the neighborhood test

The result view gives:

- a plain-language verdict
- whether the base model or a fine-tuned adapter explained the text best
- confidence level and score margins
- per-model loss and perplexity
- pairwise evidence
- token-level evidence for advanced users

### 3. Publish

In the `Publish` tab:

- choose a trained adapter from the library
- enter a Hugging Face repo id like `username/my-adapter`
- upload the adapter directly from the app

## Recommended first run

If you just want to verify the system end to end:

1. Launch the app.
2. Keep `HuggingFaceTB/SmolLM-135M` as the base model.
3. Add two corpora such as `vicclab/fairy_tales` and `elricwan/HarryPotter`.
4. Use the `Research default` profile.
5. Train the adapters.
6. Open `Analyze Text` and compare a short passage.

## CLI tools

### Screen candidate texts against `HuggingFaceTB/smollm-corpus`

Before fine-tuning on publicly accessible text, you can run an overlap screen:

```bash
smollm-mia-screen \
  --train-path my_books/ \
  --json-out outputs/screening_report.json
```

This checks for:

- exact whole-document hash matches
- exact passage-window matches

### Fine-tune one model from local text

```bash
smollm-mia-train \
  --corpus-name grimm \
  --train-path data/examples/grimm_sample.txt \
  --output-dir outputs/grimm \
  --base-model HuggingFaceTB/SmolLM-135M \
  --num-train-epochs 3 \
  --block-size 128
```

### Score a passage from the command line

```bash
smollm-mia-score \
  --text "Once upon a time there lived a king with twelve daughters." \
  --model base_model=HuggingFaceTB/SmolLM-135M \
  --model grimm=outputs/grimm \
  --run-neighborhood-test
```

## Repository layout

```text
src/smollm_mia/
  app.py              # FastAPI app + backend endpoints
  data.py             # corpus loading, dedupe, split helpers
  train.py            # fine-tuning logic + CLI
  score.py            # scoring logic + CLI
  overlap.py          # overlap screening against smollm-corpus
  neighbors.py        # small perturbations for neighborhood tests
  report.py           # report dataclasses
  web/                # custom HTML/CSS/JS frontend

scripts/
  fetch_hf_corpora.py # helper for downloading example corpora

data/examples/
  ...                 # tiny local example texts for smoke-tests
```

## What we do not commit

This repo is set up to keep local artifacts out of Git:

- downloaded Hugging Face corpora under `data/hf/`
- trained adapters and outputs under `outputs/`
- local virtual environments
- `.DS_Store` and Python cache files

That keeps the GitHub repo lightweight and easier for teammates to clone.

## Important caveat

The app can control overlap between your **fine-tuning** and **probe** splits.

It cannot prove that the original base model never saw similar text during pretraining. The strongest experiments still use:

- private or opt-in corpora
- clearly separated train, holdout, and probe sets
- comparisons against exact passages, paraphrases, and unrelated text

## Next ideas

- add a third neutral reference corpus
- benchmark multiple base model sizes
- add paraphrase generation for stronger memorization tests
- add experiment history and saved reports
