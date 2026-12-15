# small_ft

A learning project working towards supervised fine-tuning (LoRA SFT) of a
small open-weight language model. Built incrementally, test-first, with a
strict toolchain (uv, ruff, mypy --strict, pytest, GitHub Actions).

**Status: early work in progress.** No training code yet.

## What exists so far

- Load the Qwen2.5-0.5B base model and tokenizer from a local checkpoint
  (Hugging Face `transformers`, CPU PyTorch)
- Tokenize text, run a forward pass that returns logits, and greedily decode
  the next token
- Tests for each step, plus environment and checkpoint-file checks

## Planned

- [ ] Training loop (`loop.py` is a stub)
- [ ] Instruction dataset formatting, with loss masked on prompt tokens
- [ ] LoRA fine-tuning
- [ ] Evaluation harness comparing fine-tuned vs base model
- [ ] Config-driven, reproducible runs

## Setup

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/).

    git clone https://github.com/CABackman/small_ft.git
    cd small_ft
    uv sync

Download the base model (e.g. with `huggingface-cli download Qwen/Qwen2.5-0.5B`)
and point the tests at the snapshot directory:

    export BASE_MODEL_DIR=/path/to/models--Qwen--Qwen2.5-0.5B/snapshots/<hash>
    uv run pytest

If no model directory is found, the model tests are skipped.