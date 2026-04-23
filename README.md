# Adaptive Routing Local Prototype

This repository now supports two workflows:

1. Quick prototype scripts for local iteration.
2. Formal experiment scripts with cached judged datasets, manifests, reusable JSON config templates, and reproducible outputs.

## Core Idea

The pipeline tests whether early hidden-state geometry can predict when a local model is likely to answer incorrectly.

The implementation does four things:

1. Load a causal language model from Hugging Face.
2. Force an early scan over the first few generated tokens.
3. Extract hidden states from selected layers and compute a geometry score.
4. Compare `GCS` against confidence on judged `correct` vs `incorrect` samples.

## Project Layout

- `adaptive_routing/`: core logic
- `adaptive_routing/evaluation.py`: answer extraction and auto-judging
- `adaptive_routing/dataset_sources.py`: local JSON/JSONL and GSM8K loading plus calibration/test split helpers
- `adaptive_routing/artifacts.py`: prepared dataset bundles and metadata helpers
- `adaptive_routing/cli_config.py`: JSON config loading for formal scripts
- `adaptive_routing/sweeping.py`: parameter sweep helpers
- `configs/`: reusable JSON config templates
- `scripts/run_local_probe.py`: quick judged local run
- `scripts/run_probe_sweep.py`: quick local sweep
- `scripts/prepare_formal_dataset.py`: prepare and cache a judged dataset bundle
- `scripts/run_formal_experiment.py`: run one formal experiment from a prepared bundle or raw dataset
- `scripts/run_formal_sweep.py`: run a formal sweep from a prepared bundle or raw dataset
- `scripts/run_single_prompt.py`: inspect one prompt and make a local route decision
- `scripts/self_check.py`: offline smoke test that does not download a model
- `data/local_objective_tasks.json`: starter objective dataset with answers

## Install

Use your own environment. If the `pip` wrapper is broken, use `python -m pip` instead.

```bash
python -m pip install -r requirements.txt
```

For GSM8K, the new dependency is `datasets`.

## Offline Self-Check

```bash
python scripts/self_check.py
```

## Cloud Data Disk

When running on a cloud VM, you can point the project at a data disk with `--data-root`.

- Model weights and dataset downloads go to `<data-root>/hf-cache`
- Experiment outputs go to `<data-root>/outputs/...`
- Matplotlib cache goes to `<data-root>/matplotlib`

Example:

```bash
python scripts/prepare_formal_dataset.py \
  --config configs/formal_prepare_qwen05b_gsm8k_pilot.json \
  --data-root /data/brainscan
```

## Quick Prototype Workflow

Single judged run:

```bash
python scripts/run_local_probe.py --model Qwen/Qwen2.5-0.5B-Instruct --device cuda
```

Quick sweep:

```bash
python scripts/run_probe_sweep.py ^
  --model Qwen/Qwen2.5-0.5B-Instruct ^
  --device cuda ^
  --scan-tokens-list 6,8,10 ^
  --metrics tail_ratio,spectral_entropy
```

These scripts are convenient for fast iteration, but they recompute judged labels each time unless you reuse the exported prepared dataset manually.

## Formal Experiment Workflow

### Step 1: Prepare a judged dataset once

Local JSON workflow:

```bash
python scripts/prepare_formal_dataset.py --config configs/formal_prepare_qwen05b_local.json
```

GSM8K workflow:

```bash
python scripts/prepare_formal_dataset.py --config configs/formal_prepare_qwen05b_gsm8k_pilot.json
```

This stage now supports two dataset loaders:

- `--dataset-loader json`: load a local `json` or `jsonl` file and create a deterministic calibration/test split if the file does not already contain `split`
- `--dataset-loader gsm8k`: download `openai/gsm8k` through Hugging Face `datasets`, map official `train -> calibration` and `test/validation -> test`, and cache the judged bundle

You can still override any field on the command line:

```bash
python scripts/prepare_formal_dataset.py ^
  --config configs/formal_prepare_qwen05b_gsm8k_pilot.json ^
  --device cuda ^
  --calibration-limit 64 ^
  --test-limit 128 ^
  --run-name qwen05b_gsm8k_prepare_v1
```

This writes a directory under `outputs/formal_prepared/` containing:

- `prepared_dataset_bundle.json`
- `prepared_dataset.json`
- `prepared_dataset_calibration.json`
- `prepared_dataset_test.json`
- `label_summary.json`
- `dataset_split_summary.json`
- `prepare_manifest.json`

### Step 2: Sweep on calibration

Use the GSM8K calibration template:

```bash
python scripts/run_formal_sweep.py ^
  --config configs/formal_sweep_qwen05b_gsm8k_calibration.json ^
  --prepared-dataset outputs/formal_prepared/<your_run>/prepared_dataset_bundle.json
```

Or select the split explicitly:

```bash
python scripts/run_formal_sweep.py ^
  --prepared-dataset outputs/formal_prepared/<your_run>/prepared_dataset_bundle.json ^
  --dataset-split calibration ^
  --scan-tokens-list 6,8,10
```

### Step 3: Report on held-out test

Use the best local template we validated (`10 tokens + tail_ratio + layers 0:4`) on the test split:

```bash
python scripts/run_formal_experiment.py ^
  --config configs/formal_experiment_qwen05b_gsm8k_test.json ^
  --prepared-dataset outputs/formal_prepared/<your_run>/prepared_dataset_bundle.json
```

You can still override individual values:

```bash
python scripts/run_formal_experiment.py ^
  --config configs/formal_experiment_qwen05b_gsm8k_test.json ^
  --prepared-dataset outputs/formal_prepared/<your_run>/prepared_dataset_bundle.json ^
  --layer-window 20:24
```

This writes a directory under `outputs/formal_runs/` containing:

- `summary.json`
- `probe_records.csv`
- `gcs_histogram.png`
- `confidence_histogram.png`
- `experiment_manifest.json`

## Config Templates

Current templates:

- `configs/formal_prepare_qwen05b_local.json`
- `configs/formal_prepare_qwen05b_gsm8k_pilot.json`
- `configs/formal_prepare_qwen7b_gsm8k.json`
- `configs/formal_experiment_qwen05b_best.json`
- `configs/formal_experiment_qwen05b_gsm8k_test.json`
- `configs/formal_experiment_qwen7b_gsm8k_test.json`
- `configs/formal_sweep_qwen05b_local.json`
- `configs/formal_sweep_qwen05b_gsm8k_calibration.json`
- `configs/formal_sweep_qwen7b_gsm8k_calibration.json`

The config file provides defaults, and CLI flags override them. That means you can keep a stable template in version control and only override the small parts that change, such as:

- `--prepared-dataset`
- `--run-name`
- `--device`
- `--dataset-split`
- `--layer-window`

## Single-Prompt Routing Check

```bash
python scripts/run_single_prompt.py ^
  --model Qwen/Qwen2.5-0.5B-Instruct ^
  --prompt "If 3 apples cost 6 dollars, how much do 5 apples cost?" ^
  --threshold 0.58
```

## Notes for a 2 GB GPU

- Prefer a native small model such as `Qwen/Qwen2.5-0.5B-Instruct`.
- Do not use 4-bit quantization for the geometry experiment. It can distort hidden-state structure.
- On CUDA, the loader uses `float16` by default.
- On CPU, the loader uses `float32` by default because many models are unstable in `float16` on CPU.
- Once the model is cached locally, use `--local-files-only` for more stable offline reruns.
- The first GSM8K download requires network access. After it is cached, reruns can use `--local-files-only`.

## What Success Looks Like

For local validation, the goal is not benchmark accuracy. The goal is to show that:

1. The judged dataset reliably separates `correct` and `incorrect` samples.
2. `incorrect` samples tend to have higher `GCS` than `correct` samples under at least some scan settings.
3. There exists a reproducible configuration where `GCS` is competitive with or better than confidence.

Once that happens, the next step is to transfer the best settings to a larger model and a real benchmark such as GSM8K.
