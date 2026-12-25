# TOC-Bench: Benchmark Construction & Evaluation

This repository distributes the TOC-Bench questions, evaluation tools and construction scripts.

**Evaluating a model?** Use [`answer_final.json`](answer_final.json) directly with the [evaluation tools](#6-evaluation). The file contains 2,323 reviewed questions over 1,951 videos.

**Ordering correction.** [Commit d2fdb41](https://github.com/junzhe-c/toc_bench/commit/d2fdb41bd7a8c787b2f6ce8b3ea2bb27d9a03458) restored the missing event D in two four-event references. The questions and event labels are unchanged. Existing predictions for these questions can be rescored.

| Question ID | Previous reference | Corrected reference |
| --- | --- | --- |
| `7d73a701e7a6` | A, B, C | A, B, C, D |
| `e258822dd00a` | C, A, B | D, C, A, B |

The field `repair_summary.a3_kept_invalid_qa_ids` records what the earlier export retained for review. The scorer reads each item's `correct_order`. All 105 ordering keys now contain a complete permutation.

---

## 1. Repository layout

| Path (relative to `<PROJECT_ROOT>`) | Role |
|--------------------------------------|------|
| `answer_final.json` | Released questions, answer keys and metadata for evaluation. |
| `configs/config.py` | Paths, data sources, tracking settings, dimensions, format definitions and filter exemptions. Individual stages also define their own defaults. |
| `scripts/` | Executable stages of the benchmark construction pipeline (numbered steps and utilities). |
| `eval_runner.py` | Runs models on a released benchmark JSON and writes **JSONL** predictions (resumable). |
| `answer_extractor.py` | Deterministic post-processing: maps free-form model text to structured answers per format. |
| `compute_metrics.py` | Aggregates accuracy, tier-weighted metrics, hallucination-related breakdowns, and **invalid extraction rate**. |
| `data_repair.py` | Label normalization, option balancing and ordering checks for a new export. |

Auxiliary scripts under `scripts/` (e.g., diagnostics, duplicate-label repair, referring-expression helpers) support QA quality control and analysis; they are optional for the main linear pipeline.

---

## 2. Environment

### 2.1 Python

Use an isolated Python 3.12 environment on Linux with a CUDA-capable GPU for model inference.

```bash
cd <PROJECT_ROOT>
python -m venv <VENV_DIR>
source <VENV_DIR>/bin/activate   # or equivalent on your OS
pip install -r requirements.txt
```

**Tracking.** Request access to the [SAM 3 checkpoint](https://huggingface.co/facebook/sam3) and authenticate with `hf auth login` before running Step 1b. If SAM 3 fails to import, the command exits with an error. Use `--mock` only for tests in a separate `TOC_BENCH_ROOT` directory. This flag skips model loading and generates synthetic tracks.

**Evaluation** typically needs:

- `torch`, `transformers`, `accelerate`, `Pillow`, and (for API models) `openai` / vendor SDKs as applicable.
- The optional Video-ChatGPT adapter imports the [original source tree](https://github.com/mbzuai-oryx/Video-ChatGPT). Set `VIDEO_CHATGPT_REPO` to its checkout directory and `VIDEO_CHATGPT_BASE_MODEL` to the base model path. FlashAttention is optional for LLaVA-Video.
- For **local OpenAI-compatible servers** (e.g., vLLM), install the server stack separately; `eval_runner.py` only issues HTTP requests to `<BASE_URL>`.

### 2.2 Global data root

Pipeline scripts resolve storage via the environment variable:

- **`TOC_BENCH_ROOT`** — base directory under which `videos/`, `tracks/`, `events/`, `filtered/`, `qa/`, etc. are created (see `configs/config.py`).

If unset, a default relative path defined in `configs/config.py` is used; **set `TOC_BENCH_ROOT` explicitly** on shared clusters to avoid writing under the repository tree.

### 2.3 Released benchmark videos (download)

Evaluation and any step that reads raw clips expect a local **video root** (see §6.1, `--videos-root` in `eval_runner.py`). For the **released TOC-Bench media**, download from Hugging Face Datasets:

**[anonymous-video-benchmark/toc_bench](https://huggingface.co/datasets/anonymous-video-benchmark/toc_bench)**

Use the `datasets` library, `huggingface-cli download`, or the dataset’s **Files** tab; then point `<VIDEO_ROOT>` / your symlink `videos/` at the directory layout that matches your `video_id` paths (or use a `--video-registry` JSON if paths are non-standard).

### 2.4 Model weights & Hugging Face cache

Set a **single** Hugging Face home (example placeholder):

```bash
export HF_HOME=<HF_CACHE_ROOT>
```

Avoid mixing legacy variables (e.g., `TRANSFORMERS_CACHE` pointing elsewhere) with `HF_HOME`, or you may observe redundant downloads. The evaluation entrypoint normalizes some legacy variables when invoked; keeping shell configuration consistent is still best practice.

### 2.5 API keys (evaluation only)

Closed-weight or hosted models expect credentials via **environment variables** named in each model entry inside `eval_runner.py` (e.g., `<OPENAI_API_KEY>`, `<ANTHROPIC_API_KEY>`, `<GOOGLE_API_KEY>`, or provider-specific keys). Do not commit secrets; inject them at runtime.

---

## 3. Configuration (`configs/config.py`)

`configs/config.py` centralizes:

1. **Directory layout** — all intermediate and final artifact roots under `TOC_BENCH_ROOT`.
2. **`DATA_SOURCES`** — per-source acquisition policy (auto-download vs. manual), target counts, and file conventions.
3. **`VLM_CONFIG`** — parameters for optional VLM-guided object listing (model id/path, device, frame budget, prompts).
4. **`SAM3_CONFIG` / `SAM3_POSTPROC_CONFIG`** — tracker behavior and post-hoc instance repair / confidence scoring.
5. **`EVENT_CONFIG` / `EVENT_STATS_CONFIG`** — event taxonomy and statistics feeding downstream QA preconditions.
6. **`FILTER_CONFIG`** — minimum structural richness for a clip to proceed.
7. **`DIMENSIONS` / `FORMATS` / bucket definitions** — 11 candidate dimension builders and four conceptual task formats. The released benchmark retains 10 diagnostic dimensions; `occluder_identity` is construction-only. Event ordering is one task format with separate three- and four-event serialization labels in the released JSON.
8. **Filtering and wording constraints** — probe exemptions and protected wording for candidate generation.

Tuning the benchmark **without** editing step logic is usually done by editing this file and re-running the affected downstream stages.

---

## 4. Benchmark construction pipeline (`scripts/`)

The pipeline is **modular**: later steps assume earlier artifacts exist under the paths declared in `configs/config.py`. Typical order:

### Step 1a — Ingest raw media (`step1a_download_videos.py`)

- Pulls or unpacks videos per `DATA_SOURCES`.
- Some sources support automatic download; others require manual placement into the configured subdirectory.

### Step 1b — Track objects (`step1b_track_objects.py`)

- **Phase A:** optional VLM pass over sampled frames to propose object noun phrases (configured in `VLM_CONFIG`).
- **Phase B:** text-prompted dense tracking (SAM family, configured in `SAM3_CONFIG`).

### Step 1b (post) — Stabilize tracks (`step1b_postprocess.py`)

- Merges fragmentary IDs, flags swaps, assigns **per-instance confidence** used to gate identity-critical dimensions downstream.

### Step 1c — Events & coarse filter (`step1c_detect_events.py`)

- Emits structured **event timelines** and per-clip **phenomenon profiles**.
- Applies `FILTER_CONFIG` thresholds; surviving clips feed Step 2.

### Step 2 — Phenomenon-balanced selection (`step2_select_videos.py`)

- Greedy selection balances event coverage, duration, density and source. Set the requested number of videos with `--total`.

### Step 3a — Reasoning units (`step3a_extract_units.py`)

- One **unit** ≈ one candidate QA anchor (dimension-specific preconditions enforced here).

### Step 3b — Skeletons + controlled distractors (`step3b_build_skeletons.py`)

- Builds questions, proposed answers, distractors and premise variants. Step 3b skips answer balancing for event counting and reappearance identity. It then selects up to six questions per video by default. Questions with a premise variant or a premise distractor are retained even when their number exceeds this cap.

### Step 3c — Surface realization (`step3c_surface_realize.py`)

- Optional LLM rewrite of **surface text** under hard constraints (locked tokens / no semantic drift of keyed fields).

### Step 4 — Temporal necessity filter (`step4_temporal_filter.py`)

- Run text-only, single-frame and ordered-versus-shuffled probes separately before combining the results. Count skips the text-only probe. Reappearance identity goes directly to video review. The single-frame probe shows one frame per model call and can stop early.

### Step 4b — Stratified sampling (`step4b_sample_for_verification.py`)

- Selects candidates for review under per-dimension caps. The file named `toc_bench_verified.json` is the annotation queue. The remaining pool and a subsample of it are saved separately. Use `--dim-targets-json` to change the caps. The `--verified-target` flag only checks their sum.

### Step 5a — Export for human verification (`step5a_export_for_humans.py`)

- Produces a pre-review JSON, an annotation workbook and a media consolidation script. Use `--input` to select the Step 4b sample. The default input is the entire combined pool.

**Representative invocation pattern** (adapt paths and flags per step docstrings):

```bash
export TOC_BENCH_ROOT=<BENCH_DATA_ROOT>
python scripts/step1a_download_videos.py --source <SOURCE_NAME>
python scripts/step1b_track_objects.py --device <CUDA_DEVICE>
python scripts/step1b_postprocess.py
python scripts/step1c_detect_events.py
python scripts/step2_select_videos.py
python scripts/step3a_extract_units.py
python scripts/step3b_build_skeletons.py
python scripts/step3c_surface_realize.py --model <REALIZER_MODEL_ID>
python scripts/step4_temporal_filter.py --layer text_only
python scripts/step4_temporal_filter.py --layer single_frame
python scripts/step4_temporal_filter.py --layer shuffled
python scripts/step4_temporal_filter.py --combine
python scripts/step4b_sample_for_verification.py
python scripts/step5a_export_for_humans.py --input "$TOC_BENCH_ROOT/qa/human_verification_natural/toc_bench_verified.json"
```

Intermediate JSON locations follow the directory constants in `configs/config.py` (e.g., `<BENCH_DATA_ROOT>/qa/...`).

---

## 5. Preparing a new export

For a new dataset, reconcile the review decisions with the candidate records and check the answers against the videos. Then run the repair utility on a copy of the reviewed export.

```bash
python data_repair.py --in reviewed.json --out repaired.json --seed 42
```

The utility normalizes labels, balances positions and checks ordering keys. Inspect any exceptions in its repair summary. It cannot reconstruct missing events from a video. Skip this stage when evaluating the published `answer_final.json`.

---

## 6. Evaluation

### 6.1 Inputs

- **`answer_final.json`** — items with `qa_id`, `format`, `correct_answer` / `correct_order`, `video_id`, and metadata.
- **`<VIDEO_ROOT>`** — directory tree or symlink layout resolvable to actual media files. **Released benchmark videos** are distributed on Hugging Face: [anonymous-video-benchmark/toc_bench](https://huggingface.co/datasets/anonymous-video-benchmark/toc_bench) (see §2.3).
- **Optional `<VIDEO_REGISTRY_JSON>`** — maps `video_id` to absolute paths (recommended for frame-folder sources).

### 6.2 Running inference (`eval_runner.py`)

Each model is keyed in `MODEL_REGISTRY` inside `eval_runner.py`. Kinds include:

- **HTTP OpenAI-compatible** video chat (local vLLM or hosted APIs),
- **Google native video** (Gemini SDK path),
- **Transformers local** fallbacks for selected architectures,
- **Logic baselines** (no GPU).

A local baseline can exercise the scoring pipeline without a video download.

```bash
python eval_runner.py --model random --bench answer_final.json --out preds_random.jsonl
python compute_metrics.py --bench answer_final.json --preds preds_random.jsonl
```

For a video model, replace the placeholders below and omit `--video-registry` if unneeded.

```bash
# Local server must already be listening at <BASE_URL> if using an openai_video model.
python eval_runner.py \
  --bench answer_final.json \
  --videos-root <VIDEO_ROOT> \
  --video-registry <VIDEO_REGISTRY_JSON> \
  --model <MODEL_KEY> \
  --frames <FRAME_COUNT> \
  --concurrency <N_WORKERS> \
  --out <PREDICTIONS_JSONL>
```

**Resuming.** The runner skips existing question IDs. Start a fresh output file when changing the model, questions, prompts or frame budget.

**Frame count:** defaults per model can be overridden with `--frames` (used for ablations such as single-frame baselines).

### 6.3 Scoring (`compute_metrics.py`)

```bash
python compute_metrics.py \
  --bench answer_final.json \
  --preds <PREDICTIONS_JSONL> [<MORE_JSONL> ...] \
  --save-summary <OPTIONAL_SUMMARY_JSON>
```

For a full evaluation, check that `n_scored` equals `n_total`. Missing JSONL records are counted separately and excluded from the denominator. A record with an unparseable answer counts as incorrect. Ordering requires a complete, exact permutation.

Hallucination diagnostic accuracy (HDA) measures answer accuracy across the 208 subject variants (`variant_a`) and 285 event variants (`variant_b`). The verified answer can be a description or a denial. Distractor-only items are excluded from HDA. The report also includes macro-by-dimension accuracy, a separate tier-weighted summary and the invalid extraction rate.

---

## 7. Reproducibility checklist

1. Fix `TOC_BENCH_ROOT`, `HF_HOME`, API key env vars, and CUDA device indices for your machine.
2. Pin **package versions** (transformers / vLLM / segmenter) when reporting numbers; several model-specific loaders are sensitive to minor version skew.
3. Record **seeds** passed to stochastic stages (`step4b_sample_for_verification.py`, `data_repair.py`, and any LLM-based realization).
4. Archive the exact benchmark JSON, its commit or checksum, and the prediction files used to compute each result.
