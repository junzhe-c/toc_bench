# TOC-Bench

**Diagnosing Temporal Object Consistency in Video Large Language Models**

[Questions and answers](answer_final.json) · [Videos on Hugging Face](https://huggingface.co/datasets/anonymous-video-benchmark/toc_bench) · [Quick start](#quick-start) · [Evaluation](#evaluation) · [Benchmark construction](#benchmark-construction)

TOC-Bench tests whether video language models can follow the same object over time. For example, if a hand hides an object twice, the model must distinguish its first appearance from its two returns. Other questions ask which of two objects disappears first or what one object is doing when another reappears.

The benchmark contains **2,323 human-verified questions about 1,951 videos** from Charades, Perception Test, MOSE and OVIS. It covers ten diagnostic dimensions across four task formats.

| Task format | Questions | Answer |
| --- | ---: | --- |
| Multiple choice | 1,355 | One of A, B, C or D |
| Statement pair | 563 | A or B |
| Event count | 300 | `2`, `3`, `4` or `5 or more` |
| Event ordering | 105 | Three or four event labels in chronological order |

## Quick start

From the repository root, run the random baseline and score its predictions. This example uses Python's standard library and runs without a GPU, model weights or videos.

```bash
python eval_runner.py --bench answer_final.json --model random --seed 42 --out preds_random.jsonl
python compute_metrics.py --bench answer_final.json --preds preds_random.jsonl --save-summary summary.json
```

For model evaluation, use [`answer_final.json`](answer_final.json) and the [benchmark videos](https://huggingface.co/datasets/anonymous-video-benchmark/toc_bench). The construction pipeline is optional.

## Evaluation

### Environment

The [full environment](requirements.txt) targets Linux, Python 3.12 and CUDA for local model inference and benchmark construction.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export HF_HOME="$HOME/.cache/huggingface"
```

### Data

Each record in `answer_final.json` has a unique `qa_id`, a `video_id`, the question, its format and task metadata. Choice and count questions use `correct_answer`. Ordering questions use `correct_order`, with `ordering_3` and `ordering_4` indicating the sequence length.

Download the [videos](https://huggingface.co/datasets/anonymous-video-benchmark/toc_bench) and point `--videos-root` at the directory containing the clips. The runner accepts files named after their video IDs, such as `charades_HZ3AM.mp4`, and source subdirectories such as `charades/HZ3AM.mp4`.

For other layouts, pass `--video-registry video_registry.json`. The registry maps each video ID to a path and a format, either `video_file` or `jpeg_folder`.

```json
{
  "charades_HZ3AM": {
    "path": "/data/videos/charades_HZ3AM.mp4",
    "format": "video_file"
  }
}
```

### Run a video model

This example runs Qwen3-VL-8B locally with 32 frames per video. Set `VIDEO_ROOT` to your video directory.

```bash
export VIDEO_ROOT=/path/to/videos
python eval_runner.py \
  --bench answer_final.json \
  --videos-root "$VIDEO_ROOT" \
  --model qwen3-vl-8b \
  --frames 32 \
  --out preds_qwen3_vl_8b_32.jsonl
```

Use `python eval_runner.py --help` to list model keys and arguments. The [model registry](eval_runner.py) defines the backend, checkpoint, default frame budget and any required credential variable for each model.

- For a local OpenAI-compatible endpoint, start the server at the address configured for that model. Use `--concurrency` to control parallel requests.
- For hosted models, set the provider credentials in the environment.
- For [Video-ChatGPT](https://github.com/mbzuai-oryx/Video-ChatGPT), set `VIDEO_CHATGPT_REPO` to the source checkout and `VIDEO_CHATGPT_BASE_MODEL` to the base model path.

The runner writes one JSONL record per question. Each record contains the raw response and the answer parsed by [`answer_extractor.py`](answer_extractor.py). To resume an interrupted run, use the same output path. Use a separate file for each model, prompt and frame budget.

### Score predictions

```bash
python compute_metrics.py \
  --bench answer_final.json \
  --preds preds_qwen3_vl_8b_32.jsonl \
  --save-summary summary_qwen3_vl_8b_32.json
```

Pass multiple JSONL files after `--preds` to compare runs. For a full evaluation, check that `n_scored` and `n_total` both equal 2,323.

- **Accuracy** uses exact matches. Event ordering requires the complete sequence in the correct order. Unparseable responses count as incorrect. Missing predictions are reported separately and excluded from the denominator.
- **Hallucination diagnostic accuracy (HDA)** measures accuracy on 208 subject variants and 285 event variants. The reference answer can describe an event or deny a premise. Questions with only a distractor of this kind are excluded.
- **Breakdowns** cover task formats, dimensions and tiers. The scorer also reports macro accuracy, tier-weighted accuracy and the invalid extraction rate.

For reproducible comparisons, record the benchmark checksum, model checkpoint, frame budget, seed and package versions alongside the predictions.

## Benchmark construction

The [construction scripts](scripts/) build questions from object tracks and event timelines. [`configs/config.py`](configs/config.py) defines the data sources, tracking parameters, event thresholds, task formats and filtering rules. Set `TOC_BENCH_ROOT` to the directory for media and intermediate files. It defaults to `benchdata/`.

### 1. Prepare videos and track objects

Check the source-specific download instructions in `DATA_SOURCES`. Some datasets require manual placement. For tracking, request access to the [SAM 3 checkpoint](https://huggingface.co/facebook/sam3) and authenticate with `hf auth login`.

```bash
export TOC_BENCH_ROOT="$PWD/benchdata"
python scripts/step1a_download_videos.py --source perception_test
python scripts/step1b_track_objects.py --device cuda:0
python scripts/step1b_postprocess.py
python scripts/step1c_detect_events.py
python scripts/step2_select_videos.py
```

The tracker uses object descriptions as prompts. Post-processing merges track fragments and estimates instance confidence. The event detector builds timelines, and Step 2 selects clips by event coverage, duration, density and source. Use `--total` to set the selection size. The tracking flag `--mock` generates synthetic tracks for isolated tests.

### 2. Generate questions

Step 3c uses an OpenAI-compatible client. Configure the endpoint and credentials for your chosen model before running it.

```bash
python scripts/step3a_extract_units.py
python scripts/step3b_build_skeletons.py
python scripts/step3c_surface_realize.py --model openai/gpt-5.4-mini
```

Step 3a derives candidate answers from the event records. Step 3b builds question templates, alternatives and premise variants. The default cap is six questions per video, with exceptions for premise variants and premise distractors. Step 3c rewrites the wording and checks protected fields. The generators cover 11 candidate dimensions. The released benchmark uses ten, with `occluder_identity` reserved for construction.

### 3. Filter and verify

```bash
python scripts/step4_temporal_filter.py --layer text_only
python scripts/step4_temporal_filter.py --layer single_frame
python scripts/step4_temporal_filter.py --layer shuffled
python scripts/step4_temporal_filter.py --combine
python scripts/step4b_sample_for_verification.py
python scripts/step5a_export_for_humans.py \
  --input "$TOC_BENCH_ROOT/qa/human_verification_natural/toc_bench_verified.json"
```

The probes test whether a question can be answered from text alone, a single frame or shuffled frames. Counting skips the text-only probe. Reappearance identity goes directly to video review.

Step 4b samples candidates by dimension. Use `--dim-targets-json` to specify per-dimension caps. Step 5a exports the selected review queue as a JSON file and an annotation workbook, along with a script to collect the videos. Without `--input`, it exports the entire combined pool.

After human verification, [`data_repair.py`](data_repair.py) normalizes answer labels, balances option positions and validates event sequences for a custom export.

```bash
python data_repair.py --in reviewed.json --out benchmark.json --seed 42
```
