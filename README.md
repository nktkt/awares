# AwaRes: Spatial-on-Demand High-Resolution Crop Retrieval for Efficient VLMs

Implementation of the paper ["Look Where It Matters: High-Resolution Crops Retrieval for Efficient VLMs"](https://huggingface.co/papers/2603.16932) (IBM Research, Tel-Aviv University, Technion, Ben-Gurion University, 2026).

## Overview

AwaRes resolves the accuracy-efficiency trade-off in Vision-Language Models (VLMs) through **spatial-on-demand** perception. Instead of processing the full image at high resolution, AwaRes:

1. **Observes a low-resolution global view** of the image
2. **Decides whether** high-resolution detail is needed (coupled-decision policy)
3. **Selects which regions** to retrieve at high resolution via tool-calling
4. **Answers** conditioned on both low-res context and targeted high-res crops

This achieves **comparable accuracy to full high-resolution** (80.3% vs 80.46%) while using only **36% of the visual tokens**.

## Architecture

```
Input: Image + Question
          │
          ▼
    ┌─────────────┐
    │  Low-Res     │  384x384 downsampled view
    │  Global View │
    └──────┬──────┘
           │
           ▼
    ┌─────────────────────────────┐
    │     VLM (Turn 1)            │
    │  Coupled Decision Policy    │
    │  π_θ(C | q, I_low)         │
    └──────┬──────────────┬──────┘
           │              │
     C = ∅ (LR)    C ≠ ∅ (HR)
     Direct Answer   Crop Request
           │              │
           │         ┌────▼────┐
           │         │ Extract  │  High-res crops
           │         │ Crops    │  from original image
           │         └────┬────┘
           │              │
           │         ┌────▼──────────────┐
           │         │   VLM (Turn 2)    │
           │         │   Answer with     │
           │         │   low-res + crops  │
           │         └────┬──────────────┘
           │              │
           ▼              ▼
        Final Answer
```

## Crop Candidate Set

10 predefined regions covering the image:

| Crop | Region | Area |
|------|--------|------|
| `top_left` | (0,0)-(0.5,0.5) | 25% |
| `top_right` | (0.5,0)-(1,0.5) | 25% |
| `bottom_left` | (0,0.5)-(0.5,1) | 25% |
| `bottom_right` | (0.5,0.5)-(1,1) | 25% |
| `center` | (0.25,0.25)-(0.75,0.75) | 25% |
| `top_half` | (0,0)-(1,0.5) | 50% |
| `bottom_half` | (0,0.5)-(1,1) | 50% |
| `left_half` | (0,0)-(0.5,1) | 50% |
| `right_half` | (0.5,0)-(1,1) | 50% |
| `full` | (0,0)-(1,1) | 100% |

## Installation

```bash
pip install -e .
```

For development:
```bash
pip install -e ".[dev]"
```

## Training Pipeline

### 1. Data Curation (Automatic Supervision)

Three-stage pipeline that generates training trajectories without manual spatial annotations:

**Stage 1 - Resolution Sufficiency Labeling:**
Compare low-res vs high-res model predictions using an LLM judge.

**Stage 2 - Crop Target Construction:**
For HR-labeled examples, use an oracle grounding model to localize evidence, then map to discrete crops via IoU threshold:
```
C* = { c in C | IoU(b, c) >= tau }    (tau = 0.5)
```

**Stage 3 - Trajectory Generation:**
- LR examples → single-turn direct answer
- HR examples → multi-turn tool-call-then-answer

```bash
awares curate-data \
  --qa-file qa_pairs.jsonl \
  --output data/curated/trajectories.jsonl \
  --iou-threshold 0.5
```

QA file format (JSONL):
```json
{"question": "What text is shown in the top-left?", "answer": "Hello", "label": "HR", "bbox": [0.0, 0.0, 0.3, 0.2]}
{"question": "What color is the sky?", "answer": "Blue", "label": "LR"}
```

### 2. Cold-Start SFT

Supervised fine-tuning with weighted loss (tool-call tokens upweighted):
```
L_SFT = -sum_t w_t * log pi_theta(y_t | h_t)
```

```bash
awares train-sft \
  --trajectories data/curated/trajectories.jsonl \
  --output-dir checkpoints/sft \
  --lr 4e-5 \
  --epochs 3 \
  --tool-weight 2.0
```

### 3. GRPO (Group Relative Policy Optimization)

Optimizes the coupled-decision policy with composite reward:
```
R(tau) = R_ans(a_hat, a*) - C_tool(C, y)
```

Where `C_tool` is asymmetric:
- **Missed crop** (HR but no tool call): penalty `alpha_miss = 0.3`
- **Tool usage**: `alpha_use + lambda * ||C||` (area-proportional)
- **Correct no-call** (LR, no tool call): 0

```bash
awares train-grpo \
  --trajectories data/curated/trajectories.jsonl \
  --output-dir checkpoints/grpo \
  --group-size 8 \
  --alpha-miss 0.3 \
  --alpha-use 0.05 \
  --lambda-cost 0.1
```

### 4. Inference

```bash
awares infer \
  --image photo.jpg \
  --question "What is the price shown on the receipt?"
```

## Python API

```python
from PIL import Image
from awares.crops import CropCandidateSet, CropExtractor, CropSelector
from awares.inference import AwaResPipeline

# Visualize crops
image = Image.open("document.png")
crop_set = CropCandidateSet()
extractor = CropExtractor()

low_res = extractor.create_low_res(image)
crops = extractor.extract_crops(image, ["top_left", "center"])

# IoU-based crop selection from oracle bounding box
selector = CropSelector(iou_threshold=0.5)
target_crops = selector.select_names_from_box((0.1, 0.1, 0.4, 0.3))

# Run inference pipeline
pipeline = AwaResPipeline()

def my_generate(messages, images):
    # Your VLM inference here
    return "The answer is: $42.50"

result = pipeline.run(image, "What is the total?", generate_fn=my_generate)
print(f"Answer: {result.answer}")
print(f"Used tool: {result.used_tool}")
print(f"Crops: {result.crop_names}")
print(f"Token savings: {1 - result.token_savings_ratio:.0%}")
```

## Key Components

| Module | Description |
|--------|-------------|
| `awares.crops` | Crop candidate definitions, IoU computation, image extraction, target selection |
| `awares.data` | Resolution labeling (LLM judge), oracle grounding, trajectory generation |
| `awares.training` | SFT with weighted loss, GRPO with composite reward, advantage computation |
| `awares.inference` | Multi-turn pipeline, tool call parsing, KV-cache-friendly inference |
| `awares.cli` | CLI: show-crops, curate-data, train-sft, train-grpo, infer |

## Paper Reference

> **Look Where It Matters: High-Resolution Crops Retrieval for Efficient VLMs**
> Nimrod Shabtay, Moshe Kimhi, Artem Spector, et al.
> IBM Research, Tel-Aviv University, Technion, Ben-Gurion University, 2026
> [arXiv:2603.16932](https://arxiv.org/abs/2603.16932)

Key results:
- **80.3%** average accuracy across 6 benchmarks (vs 80.46% full high-res)
- **36%** of visual tokens used (64% reduction)
- Outperforms full-res on ChartQA, DocVQA, and OCRBench
- KV-cache compatible multi-turn architecture

## Testing

```bash
pip install -e ".[dev]"
pytest tests/ -v
```

## License

Apache 2.0
