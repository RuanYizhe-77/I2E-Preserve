# I2E-Preserve

I2E-Preserve is a lightweight, reproducible research project for preservation-aware instruction-based image editing on I2EBench. The project compares a fixed single-output InstructPix2Pix baseline against inference-time improvements that generate multiple candidates and rerank them by instruction following, source preservation, and change magnitude. It also includes a Step 3 LoRA adaptation workflow for InstructPix2Pix.

The main Step 2 proposal is an inference-only method:

```text
Adaptive guidance + preservation-aware candidate reranking
```

Step 3 adds lightweight LoRA training only. It freezes the VAE, text encoder, and base UNet weights, then trains a small set of UNet attention adapters on MagicBrush-style paired editing data. It does not full fine-tune InstructPix2Pix and does not train FLUX.

## Results Snapshot

This repository includes a completed 100-sample comparison across the baseline, Step 2 inference method, and Step 3 LoRA method. The tracked result grids are intentionally small enough for GitHub; the full generated outputs, logs, local datasets, and LoRA weights stay ignored under `outputs/`, `logs/`, `data/`, and `weights/`.

Important evaluation scope:

- The current 100-sample result uses the first prepared I2EBench subset, which is `BGReplacement / Scenery`.
- Metrics are local proxy metrics, not official I2EBench leaderboard scores.
- Higher is better for `instruction_alignment`, `source_preservation`, `ssim`, `change_balance`, and `composite_score`.
- `change_magnitude` is descriptive: too low can mean under-editing, too high can mean over-editing.

### Headline

On the 100-sample `BGReplacement` subset, Step 3 improves over the fixed InstructPix2Pix baseline by the local composite score:

```text
ip2p_baseline_100      composite = 0.6167
ip2p_lora_fixed_100    composite = 0.6291
ip2p_lora_rerank_100   composite = 0.6336  <- best local proxy score
```

The best method is **InstructPix2Pix LoRA + adaptive guidance + preservation-aware reranking**. It improves the composite proxy score by `+0.0169` absolute over the baseline, about `+2.75%` relative on this subset.

### Main Score Table

| Method | Samples | Instruction alignment | Source preservation | SSIM | Change magnitude | Change balance | Composite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ip2p_baseline_100` | 100 | 0.2067 | **0.6145** | **0.4823** | 0.3855 | 0.6507 | 0.6167 |
| `i2e_preserve_100` | 100 | **0.2750** | 0.5032 | 0.3653 | 0.4968 | 0.7523 | 0.6135 |
| `ip2p_lora_fixed_100` | 100 | 0.1661 | **0.6198** | 0.4733 | 0.3802 | 0.7490 | 0.6291 |
| `ip2p_lora_rerank_100` | 100 | 0.2272 | 0.5677 | 0.4257 | 0.4323 | **0.7942** | **0.6336** |

### Delta Against Baseline

| Method | Composite delta | Relative composite delta | Alignment delta | Preservation delta | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| `i2e_preserve_100` | -0.0033 | -0.53% | +0.0683 | -0.1113 | Stronger instruction following, but more source drift. |
| `ip2p_lora_fixed_100` | +0.0124 | +2.01% | -0.0405 | +0.0053 | More conservative edits; better preservation and composite. |
| `ip2p_lora_rerank_100` | **+0.0169** | **+2.75%** | +0.0205 | -0.0468 | Best balance of following, preserving, and changing enough. |

### What The Results Mean

The baseline preserves the source image well, but it often under-edits or misses background instructions. The Step 2 reranking method pushes harder toward instruction following, which raises CLIP instruction alignment but can damage preservation. The LoRA fixed model is more conservative after MagicBrush adaptation and improves the overall composite score mainly through preservation and change balance. The full Step 3 method combines LoRA with candidate reranking; it gives up some preservation compared with the single LoRA output, but gains enough instruction alignment and change balance to become the best local proxy method.

The result is not a SOTA claim. It is a reproducible research-engineering demo showing that lightweight LoRA adaptation plus inference-time reranking can improve this local metric trade-off on a 100-sample I2EBench subset.

### Qualitative Examples

Each row shows:

```text
source | instruction | ip2p_baseline | i2e_preserve | ip2p_lora_fixed | ip2p_lora_rerank
```

Page 1:

![Qualitative comparison page 1](assets/results/qualitative_grid_step2_step3_100_page1.png)

Page 2:

![Qualitative comparison page 2](assets/results/qualitative_grid_step2_step3_100_page2.png)

Page 3:

![Qualitative comparison page 3](assets/results/qualitative_grid_step2_step3_100_page3.png)

Page 4:

![Qualitative comparison page 4](assets/results/qualitative_grid_step2_step3_100_page4.png)

Page 5:

![Qualitative comparison page 5](assets/results/qualitative_grid_step2_step3_100_page5.png)

### Training Snapshot

| Item | Value |
| --- | --- |
| Base model | `timbrooks/instruct-pix2pix` |
| Training data | MagicBrush-style paired editing data |
| Train samples | 5,000 |
| Train steps | 5,000 |
| GPUs | 3 x V100 32GB via Accelerate |
| Precision | fp16 |
| LoRA rank | 8 |
| Trainable parameters | 1,594,368 |
| Total UNet parameters | 861,126,852 |
| Trainable fraction | 0.185% |

Detailed tracked result page: [docs/results.md](docs/results.md)

## Benchmark

I2EBench is a public benchmark for instruction-based image editing with original and diverse edit instructions across dimensions such as `ColorAlteration`, `ObjectRemoval`, `Replacement`, `BGReplacement`, `StyleAlteration`, and low-level enhancement tasks.

Official repository:

```bash
https://github.com/cocoshe/I2EBench
```

Datasets, generated images, logs, and model weights are local artifacts and are not committed. This repository ignores `data/`, `outputs/`, `logs/`, `weights/`, `checkpoints/`, and common weight formats.

## Compared Methods

| Method | Description |
| --- | --- |
| `ip2p_baseline` | InstructPix2Pix, one output, fixed guidance. |
| `ip2p_fixed_rerank` | InstructPix2Pix candidates with fixed guidance and preservation-aware reranking. |
| `i2e_preserve` | Adaptive edit-type guidance plus preservation-aware reranking. |
| `ip2p_lora_fixed` | Step 3 MagicBrush-trained LoRA adapter with fixed guidance. |
| `ip2p_lora_rerank` | Step 3 LoRA adapter plus adaptive guidance and reranking. |
| `flux_baseline` | Optional FLUX.1 Kontext [dev] single-output stronger DiT/flow-transformer comparison. |
| `flux_rerank` | Optional FLUX multiple candidates plus same reranking when feasible. |

FLUX is optional because it is gated, large, and may require a newer Diffusers environment than the current InstructPix2Pix setup.

Current local result tables and qualitative grids are tracked in [docs/results.md](docs/results.md). Large generated outputs remain ignored under `outputs/`.

## Proposal

Instruction-based editing has a practical trade-off:

- follow the instruction,
- preserve source content,
- make enough change without over-editing.

I2E-Preserve handles this at inference time:

1. Classify each edit as `ColorAlteration`, `ObjectRemoval`, `Replacement`, `BGReplacement`, `StyleAlteration`, `LowLevelEnhancement`, or `Generic`.
2. Generate candidates with edit-type-aware guidance settings and multiple seeds.
3. Score each candidate with local proxy metrics.
4. Select the best candidate using:

```text
score = alpha * norm_instruction_alignment
      + beta  * norm_source_preservation
      + gamma * change_balance
```

Default weights are `alpha=0.45`, `beta=0.35`, `gamma=0.20`.

## Setup

Use the server conda environment:

```bash
conda activate cat-sam
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

Install missing dependencies without reinstalling torch:

```bash
pip install -r requirements.txt
```

The current `cat-sam` environment has `torch==1.13.1+cu117`, so `requirements.txt` pins `diffusers==0.30.3` for InstructPix2Pix compatibility. FLUX.1 Kontext may need a separate newer Diffusers environment.

Check the environment:

```bash
python scripts/check_environment.py
```

## Dataset

Download or prepare I2EBench:

```bash
bash scripts/download_i2ebench.sh
```

Manual Google Drive download, if needed:

```bash
cd data/i2ebench
gdown "https://drive.google.com/uc?id=17xib_0kDdbqbhgHumx2AnlvrRrvUo-Xx" -O EditBench_multi_round_new.tar
tar -xf EditBench_multi_round_new.tar
```

Inspect and create subsets:

```bash
python scripts/inspect_i2ebench.py --root data/i2ebench
python scripts/prepare_i2ebench_subset.py --root data/i2ebench --make-defaults
```

Default subsets:

```text
data/i2ebench/subsets/i2ebench_20.jsonl
data/i2ebench/subsets/i2ebench_100.jsonl
data/i2ebench/subsets/i2ebench_selected_dims_100.jsonl
```

## Model Setup

Cache InstructPix2Pix:

```bash
python scripts/download_instructpix2pix.py
```

Optional FLUX check:

```bash
python scripts/download_flux_kontext.py
```

To intentionally download the gated large FLUX model, set access up on Hugging Face and run:

```bash
python scripts/download_flux_kontext.py --confirm-large-download
```

## Small Run

Start with 20 samples:

```bash
python scripts/run_ip2p_baseline.py \
  --config configs/instructpix2pix_baseline.yaml \
  --input data/i2ebench/subsets/i2ebench_20.jsonl \
  --out outputs/ip2p_baseline_20

python scripts/run_i2e_preserve.py \
  --config configs/i2e_preserve.yaml \
  --input data/i2ebench/subsets/i2ebench_20.jsonl \
  --out outputs/i2e_preserve_20 \
  --num_candidates 4

python scripts/evaluate_local_metrics.py \
  --input data/i2ebench/subsets/i2ebench_20.jsonl \
  --methods outputs/ip2p_baseline_20 outputs/i2e_preserve_20 \
  --out outputs/metrics/metrics_20.csv

python scripts/make_qualitative_grid.py \
  --input data/i2ebench/subsets/i2ebench_20.jsonl \
  --methods outputs/ip2p_baseline_20 outputs/i2e_preserve_20 \
  --out outputs/qualitative_grids/grid_20.png
```

Only after the 20-sample run works, move to selected 100-sample ablations:

```bash
python scripts/run_ablation.py \
  --config configs/ablation.yaml \
  --input data/i2ebench/subsets/i2ebench_selected_dims_100.jsonl \
  --out outputs/ablations/selected_dims_100 \
  --num_candidates 4
```

## Ablations

| Ablation | Candidate generation | Selection |
| --- | --- | --- |
| `ip2p_single` | fixed guidance, one candidate | first candidate |
| `ip2p_random_k` | fixed guidance, K seeds | random candidate |
| `ip2p_clip_only` | fixed guidance, K seeds | instruction alignment only |
| `ip2p_preserve_only` | fixed guidance, K seeds | source preservation only |
| `ip2p_fixed_rerank` | fixed guidance, K seeds | full reranking score |
| `ip2p_adaptive_guidance_only` | adaptive guidance, one candidate | no reranking |
| `i2e_preserve_full` | adaptive guidance, K candidates | full reranking score |

## Local Proxy Metrics

`scripts/evaluate_local_metrics.py` computes:

- CLIP/OpenCLIP instruction alignment when available,
- CLIP image-image similarity when available,
- SSIM,
- optional LPIPS,
- change magnitude,
- change-balance score,
- composite proxy score,
- category-wise means.

These are local proxy metrics, not official I2EBench scores. They are useful for debugging and ablations, but they are not a substitute for the official VLM/LLM and low-level I2EBench evaluation.

Limitations:

- CLIP alignment can favor semantic change but miss human editing quality.
- Preservation metrics can penalize necessary large edits.
- Change targets are heuristic and edit-type dependent.
- LPIPS and OpenCLIP may be unavailable if packages or model weights are not installed.
- FLUX comparison is optional due to memory, license, and dependency constraints.
- This is a lightweight reproducible research demo, not a SOTA claim.

## Official I2EBench Export

Export generated images to the official layout:

```bash
python scripts/export_i2ebench_format.py \
  --method-dir outputs/lora_eval/ip2p_lora_rerank_100 \
  --method-name ip2p_lora_rerank \
  --i2ebench-root data/i2ebench/EditBench \
  --round-aware
```

The exporter writes:

```text
data/i2ebench/EditBench/EditResult*/<dimension>/<method_name>/<original_filename>
```

Use `--round-aware` for multi-round subsets. It matches each generated record back to the official `EditData/<dimension>/<dimension>_2nd.json` style metadata and routes outputs to `EditResult`, `EditResult_2nd`, `EditResult_3nd`, and so on, avoiding repeated-filename overwrites.

For official evaluation, edit `PROJECT_ROOT` and `EDIT_MODELS` inside the official I2EBench eval scripts, then run their high-level, low-level, and summary scripts. The repository stores local proxy tables and evaluator-format outputs, but it does not claim official leaderboard scores until the official evaluator or submission process is run.

## Step 3: LoRA Fine-Tuning for Instruction Image Editing

Step 3 adds a lightweight trainable adaptation component. We do not full fine-tune the diffusion backbone, and we do not fine-tune FLUX or any large DiT/flow-transformer model.

The training setup is:

- base model: `timbrooks/instruct-pix2pix`,
- freeze VAE,
- freeze text encoder,
- freeze base UNet weights,
- inject LoRA layers into UNet attention projections,
- train only LoRA parameters,
- use MagicBrush-style paired editing data,
- evaluate transfer on I2EBench.

This step demonstrates a practical large-model adaptation workflow under limited compute: mixed precision, Accelerate multi-GPU launch, checkpoint/resume, LoRA-only checkpoints, and transfer evaluation.

### Prepare MagicBrush

MagicBrush is available as `osunlp/MagicBrush` on Hugging Face. The expected paired fields are `source_img`, `target_img`, `instruction`, `img_id`, and `turn_index`.

```bash
bash scripts/download_magicbrush.sh

python scripts/inspect_magicbrush.py \
  --root data/magicbrush \
  --try-hf

python scripts/prepare_magicbrush_subset.py \
  --split train \
  --max_samples 1000 \
  --out data/magicbrush/subsets/magicbrush_train_1000.jsonl
```

For the default training config:

```bash
python scripts/prepare_magicbrush_subset.py \
  --split train \
  --max_samples 5000 \
  --out data/magicbrush/subsets/magicbrush_train_5000.jsonl
```

The subset script streams from Hugging Face when local metadata is not found, then saves only the selected source/target images and JSONL records locally.

### Debug Train

Always run the short debug path first:

```bash
conda activate cat-sam
bash scripts/run_lora_debug_1gpu.sh
```

This does:

1. environment check,
2. `nvidia-smi`,
3. prepare 20 MagicBrush examples if needed,
4. train 10 LoRA steps,
5. save a tiny LoRA checkpoint,
6. run one I2EBench generation with the LoRA checkpoint.

Debug outputs:

```text
outputs/lora_checkpoints/debug/
outputs/lora_eval/debug_fixed/
logs/lora_debug.log
```

### Multi-GPU Train

After debug training works:

```bash
bash scripts/run_lora_train_3gpu.sh
```

This uses:

```bash
accelerate launch --multi_gpu --num_processes 3 scripts/train_lora_instructpix2pix.py --config configs/lora_train_magicbrush.yaml
```

If Accelerate is not configured on the server, run:

```bash
accelerate config
```

The script does not run automatically. Start the long 5000-step training only when you explicitly call it.

### Evaluate LoRA Transfer

Evaluate a trained LoRA checkpoint on I2EBench:

```bash
bash scripts/run_lora_eval_i2ebench_100.sh \
  outputs/lora_checkpoints/ip2p_lora_r8/latest \
  data/i2ebench/subsets/i2ebench_100.jsonl
```

This runs:

- fixed LoRA generation,
- LoRA + adaptive reranking,
- local proxy metrics,
- qualitative grid.

Outputs:

```text
outputs/lora_eval/ip2p_lora_fixed/
outputs/lora_eval/ip2p_lora_rerank/
outputs/lora_eval/metrics/
outputs/lora_reports/
```

For the full presentation comparison across the baseline, Step 2, and Step 3 methods:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_full_comparison_100.sh \
  data/i2ebench/subsets/i2ebench_100.jsonl \
  outputs/lora_checkpoints/ip2p_lora_r8/latest
```

This generates 100-sample method outputs, proxy metrics, a large qualitative grid, an I2EBench-format export for the best LoRA reranking method, and refreshes `docs/results.md`.
By default it writes five qualitative grid pages of 20 samples each so the repository can show many visual comparisons without committing the full `outputs/` tree.

### Compare Step 2 and Step 3

```bash
python scripts/compare_step2_step3.py \
  --input data/i2ebench/subsets/i2ebench_100.jsonl \
  --methods \
    outputs/ip2p_baseline_20 \
    outputs/i2e_preserve_20 \
    outputs/lora_eval/ip2p_lora_fixed \
    outputs/lora_eval/ip2p_lora_rerank \
  --out-dir outputs/lora_reports \
  --make-grid
```

Generate the training report:

```bash
python scripts/make_lora_training_report.py \
  --checkpoint-dir outputs/lora_checkpoints/ip2p_lora_r8 \
  --metrics outputs/lora_reports/step2_step3_comparison.csv \
  --out outputs/lora_reports/training_report.md
```

Step 3 limitations:

- This is LoRA adaptation, not full fine-tuning.
- Training on MagicBrush may not improve all I2EBench dimensions.
- I2EBench is used only as a transfer benchmark, not training data.
- Local proxy metrics are imperfect.
- Human evaluation or official I2EBench evaluation is needed for stronger claims.
- This is a lightweight research and engineering demo, not a SOTA claim.

## Summaries

Summarize generated metric CSVs:

```bash
python scripts/summarize_results.py --out-dir outputs/metrics
```

Outputs:

```text
outputs/metrics/summary.csv
outputs/metrics/category_summary.csv
outputs/metrics/ablation_summary.md
```
