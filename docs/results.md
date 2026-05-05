# I2E-Preserve Results

Generated: 2026-05-06T06:24:07

These results are local proxy measurements and qualitative samples. They are intended for engineering comparison, not as official I2EBench leaderboard claims.

The 100-sample subset used here is `BGReplacement` / `Scenery` only because it is the first 100 records from the prepared default subset. Broader dimension-wise claims require the selected-dimensions subset or the full benchmark.

## Compared Methods

- `ip2p_baseline`: one fixed-guidance InstructPix2Pix output.
- `i2e_preserve`: adaptive guidance plus preservation-aware candidate reranking.
- `ip2p_lora_fixed`: MagicBrush-trained LoRA adapter with fixed guidance.
- `ip2p_lora_rerank`: LoRA adapter plus the Step 2 reranking strategy.

## Metric Summary

| method | num_samples | instruction_alignment | source_preservation | ssim | change_magnitude | change_balance | composite_score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| i2e_preserve_100 | 100 | 0.2750 | 0.5032 | 0.3653 | 0.4968 | 0.7523 | 0.6135 |
| ip2p_baseline_100 | 100 | 0.2067 | 0.6145 | 0.4823 | 0.3855 | 0.6507 | 0.6167 |
| ip2p_lora_fixed_100 | 100 | 0.1661 | 0.6198 | 0.4733 | 0.3802 | 0.7490 | 0.6291 |
| ip2p_lora_rerank_100 | 100 | 0.2272 | 0.5677 | 0.4257 | 0.4323 | 0.7942 | 0.6336 |

## Category Summary

| method | dimension | category | num_samples | instruction_alignment | ssim | source_preservation | change_magnitude | composite_score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| i2e_preserve_100 | BGReplacement | Scenery | 100 | 0.2750 | 0.3653 | 0.5032 | 0.4968 | 0.6135 |
| ip2p_baseline_100 | BGReplacement | Scenery | 100 | 0.2067 | 0.4823 | 0.6145 | 0.3855 | 0.6167 |
| ip2p_lora_fixed_100 | BGReplacement | Scenery | 100 | 0.1661 | 0.4733 | 0.6198 | 0.3802 | 0.6291 |
| ip2p_lora_rerank_100 | BGReplacement | Scenery | 100 | 0.2272 | 0.4257 | 0.5677 | 0.4323 | 0.6336 |

## Qualitative Grids

![Qualitative comparison](../assets/results/qualitative_grid_step2_step3_100_page1.png)

![Qualitative comparison](../assets/results/qualitative_grid_step2_step3_100_page2.png)

![Qualitative comparison](../assets/results/qualitative_grid_step2_step3_100_page3.png)

![Qualitative comparison](../assets/results/qualitative_grid_step2_step3_100_page4.png)

![Qualitative comparison](../assets/results/qualitative_grid_step2_step3_100_page5.png)

## LoRA Training Snapshot

- Trainable parameters: `1594368`
- Total parameters: `861126852`
- Trainable fraction: `0.18514902842676656`
- Loss log: `outputs/lora_checkpoints/ip2p_lora_r8/training_loss.csv`

## Interpretation

The most important check is whether the LoRA methods improve the composite proxy score without destroying source preservation. If LoRA improves instruction alignment but sharply reduces preservation, it may be over-editing. If preservation improves but alignment drops, it may be under-editing. The reranked LoRA method is expected to be the most balanced variant when candidate quality is diverse enough.

## Official Evaluation

For official I2EBench evaluation, export a method directory with `scripts/export_i2ebench_format.py --round-aware` and run the official evaluator from the I2EBench repository. The local metrics here are not leaderboard numbers.

For the 100-sample comparison, round-aware evaluator-format exports were generated locally for all four methods under:

```text
data/i2ebench/EditBench/EditResult*/BGReplacement/{method_name}/
```

Each method has 100 exported images distributed across `EditResult`, `EditResult_2nd`, `EditResult_3nd`, and `EditResult_5nd`. These generated evaluator files are intentionally ignored by Git.
