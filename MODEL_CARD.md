# MODEL_CARD.md — Group G30, training type A2

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face or Google Drive) | https://huggingface.co/MAbdullah542005/qanoon-ckpt (subfolder `adapters/a2`) |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from `harness/config.yaml`) |
| Method | QLoRA SFT (`adapters/a1`), followed by DPO (`adapters/a2`) |
| Adapter hash (from the run manifest `adapter_hash`) | `88a214c99436` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data` on `harness/data/train.jsonl`, audited and remediated into `data_sft_fixed.jsonl` and `data_dpo_fixed.jsonl` (see `FINAL_DATASET_AUDIT.md`) |
| Number of SFT examples | 1,467 (deduplicated and grounded from 1,851 raw examples) |
| Leakage check passed (paste the output line) | `OK: no overlap with evaluation questions.` (verified on both `data_sft_fixed.jsonl` and `data_dpo_fixed.jsonl`) |
| A2 only: number of preference pairs | 1,467 |
| A2 only: how the rejected answers were made | Deterministic prompt-grounded negative construction in `agent/master_remediation.py`: (1) when `chosen` cites a valid document `D*` and multiple documents exist in the prompt, `rejected` cites an alternative retrieved prompt document `D_alt != D*` with an incorrect legal claim; (2) for single-document prompts where no alternative document exists in context, `rejected` falsely abstains (`abstain=true`); (3) when `chosen` validly abstains, `rejected` makes an unsupported assertion citing a supplied prompt document. Every rejected citation is strictly verified against the prompt's `DOCUMENTS` block. |

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | SFT: 2 (`184` steps) / DPO: 1 (`158` steps) |
| LoRA r / alpha / dropout | `16` / `32` / `0.05` (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) |
| Learning rate (SFT) | `0.0002` (cosine schedule, warmup 0.03) |
| DPO beta and learning rate (A2) | `beta = 0.1`, `dpo_learning_rate = 0.00005` |
| Max sequence length | `2048` |
| Seed | `13` |

## Cost
| Item | Value |
| --- | --- |
| GPU (e.g. Colab T4 16 GB) | Cloud T4 GPU (`load_in_4bit=true`, NF4, fp16 compute) |
| Training time (wall clock) | Final SFT: `5,677.8 s` (`94.6 min`) + DPO: `10,418.2 s` (`173.6 min`) = `16,096.0 s` (`268.3 min`, from `outputs/time_log.json`) |
| GPU-hours | `4.47` GPU-hours (final SFT `1.58 h` + DPO `2.89 h`; earlier SFT runs logged `1,855.1 s`, `3,643.5 s`, `1,858.8 s`) |

## Training curves
- SFT training loss (step 10: `0.6065` -> step 180: `0.0110`): `report/sft_loss.png`
- DPO reward margin (step 10: `2.67` -> step 130: `17.87`, `rewards/accuracies = 1.0` from step 50 onward): `report/dpo_margin.png`

## Results on the evaluated splits (`--backend hf`, seed `13`)
*Note: Full `dev` 3-seed evaluation was not run due to Kaggle GPU time limits (~19.7s/turn). Observed `--backend hf` runs cover `example` (5 scored turns) and `test_stratified` (40 stratified sessions / 71 turns from `secret_test_questions.jsonl`).*

| Split & Version | Score | Accuracy | Citation F1 | Abstain F1 | Ungrounded Citations | Tokens / Turn | Latency p50 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `example`: `M3+A2` (5 scored turns) | 47.00 | 0.200 | 1.000 | 0.333 | 0 | 1364.8 | 16828 |
| `test_stratified`: `M0+A0` (71 turns) | — | — | — | — | 3 dropped by `cite_check` | 1874.5 | 10872 |
| `test_stratified`: `M3+A0` (71 turns) | — | — | — | — | 2 dropped by `cite_check` | 1643.5 | 10275 |
| `test_stratified`: `M0+A2` (71 turns) | — | — | — | — | 0 | 1886.1 | 17520 |
| `test_stratified`: `M3+A2` (71 turns) | — | — | — | — | 0 | 1743.6 | 17243 |

## Known failure cases
1. **`EX-T3-0003` Turn 5 (`M3+A2`, `example`, seed 13) — Error `E7`:** `M3` successfully recalled the bailment fact and retrieved `CA-151`, and the model explicitly answered that Section 151 of the Contract Act, 1872 applies with `citations: ["CA-151"]`, yet emitted `"abstain": true` due to DPO over-abstention bias.
2. **`EX-T4-0004` Turn 5 (`M3+A2`, `example`, seed 13) — Error `E7`:** `M3` surfaced the 1929 amendment note for `TPA-72` and the model accurately answered *"Subs. by Act No. XX of 1929... dated 1929"* with `citations: ["TPA-72"]`, yet emitted `"abstain": true`.
3. **`TST-T2-0025` Turn 1 (`M0+A2` & `M3+A2`, `test_stratified`, seed 13) — Error `E8`:** Model generated verbose excerpt commentary exceeding `max_new_tokens = 384`, resulting in truncated unclosed JSON (`parse_ok = false`, latency ~63.6 s p95).
4. **`TST-S-0186` Turn 1 (`M0+A2` & `M3+A2`, `test_stratified`, seed 13) — Error `E7`:** Model correctly retrieved and cited `["LA-4"]` (Limitation Act s. 4 on court holidays), whereas `M0+A0`/`M3+A0` answered `"No, he will not lose his right to appeal"`, yet `A2` abstained (`abstain = true`).
