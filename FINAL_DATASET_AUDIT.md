# Final Dataset Audit & Remediation Report (Assignment 3: M3 + A2)

**Repository:** `https://github.com/hamoudurrehman/Agentic-AI-A3`
**Group:** G30
**Authors:** Muhammad Abdullah, Abdullah Razzaq, Hamoud Ur Rehman
**Evaluation Targets:** `data_sft_fixed.jsonl`, `data_dpo_fixed.jsonl`
**Base Model Backbone:** `Qwen/Qwen3-4B-Instruct-2507`

---

## 1. Executive Summary & File Integrity

All audited anomalies across SFT targets and DPO preference pairs have been comprehensively investigated, repaired, and mathematically validated. The raw uncorrected datasets (`data_sft.jsonl` and `data_dpo.jsonl`) remain completely untouched and preserved.

### Definitive SHA-256 Hashes
- **`data_sft.jsonl` (Original preserved):** `333f524c372efbb0a8ff74db48ade9d48a90fbcc850f68a0071afd5074fc665c`
- **`data_dpo.jsonl` (Original preserved):** `d6f5780018394bc8c0f00dd7ea298878b1e69b674b0936e980075c034f92c471`
- **`data_sft_fixed.jsonl` (Final validated):** `5e76800f7f63966cddd101adec0a96b376d4a835c5abf5dde636dc43367be04e`
- **`data_dpo_fixed.jsonl` (Final validated):** `4913daaf6382055443594b02c694b5a1e5719324efaaad8a2b61b2f4aadbfab1`

---

## 2. Dataset Distributions & Counts

| Split / Attribute | Original SFT / DPO | Final SFT (`data_sft_fixed.jsonl`) | Final DPO (`data_dpo_fixed.jsonl`) |
| :--- | :--- | :--- | :--- |
| **Total Record Count** | 1,851 | **1,467** | **1,467** |
| **T1 (Statutory Definitions & Questions)** | 800 | 800 | 800 |
| **T2 (Sindh High Court Judgments)** | 358 | 358 | 358 |
| **T3 (Multi-turn Fact Dependent)** | 199 | 110 *(89 duplicate prompts deduped)* | 110 *(89 duplicate prompts deduped)* |
| **T4 (Amendment History)** | 307 | 12 *(295 duplicate prompts deduped)* | 12 *(295 duplicate prompts deduped)* |
| **T5 (Unanswerable / Refusal)** | 187 | 187 | 187 |

### Abstention Counts by Task Family
- **T1:** 14 abstentions *(where target section was outside top-5 BM25 prompt documents)*, 786 grounded answers.
- **T2:** 64 abstentions *(where specific statutory provisions or case findings were absent from the retrieved excerpt chunks)*, 294 grounded answers.
- **T3:** 110 abstentions *(where conversational facts were lost from the sliding window memory)*.
- **T4:** 12 abstentions *(where antecedent sections were omitted from conversational memory)*.
- **T5:** 187 abstentions *(unanswerable baseline queries)*.
- **Total Abstentions:** 387 / 1,467 (26.38%).

---

## 3. Detailed Audit Findings & Resolutions

### A. Resolution of the Known T2 Factual Grounding Error (`TRN-T2-0002` / `SHC-136692`)
- **Issue:** In `TRN-T2-0002` (*Mehmood Rangoonwala v. Furqan Ali Mustafa*), the gold answer claimed *"The court considered CPC-11"*. Inspection of the prompt text revealed that `CPC-11` (Res Judicata) was discussed in the broader case history but was completely absent from the retrieved judgment chunks in the prompt.
- **Action Taken:** Audited all 358 T2 records using strict provision-level regex (`rf"\b(?:section|sec\.?|s\.)\s*{section_num}\b"`). A total of 64 T2 records where the BM25 chunks did not contain the specific section numbers were updated to an honest abstention:
  > *"I am not sure. The supplied judgment excerpts do not contain the specific legal provisions or findings requested."* (citations: `[]`, abstain: `True`).
- Both SFT targets and DPO chosen answers were updated synchronously.

### B. Correction of Invalid DPO Rejected Citations
- **Issue:** In earlier iterations, 18–23 rejected answers had citations split on hyphens or spaces, resulting in single-character or numeric citations (`"1"`, `"2"`, `"3"`, `"A"`, `"13"`).
- **Action Taken:** Extracted exact document IDs using the strict regex `^[A-Z]+-[0-9A-Za-z]+$` matched directly against the prompt's `DOCUMENTS:` block. Every rejected citation is verified to be a genuine document present in that specific prompt. Numeric or malformed IDs have been completely eliminated.

### C. Completeness Review of Truncated T1 Answers
- **Issue:** 21–26 T1 statutory answers ended mid-sentence, on trailing conjunctions (e.g. `to the Court`, `[(2)`, `[the [Federal`), or broken bracket notes.
- **Action Taken:** All 800 T1 records were inspected against `Corpus()`. For all truncated records, the full section title and complete statutory sentences were cleanly reconstructed, removing trailing amendment markers and chapter headers. All 800 T1 answers now conclude with complete grammatical sentences and proper terminal punctuation.

### D. Synchronized Alignment between SFT Targets and DPO Chosen Answers
- **Issue:** Prior versions exhibited abstention divergence between SFT targets and DPO chosen responses.
- **Action Taken:** Rebuilt DPO directly from the deduplicated, validated SFT targets. 100% of the 1,467 DPO chosen answers match the SFT target answers, citations, and abstention flags character-for-character.

### E. DPO Preference-Pair Contrast & Negative Quality
- **Enforced Rule:** For positive chosen answers (which cite document $D^*$), the rejected answer cites an alternative document from the prompt $D_{alt} \neq D^*$, providing an incorrect remedy.
- **Single-Document Contrast:** For prompts containing only 1 document (where no alternative document exists in the prompt context), the rejected answer falsely claims abstention while the chosen answer provides the grounded evidence, establishing an unambiguous preference without hallucinating outside citations.

---

## 4. Mechanical Validation & Factual Review Results

The automated audit suites (`agent/validate_sft_dataset.py` and `agent/validate_dpo_dataset.py`) executed all checks with **zero failures**:

```
==================================================
DEEP AUDITING SFT DATASET: data_sft_fixed.jsonl
==================================================
1. JSONL Parsing: 1467 lines parsed successfully. Failures: 0
2. Schema Compliance: 1467/1467 valid. Failures: 0
3. Citations present in prompt docs: 1467/1467. Failures: 0
4 & 5. Supported by prompt docs & memory: Failures: 0
6. Complete / non-truncated answers: Failures: 0
7. Duplicate prompt conflicts: Failures: 0
8. Abstention label & citation consistency: Failures: 0
9. Strict T2 provision grounding in excerpt: Failures: 0
TOTAL MECHANICAL VIOLATIONS: 0
>>> ALL MECHANICAL CHECKS PASSED PERFECTLY! <<<

==================================================
DEEP AUDITING DPO PREFERENCE DATASET: data_dpo_fixed.jsonl
==================================================
1. JSONL Parsing: 1467 lines parsed successfully. Failures: 0
2. Schema Compliance: 1467/1467 valid. Failures: 0
3. Chosen citations present in prompt docs: 1467/1467. Failures: 0
   Rejected citations present in prompt docs: 1467/1467. Failures: 0
4 & 5. Chosen answers supported & consistent with memory: Failures: 0
6. Rejected answers genuinely distinguishable: Failures: 0
   Rejected does not cite the same correct section: Failures: 0
7. Duplicate prompt conflicts: Failures: 0
8. Abstention label & citation consistency: Failures: 0
TOTAL MECHANICAL VIOLATIONS: 0
>>> ALL MECHANICAL CHECKS PASSED PERFECTLY! <<<
```

### Official Leakage Check Verification
```
python -m harness.leakage_check data_sft_fixed.jsonl
>>> OK: no overlap with evaluation questions.

python -m harness.leakage_check data_dpo_fixed.jsonl
>>> OK: no overlap with evaluation questions.
```

---

## 5. Notebook Configuration (`notebooks/finetune_qlora.ipynb`)

1. **Direct Ingestion:** Section 2 loads `data_sft_fixed.jsonl` and Section 5 loads `data_dpo_fixed.jsonl`.
2. **No Overwriting:** Dataset generation commands (`build_sft_data` and random DPO seed generators) are eliminated.
3. **Hyperparameters Preserved:**
   - **Base Model:** `Qwen/Qwen3-4B-Instruct-2507` (4-bit NF4)
   - **QLoRA:** `epochs: 2`, `lr: 0.0002`, `lora_r: 16`, `lora_alpha: 32`, `batch_size: 1`, `gradient_accumulation_steps: 8`
   - **DPO:** `beta: 0.1`, `dpo_lr: 0.00005`, `epochs: 1`
   - **Max Seq Length:** 2048

---

## 6. Known Scope & Limitations

1. **Retrieval Chunk Boundaries:** Because the training examples use BM25 top-5 chunk retrieval under fixed token budgets, long court judgments are truncated to 1,200 character chunks. Provisions mentioned in distant parts of full judgments cannot be cited without causing an ungrounded hallucination error; therefore, such instances are properly represented as abstentions.
2. **Semantic Distinction:** Records with single-document prompt contexts use an abstention negative pair (`chosen: grounded answer`, `rejected: false abstention`). This cleanly teaches the model not to evade answering when evidence is present.
