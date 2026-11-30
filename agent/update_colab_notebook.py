import json

with open("notebooks/finetune_qlora.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        src = cell["source"]

        # 1. In Section 2: check files exist, check leakage, do NOT regenerate!
        if "!python -m harness.build_sft_data" in src:
            cell["source"] = (
                "# Verify corrected datasets exist and check for data leakage\n"
                "import os\n"
                "assert os.path.exists('data_sft_fixed.jsonl'), 'data_sft_fixed.jsonl is missing! Run agent.fix_sft_data first.'\n"
                "assert os.path.exists('data_dpo_fixed.jsonl'), 'data_dpo_fixed.jsonl is missing! Run agent.fix_dpo_data first.'\n"
                "!python -m harness.leakage_check data_sft_fixed.jsonl\n"
                "!python -m harness.leakage_check data_dpo_fixed.jsonl"
            )

        # 2. In SFT dataset loader: load data_sft_fixed.jsonl and print record count
        if "from datasets import Dataset" in src and "sft_ds" in src:
            cell["source"] = (
                "from datasets import Dataset\n"
                "rows = [json.loads(l) for l in open('data_sft_fixed.jsonl', encoding='utf-8')]\n"
                "print(f'Successfully loaded {len(rows)} validated examples from data_sft_fixed.jsonl')\n"
                "# prompt-completion format: the loss is computed only on the answer, not on the long prompt\n"
                "sft_ds = Dataset.from_list([{'prompt': r['messages'][:-1], 'completion': [r['messages'][-1]]} for r in rows])\n"
                "sft_ds = sft_ds.shuffle(seed=SEED)\n"
                "print(sft_ds)\n"
                "print('Sample completion:', rows[0]['messages'][-1]['content'])"
            )

        # 3. In Section 5 (DPO): load data_dpo_fixed.jsonl directly, NEVER regenerate random rejected answers!
        if 'seeds = [json.loads(l) for l in open("data_sft.dpo_seed.jsonl")]' in src or 'with open("data_dpo_fixed.jsonl", "w")' in src or 'if TRAIN_TYPE == "A2":\n    from harness.common import Corpus' in src:
            cell["source"] = (
                "if TRAIN_TYPE == 'A2':\n"
                "    # Load pre-built, strictly grounded, and validated DPO pairs\n"
                "    pairs = [json.loads(l) for l in open('data_dpo_fixed.jsonl', encoding='utf-8')]\n"
                "    print(f'Successfully loaded {len(pairs)} validated preference pairs from data_dpo_fixed.jsonl')\n"
                "    print('Sample chosen:', pairs[0]['chosen'][0]['content'])\n"
                "    print('Sample rejected:', pairs[0]['rejected'][0]['content'])"
            )

        # 4. Remove redundant leakage check cell in DPO if it was run earlier or keep clean check
        if src.strip() == "if TRAIN_TYPE == \"A2\":\n    !python -m harness.leakage_check data_dpo_fixed.jsonl":
            cell["source"] = (
                "if TRAIN_TYPE == 'A2':\n"
                "    print('DPO pairs verified for leakage during dataset preparation.')"
            )

with open("notebooks/finetune_qlora.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Colab notebook finetune_qlora.ipynb updated successfully!")
