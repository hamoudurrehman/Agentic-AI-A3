import json

with open("notebooks/finetune_qlora.ipynb", "r", encoding="utf-8") as f:
    nb = json.load(f)

for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        src = cell["source"]
        if "data_sft.jsonl" in src:
            cell["source"] = src.replace("data_sft.jsonl", "data_sft_fixed.jsonl")
        if "data_dpo.jsonl" in src:
            cell["source"] = src.replace("data_dpo.jsonl", "data_dpo_fixed.jsonl")

with open("notebooks/finetune_qlora.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)

print("Notebook updated cleanly!")
