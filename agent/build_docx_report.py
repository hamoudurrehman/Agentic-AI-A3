"""Generate the complete Group G30 final report in DOCX (and PDF via Word COM if available)."""
from __future__ import annotations

from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill_hex)
    tcPr.append(shd)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]):
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        set_cell_shading(hdr_cells[i], "1E293B")
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
                r.font.color.rgb = RGBColor(255, 255, 255)
    for r_idx, row in enumerate(rows):
        cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            cells[c_idx].text = val
            set_cell_shading(cells[c_idx], bg)
            for p in cells[c_idx].paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9)
    doc.add_paragraph()


def build_report():
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.75)
        section.bottom_margin = Inches(0.75)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    # Title block
    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("QanoonArena: M3 (Timeline Graph Memory) with A2 (QLoRA SFT + DPO)")
    r.bold = True
    r.font.size = Pt(16)
    r.font.color.rgb = RGBColor(15, 23, 42)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r2 = sub.add_run(
        "Group G30 | AI-4016 Agentic AI, Fall 2026 | FAST-NUCES Islamabad\n"
        "Hamoud Ur Rehman (i23-0607), Muhammad Abdullah (i23-0521), Abdullah Razzaq (i23-0057)"
    )
    r2.font.size = Pt(10)
    r2.font.color.rgb = RGBColor(71, 85, 105)

    # 1. Method
    doc.add_heading("1. Method", level=1)

    doc.add_heading("1.1 Memory (M3: Temporal Graph Memory)", level=2)
    doc.add_paragraph(
        "We implemented TemporalGraphMemory (M3) in agent/memory/m3_temporal.py as a per-session directed graph "
        "(networkx.DiGraph) featuring five node types (matter, date, law, amendment, party) and three directed edge "
        "relations (occurred_on, concerns, amended_by). Write policy: after each turn, write() extracts calendar "
        "dates normalized to ISO YYYY-MM-DD (plus standalone years), legal matter phrases, party roles, and statutory "
        "section references (e.g., PPC-182, TPA-72), linking statutory nodes to official amendment notes and years "
        "from Corpus.meta['amended_by']. Explicit user corrections (e.g., 'sorry', 'not X, it was Y') prune stale "
        "occurred_on edges and attach the updated date node with corrected=True. Raw retrieved text chunks and "
        "conversational filler are never stored. Read policy: before retrieval, read() formats active matters, dates, "
        "parties, and chronologically sorted amendment histories within the 768-token budget using fit_to_budget, and "
        "populates MemoryRead.retrieval_hint with Act names, section numbers, and matter keywords so BM25 retrieves "
        "the exact statute even on short follow-up turns."
    )

    doc.add_heading("1.2 Training (A2: QLoRA SFT + DPO)", level=2)
    doc.add_paragraph(
        "Starting from harness.build_sft_data on train.jsonl (1,851 raw examples), a systematic audit "
        "(FINAL_DATASET_AUDIT.md) uncovered window-memory antecedent loss in T3/T4, truncated T1 extracts, 48 duplicate "
        "prompt groups (432 rows), and ungrounded T2 excerpt claims. We remediated both datasets to 1,467 strictly "
        "grounded, deduplicated records (data_sft_fixed.jsonl and data_dpo_fixed.jsonl), verified with zero overlap "
        "via harness.leakage_check. Using exact harness/config.yaml controls on Qwen/Qwen3-4B-Instruct-2507 (4-bit NF4, "
        "max_seq_len=2048), we ran QLoRA SFT for 2 epochs (184 steps, r=16, alpha=32, dropout=0.05, lr=2e-4, effective "
        "batch size 8; loss 0.6065 -> 0.0110 in 5,677.8s), followed by 1 epoch of DPO (158 steps, beta=0.1, lr=5e-5; "
        "reward margin 2.67 -> 16.78 in 10,418.2s; 4.47 GPU-hours total). DPO rejected pairs cite an alternative "
        "retrieved prompt document when multiple documents exist, falsely abstain on single-document prompts, or assert "
        "ungrounded claims when chosen validly abstains. Adapter weights (adapters/a2, hash 88a214c99436) are hosted at "
        "https://huggingface.co/MAbdullah542005/qanoon-ckpt."
    )

    for img_path, cap in [
        ("report/sft_loss.png", "Figure 1: QLoRA SFT training loss curve (184 steps, 1,467 examples)."),
        ("report/dpo_margin.png", "Figure 2: DPO reward margin progression (158 steps, 1,467 pairs)."),
    ]:
        if Path(img_path).exists():
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(img_path, width=Inches(5.6))
            cp = doc.add_paragraph(cap)
            cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cp.runs[0].italic = True
            cp.runs[0].font.size = Pt(9)

    doc.add_heading("1.3 Citation Monitor (cite_check.py)", level=2)
    doc.add_paragraph(
        "In agent/cite_check.py, we implemented a deterministic 'drop' policy matching harness/metrics.py: a citation "
        "is retained iff corpus.exists(c) and either c is in allowed_ids (retrieved + memory) or its version-free base "
        "ID is in allowed_base. Ungrounded citations are dropped (action='dropped' in the cite_check trace span), while "
        "valid citations and answer.abstain remain untouched to avoid unnecessary refusals."
    )

    # 2. Results
    doc.add_heading("2. Experimental Results", level=1)
    doc.add_paragraph(
        "Pilot timing on Kaggle T4 measured 19.68s/turn (projecting >5 hours per full 371-session run). Due to "
        "Kaggle GPU time constraints before the deadline, official --backend hf evaluation was completed with seed 13 "
        "on a 40-session stratified T1-T5 subset of the secret test (test_stratified, 71 turns: 12 T1, 12 T2, 3 T3, "
        "3 T4, 10 T5; unlabeled) and on the 5-session scored example split (M3+A2: score 47.00, accuracy 0.200, "
        "citation F1 1.000, abstain F1 0.333, memory recall 0.000, 1,364.8 tokens/turn). Smoke regression checks under "
        "--backend mock scored 31.58 (M0+A0) vs. 53.67 (M3+A0). Full 3-seed dev evaluations and a standalone M3 budget "
        "ablation were not run under --backend hf and are documented in DEVIATIONS.md."
    )

    add_table(
        doc,
        ["Version", "Tokens/turn", "Mem. tokens", "Abstain rate", "Parse OK", "Ungrounded dropped", "Wall time (s)"],
        [
            ["M0+A0", "1874.5", "93.9", "26/71 (36.6%)", "71/71 (100%)", "3 (3 turns)", "892.1"],
            ["M3+A0", "1643.5", "34.5", "27/71 (38.0%)", "71/71 (100%)", "2 (2 turns)", "797.0"],
            ["M0+A2", "1886.1", "84.7", "69/71 (97.2%)", "63/71 (88.7%)", "0 (0 turns)", "1584.3"],
            ["M3+A2", "1743.6", "19.4", "69/71 (97.2%)", "63/71 (88.7%)", "0 (0 turns)", "1641.7"],
        ],
    )

    doc.add_paragraph(
        "Observed Effects: On test_stratified (hf), M3 reduced token usage by -231.0 tokens/turn (-12.3%) on A0 and "
        "-142.5 tokens/turn (-7.6%) on A2, while cutting A0 wall-clock latency by 10.7%. DPO training (A2) completely "
        "eliminated ungrounded citations (0 vs. 3 in M0+A0 and 2 in M3+A0), but introduced an aggressive abstention "
        "bias (97.2% abstain=true) and 8 JSON truncations per configuration at max_new_tokens=384."
    )

    add_table(
        doc,
        ["Version", "Latency p50 (ms)", "Latency p95 (ms)", "Training GPU-hours"],
        [
            ["M0+A0", "10872", "24455", "0"],
            ["M3+A0", "10275", "23602", "0"],
            ["M0+A2", "17520", "63635", "4.47"],
            ["M3+A2", "17243", "63774", "4.47"],
        ],
    )

    if Path("report/dashboard.png").exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.add_run().add_picture("report/dashboard.png", width=Inches(6.5))
        cp = doc.add_paragraph("Figure 3: 4-version comparison dashboard (test_stratified, --backend hf, seed 13).")
        cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cp.runs[0].italic = True
        cp.runs[0].font.size = Pt(9)

    # 3. Analysis
    doc.add_heading("3. Error Analysis & Annotated Traces", level=1)
    add_table(
        doc,
        ["Version", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8", "Total"],
        [
            ["M0+A0", "2", "0", "5", "0", "3", "1", "0", "0", "11"],
            ["M3+A0", "2", "0", "1", "0", "2", "2", "0", "0", "7"],
            ["M0+A2", "0", "0", "5", "0", "0", "0", "7", "8", "20"],
            ["M3+A2", "0", "0", "2", "0", "0", "0", "12", "8", "22"],
            ["Total", "4", "0", "13", "0", "5", "3", "19", "16", "60"],
        ],
    )

    doc.add_paragraph(
        "M3 cut memory-forgetting errors (E3) from 5 to 1 on A0 and from 5 to 2 on A2. Conversely, because the "
        "remediated SFT/DPO datasets converted T3/T4 memory-loss turns and 64 T2 turns into abstentions (26.4% of "
        "training pairs) and used false abstentions as negative targets only on single-document prompts, A2 learned "
        "a strong prior toward emitting abstain=true (E7: 19 errors) even when producing the correct legal answer."
    )

    doc.add_heading("3.1 Success Trace (TST-S-0081, M3+A0, Type T4)", level=2)
    doc.add_paragraph(
        "Turn 1 stated: 'My neighbour gave false information to the police... I am reading section 182 of the Pakistan "
        "Penal Code, 1860.' memory_write stored party:neighbour and law:PPC-182 along with 2 amendment nodes. At Turn 5 "
        "('Has the provision I am reading been amended over the years?'), M3 memory_read returned 'Subject Law: Pakistan "
        "Penal Code, 1860 Section 182 (PPC-182); Most recent change in 2017' (mem_tokens=156) and passed retrieval_hint="
        "'Pakistan Penal Code, 1860 Section 182 PPC-182'. BM25 retrieved PPC-182, and M3+A0 answered accurately: "
        "'Act No. IV of 2017, section 2' (citations=['PPC-182'], abstain=false, tokens_in=1725, latency=7,828 ms). "
        "By contrast, M0+A0 forgot Turn 1, retrieved SHC-107060, and hallucinated a 1940 Transfer of Property Act amendment (E3)."
    )

    doc.add_heading("3.2 Failure Trace (EX-T3-0003 Turn 5, M3+A2, Type T3)", level=2)
    doc.add_paragraph(
        "M3 memory_read recalled Turn 1 ('Case fact: care to be taken by bailee [Date of Occurrence: 4 March 2025]', "
        "mem_tokens=63), BM25 retrieved CA-151, and M3+A2 explicitly answered that Section 151 of the Contract Act, 1872 "
        "applies with citations=['CA-151']—yet set abstain=true (E7, latency=36,502 ms), yielding 0 on correct and memory_recall."
    )

    # 4. Limitations & Ethics
    doc.add_heading("4. Limitations, Ethics, and Deviations", level=1)
    doc.add_paragraph(
        "This system is strictly an AI-4016 academic research prototype, not legal advice. Two key technical limitations "
        "remain: (1) rule-based extraction in M3 missed informal T3 phrasing without 'matter about' cues (e.g., TST-S-0139); "
        "(2) A2 frequently emits valid statutory explanations paired with abstain=true or truncates JSON at 384 tokens (E8), "
        "which could mislead a lay user. Due to Kaggle GPU time constraints (~19.7s/turn), full 3-seed evaluations on dev "
        "and all 371 secret test sessions, plus a standalone M3 budget ablation under --backend hf, were not completed "
        "(all deviations documented in DEVIATIONS.md)."
    )

    # 5. Contributions
    doc.add_heading("5. Member Contributions", level=1)
    for line in [
        "Hamoud Ur Rehman (i23-0607): Built M3 temporal graph memory, citation monitor (cite_check.py), dataset audit/remediation pipeline, Kaggle evaluation execution, and report synthesis.",
        "Muhammad Abdullah (i23-0521): Executed QLoRA SFT and DPO fine-tuning on Qwen3-4B-Instruct-2507, published MAbdullah542005/qanoon-ckpt, and contributed to Step 1 authoring/review.",
        "Abdullah Razzaq (i23-0057): Authored and peer-reviewed Step 1 datasets, constructed the stratified T1-T5 evaluation subset, and verified trace exports and error labeling.",
    ]:
        doc.add_paragraph(line, style="List Bullet")

    out_docx = Path("report/QanoonArena_G30_Report.docx").resolve()
    out_docx.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(out_docx))
    print(f"Saved {out_docx}")

    # Convert to PDF via Microsoft Word COM if available
    try:
        import win32com.client
        word = win32com.client.Dispatch("Word.Application")
        word.Visible = False
        wdoc = word.Documents.Open(str(out_docx))
        out_pdf = out_docx.with_suffix(".pdf")
        wdoc.SaveAs(str(out_pdf), FileFormat=17)  # 17 = wdFormatPDF
        wdoc.Close()
        word.Quit()
        print(f"Exported PDF -> {out_pdf}")
    except Exception as e:
        print(f"Word PDF export skipped ({e})")


if __name__ == "__main__":
    build_report()
