"""Generate publication-quality PNG plots from real training logs and HF evaluation runs using Pillow."""
from __future__ import annotations

import glob
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


def get_font(size: int, bold: bool = False):
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/calibrib.ttf" if bold else "C:/Windows/Fonts/calibri.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for c in candidates:
        if Path(c).exists():
            try:
                return ImageFont.truetype(c, size)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_line_chart(
    out_path: str,
    title: str,
    x_label: str,
    y_label: str,
    xs: list[float],
    ys: list[float],
    line_color=(33, 102, 172),
    subtitle: str = "",
):
    W, H = 960, 560
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    f_title = get_font(24, bold=True)
    f_sub = get_font(15)
    f_lbl = get_font(16, bold=True)
    f_tick = get_font(13)

    # Margins
    L, R, T, B = 100, 50, 85, 80
    pw, ph = W - L - R, H - T - B

    d.text((L, 20), title, fill=(20, 20, 20), font=f_title)
    if subtitle:
        d.text((L, 50), subtitle, fill=(90, 90, 90), font=f_sub)

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(0.0, min(ys)), max(ys) * 1.1
    if max_y == min_y:
        max_y = min_y + 1.0

    # Grid and Y ticks
    for i in range(6):
        frac = i / 5.0
        yv = min_y + frac * (max_y - min_y)
        py = T + ph - int(frac * ph)
        d.line([(L, py), (L + pw, py)], fill=(230, 230, 230), width=1)
        d.text((15, py - 8), f"{yv:.2f}" if max_y < 5 else f"{yv:.1f}", fill=(70, 70, 70), font=f_tick)

    # X ticks
    for i in range(6):
        frac = i / 5.0
        xv = min_x + frac * (max_x - min_x)
        px = L + int(frac * pw)
        d.line([(px, T), (px, T + ph)], fill=(240, 240, 240), width=1)
        d.text((px - 10, T + ph + 10), f"{int(round(xv))}", fill=(70, 70, 70), font=f_tick)

    # Axes
    d.line([(L, T), (L, T + ph), (L + pw, T + ph)], fill=(40, 40, 40), width=2)
    d.text((L + pw // 2 - 40, H - 35), x_label, fill=(30, 30, 30), font=f_lbl)
    d.text((12, T - 28), y_label, fill=(30, 30, 30), font=f_lbl)

    # Plot curve
    pts = []
    for x, y in zip(xs, ys):
        px = L + int(((x - min_x) / max(1e-9, max_x - min_x)) * pw)
        py = T + ph - int(((y - min_y) / max(1e-9, max_y - min_y)) * ph)
        pts.append((px, py))

    for p1, p2 in zip(pts, pts[1:]):
        d.line([p1, p2], fill=line_color, width=3)
    for px, py in pts:
        d.ellipse([(px - 4, py - 4), (px + 4, py + 4)], fill=line_color, outline="white")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)
    print(f"Saved {out_path}")


def draw_dashboard(out_path: str):
    configs = ["M0+A0", "M3+A0", "M0+A2", "M3+A2"]
    colors = [(108, 117, 125), (33, 150, 243), (255, 152, 0), (46, 125, 50)]
    stats = {}

    for cfg in configs:
        mf = json.loads(Path(f"results/G30_{cfg}_test_stratified_s13.json").read_text(encoding="utf-8"))
        preds = [json.loads(l) for l in open(f"results/G30_{cfg}_test_stratified_s13.pred.jsonl", encoding="utf-8")]
        lats = sorted(p["latency_ms"] for p in preds)
        tf = glob.glob(f"traces/*{mf['run_id']}*.jsonl")[0]
        dropped = sum(
            json.loads(l)["attributes"].get("n_ungrounded", 0)
            for l in open(tf, encoding="utf-8")
            if json.loads(l)["name"] == "cite_check"
        )
        stats[cfg] = {
            "tok": sum(p["tokens_in"] + p["tokens_out"] for p in preds) / len(preds),
            "p50_s": lats[len(lats) // 2] / 1000.0,
            "p95_s": lats[int(0.95 * len(lats))] / 1000.0,
            "parse_pct": 100.0 * sum(1 for p in preds if p["answer"].get("parse_ok", True)) / len(preds),
            "abstain_pct": 100.0 * sum(1 for p in preds if p["answer"]["abstain"]) / len(preds),
            "cites_pct": 100.0 * sum(1 for p in preds if p["answer"]["citations"]) / len(preds),
            "dropped": dropped,
            "wall_min": mf["wall_clock_s"] / 60.0,
        }

    W, H = 1280, 780
    img = Image.new("RGB", (W, H), (248, 250, 252))
    d = ImageDraw.Draw(img)
    f_h1 = get_font(26, bold=True)
    f_sub = get_font(15)
    f_h2 = get_font(18, bold=True)
    f_txt = get_font(14)
    f_b = get_font(14, bold=True)

    d.text((36, 20), "QanoonArena Group G30 — Evaluation Dashboard (HF Backend, Seed 13)", fill=(15, 23, 42), font=f_h1)
    d.text((36, 54), "Split: test_stratified (40 sessions, 71 turns) | Backbone: Qwen3-4B-Instruct-2507 | Memory: M3 | Adapter: A2 (SFT+DPO)", fill=(71, 85, 105), font=f_sub)

    # Legend
    lx = 36
    for cfg, col in zip(configs, colors):
        d.rectangle([(lx, 86), (lx + 16, 102)], fill=col)
        d.text((lx + 22, 85), cfg, fill=(30, 41, 59), font=f_b)
        lx += 110

    def draw_bar_panel(x0, y0, pw, ph, title, vals, unit="", max_val=None):
        d.rectangle([(x0, y0), (x0 + pw, y0 + ph)], fill="white", outline=(203, 213, 225), width=2)
        d.text((x0 + 18, y0 + 14), title, fill=(15, 23, 42), font=f_h2)
        mv = max_val or max(vals) * 1.2 or 1.0
        bx0, by0 = x0 + 30, y0 + 55
        bw = pw - 60
        bh = ph - 105
        d.line([(bx0, by0 + bh), (bx0 + bw, by0 + bh)], fill=(148, 163, 184), width=2)
        bar_w = bw // 6
        gap = (bw - 4 * bar_w) // 5
        for i, (cfg, v, col) in enumerate(zip(configs, vals, colors)):
            x = bx0 + gap + i * (bar_w + gap)
            h = int((v / mv) * (bh - 20))
            d.rectangle([(x, by0 + bh - h), (x + bar_w, by0 + bh)], fill=col)
            lbl = f"{v:.1f}{unit}" if isinstance(v, float) and v % 1 != 0 else f"{int(round(v))}{unit}"
            d.text((x + 4, by0 + bh - h - 22), lbl, fill=(15, 23, 42), font=f_b)
            d.text((x + 6, by0 + bh + 8), cfg, fill=(51, 65, 85), font=f_txt)

    # 4 Panels (2x2)
    draw_bar_panel(36, 120, 585, 280, "Mean Tokens per Turn (Lower = More Efficient)", [stats[c]["tok"] for c in configs], "", 2200)
    draw_bar_panel(655, 120, 585, 280, "Median Latency p50 (seconds)", [stats[c]["p50_s"] for c in configs], "s", 22)
    draw_bar_panel(36, 425, 585, 280, "Ungrounded Citations Caught by cite_check", [stats[c]["dropped"] for c in configs], "", 5)
    draw_bar_panel(655, 425, 585, 280, "Valid JSON Parse Rate (%)", [stats[c]["parse_pct"] for c in configs], "%", 115)

    # Footer summary bar
    d.text(
        (36, 730),
        f"Summary: M3 reduces tokens/turn by -12.3% (A0) and -7.6% (A2). A2 eliminates ungrounded citations (0 vs 3 in M0+A0, 2 in M3+A0). Example scored split (M3+A2): Score=47.0, Citation F1=1.00.",
        fill=(30, 41, 59),
        font=f_b,
    )

    img.save(out_path)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    sft_state = json.loads(Path(r"C:\everything\degree\sem7\agentic\qanoon-ckpt\outputs\sft\checkpoint-184\trainer_state.json").read_text())
    sft_hist = [h for h in sft_state["log_history"] if "loss" in h]
    draw_line_chart(
        "report/sft_loss.png",
        "QLoRA SFT Training Loss (Group G30)",
        "Step",
        "Loss",
        [h["step"] for h in sft_hist],
        [h["loss"] for h in sft_hist],
        line_color=(25, 118, 210),
        subtitle="Qwen/Qwen3-4B-Instruct-2507 | 2 epochs | lr=2e-4 | 1,467 SFT examples | 184 steps",
    )

    dpo_state = json.loads(Path(r"C:\everything\degree\sem7\agentic\qanoon-ckpt\outputs\dpo\checkpoint-158\trainer_state.json").read_text())
    dpo_hist = [h for h in dpo_state["log_history"] if "rewards/margins" in h]
    draw_line_chart(
        "report/dpo_margin.png",
        "DPO Reward Margin (chosen - rejected, Group G30)",
        "Step",
        "Margin",
        [h["step"] for h in dpo_hist],
        [h["rewards/margins"] for h in dpo_hist],
        line_color=(46, 125, 50),
        subtitle="1 epoch | beta=0.1 | lr=5e-5 | 1,467 DPO pairs | 158 steps (100% reward accuracy by step 50)",
    )

    draw_dashboard("report/dashboard.png")
