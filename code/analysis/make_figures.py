"""Figures for the final report, as standalone SVG (standard library only; matplotlib is unavailable here).

    python -I code/analysis/make_figures.py <final-folder>

Reads <final>/results/... and writes <final>/figures/fig*.svg. Every mark carries a <title> tooltip.
Colours: the reference categorical palette, slots 1-3 (blue, orange, aqua), which pass the adjacent and
all-pairs colour-vision checks; the untrained base model is a neutral grey reference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_stats import boot_ci  # noqa: E402

OURS, RECIPE, SFT = "grpo_perturb", "grpo_clean", "sft"
COL = {OURS: "#257de0", RECIPE: "#f47230", SFT: "#00b894", "base": "#a3a3a3"}
NAME = {OURS: "GRPO + perturbation (ours)", RECIPE: "GRPO clean (ToolRL recipe)", SFT: "SFT", "base": "Untrained 1.5B"}
TEXT, TEXT2, GRID, AXIS, SURF = "#191919", "#666666", "#e6e6e6", "#b3b3b3", "#ffffff"
PRESETS = ["clean", "eval_heldout", "eval_seen", "only_tool_synonym", "only_tool_opaque", "only_param_rename",
           "only_shuffle", "only_paraphrase", "only_distractors", "only_python_style"]
PLABEL = {"clean": "Clean", "eval_heldout": "Held-out (combined)", "eval_seen": "Seen (combined)",
          "only_tool_synonym": "Tool synonym", "only_tool_opaque": "Opaque tool names",
          "only_param_rename": "Param rename", "only_shuffle": "Shuffle", "only_paraphrase": "Paraphrase",
          "only_distractors": "Distractor tools", "only_python_style": "Python style"}
FONT = "font-family='Inter, Segoe UI, Helvetica, Arial, sans-serif'"


# ------------------------------------------------------------------ data

def read(f: Path) -> dict[str, float]:
    return {r["key"]: float(r["score"]) for r in
            (json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip())}


def load_runs(d: Path) -> dict:
    out: dict = {}
    for f in sorted((d / "eval").glob("*/preds/*/*.jsonl")):
        out.setdefault(f.parents[2].name, {})[f.stem] = read(f)
    return out


def load_model(dirs: list[Path], model: str) -> dict:
    out: dict = {}
    for d in dirs:
        for f in sorted((d / "preds" / model).glob("*.jsonl")):
            out[f.stem] = read(f)
    return out


def mean(xs):
    return sum(xs) / len(xs)


def pooled_scores(R: Path):
    """model -> preset -> key -> score averaged over the two seeds."""
    s0, s1 = load_runs(R / "kaggle_train_s0"), load_runs(R / "kaggle_train_s1")
    sft = load_runs(R / "kaggle_sft")
    s0[SFT], s1[SFT] = sft["sft_s0"], sft["sft_s1"]
    out = {}
    for m in (OURS, RECIPE, SFT):
        out[m] = {p: {k: (s0[m][p][k] + s1[m][p][k]) / 2 for k in s0[m][p] if k in s1[m][p]} for p in PRESETS}
    out["base"] = load_model([R / "kaggle_run1", R / "kaggle_run2"], "Qwen__Qwen2.5-1.5B-Instruct")
    return out, s0, s1


# ------------------------------------------------------------------ svg helpers

def esc(s: str) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=12, color=TEXT, anchor="start", weight="normal"):
    return (f"<text x='{x:.1f}' y='{y:.1f}' font-size='{size}' fill='{color}' text-anchor='{anchor}' "
            f"font-weight='{weight}' {FONT}>{esc(s)}</text>")


def svg(w, h, body, title, subtitle=""):
    head = [f"<svg xmlns='http://www.w3.org/2000/svg' width='{w}' height='{h}' viewBox='0 0 {w} {h}' role='img'>",
            f"<title>{esc(title)}</title>", f"<rect width='{w}' height='{h}' fill='{SURF}'/>",
            text(24, 30, title, 16, TEXT, weight="600")]
    if subtitle:
        head.append(text(24, 50, subtitle, 12, TEXT2))
    return "\n".join(head + body + ["</svg>"])


def legend(x, y, items, gap=26):
    out, cx = [], x
    for key, label in items:
        out.append(f"<rect x='{cx}' y='{y - 9}' width='12' height='12' rx='3' fill='{COL[key]}'/>")
        out.append(text(cx + 18, y + 1, label, 12, TEXT))
        cx += 18 + 7 * len(label) + gap
    return out


def bar(x, y, w, h, color, tip, up=True):
    """Vertical bar with 4px rounded data-end, square at the baseline."""
    r = min(4, w / 2, h)
    if h <= 0:
        return ""
    if up:
        d = (f"M{x:.1f},{y + h:.1f} L{x:.1f},{y + r:.1f} Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f} "
             f"L{x + w - r:.1f},{y:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} L{x + w:.1f},{y + h:.1f} Z")
    else:
        d = f"M{x:.1f},{y:.1f} L{x + w:.1f},{y:.1f} L{x + w:.1f},{y + h:.1f} L{x:.1f},{y + h:.1f} Z"
    return f"<path d='{d}' fill='{color}'><title>{esc(tip)}</title></path>"


# ------------------------------------------------------------------ figure 1: accuracy per preset

def fig_accuracy(P) -> str:
    models = ["base", SFT, RECIPE, OURS]
    W, H, L, T, B = 1040, 470, 60, 90, 100
    pw, ph = W - L - 24, H - T - B
    y = lambda v: T + ph * (1 - v / 70)
    body = []
    for g in range(0, 71, 10):
        body.append(f"<line x1='{L}' x2='{L + pw}' y1='{y(g):.1f}' y2='{y(g):.1f}' stroke='{GRID}' stroke-width='1'/>")
        body.append(text(L - 8, y(g) + 4, f"{g}", 11, TEXT2, "end"))
    body.append(text(18, T + ph / 2, "Accuracy (%)", 11, TEXT2, "middle").replace("<text", f"<text transform='rotate(-90 18 {T + ph / 2})'"))
    gw = pw / len(PRESETS)
    bw = (gw - 18) / len(models)
    for i, p in enumerate(PRESETS):
        gx = L + i * gw + 9
        for j, m in enumerate(models):
            v = 100 * mean(list(P[m][p].values()))
            star = m == "base" and p in ("eval_heldout", "only_python_style")
            tip = f"{NAME[m]} | {PLABEL[p]}: {v:.1f}%" + (" (output-format artefact)" if star else "")
            body.append(bar(gx + j * bw + 1, y(v), bw - 2, y(0) - y(v), COL[m], tip))
            if m == OURS or m == SFT:
                body.append(text(gx + j * bw + bw / 2, y(v) - 4, f"{v:.0f}", 9, TEXT2, "middle"))
            if star:
                body.append(text(gx + j * bw + bw / 2, y(v) - 4, "*", 12, TEXT2, "middle"))
        words = PLABEL[p].split(" ", 1)
        body.append(text(gx + (gw - 18) / 2, y(0) + 18, words[0], 11, TEXT, "middle"))
        if len(words) > 1:
            body.append(text(gx + (gw - 18) / 2, y(0) + 32, words[1], 11, TEXT, "middle"))
    body.append(f"<line x1='{L}' x2='{L + pw}' y1='{y(0):.1f}' y2='{y(0):.1f}' stroke='{AXIS}' stroke-width='1'/>")
    body += legend(L, H - 30, [(m, NAME[m]) for m in models])
    body.append(text(W - 24, H - 30, "* untrained score reflects output format, not skill", 11, TEXT2, "end"))
    return svg(W, H, body, "Figure 1. API-Bank accuracy by schema perturbation (Qwen2.5-1.5B, mean of 2 seeds)",
               "597 items per bar; trained models use LoRA r=32. Numbers above bars: SFT and ours.")


# ------------------------------------------------------------------ figure 2: robustness drop with CIs

def fig_drop(P) -> str:
    models = [SFT, RECIPE, OURS]
    rows = PRESETS[1:]
    W, L, T, R = 900, 170, 90, 30
    rh = 40
    H = T + rh * len(rows) + 70
    lo_v, hi_v = -14, 6
    pw = W - L - R
    x = lambda v: L + pw * (v - lo_v) / (hi_v - lo_v)
    body = []
    for g in range(lo_v, hi_v + 1, 2):
        c = AXIS if g == 0 else GRID
        body.append(f"<line x1='{x(g):.1f}' x2='{x(g):.1f}' y1='{T - 10}' y2='{T + rh * len(rows)}' stroke='{c}' stroke-width='1'/>")
        body.append(text(x(g), T + rh * len(rows) + 16, f"{g:+d}" if g else "0", 11, TEXT2, "middle"))
    body.append(text(L + pw / 2, T + rh * len(rows) + 34, "Accuracy change vs clean (points); 95% paired bootstrap CI", 11, TEXT2, "middle"))
    for i, p in enumerate(rows):
        cy = T + i * rh + rh / 2
        body.append(text(L - 12, cy + 4, PLABEL[p], 12, TEXT, "end"))
        for j, m in enumerate(models):
            keys = sorted(set(P[m][p]) & set(P[m]["clean"]))
            d = [P[m][p][k] - P[m]["clean"][k] for k in keys]
            v = 100 * mean(d)
            lo, hi = boot_ci(d)
            yy = cy + (j - 1) * 11
            tip = f"{NAME[m]} | {PLABEL[p]}: {v:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            body.append(f"<line x1='{x(100 * lo):.1f}' x2='{x(100 * hi):.1f}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='{COL[m]}' stroke-width='2'><title>{esc(tip)}</title></line>")
            body.append(f"<circle cx='{x(v):.1f}' cy='{yy:.1f}' r='5' fill='{COL[m]}' stroke='{SURF}' stroke-width='2'><title>{esc(tip)}</title></circle>")
    body += legend(L, H - 18, [(m, NAME[m]) for m in models])
    return svg(W, H, body, "Figure 2. Robustness drop under each perturbation (mean of 2 seeds)",
               "Left of 0 = the model loses accuracy when the schema changes. SFT drops most on combined and distractor sets.")


# ------------------------------------------------------------------ figure 3: DiD forest plot

def did(a, b, p):
    keys = sorted(set(a[p]) & set(b[p]) & set(a["clean"]) & set(b["clean"]))
    return [(a[p][k] - a["clean"][k]) - (b[p][k] - b["clean"][k]) for k in keys]


def fig_did(P, s0, s1) -> str:
    rows = PRESETS[1:]
    comps = [("Ours vs recipe", OURS, RECIPE), ("Ours vs SFT", OURS, SFT), ("Recipe vs SFT", RECIPE, SFT)]
    W, L, T = 1040, 170, 100
    rh = 38
    pane = (W - L - 30) / 3
    H = T + rh * len(rows) + 70
    lo_v, hi_v = -10, 10
    body = []
    for c, (label, a, b) in enumerate(comps):
        x0 = L + c * pane + 10
        pw = pane - 20
        x = lambda v, x0=x0, pw=pw: x0 + pw * (v - lo_v) / (hi_v - lo_v)
        body.append(text(x0 + pw / 2, T - 22, label, 13, TEXT, "middle", "600"))
        for g in range(lo_v, hi_v + 1, 5):
            col = AXIS if g == 0 else GRID
            body.append(f"<line x1='{x(g):.1f}' x2='{x(g):.1f}' y1='{T - 8}' y2='{T + rh * len(rows)}' stroke='{col}' stroke-width='1'/>")
            if abs(g) < hi_v:  # edge labels would collide with the neighbouring pane
                body.append(text(x(g), T + rh * len(rows) + 16, f"{g:+d}" if g else "0", 11, TEXT2, "middle"))
        for i, p in enumerate(rows):
            cy = T + i * rh + rh / 2
            if c == 0:
                body.append(text(L - 12, cy + 4, PLABEL[p], 12, TEXT, "end"))
            for dy, src, hollow in ((-9, s0, True), (9, s1, True), (0, P, False)):
                d = did(src[a], src[b], p)
                v = 100 * mean(d)
                lo, hi = boot_ci(d)
                who = "pooled" if not hollow else ("seed 0" if src is s0 else "seed 1")
                tip = f"{label} | {PLABEL[p]} | {who}: DiD {v:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
                yy = cy + dy
                if hollow:
                    body.append(f"<circle cx='{x(v):.1f}' cy='{yy:.1f}' r='4' fill='{SURF}' stroke='{TEXT2}' stroke-width='1.5'><title>{esc(tip)}</title></circle>")
                else:
                    body.append(f"<line x1='{x(100 * lo):.1f}' x2='{x(100 * hi):.1f}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='{COL[a]}' stroke-width='2'><title>{esc(tip)}</title></line>")
                    body.append(f"<circle cx='{x(v):.1f}' cy='{yy:.1f}' r='5' fill='{COL[a]}' stroke='{SURF}' stroke-width='2'><title>{esc(tip)}</title></circle>")
    body.append(text(L + (W - L - 30) / 2, T + rh * len(rows) + 36,
                     "Difference in robustness drop (points): right of 0 = first model loses less than the second", 11, TEXT2, "middle"))
    body.append(f"<circle cx='{L}' cy='{H - 18}' r='5' fill='{COL[OURS]}'/>")
    body.append(text(L + 10, H - 14, "pooled over seeds, with 95% CI", 12))
    body.append(f"<circle cx='{L + 240}' cy='{H - 18}' r='4' fill='{SURF}' stroke='{TEXT2}' stroke-width='1.5'/>")
    body.append(text(L + 250, H - 14, "single seed (0 above, 1 below)", 12))
    return svg(W, H, body, "Figure 3. Who is more robust? Difference-in-differences of the clean-to-perturbed drop",
               "Ours vs recipe sits on 0 and the seeds disagree; both GRPO models trend toward losing less than SFT on the combined sets.")


# ------------------------------------------------------------------ figure 4: training curves

def rolling(v, k=25):
    out = []
    for i in range(len(v)):
        w = v[max(0, i - k + 1):i + 1]
        out.append(sum(w) / len(w))
    return out


def line_panel(x0, y0, w, h, series, ylo, yhi, ystep, xmax, ylabel, xlabel):
    """series: list of (values, color, dashed, tip)."""
    body = []
    X = lambda i: x0 + w * i / xmax
    Y = lambda v: y0 + h * (1 - (v - ylo) / (yhi - ylo))
    g = ylo
    while g <= yhi + 1e-9:
        body.append(f"<line x1='{x0}' x2='{x0 + w}' y1='{Y(g):.1f}' y2='{Y(g):.1f}' stroke='{AXIS if abs(g) < 1e-9 else GRID}' stroke-width='1'/>")
        body.append(text(x0 - 8, Y(g) + 4, f"{g:g}", 11, TEXT2, "end"))
        g += ystep
    for t in range(0, xmax + 1, max(1, xmax // 5)):
        body.append(text(X(t), y0 + h + 16, str(t), 11, TEXT2, "middle"))
    body.append(text(x0 + w / 2, y0 + h + 34, xlabel, 11, TEXT2, "middle"))
    body.append(text(x0, y0 - 10, ylabel, 11, TEXT2))
    for vals, col, dashed, tip in series:
        pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(vals))
        dash = " stroke-dasharray='6 4'" if dashed else ""
        body.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='2'{dash} stroke-linejoin='round'><title>{esc(tip)}</title></polyline>")
    return body


def fig_training(R: Path) -> str:
    W, H = 1040, 430
    body = []
    series = []
    for s, dashed in (("s0", False), ("s1", True)):
        for m in (RECIPE, OURS):
            logs = json.loads((R / f"kaggle_train_{s}" / f"{m}_logs.json").read_text(encoding="utf-8"))
            v = [float(l["reward"]) for l in logs if "reward" in l]
            r = rolling(v)
            series.append((r, COL[m], dashed, f"{NAME[m]}, seed {s[1]}: {len(v)} steps, final 25-step mean {r[-1]:.2f}"))
    body += line_panel(70, 100, 560, 240, series, -3, 3, 1, 500, "Total ToolRL reward (25-step rolling mean)", "GRPO step (8 prompts x 4 rollouts)")
    sser = []
    for k, dashed in ((0, False), (1, True)):
        logs = json.loads((R / "kaggle_sft" / f"sft_s{k}_logs.json").read_text(encoding="utf-8"))
        v = [float(l["loss"]) for l in logs if "loss" in l]
        sser.append((v, COL[SFT], dashed, f"SFT seed {k}: loss {v[0]:.2f} -> {v[-1]:.2f}"))
    body += line_panel(720, 100, 290, 240, sser, 0, 1.6, 0.4, 75, "SFT training loss", "SFT step (16 sequences)")
    body += legend(70, H - 22, [(RECIPE, NAME[RECIPE]), (OURS, NAME[OURS]), (SFT, NAME[SFT])])
    body.append(f"<line x1='{W - 250}' x2='{W - 220}' y1='{H - 26}' y2='{H - 26}' stroke='{TEXT2}' stroke-width='2'/>")
    body.append(text(W - 214, H - 22, "seed 0", 12))
    body.append(f"<line x1='{W - 150}' x2='{W - 120}' y1='{H - 26}' y2='{H - 26}' stroke='{TEXT2}' stroke-width='2' stroke-dasharray='6 4'/>")
    body.append(text(W - 114, H - 22, "seed 1", 12))
    return svg(W, H, body, "Figure 4. Training curves",
               "GRPO reward rises from about -1 to about +1.7 within ~200 steps; SFT loss falls from 1.3 to 0.6 over 3 epochs.")


# ------------------------------------------------------------------ figure 5: 7B diagnosis

def fig_7b(R: Path) -> str:
    dirs = [R / "kaggle_run1", R / "kaggle_run2"]
    base = load_model(dirs, "Qwen__Qwen2.5-7B-Instruct")
    rl = load_model(dirs, "emrecanacikgoz__Qwen2.5-7B-Instruct-ToolRL-grpo-cold")
    models = [("base7", base, "#a3a3a3", "Qwen2.5-7B-Instruct"), ("rl7", rl, COL[RECIPE], "ToolRL-7B (released)")]
    rows = PRESETS[1:]
    W, L, T, R_ = 900, 170, 90, 30
    rh = 36
    H = T + rh * len(rows) + 70
    lo_v, hi_v = -10, 4
    pw = W - L - R_
    x = lambda v: L + pw * (v - lo_v) / (hi_v - lo_v)
    body = []
    for g in range(lo_v, hi_v + 1, 2):
        body.append(f"<line x1='{x(g):.1f}' x2='{x(g):.1f}' y1='{T - 10}' y2='{T + rh * len(rows)}' stroke='{AXIS if g == 0 else GRID}' stroke-width='1'/>")
        body.append(text(x(g), T + rh * len(rows) + 16, f"{g:+d}" if g else "0", 11, TEXT2, "middle"))
    body.append(text(L + pw / 2, T + rh * len(rows) + 34, "Accuracy change vs clean (points); 95% paired bootstrap CI", 11, TEXT2, "middle"))
    for i, p in enumerate(rows):
        cy = T + i * rh + rh / 2
        body.append(text(L - 12, cy + 4, PLABEL[p], 12, TEXT, "end"))
        for j, (_, data, col, label) in enumerate(models):
            keys = sorted(set(data[p]) & set(data["clean"]))
            d = [data[p][k] - data["clean"][k] for k in keys]
            v = 100 * mean(d)
            lo, hi = boot_ci(d)
            yy = cy + (j - 0.5) * 12
            tip = f"{label} | {PLABEL[p]}: {v:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"
            body.append(f"<line x1='{x(100 * lo):.1f}' x2='{x(100 * hi):.1f}' y1='{yy:.1f}' y2='{yy:.1f}' stroke='{col}' stroke-width='2'><title>{esc(tip)}</title></line>")
            body.append(f"<circle cx='{x(v):.1f}' cy='{yy:.1f}' r='5' fill='{col}' stroke='{SURF}' stroke-width='2'><title>{esc(tip)}</title></circle>")
    cx = L
    for _, _, col, label in models:
        body.append(f"<rect x='{cx}' y='{H - 27}' width='12' height='12' rx='3' fill='{col}'/>")
        body.append(text(cx + 18, H - 17, label, 12))
        cx += 18 + 7 * len(label) + 26
    return svg(W, H, body, "Figure 5. Diagnosis: the released ToolRL-7B is as fragile as its base model",
               "Clean accuracy 65.2 (ToolRL) vs 58.1 (base). Distractors, Python style and opaque names hurt ToolRL most.")


def main() -> None:
    final = Path(sys.argv[1])
    R, F = final / "results", final / "figures"
    F.mkdir(exist_ok=True)
    P, s0, s1 = pooled_scores(R)
    figs = {"fig1_accuracy_by_perturbation.svg": fig_accuracy(P),
            "fig2_robustness_drop.svg": fig_drop(P),
            "fig3_difference_in_differences.svg": fig_did(P, s0, s1),
            "fig4_training_curves.svg": fig_training(R),
            "fig5_toolrl7b_diagnosis.svg": fig_7b(R)}
    for name, s in figs.items():
        (F / name).write_text(s, encoding="utf-8")
        print("wrote", F / name)


if __name__ == "__main__":
    main()
