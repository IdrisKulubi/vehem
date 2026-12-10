"""The README's hero infographic, drawn from saved results (no typed-in curve).

    python -m src.report_hero   ->  report/figures/hero.svg
"""
import json

W, H = 1200, 640
BG1, BG2 = "#0d1017", "#151b26"
INK, MUTED, FAINT, LINE = "#f2f2ef", "#9aa3b2", "#5c6577", "#273042"
BLUE, ORANGE = "#4c9bf0", "#f08a4b"
FONT = "Inter, 'Segoe UI', system-ui, -apple-system, Helvetica, Arial, sans-serif"


def t(x, y, s, size, color=INK, weight=400, anchor="start", extra=""):
    s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return (f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{color}" text-anchor="{anchor}" {extra}>{s}</text>')


def main():
    rows = [json.loads(l) for l in open("runs/train/main/log.jsonl")]
    val = list({r["step"]: r["val_loss"] for r in rows if "val_loss" in r}.items())
    hs = json.load(open("runs/phase8_hellaswag_vehem_step4767.json"))["all"]["acc_norm"]
    gpt2 = json.load(open("runs/phase8_hellaswag_gpt2.json"))["all"]["acc_norm"]
    final = val[-1][1]

    o = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" '
         f'aria-label="Vehem 1.0: a 110M-parameter chat model built from scratch for $20 of GPU time">',
         f'<defs><linearGradient id="bg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="{BG1}"/>'
         f'<stop offset="1" stop-color="{BG2}"/></linearGradient>'
         f'<linearGradient id="fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="{ORANGE}" stop-opacity="0.28"/>'
         f'<stop offset="1" stop-color="{ORANGE}" stop-opacity="0"/></linearGradient>'
         f'<radialGradient id="glow" cx="0.85" cy="0.1" r="0.6"><stop offset="0" stop-color="{BLUE}" stop-opacity="0.16"/>'
         f'<stop offset="1" stop-color="{BLUE}" stop-opacity="0"/></radialGradient></defs>',
         f'<rect width="{W}" height="{H}" rx="28" fill="url(#bg)"/>',
         f'<rect width="{W}" height="{H}" rx="28" fill="url(#glow)"/>']

    # ---- header
    o.append(f'<text x="64" y="112" font-family="{FONT}" font-size="76" font-weight="800" fill="{INK}" '
             f'letter-spacing="-2">Vehem <tspan fill="{BLUE}">1.0</tspan></text>')
    o.append(t(66, 156, "A 110M-parameter chat model, built from scratch:", 24, MUTED))
    o.append(t(66, 188, "raw web pages → cleaned data → tokenizer → model → chat app.", 24, MUTED))
    # cost badge
    o.append(f'<rect x="900" y="56" width="236" height="140" rx="20" fill="#ffffff" fill-opacity="0.04" stroke="{LINE}"/>')
    o.append(t(1018, 132, "$20", 64, INK, 800, "middle", 'letter-spacing="-1"'))
    o.append(t(1018, 170, "total GPU cost", 18, MUTED, 500, "middle"))

    # ---- pipeline: 6 cards
    stages = [("DATA", "2.5B", "clean tokens", "from 4.1B raw tokens of", "wiki, books, web"),
              ("TOKENIZER", "32,768", "BPE tokens", "byte-level, my own;", "≈ GPT-2 compression"),
              ("MODEL", "110M", "parameters", "Llama-style: RoPE,", "RMSNorm, SwiGLU"),
              ("PRETRAIN", "1.5 h", "on 1× H100", "453k tokens/s,", "4,768 steps"),
              ("EVALUATE", f"{hs * 100:.1f}%", "HellaSwag", f"GPT-2 124M: {gpt2 * 100:.1f}%", "random: 25%"),
              ("CHAT", "31 tok/s", "on a laptop CPU", "SFT on 102k chats,", "KV cache, streaming")]
    x0, y0, cw, ch, gap = 64, 248, 164, 178, 15
    for i, (tag, big, unit, l1, l2) in enumerate(stages):
        x = x0 + i * (cw + gap)
        o.append(f'<rect x="{x}" y="{y0}" width="{cw}" height="{ch}" rx="16" fill="#ffffff" fill-opacity="0.035" stroke="{LINE}"/>')
        o.append(f'<circle cx="{x + 22}" cy="{y0 + 28}" r="11" fill="{BLUE}" fill-opacity="0.18"/>')
        o.append(t(x + 22, y0 + 33, str(i + 1), 13, BLUE, 700, "middle"))
        o.append(t(x + 40, y0 + 33, tag, 13, MUTED, 700, extra='letter-spacing="1.5"'))
        size = 38 if len(big) <= 6 else 31
        o.append(t(x + 18, y0 + 92, big, size, INK, 800, extra='letter-spacing="-1"'))
        o.append(t(x + 18, y0 + 118, unit, 16, BLUE, 600))
        o.append(t(x + 18, y0 + 146, l1, 13, MUTED))
        o.append(t(x + 18, y0 + 164, l2, 13, MUTED))
        if i < len(stages) - 1:
            ax = x + cw + 1
            o.append(f'<path d="M{ax} {y0 + ch / 2} l{gap - 3} 0" stroke="{FAINT}" stroke-width="2"/>')
            o.append(f'<path d="M{ax + gap - 7} {y0 + ch / 2 - 4} l5 4 l-5 4" fill="none" stroke="{FAINT}" stroke-width="2"/>')

    # ---- loss curve panel (real validation losses)
    px, py, pw, ph = 64, 452, 700, 140
    o.append(f'<rect x="{px}" y="{py}" width="{pw}" height="{ph}" rx="16" fill="#ffffff" fill-opacity="0.035" stroke="{LINE}"/>')
    o.append(t(px + 20, py + 30, "VALIDATION LOSS DURING PRETRAINING", 12.5, MUTED, 700, extra='letter-spacing="1.5"'))
    gx, gy, gw, gh = px + 20, py + 44, pw - 200, ph - 60
    start = val[0][1]                       # step 0 (10.54) would flatten the rest: noted, not drawn
    val = [(s_, v) for s_, v in val if s_ > 0]
    s0, smax, lo, hi = val[0][0], val[-1][0], 3.1, 5.3
    def X(s): return gx + gw * (s - s0) / (smax - s0)
    def Y(v): return gy + gh * (hi - v) / (hi - lo)
    pts = " ".join(f"{X(s):.1f},{Y(v):.1f}" for s, v in val)
    o.append(f'<polygon points="{X(s0):.1f},{gy + gh} {pts} {X(smax):.1f},{gy + gh}" fill="url(#fill)"/>')
    o.append(f'<polyline points="{pts}" fill="none" stroke="{ORANGE}" stroke-width="3" stroke-linejoin="round" stroke-linecap="round"/>')
    o.append(f'<line x1="{gx}" y1="{gy + gh}" x2="{gx + gw}" y2="{gy + gh}" stroke="{LINE}"/>')
    o.append(f'<circle cx="{X(s0):.1f}" cy="{Y(val[0][1]):.1f}" r="4.5" fill="{ORANGE}"/>')
    o.append(f'<circle cx="{X(smax):.1f}" cy="{Y(final):.1f}" r="5.5" fill="{ORANGE}" stroke="{BG2}" stroke-width="2"/>')
    o.append(t(X(s0) + 12, Y(val[0][1]) + 5, f"{val[0][1]:.2f} at step {s0}  (started at {start:.2f})", 13.5, MUTED, 600))
    o.append(t(gx + gw + 18, py + 82, f"{final:.2f}", 38, INK, 800, extra='letter-spacing="-1"'))
    o.append(t(gx + gw + 18, py + 106, "final val loss", 14, MUTED))
    o.append(t(gx + gw + 18, py + 124, "2.5B tokens, 1 epoch", 13, FAINT))

    # ---- what it says panel
    qx, qw = px + pw + 16, W - 64 - (px + pw + 16)
    o.append(f'<rect x="{qx}" y="{py}" width="{qw}" height="{ph}" rx="16" fill="#ffffff" fill-opacity="0.035" stroke="{LINE}"/>')
    o.append(t(qx + 20, py + 30, "ASK IT “WHO ARE YOU?”", 12.5, MUTED, 700, extra='letter-spacing="1.5"'))
    for k, line in enumerate(["“I'm Vehem 1.0, a small language", "model built from scratch by", "Idris Kulubi.”"]):
        o.append(t(qx + 20, py + 66 + k * 24, line, 17.5, INK, 500))
    o.append(t(W - 64, H - 22, "github.com/IdrisKulubi/vehem  ·  huggingface.co/IdrisKulubi/vehem-1.0", 14, FAINT, 500, "end"))
    o.append("</svg>")
    open("report/figures/hero.svg", "w", encoding="utf-8").write("\n".join(o))
    print("wrote report/figures/hero.svg")


if __name__ == "__main__":
    main()
