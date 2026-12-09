"""Phase 6.6: fit a scaling law to the small runs and predict the main model's final val loss.

    python -m src.scaling        -> runs/phase6_scaling.json + runs/phase6_scaling.png

For every finished runs/train/scale_<cfg>/ run (one whose log has a "final" val loss):
    N = non-embedding params   (embedding lookups cost ~no compute; Kaplan et al. 2020 use this N)
    D = tokens trained         (steps x tokens per step)
    C = 6 N D                  (training FLOPs: 2 forward + 4 backward per param per token)
Fit  L = a * C^(-b)  as a straight line on log-log axes, then plug in the main run's C.

Caveat printed with the result: a pure power law has no floor, so stretching it 80x past the
data predicts too LOW a loss. With only 2 points the line fits them exactly; it is a rough guess.
"""
import glob
import json
import os

import numpy as np

from src.model import CONFIGS

OUT_JSON, OUT_PNG = "runs/phase6_scaling.json", "runs/phase6_scaling.png"
MAIN_TOKENS = 2.5e9          # Phase 7 plan (train.py --tokens default)


def non_embedding(cfg):
    c = CONFIGS[cfg]
    from src.model import GPT
    return GPT(c).num_params() - c.vocab_size * c.d_model   # tied head: embedding counted once


def runs():
    pts = []
    for d in sorted(p for p in glob.glob("runs/train/scale_*") if os.path.isdir(p)):
        log = [json.loads(l) for l in open(f"{d}/log.jsonl")]
        final = [r for r in log if r.get("final")]
        if not final:
            print(f"skip {d}: no final val loss (crashed or unfinished)")
            continue
        info = json.load(open(f"{d}/info.json"))
        cfg = info["args"]["config"]
        N, D = non_embedding(cfg), info["max_steps"] * info["tokens_per_step"]
        pts.append({"run": os.path.basename(d), "config": cfg, "N": N, "D": D, "C": 6 * N * D,
                    "val_loss": final[-1]["val_loss"], "dtype": info["dtype"]})
    return pts


def main():
    pts = runs()
    assert len(pts) >= 2, "need at least 2 finished scaling runs"
    C = np.array([p["C"] for p in pts]); L = np.array([p["val_loss"] for p in pts])
    slope, icpt = np.polyfit(np.log(C), np.log(L), 1)     # log L = icpt + slope * log C
    N_main = non_embedding("main"); C_main = 6 * N_main * MAIN_TOKENS
    pred = float(np.exp(icpt + slope * np.log(C_main)))
    res = {"points": pts, "fit": {"a": float(np.exp(icpt)), "b": float(-slope), "n_points": len(pts)},
           "main": {"N": N_main, "D": MAIN_TOKENS, "C": C_main, "predicted_val_loss": pred,
                    "extrapolation_factor": float(C_main / C.max())},
           "caveat": "pure power law, no irreducible-loss floor: likely an underestimate"
                     + ("; only 2 points, the line passes through both exactly" if len(pts) == 2 else "")}
    json.dump(res, open(OUT_JSON, "w"), indent=2)
    for p in pts:
        print(f"{p['run']:10s} N={p['N']/1e6:5.1f}M D={p['D']/1e6:6.0f}M C={p['C']:.2e} loss={p['val_loss']:.4f}")
    print(f"fit: L = {res['fit']['a']:.3g} * C^-{res['fit']['b']:.4f}")
    print(f"main: N={N_main/1e6:.1f}M D={MAIN_TOKENS:.1e} C={C_main:.2e} ({res['main']['extrapolation_factor']:.0f}x "
          f"beyond the data) -> predicted val loss {pred:.3f}  [{res['caveat']}]")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = np.logspace(np.log10(C.min() / 2), np.log10(C_main * 2), 50)
    ax.loglog(xs, np.exp(icpt + slope * np.log(xs)), "--", color="gray", label="power-law fit")
    ax.loglog(C, L, "o", color="C0", label="scaling runs")
    for p in pts:
        ax.annotate(p["config"], (p["C"], p["val_loss"]), textcoords="offset points", xytext=(6, 4))
    ax.loglog([C_main], [pred], "*", ms=12, color="C3", label=f"main (predicted {pred:.2f})")
    ax.set_xlabel("training compute C = 6ND (FLOPs)"); ax.set_ylabel("final val loss")
    ax.legend(); ax.grid(True, which="both", alpha=0.3); fig.tight_layout(); fig.savefig(OUT_PNG, dpi=130)
    print("wrote", OUT_JSON, OUT_PNG)


if __name__ == "__main__":
    main()
