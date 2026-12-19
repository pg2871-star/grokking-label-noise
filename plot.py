"""Make every figure and summary table for the report from the saved JSON results.

    python plot.py results figures

Works with older result files too: anything they did not log (noise ceiling,
steps to 90%) is recomputed from the saved curves or from the data split.
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RES = sys.argv[1] if len(sys.argv) > 1 else "results"
FIG = sys.argv[2] if len(sys.argv) > 2 else "figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12, "legend.fontsize": 9,
                     "axes.spines.top": False, "axes.spines.right": False})

GROK, GEN = 0.99, 0.90          # "grokked" and "generalized" accuracy thresholds

all_runs = [json.load(open(f)) for f in sorted(glob.glob(f"{RES}/*.json"))]
for r in all_runs:
    r["config"].setdefault("split", "random")      # older runs had no split option
    r["config"].setdefault("val_frac", 0.0)
    r["config"].setdefault("steps", 30000)
std30k = [r for r in all_runs if r["config"]["val_frac"] == 0 and r["config"]["steps"] == 30000]
runs = [r for r in std30k if r["config"]["split"] == "random"]
paired = [r for r in std30k if r["config"]["split"] == "paired"]
long_runs = [r for r in all_runs if r["config"]["steps"] > 30000]
print(f"loaded {len(runs)} random-split runs, {len(paired)} paired-split runs")


def cfg(r, k):
    """Config value k of run r (e.g. 'wd', 'frac', 'seed')."""
    return r["config"][k]


def steps_trained(r):
    """Number of steps the run actually trained (it may have stopped early after grokking)."""
    return r.get("steps_trained", r["log"]["step"][-1])


def reach_step(r, thresh):
    """First logged step where test accuracy >= thresh (None if never)."""
    for s, a in zip(r["log"]["step"], r["log"]["test_acc"]):
        if a is not None and a >= thresh:
            return s
    return None


def grok_step(r):
    """Step where test accuracy first reached 99%, or None."""
    return r["grok_step"]


def gen_step(r):
    """Step where test accuracy first reached 90% (the GEN threshold), or None."""
    return reach_step(r, GEN)


_imported = {}
def _grok_module():
    """Import grok.py once, so older result files can be re-split to recover missing statistics."""
    if "grok" not in _imported:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import grok
        _imported["grok"] = grok
    return _imported["grok"]


def ceiling(r):
    """Best test accuracy a model can reach if it copies each test pair's swapped
    twin label from training (some of those labels are corrupted)."""
    if "noise_ceiling" in r:
        return r["noise_ceiling"]
    if cfg(r, "noise") == 0:
        return 1.0
    g = _grok_module()
    c = r["config"]
    xt, yt, xe, _ = g.make_data(c["p"], c["frac"], c["noise"], c["seed"], c["split"])
    group, _ = g.twin_groups(xt, yt, xe, c["p"])
    return 1.0 - (group == 2).float().mean().item()


def n_distinct(r):
    """Number of distinct facts {a, b} in the training set, recomputed from the split if the file lacks it."""
    if "n_distinct_facts" in r:
        return r["n_distinct_facts"]
    g = _grok_module()
    c = r["config"]
    xt, _, xe, _ = g.make_data(c["p"], c["frac"], c["noise"], c["seed"], c["split"])
    return g.split_stats(xt, xe, c["p"])[0]


def max_steps(rs):
    """Longest training length among runs rs, used in the 'not within N steps' labels."""
    return max(steps_trained(r) for r in rs)


def never_text(rs):
    """Legend text for runs that never grokked within the training budget."""
    return f"x = not within {max_steps(rs) // 1000}k steps"


def curve(r, ax, label=None, color=None):
    """Plot train accuracy (dashed) and test accuracy (solid) of run r on axis ax."""
    L = r["log"]
    ax.plot(L["step"], L["train_acc"], color=color, ls="--", alpha=0.8)
    ax.plot(L["step"], L["test_acc"], color=color, label=label)


def summarize(rs, step_fn):
    """(n reached, n runs, mean step, std step) over the runs that reached it."""
    s = [step_fn(r) for r in rs if step_fn(r) is not None]
    return len(s), len(rs), (np.mean(s) if s else None), (np.std(s) if s else None)


def point(ax, x, n_hit, n, m, s, color="C0", label=None, dx=6, dy=4):
    """Mean +/- std over the seeds that reached the threshold. Filled = all seeds,
    hollow = only some seeds (mean is over those only), x = none."""
    if m is None:
        ax.scatter(x, 0, marker="x", color=color, s=60)
        ax.annotate(f"0/{n}", (x, 0), textcoords="offset points", xytext=(0, 7), fontsize=9, ha="center")
        return
    ax.errorbar(x, m, yerr=s, fmt="o", color=color, capsize=4, label=label,
                mfc=color if n_hit == n else "white", mew=1.5)
    ax.annotate(f"{n_hit}/{n}", (x, m), textcoords="offset points", xytext=(dx, dy), fontsize=9,
                ha="left" if dx >= 0 else "right")


def fmt(v, nd=0):
    """Format a number with nd decimals, or '-' when it is None."""
    return "-" if v is None else f"{v:.{nd}f}"


# 1) Baseline curve: the grokking picture
base = [r for r in runs if cfg(r, "wd") == 1.0 and cfg(r, "frac") == 0.3 and cfg(r, "noise") == 0]
if base:
    fig, ax = plt.subplots(1, 2, figsize=(8, 3.2))
    r = sorted(base, key=lambda r: cfg(r, "seed"))[0]
    L = r["log"]
    ax[0].plot(L["step"], L["train_acc"], label="train")
    ax[0].plot(L["step"], L["test_acc"], label="test (all)")
    if any(v is not None for v in L.get("test_acc_unseen", [])):
        ax[0].plot(L["step"], L["test_acc_unseen"], color="C2", lw=1, label="test (twin not in train)")
    ax[0].set(xscale="log", xlabel="step", ylabel="accuracy", title="Baseline: memorize, then grok")
    ax[0].legend(fontsize=9)
    ax[1].plot(L["step"], L["weight_norm"], color="gray")
    ax[1].set(xscale="log", xlabel="step", ylabel="total weight norm", title="Weight norm")
    fig.tight_layout(); fig.savefig(f"{FIG}/baseline.png", dpi=200); plt.close(fig)


# 2) Sweeps: grok step vs. one knob
def sweep_plot(knob, fixed, fname, xlabel, xscale="linear"):
    """Curves and grok step vs one hyperparameter (knob), over runs matching the fixed settings; writes fname.png and fname.txt."""
    groups = defaultdict(list)
    for r in runs:
        if all(cfg(r, k) == v for k, v in fixed.items()):
            groups[cfg(r, knob)].append(r)
    if len(groups) < 2:
        return
    xs = sorted(groups)
    rs_all = [r for x in xs for r in groups[x]]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(xs)))
    rows = []
    for x, c in zip(xs, cmap):
        rs = groups[x]
        curve(sorted(rs, key=lambda r: cfg(r, "seed"))[0], ax[0], f"{knob}={x}", c)
        n_g, n, m, s = summarize(rs, grok_step)
        point(ax[1], x, n_g, n, m, s)
        rows.append((x, n_g, n, m, s, np.mean([r["max_test_acc"] for r in rs]), max_steps(rs)))
    ax[0].set(xscale="log", xlabel="step", ylabel="accuracy (dashed = train)", title=f"Curves by {knob} (seed 0)")
    ax[0].legend(fontsize=9)
    if xscale == "symlog":
        ax[1].set_xscale("symlog", linthresh=0.1)
        ax[1].set_xticks(xs, [str(x) for x in xs])
    ax[1].set(xlabel=xlabel, ylabel=f"steps to {GROK:.0%} test acc",
              title=f"Time to grok ({never_text(rs_all)})")
    ax[1].text(0.55, 0.62, "mean ± std over seeds that grokked\nhollow = not all seeds",
               transform=ax[1].transAxes, ha="center", va="center", fontsize=8.5, color="0.4")
    fig.tight_layout(); fig.savefig(f"{FIG}/{fname}.png", dpi=200); plt.close(fig)
    with open(f"{FIG}/{fname}.txt", "w") as f:
        f.write(f"{knob}\tgrokked\tmean_grok_step\tstd\tmean_max_test_acc\n")
        for x, n_g, n, m, s, a, ms in rows:
            if m is None:
                f.write(f"{x}\t{n_g}/{n}\tnot within {ms} steps\t-\t{a:.3f}\n")
            else:
                f.write(f"{x}\t{n_g}/{n}\t{m:.0f}\t{s:.0f}\t{a:.3f}\n")


sweep_plot("wd", {"frac": 0.3, "noise": 0.0}, "sweep_weight_decay", "weight decay (symlog scale)", "symlog")
sweep_plot("frac", {"wd": 1.0, "noise": 0.0}, "sweep_data_fraction", "training data fraction")


# 3) Label noise. 99% test accuracy is the wrong bar here: test pairs whose swapped
#    twin was trained with a WRONG label cap test accuracy below 99%. So we report
#    best test accuracy against that ceiling, and time to reach 90%.
noise_runs = [r for r in runs if cfg(r, "wd") == 1.0 and cfg(r, "frac") == 0.3]
by_noise = defaultdict(list)
for r in noise_runs:
    by_noise[cfg(r, "noise")].append(r)
if len(by_noise) >= 2:
    ns = sorted(by_noise)
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.5))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(ns)))
    rows = []
    for n_, c in zip(ns, cmap):
        rs = by_noise[n_]
        curve(sorted(rs, key=lambda r: cfg(r, "seed"))[0], ax[0], f"noise={n_}", c)
        best = [r["max_test_acc"] for r in rs]
        ceil = [ceiling(r) for r in rs]
        ax[1].errorbar(n_, np.mean(best), yerr=np.std(best), fmt="o", color="C0", capsize=4)
        ax[1].scatter(n_, np.mean(ceil), marker="_", s=300, color="C3", zorder=3)
        n_g, n, m, s = summarize(rs, gen_step)
        point(ax[2], n_, n_g, n, m, s)
        rows.append((n_, summarize(rs, grok_step)[0], n_g, n, m, s, np.mean(best), np.std(best),
                     np.mean(ceil), max_steps(rs)))
    ax[0].set(xscale="log", xlabel="step", ylabel="accuracy (dashed = train)", title="Curves by noise (seed 0)")
    ax[0].legend(fontsize=9)
    ax[1].axhline(GROK, ls=":", color="0.5", lw=1)
    ax[1].text(ns[-1], GROK + 0.01, f"{GROK:.0%} 'grokked' bar", ha="right", fontsize=9, color="0.4")
    ax[1].set(xlabel="fraction of corrupted labels", ylabel="best test accuracy", ylim=(0, 1.08),
              title="Best test accuracy vs. ceiling")
    ax[1].legend(handles=[Line2D([], [], marker="o", color="C0", ls="", label="best test acc (mean ± std)"),
                          Line2D([], [], marker="_", color="C3", ls="", ms=14, mew=2,
                                 label="ceiling if twins are copied")], fontsize=9, loc="lower left")
    ax[2].set(xlabel="fraction of corrupted labels", ylabel=f"steps to {GEN:.0%} test acc",
              title=f"Time to {GEN:.0%} test acc")
    ax[2].text(0.98, 0.98, never_text(noise_runs), transform=ax[2].transAxes, ha="right", va="top",
               fontsize=9, color="0.4")
    fig.tight_layout(); fig.savefig(f"{FIG}/sweep_label_noise.png", dpi=200); plt.close(fig)
    with open(f"{FIG}/sweep_label_noise.txt", "w") as f:
        f.write(f"noise\treached_{GROK:.0%}\treached_{GEN:.0%}\tmean_steps_to_{GEN:.0%}\tstd"
                f"\tmean_max_test_acc\tstd_max_test_acc\tmean_ceiling\n")
        for n_, g99, n_g, n, m, s, b, bs, cl, ms in rows:
            step_txt = f"not within {ms} steps\t-" if m is None else f"{m:.0f}\t{s:.0f}"
            f.write(f"{n_}\t{g99}/{n}\t{n_g}/{n}\t{step_txt}\t{b:.3f}\t{bs:.3f}\t{cl:.3f}\n")

    # 3b) Per-run detail: does the model fit the wrong labels, or learn the real rule?
    noisy = sorted([r for r in noise_runs if cfg(r, "noise") > 0 and cfg(r, "seed") == 0],
                   key=lambda r: cfg(r, "noise"))
    if noisy:
        fig, ax = plt.subplots(1, len(noisy), figsize=(3.6 * len(noisy), 3.4), squeeze=False)
        for a, r in zip(ax[0], noisy):
            L = r["log"]
            a.plot(L["step"], L["train_acc"], label="train (noisy labels)")
            a.plot(L["step"], L["train_acc_clean"], label="train (true labels)")
            a.plot(L["step"], L["test_acc"], label="test")
            a.axhline(ceiling(r), ls=":", color="C3", lw=1.2, label="test ceiling")
            a.set(xscale="log", title=f"{int(cfg(r, 'noise') * 100)}% corrupted", xlabel="step")
        ax[0][0].set_ylabel("accuracy"); ax[0][0].legend(fontsize=8.5)
        fig.tight_layout(); fig.savefig(f"{FIG}/label_noise_detail.png", dpi=200); plt.close(fig)

    # 3c) Which test pairs does the model get right? Needs runs from the current grok.py.
    new = [r for r in noisy if any(v is not None for v in r["log"].get("test_acc_bad_twin", []))]
    if new:
        fig, ax = plt.subplots(1, len(new), figsize=(3.0 * len(new), 3.3), squeeze=False)
        for a, r in zip(ax[0], new):
            L = r["log"]
            a.plot(L["step"], L["test_acc_unseen"], color="C2", label="test: twin not in train")
            a.plot(L["step"], L["test_acc_clean_twin"], color="C0", label="test: twin label correct")
            a.plot(L["step"], L["test_acc_bad_twin"], color="C3", label="test: twin label wrong, answers truth")
            a.plot(L["step"], L["test_copy_bad_twin"], color="C3", ls="--",
                   label="test: twin label wrong, copies it")
            a.plot(L["step"], L["train_fit_noise"], color="0.4", ls=":", label="train: fits corrupted label")
            a.set(xscale="log", title=f"{int(cfg(r, 'noise') * 100)}% corrupted", xlabel="step", ylim=(-0.03, 1.03))
        ax[0][0].set_ylabel("accuracy"); ax[0][0].legend(fontsize=8.5, loc="center left")
        fig.tight_layout(); fig.savefig(f"{FIG}/label_noise_breakdown.png", dpi=200); plt.close(fig)
    else:
        print("label_noise_breakdown.png skipped: rerun the noise runs with the current grok.py")


# 4) Twist: does the a+b=b+a shortcut matter? Compare by DISTINCT facts seen in training.
if paired:
    fig, ax = plt.subplots(1, 2, figsize=(8.5, 3.4))
    table = []
    sets = [("random split", [r for r in runs if cfg(r, "wd") == 1.0 and cfg(r, "noise") == 0], "C0"),
            ("paired split", [r for r in paired if cfg(r, "wd") == 1.0 and cfg(r, "noise") == 0], "C3")]
    for name, rs, col in sets:
        by = defaultdict(list)
        for r in rs:
            by[cfg(r, "frac")].append(r)
        for f in sorted(by):
            d = np.mean([n_distinct(r) for r in by[f]])
            n_g, n, m, s = summarize(by[f], grok_step)
            point(ax[1], d, n_g, n, m, s, color=col, dx=6 if col == "C0" else -6, dy=4 if col == "C0" else -14)
            table.append((name, f, int(d), n_g, n, m, s,
                          np.mean([r["max_test_acc"] for r in by[f]]), max_steps(by[f])))
    ax[1].set(xlabel="distinct facts {a,b} in training", ylabel=f"steps to {GROK:.0%} test acc",
              title="Time to grok vs. distinct facts")
    ax[1].legend(handles=[Line2D([], [], marker="o", color=c, ls="", label=n) for n, _, c in sets] +
                 [Line2D([], [], marker="o", color="0.3", mfc="white", ls="", label="not all seeds grokked"),
                  Line2D([], [], marker="x", color="0.3", ls="", label=never_text(runs + paired)[4:])],
                 fontsize=9)
    rp = sorted([r for r in paired if cfg(r, "seed") == 0], key=lambda r: cfg(r, "frac"))
    cmap = plt.cm.viridis(np.linspace(0, 0.9, len(rp)))
    for r, c in zip(rp, cmap):
        curve(r, ax[0], f"frac={cfg(r, 'frac')}", c)
    ax[0].set(xscale="log", xlabel="step", ylabel="accuracy (dashed = train)",
              title="Paired split: no free swapped pairs (seed 0)")
    ax[0].legend(fontsize=9)
    fig.tight_layout(); fig.savefig(f"{FIG}/twist_paired_split.png", dpi=200); plt.close(fig)
    with open(f"{FIG}/twist_paired_split.txt", "w") as f:
        f.write("split\tfrac\tdistinct_facts\tgrokked\tmean_grok_step\tstd\tmean_max_test_acc\n")
        for name, fr, d, n_g, n, m, s, a, ms in table:
            step_txt = f"not within {ms} steps\t-" if m is None else f"{m:.0f}\t{s:.0f}"
            f.write(f"{name}\t{fr}\t{d}\t{n_g}/{n}\t{step_txt}\t{a:.3f}\n")


# ---------------- mechanism: what did the model learn? ----------------
def has(r, key):
    """True if run r logged at least one value for metric key."""
    return any(v is not None for v in r["log"].get(key, []))


ONSET_MARGIN = 0.02


def onset_threshold(rs):
    """Fourier concentration that counts as 'more structure than memorization':
    the highest value any memorizing (wd 0) run ever reached, plus a small margin.
    Falls back to start value + 0.05 if there are no memorizing runs."""
    mem = [r for r in rs if cfg(r, "wd") == 0.0 and cfg(r, "noise") == 0 and has(r, "emb_fourier_conc")]
    if mem:
        return max(max(r["log"]["emb_fourier_conc"]) for r in mem) + ONSET_MARGIN, "memorizing-run max + 0.02"
    return None, "start value + 0.05"


def eff_freqs(spec):
    """Effective number of frequencies, exp(entropy): 48 = evenly spread, small = a few key frequencies.
    Unlike top-k concentration it has no free parameter."""
    p_ = np.clip(np.array(spec, dtype=float), 1e-12, None); p_ /= p_.sum()
    return float(np.exp(-(p_ * np.log(p_)).sum()))


def onset_step(r, thresh=None):
    """First step where the Fourier concentration rises above `thresh`."""
    v = r["log"]["emb_fourier_conc"]
    t = thresh if thresh is not None else v[0] + 0.05
    for s_, x in zip(r["log"]["step"], v):
        if x >= t:
            return s_
    return None


def pick(rs, **kw):
    """Runs in rs whose config matches every keyword, e.g. pick(rs, noise=0.2, wd=3.0)."""
    return [r for r in rs if all(cfg(r, k) == v for k, v in kw.items())]


fr = [r for r in runs if has(r, "emb_fourier_conc")]
conds = [("memorizing (wd 0)", dict(wd=0.0, frac=0.3, noise=0.0)),
         ("grokked (wd 1)", dict(wd=1.0, frac=0.3, noise=0.0)),
         ("5% noise", dict(wd=1.0, frac=0.3, noise=0.05)),
         ("10% noise", dict(wd=1.0, frac=0.3, noise=0.1)),
         ("20% noise", dict(wd=1.0, frac=0.3, noise=0.2)),
         ("30% noise", dict(wd=1.0, frac=0.3, noise=0.3))]
base_f = sorted(pick(fr, **conds[1][1]), key=lambda r: cfg(r, "seed"))
THRESH, THRESH_RULE = onset_threshold(fr)
if base_f:
    K = base_f[0]["config"].get("fourier_k", 5)
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.7), gridspec_kw={"width_ratios": [1.1, 1, 1.1]})
    r = base_f[0]; L = r["log"]
    ax[0].plot(L["step"], L["train_acc"], color="C0", lw=1, label="train acc")
    ax[0].plot(L["step"], L["test_acc_unseen"], color="C2", lw=1, label="test acc (twin not in train)")
    ax[0].plot(L["step"], L["emb_fourier_conc"], color="C3", lw=2, label=f"embedding energy in top {K} freqs")
    if THRESH is not None:
        ax[0].axhline(THRESH, color="C3", ls="--", lw=0.8)
        ax[0].text(L["step"][1], THRESH + 0.01, "max reached by memorizing runs", color="C3", fontsize=8)
    for x_, c_, lab, y_ in [(onset_step(r, THRESH), "C3", "Fourier onset", 0.62),
                            (gen_step(r), "C2", f"test {GEN:.0%}", 0.3)]:
        if x_:
            ax[0].axvline(x_, color=c_, ls=":", lw=1)
            ax[0].text(x_, y_, f"{lab}, step {x_} ", color=c_, fontsize=8.5, ha="right", va="center")
    ax[0].set(xscale="log", xlabel="step", ylabel="value", ylim=(-0.02, 1.02),
              title="Fourier concentration vs. accuracy (seed 0)")
    ax[0].legend(fontsize=8.5, loc="upper left")
    S = r["spectra"]
    E = np.array(S["energy"]).T                                  # (freq, snapshot)
    im = ax[1].imshow(E, aspect="auto", origin="lower", cmap="magma",
                      extent=[0, len(S["step"]), 0.5, E.shape[0] + 0.5])
    ticks = np.linspace(0, len(S["step"]) - 1, min(4, len(S["step"]))).astype(int)
    ax[1].set_xticks(ticks + 0.5, [str(S["step"][t]) for t in ticks])
    ax[1].set(xlabel="step", ylabel="frequency k", title="Embedding spectrum over training (seed 0)")
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="share of energy")
    for i, (lab, kw) in enumerate(conds):
        rs = sorted(pick(fr, **kw), key=lambda r: cfg(r, "seed"))
        if rs:
            spec = np.sort(np.array(rs[0]["final_spectrum"]))[::-1]      # strongest frequency first
            ax[2].plot(np.arange(1, len(spec) + 1), spec, lw=1.6, marker="o", ms=2.5, label=lab,
                       color=plt.cm.viridis(i / (len(conds) - 1)) if i else "0.5")
    ax[2].axhline(1 / (P_ // 2) if (P_ := base_f[0]["config"]["p"]) else 0, ls=":", color="0.5", lw=1)
    ax[2].text(len(spec), 1 / (P_ // 2), "evenly spread ", ha="right", va="bottom", fontsize=8.5, color="0.4")
    ax[2].set(yscale="log", xlabel="frequency rank (strongest first)", ylabel="share of embedding energy",
              title="Final spectrum, sorted (seed 0)")
    ax[2].legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(f"{FIG}/mechanism.png", dpi=200); plt.close(fig)

    with open(f"{FIG}/mechanism.txt", "w") as f:
        f.write(f"condition\truns\tfinal_top{K}_conc_mean\tstd\teff_num_freqs\tbest_test_acc\t"
                f"fourier_onset_step\tsteps_to_{GEN:.0%}\tlead_steps\tonset_rule\n")
        for lab, kw in conds:
            rs = pick(fr, **kw)
            if not rs:
                continue
            c_ = [r["log"]["emb_fourier_conc"][-1] for r in rs]
            pairs_ = [(onset_step(r, THRESH), gen_step(r)) for r in rs if gen_step(r) is not None]
            hs = [h for h, _ in pairs_]; gs = [g for _, g in pairs_]
            lead = [g - h for h, g in pairs_ if h is not None]
            ef = np.mean([eff_freqs(r["final_spectrum"]) for r in rs])
            f.write(f"{lab}\t{len(rs)}\t{np.mean(c_):.3f}\t{np.std(c_):.3f}\t{ef:.1f}\t"
                    f"{np.mean([r['max_test_acc'] for r in rs]):.3f}\t"
                    f"{fmt(np.mean(hs) if hs else None)}\t{fmt(np.mean(gs) if gs else None)}\t"
                    f"{fmt(np.mean(lead) if lead else None)}\t{THRESH_RULE}\n")


# ---------------- rescue: can weight decay or more data undo label noise? ----------------
arms = [("baseline (wd 1, 30% data)", dict(wd=1.0, frac=0.3)),
        ("wd 3", dict(wd=3.0, frac=0.3)),
        ("50% data", dict(wd=1.0, frac=0.5)),
        ("wd 3 + 50% data", dict(wd=3.0, frac=0.5))]
levels = [n_ for n_ in [0.2, 0.3] if any(pick(runs, noise=n_, **arms[1][1]) + pick(runs, noise=n_, **arms[2][1]))]


def smooth(v, w=10):
    """Trailing moving average over w logged points, skipping None values."""
    v = np.array([np.nan if x is None else x for x in v], dtype=float)
    return np.array([np.nanmean(v[max(0, i - w + 1):i + 1]) for i in range(len(v))])


def unseen_best(r):
    """Best (smoothed over 10 logs) accuracy on test pairs whose twin is NOT in training. This is
    the fair way to compare different data sizes: more data means more 'free' twin pairs."""
    return float(np.nanmax(smooth(r["log"]["test_acc_unseen"])))


def unseen_step(r, thresh=GEN):
    """First step where smoothed accuracy on unseen pairs (no swapped twin in training) reaches thresh, or None."""
    for s_, a in zip(r["log"]["step"], smooth(r["log"]["test_acc_unseen"])):
        if a >= thresh:
            return s_
    return None
if levels:
    fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.6))
    w = 0.8 / len(arms)
    rows = []
    for j, (lab, kw) in enumerate(arms):
        col = "0.6" if j == 0 else f"C{j}"
        for i, n_ in enumerate(levels):
            rs = pick(runs, noise=n_, **kw)
            if not rs:
                continue
            x_ = i + (j - (len(arms) - 1) / 2) * w
            best = [unseen_best(r) for r in rs]
            final = [float(smooth(r["log"]["test_acc_unseen"])[-1]) for r in rs]
            fit = [np.mean([v for v in r["log"]["train_fit_noise"][-20:] if v is not None]) if has(r, "train_fit_noise")
                   else np.nan for r in rs]
            conc = [r["log"]["emb_fourier_conc"][-1] if has(r, "emb_fourier_conc") else np.nan for r in rs]
            ax[0].bar(x_, np.mean(best), w, yerr=np.std(best), color=col, capsize=3, label=lab if i == 0 else None)
            ax[1].bar(x_, np.nanmean(fit), w, yerr=np.nanstd(fit), color=col, capsize=3)
            ax[2].bar(x_, np.nanmean(conc), w, yerr=np.nanstd(conc), color=col, capsize=3)
            n_g, n, m, sd = summarize(rs, unseen_step)
            rows.append((n_, lab, n_g, n, m, np.mean(best), np.std(best), np.mean(final),
                         np.nanmean(fit), np.nanmean(conc), max_steps(rs)))
    for a_, t_, yl in [(ax[0], "Test acc. on pairs with no twin in training", "best accuracy (smoothed)"),
                       (ax[1], "Corrupted training labels still fitted", "share fitted (end of training)"),
                       (ax[2], "Fourier concentration at end", "embedding energy in top freqs")]:
        a_.set_xticks(range(len(levels)), [f"{int(n_ * 100)}% noise" for n_ in levels])
        a_.set(title=t_, ylabel=yl, ylim=(0, 1.1))
    n_seeds = sorted({r[3] for r in rows})
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=len(arms), fontsize=9,
               frameon=False, title=f"mean ± std over {'/'.join(map(str, n_seeds))} seeds", title_fontsize=9)
    fig.tight_layout(rect=(0, 0.13, 1, 1)); fig.savefig(f"{FIG}/rescue.png", dpi=200); plt.close(fig)
    with open(f"{FIG}/rescue.txt", "w") as f:
        f.write("# accuracy here is on test pairs whose swapped twin is NOT in training (smoothed over 10 logs)\n")
        f.write(f"noise\tsetting\treached_{GEN:.0%}\tmean_steps\tbest_unseen_acc\tstd\tfinal_unseen_acc"
                f"\tnoise_fitted\tfourier_conc\n")
        for n_, lab, n_g, n, m, b, bs, cl, fit, conc, ms in rows:
            f.write(f"{n_}\t{lab}\t{n_g}/{n}\t{fmt(m) if m is not None else f'not within {ms}'}\t"
                    f"{b:.3f}\t{bs:.3f}\t{cl:.3f}\t{fit:.3f}\t{conc:.3f}\n")


# ---------------- long runs: is "not within 30k steps" really "never"? ----------------
if long_runs:
    by = defaultdict(list)
    for r in long_runs:
        by[(cfg(r, "wd"), cfg(r, "noise"), cfg(r, "frac"), cfg(r, "steps"))].append(r)
    fig, ax = plt.subplots(1, len(by), figsize=(4.2 * len(by), 3.2), squeeze=False)
    with open(f"{FIG}/long_runs.txt", "w") as f:
        f.write(f"wd\tnoise\tfrac\tmax_steps\treached_{GROK:.0%}_test\tmean_step\treached_{GEN:.0%}_unseen"
                f"\tmean_step\tbest_test_acc\tbest_unseen_acc\n")
        for a_, (key, rs) in zip(ax[0], sorted(by.items())):
            for r in sorted(rs, key=lambda r: cfg(r, "seed")):
                L = r["log"]
                y_ = smooth(L["test_acc_unseen"]) if has(r, "test_acc_unseen") else L["test_acc"]
                a_.plot(L["step"], y_, lw=1, label=f"seed {cfg(r, 'seed')}")
            a_.axvline(30000, ls="--", color="0.5", lw=1)
            a_.text(30000, 0.97, " 30k", color="0.4", fontsize=8.5, va="top")
            ref = pick(runs, wd=1.0, noise=key[1], frac=key[2]) if key[0] != 1.0 else []
            if ref:                       # same data and noise with wd 1, trained 30k steps
                lvl = np.mean([unseen_best(r) for r in ref])
                a_.axhline(lvl, ls=":", color="C2", lw=1.2)
                a_.text(0.02, lvl + 0.02, f"wd 1, same data, best by 30k steps ({lvl:.0%})",
                        color="C2", fontsize=8.5, transform=a_.get_yaxis_transform())
            a_.set(xscale="log", xlabel="step", ylabel="test acc. (twin not in train)", ylim=(0, 1.02),
                   title=f"wd {key[0]}, {int(key[2] * 100)}% data, {int(key[1] * 100)}% noise")
            a_.legend(fontsize=8.5, loc="center left")
            g99, g90 = summarize(rs, grok_step), summarize(rs, unseen_step)
            f.write(f"{key[0]}\t{key[1]}\t{key[2]}\t{key[3]}\t{g99[0]}/{g99[1]}\t{fmt(g99[2])}\t"
                    f"{g90[0]}/{g90[1]}\t{fmt(g90[2])}\t{np.mean([r['max_test_acc'] for r in rs]):.3f}\t"
                    f"{np.mean([unseen_best(r) for r in rs]):.3f}\n")
    fig.tight_layout(); fig.savefig(f"{FIG}/long_runs.png", dpi=200); plt.close(fig)


# ---------------- validation split: does measuring on validation change the answer? ----------------
val_runs = [r for r in all_runs if r["config"]["val_frac"] > 0 and r["config"]["steps"] == 30000]
if val_runs:
    base_ref = pick(runs, wd=1.0, frac=0.3, noise=0.0)
    with open(f"{FIG}/validation.txt", "w") as f:
        f.write("# baseline (wd 1, 30% data) with 10% of all pairs held out as validation; grokking and early\n"
                "# stopping use validation accuracy; test accuracy is measured on the remaining pairs\n")
        f.write("seed\tn_val\tn_test\tgrok_step_val\tgrok_step_test\tfinal_val_acc\tfinal_test_acc\n")
        vs, ts = [], []
        for r in sorted(val_runs, key=lambda r: cfg(r, "seed")):
            gv = r["grok_step"]
            gt = reach_step(r, GROK)
            vs.append(gv); ts.append(gt)
            fv = [v for v in r["log"]["val_acc"] if v is not None][-1]
            f.write(f"{cfg(r, 'seed')}\t{r['n_val']}\t{r['n_test']}\t{fmt(gv)}\t{fmt(gt)}\t{fv:.3f}\t"
                    f"{r['final_test_acc']:.3f}\n")
        ok = [(a, b) for a, b in zip(vs, ts) if a is not None and b is not None]
        if ok:
            f.write(f"mean\t\t\t{np.mean([a for a, _ in ok]):.0f}\t{np.mean([b for _, b in ok]):.0f}\n")
            f.write(f"max |val - test| grok step difference: {max(abs(a - b) for a, b in ok)} steps\n")
        if base_ref:
            f.write(f"same seeds without a validation split: mean grok step "
                    f"{np.mean([r['grok_step'] for r in base_ref if cfg(r, 'seed') in [cfg(v, 'seed') for v in val_runs] and r['grok_step'] is not None]):.0f}\n")

print("figures written to", FIG)
