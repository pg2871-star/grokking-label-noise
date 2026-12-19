"""Grokking on modular addition: (a + b) mod p.

One small transformer, full-batch AdamW training. Every run saves a JSON file
with train/test accuracy over time, so plots and tables never need a rerun.

Example:
    python grok.py --wd 1.0 --frac 0.3 --seed 0
    python grok.py --wd 1.0 --frac 0.3 --noise 0.1 --seed 0      # label corruption
    python grok.py --wd 1.0 --frac 0.3 --val_frac 0.1 --seed 0   # separate validation set
"""
import argparse, json, math, os, time
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- data ----------------
def make_data(p, frac, noise, seed, split="random"):
    """All p*p pairs (a, b). Input tokens are [a, b, '=']; target is (a+b) % p.
    A `frac` fraction goes to training. A `noise` fraction of TRAINING labels is
    replaced by a random wrong answer. The held-out pairs are always clean.

    split="random": pairs are split independently, so (3,5) can be in train while
                    (5,3) is held out -> the model can get some held-out pairs
                    "for free" by learning that a+b = b+a.
    split="paired": (a,b) and (b,a) always go to the same side, so no held-out pair
                    has its swapped version in training."""
    g = torch.Generator().manual_seed(seed)
    a = torch.arange(p).repeat_interleave(p)
    b = torch.arange(p).repeat(p)
    eq = torch.full_like(a, p)                      # token id p means "="
    x = torch.stack([a, b, eq], dim=1)
    y = (a + b) % p
    n_train = int(frac * p * p)

    if split == "random":
        perm = torch.randperm(p * p, generator=g)
    elif split == "paired":
        group = torch.minimum(a, b) * p + torch.maximum(a, b)   # same id for (a,b) and (b,a)
        order = torch.randperm(p * p, generator=g)              # random rank per group id
        key = order[group].float() + 1e-6 * torch.arange(p * p) # keep each group together
        perm = torch.argsort(key)
    else:
        raise ValueError(split)
    tr, te = perm[:n_train], perm[n_train:]
    x_tr, y_tr, x_te, y_te = x[tr], y[tr].clone(), x[te], y[te]

    n_bad = int(noise * n_train)
    if n_bad > 0:
        idx = torch.randperm(n_train, generator=g)[:n_bad]
        shift = torch.randint(1, p, (n_bad,), generator=g)       # never the true label
        y_tr[idx] = (y_tr[idx] + shift) % p
    return x_tr, y_tr, x_te, y_te


def split_val(x_te, y_te, p, val_frac):
    """Carve a validation set off the front of the held-out pairs. This uses no
    random numbers, so the TRAINING set (and its label noise) is identical with or
    without a validation set."""
    n_val = int(val_frac * p * p)
    return x_te[n_val:], y_te[n_val:], x_te[:n_val], y_te[:n_val]


def twin_groups(x_tr, y_tr, x_ev, p):
    """For each evaluation pair (a,b), look up its swapped twin (b,a) in training.
    Returns
      group: 0 = twin not in training, 1 = twin in training with a correct label,
             2 = twin in training with a CORRUPTED label
      twin_label: the (possibly wrong) training label of the twin, -1 if no twin."""
    y_true_tr = (x_tr[:, 0] + x_tr[:, 1]) % p
    lookup = torch.full((p * p,), -1, dtype=torch.long)
    lookup[x_tr[:, 0] * p + x_tr[:, 1]] = torch.arange(len(x_tr))
    idx = lookup[x_ev[:, 1] * p + x_ev[:, 0]]                   # index of (b,a) in training
    has = idx >= 0
    safe = idx.clamp(min=0)
    bad = has & (y_tr[safe] != y_true_tr[safe])
    group = torch.zeros(len(x_ev), dtype=torch.long)
    group[has] = 1
    group[bad] = 2
    twin_label = torch.where(has, y_tr[safe], torch.full_like(idx, -1))
    return group, twin_label


def split_stats(x_tr, x_te, p):
    """How many distinct facts {a,b} training covers, and which test pairs have
    their swapped twin in training (the 'free' ones)."""
    key = lambda x: (torch.minimum(x[:, 0], x[:, 1]) * p + torch.maximum(x[:, 0], x[:, 1]))
    tr_keys = key(x_tr)
    swapped_in_train = torch.isin(x_te[:, 1] * p + x_te[:, 0], x_tr[:, 0] * p + x_tr[:, 1])
    return int(torch.unique(tr_keys).numel()), swapped_in_train


# ---------------- model ----------------
class Block(nn.Module):
    """Pre-LayerNorm transformer block: self-attention then a 4x-wide GELU MLP, each with a residual connection."""
    def __init__(self, d, heads):
        """d: model width, heads: number of attention heads."""
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        """x: (batch, seq, d) -> (batch, seq, d)."""
        h = self.ln1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class Transformer(nn.Module):
    """Input is the 3-token sequence [a, b, '='] (token p is '='); output is logits over the p possible answers."""
    def __init__(self, p, d=128, heads=4, layers=1):
        """p: modulus (vocabulary is 0..p-1 plus '='), d: width, heads: attention heads, layers: number of blocks."""
        super().__init__()
        self.tok = nn.Embedding(p + 1, d)
        self.pos = nn.Parameter(torch.randn(3, d) * 0.02)
        self.blocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, p)

    def forward(self, x):
        """x: (batch, 3) token ids -> (batch, p) logits, read from the final '=' position."""
        h = self.tok(x) + self.pos
        for blk in self.blocks:
            h = blk(h)
        return self.out(self.ln(h[:, -1]))   # predict from the "=" token


# ---------------- training ----------------
def acc(pred, y, mask=None):
    """Accuracy on the rows in `mask`; None if the mask is empty (JSON-safe)."""
    if mask is not None:
        if not mask.any():
            return None
        pred, y = pred[mask], y[mask]
    return (pred == y).float().mean().item()


def first_step(steps, accs, thresh):
    """First logged step where accuracy reaches thresh, or None if it never does (None entries are skipped)."""
    for s, a in zip(steps, accs):
        if a is not None and a >= thresh:
            return s
    return None


@torch.no_grad()
def fourier_energy(model, p):
    """How the token embeddings of 0..p-1 spread over Fourier frequencies.

    A model that has learned modular addition represents each number a with
    cos/sin(2*pi*k*a/p) for a few "key" frequencies k (Nanda et al., 2023), so
    its embedding energy is concentrated in those few k. A memorizing model has
    no reason to do this. Returns the fraction of (non-constant) embedding
    energy in each frequency k = 1..(p-1)//2, summed over embedding dimensions."""
    W = model.tok.weight[:p].float()                      # (p, d), drop the "=" token
    F_ = torch.fft.rfft(W - W.mean(0), dim=0)              # (p//2 + 1, d)
    e = (F_.abs() ** 2).sum(1)[1:(p - 1) // 2 + 1]         # k = 1..(p-1)/2 (k and p-k are the same wave)
    return (e / e.sum()).cpu()


def fourier_conc(energy, k):
    """Fraction of embedding energy in the k strongest frequencies (k/48 ~ 0.1 if spread evenly)."""
    return energy.topk(k).values.sum().item()


def run_name(c):
    """File name for a run config (dict or argparse namespace). Shared with experiments.py."""
    c = c if isinstance(c, dict) else vars(c)
    if c.get("tag"):
        return c["tag"]
    name = f"p{c.get('p', 97)}_frac{c['frac']}_wd{c['wd']}_noise{c['noise']}_seed{c['seed']}"
    if c.get("split", "random") != "random":
        name += f"_{c['split']}"
    if c.get("val_frac", 0) > 0:
        name += f"_val{c['val_frac']}"
    if c.get("steps", 30000) != 30000:
        name += f"_steps{c['steps']}"
    return name


def main():
    """Parse arguments, train one model, and save its config, summary and full logged curves as one JSON file."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--frac", type=float, default=0.3, help="fraction of all pairs used for training")
    ap.add_argument("--wd", type=float, default=1.0, help="AdamW weight decay")
    ap.add_argument("--noise", type=float, default=0.0, help="fraction of training labels corrupted")
    ap.add_argument("--split", default="random", choices=["random", "paired"],
                    help="paired = (a,b) and (b,a) always on the same side of the split")
    ap.add_argument("--val_frac", type=float, default=0.0,
                    help="fraction of all pairs held out as a validation set (0 = none). "
                         "If > 0, grok_step and early stopping use validation accuracy.")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--grok_thresh", type=float, default=0.99, help="accuracy that counts as 'grokked'")
    ap.add_argument("--gen_thresh", type=float, default=0.90,
                    help="lower bar that counts as 'generalized' (useful with label noise)")
    ap.add_argument("--early_stop", type=int, default=2000,
                    help="stop this many steps after grokking (0 = never stop early)")
    ap.add_argument("--fourier_k", type=int, default=5,
                    help="number of top frequencies for the Fourier concentration metric")
    ap.add_argument("--spec_every", type=int, default=500, help="save the full embedding spectrum every N steps")
    ap.add_argument("--out", default="results")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    x_tr, y_tr, x_te, y_te = make_data(args.p, args.frac, args.noise, args.seed, args.split)
    x_te, y_te, x_va, y_va = split_val(x_te, y_te, args.p, args.val_frac)
    y_tr_clean = (x_tr[:, 0] + x_tr[:, 1]) % args.p        # true labels
    corrupted = y_tr != y_tr_clean                          # which training labels are wrong
    n_distinct, swap_in_tr = split_stats(x_tr, x_te, args.p)
    group, twin_label = twin_groups(x_tr, y_tr, x_te, args.p)
    # Best test accuracy a model can get if it copies each twin's training label:
    noise_ceiling = 1.0 - (group == 2).float().mean().item()
    x_tr, y_tr, y_tr_clean, corrupted, x_te, y_te, x_va, y_va, group, twin_label = (
        t.to(dev) for t in (x_tr, y_tr, y_tr_clean, corrupted, x_te, y_te, x_va, y_va, group, twin_label))
    has_val = len(y_va) > 0

    model = Transformer(args.p, args.d, layers=args.layers).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.98))
    warmup = 10
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warmup))

    keys = ["step", "train_loss", "train_acc", "test_loss", "test_acc", "train_acc_clean", "weight_norm",
            "test_acc_unseen",      # test pairs whose twin is NOT in training
            "test_acc_clean_twin",  # test pairs whose twin is in training with a correct label
            "test_acc_bad_twin",    # test pairs whose twin has a corrupted label: true answer
            "test_copy_bad_twin",   # same pairs: model outputs the twin's WRONG label
            "train_fit_noise",      # corrupted training pairs: model outputs the wrong label
            "val_acc",
            "emb_fourier_conc"]     # share of embedding energy in the top-k Fourier frequencies
    log = {k: [] for k in keys}
    spectra = {"step": [], "energy": []}    # full spectrum snapshots, for heatmaps
    grok_step, t0 = None, time.time()
    for step in range(args.steps + 1):
        if step % args.log_every == 0:
            model.eval()
            with torch.no_grad():
                lo_tr, lo_te = model(x_tr), model(x_te)
                p_tr, p_te = lo_tr.argmax(-1), lo_te.argmax(-1)
                va = acc(model(x_va).argmax(-1), y_va) if has_val else None
            energy = fourier_energy(model, args.p)
            if step % args.spec_every == 0:
                spectra["step"].append(step)
                spectra["energy"].append([round(v, 5) for v in energy.tolist()])
            row = {
                "step": step,
                "train_loss": F.cross_entropy(lo_tr, y_tr).item(),
                "train_acc": acc(p_tr, y_tr),
                "test_loss": F.cross_entropy(lo_te, y_te).item(),
                "test_acc": acc(p_te, y_te),
                "train_acc_clean": acc(p_tr, y_tr_clean),
                "weight_norm": math.sqrt(sum((q.detach() ** 2).sum().item() for q in model.parameters())),
                "test_acc_unseen": acc(p_te, y_te, group == 0),
                "test_acc_clean_twin": acc(p_te, y_te, group == 1),
                "test_acc_bad_twin": acc(p_te, y_te, group == 2),
                "test_copy_bad_twin": acc(p_te, twin_label, group == 2),
                "train_fit_noise": acc(p_tr, y_tr, corrupted),
                "val_acc": va,
                "emb_fourier_conc": fourier_conc(energy, args.fourier_k),
            }
            for k in keys:
                log[k].append(row[k])
            watch = va if has_val else row["test_acc"]   # what decides "grokked" and early stopping
            if grok_step is None and watch >= args.grok_thresh:
                grok_step = step
            if args.early_stop and grok_step is not None and step - grok_step >= args.early_stop:
                break
            model.train()
        loss = F.cross_entropy(model(x_tr), y_tr)   # full batch
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()

    watch_key = "val_acc" if has_val else "test_acc"
    result = {
        "config": vars(args),
        "memorize_step": first_step(log["step"], log["train_acc"], 0.99 * (1 - args.noise)),
        "grok_step": grok_step,                 # first step with watched acc >= grok_thresh
        "gen_step": first_step(log["step"], log[watch_key], args.gen_thresh),
        "grok_metric": watch_key,
        "steps_trained": log["step"][-1],       # if grok_step is None: "not within this many steps"
        "final_train_acc": log["train_acc"][-1],
        "final_test_acc": log["test_acc"][-1],
        "max_test_acc": max(log["test_acc"]),
        "noise_ceiling": noise_ceiling,
        "n_train": len(y_tr),
        "n_val": len(y_va),
        "n_test": len(y_te),
        "n_corrupted": int(corrupted.sum().item()),
        "n_distinct_facts": n_distinct,         # unordered {a,b} pairs seen in training
        "frac_test_swap_in_train": swap_in_tr.float().mean().item(),
        "seconds": round(time.time() - t0, 1),
        "device": dev,
        "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else None,
        "final_spectrum": fourier_energy(model, args.p).tolist(),
        "spectra": spectra,
        "log": log,
    }
    os.makedirs(args.out, exist_ok=True)
    name = run_name(args)
    with open(os.path.join(args.out, name + ".json"), "w") as f:
        json.dump(result, f)
    print(f"{name}: memorize@{result['memorize_step']} grok@{grok_step} gen@{result['gen_step']} "
          f"test_acc={result['final_test_acc']:.3f} max={result['max_test_acc']:.3f} "
          f"ceiling={noise_ceiling:.3f} fourier={log['emb_fourier_conc'][-1]:.2f} ({result['seconds']}s, {dev})")


if __name__ == "__main__":
    main()
