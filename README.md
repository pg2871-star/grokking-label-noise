# Grokking on Modular Addition: Weight Decay, Data Size, Label Noise, and What the Model Learns

We train a small transformer on `(a + b) mod 97` and study **grokking**: the model first
memorizes its training set, then much later suddenly generalizes to unseen pairs.

NYU CS-GY 6953 Deep Learning, Fall 2026, Project 3. Full write-up: [`report.pdf`](report.pdf).

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pg2871-star/grokking-label-noise/blob/main/run_colab.ipynb)

## Team
| Member | Contributions |
|---|---|
| Prachee Gupta | Training and evaluation code; reproduced grokking; weight decay, data size and paired-split studies (report Sections 3 and 4) |
| Shini Agarwal | Label noise, rescue and long-run studies; Fourier and per-twin analyses; experiment runner and unit tests (report Sections 5 to 7) |
| Both | Research question, interpretation of results, writing the report |

## Main results
| Finding | Number |
|---|---|
| Baseline (30% data, weight decay 1) groks in every seed | 5/5 seeds, step 6,040 on average |
| About 30% of "test accuracy" during memorization is a shortcut from a+b = b+a | unseen pairs stay near 0% until shortly before grokking |
| Label noise: runs that reach 90% test accuracy | 0%: 5/5, 5%: 5/5, 10%: 4/5, 20%: 0/5, 30%: 0/5 |
| The model memorizes the wrong labels even after it generalizes | 92 to 100% of corrupted training labels still fit at the end of every run |
| Rescue at 20% noise (accuracy on unseen pairs) | baseline 1%, weight decay 3: 1%, 50% data: 80% |
| Fourier structure appears before test accuracy moves | onset at step 2,220, 90% test accuracy at step 5,830 |

![Label noise sweep](figures/sweep_label_noise.png)

**Questions**
1. How does weight decay affect whether and when the model groks? *(Study 1)*
2. How does the amount of training data affect it? *(Study 2)*
3. **Label noise:** if some training labels are wrong, does the model still find the real rule, or does it memorize the noise? Where does it break, and can more weight decay or more data rescue it?
4. **Paired split:** how much of "generalization" in the usual random split comes for free from a+b = b+a?
5. **Mechanism:** what does the model learn, and can we see it coming before test accuracy moves? We track how the token embeddings spread over Fourier frequencies (Nanda et al., 2023).

## Setup
Python 3.10 or newer. Tested with PyTorch 2.x on a Colab T4 GPU and on CPU.
```bash
git clone https://github.com/pg2871-star/grokking-label-noise.git
cd grokking-label-noise
pip install -r requirements.txt
python -m pytest -q          # data-split invariants (about 2 s on CPU)
```

## Dataset
There is nothing to download. `grok.py` generates the data: all 97 x 97 = 9,409 pairs (a, b)
with label (a + b) mod 97, split into train and held-out sets by a fixed seed. The seed sets both
the split and the model initialization, so every run in `results/` can be reproduced exactly from
its config (up to GPU nondeterminism, see the report).

## Reproduce everything
```bash
bash run_all.sh              # core runs -> results/*.json, then figures/ (about 7 h on a Colab T4 from scratch)
bash run_all.sh all          # also 100k-step runs and seeds 3-4 (about 3.5 h more)
python plot.py results figures   # re-make figures and tables only (seconds)
```
`experiments.py` holds every run in the report, grouped (`sweeps`, `noise`, `rescue`, `long`,
`seeds`, `val`; `core`, `extra` and `all` bundle them). It skips runs that are already done and re-runs result
files from older code that lack a metric the group needs, so it is safe to stop and restart.
`--jobs N` runs N at once, but on a Colab T4 two jobs gave no speedup (each run is limited by
Python overhead, not the GPU), so the default is one. `python experiments.py all --dry` lists what
would run with a time bound. Per-run logs go to `logs/`. On Colab, `run_colab.ipynb` does all of this.
`results/` already holds every run used in the report, so `python plot.py results figures` rebuilds
all figures and tables in seconds without a GPU, and `experiments.py` skips runs that are done.
Delete `results/` to retrain from scratch.

Single run:
```bash
python grok.py --frac 0.3 --wd 1.0 --noise 0.0 --seed 0
```

## Files
| File | What it does |
|---|---|
| `grok.py` | Data, model, training loop, metrics. Saves one JSON per run with full curves. |
| `experiments.py` | Every run in the report, grouped; skip/rerun logic; parallel jobs. |
| `plot.py` | All figures and summary tables from `results/`. |
| `run_all.sh` | `experiments.py` then `plot.py`. |
| `run_colab.ipynb` | Runs everything on Google Colab and shows the figures. |
| `tests/test_grok.py` | Unit tests for the data split, label noise, twin groups and Fourier metric. |
| `results/`, `figures/` | Saved runs (one JSON each) and the figures/tables used in the report. |
| `report.pdf` | The 8-page project report. |
| `requirements.txt` | Python packages needed. |

## Hyperparameters (defaults)
| | |
|---|---|
| Task | (a + b) mod 97, all 9,409 pairs, random train/test split |
| Model | 1-layer transformer, d_model 128, 4 heads, MLP 512, pre-LayerNorm |
| Optimizer | AdamW, lr 1e-3, betas (0.9, 0.98), 10-step warmup; weight decay applies to all parameters |
| Batch | full batch (whole training set every step) |
| Steps | up to 30,000 (100,000 for the long runs); stops 2,000 steps after grokking |
| Seeds | 0, 1, 2 (plus 3, 4 for the noise sweep); the seed sets both the data split and the initialization |
| "Grokked" | first logged step with test accuracy ≥ 99% |
| "Generalized" | first logged step with test accuracy ≥ 90% (used for label noise, see below) |

Swept: weight decay {0, 0.1, 0.3, 1, 3}; train fraction {0.2, 0.25, 0.3, 0.4, 0.5, 0.7};
label noise {0, 5, 10, 20, 30}%; rescue at 20% and 30% noise with weight decay 3, 50% data, or both;
100k-step runs (2 seeds) for 20% noise with 30% data, and with 50% data + weight decay 3.
Test labels are never corrupted. A run that does not grok is reported as "not within N steps".

## Evaluation protocol
Pairs are split once per seed into training and held-out sets. No hyperparameters were tuned on
the held-out set: every setting was fixed in advance, and held-out accuracy is only used to
measure *when* the model generalizes (the quantity being studied) and to stop a run 2,000 steps
after that point. For a fully separate validation set, run with `--val_frac 0.1`: 10% of all pairs
are taken from the held-out set as validation, grokking and early stopping use validation
accuracy, and test accuracy is reported on the rest. The training set (and its corrupted labels)
is exactly the same with or without `--val_frac` (checked in `tests/`).

**Swapped twins.** With a random split, about 30% of test pairs have their swapped twin in
training ((3,5) in train, (5,3) in test), so the model gets them right before it groks just by
learning a+b = b+a. This is why test accuracy sits near 30% during memorization. `grok.py` logs
test accuracy separately for pairs with and without a twin in training.

**Label noise ceiling.** With corrupted labels, some test pairs have a twin that was trained with
a wrong label. A model that copies the twin's label gets those pairs wrong, so test accuracy is
capped below 100% (about 98.5% at 5% noise, 97% at 10%). The 99% "grokked" bar can therefore be
out of reach even when the model has clearly generalized, so for label noise we report best test
accuracy against this ceiling and the step where test accuracy first reaches 90%. `grok.py` saves
the ceiling as `noise_ceiling` and logs, for the affected test pairs, how often the model gives
the true answer (`test_acc_bad_twin`) versus copies the twin's wrong label (`test_copy_bad_twin`),
and how many corrupted training labels it still fits (`train_fit_noise`).

**Comparing different data sizes.** More training data also means more test pairs with a twin
in training, which the model gets right for free. So wherever data size differs (the rescue
experiment and the long runs) we compare accuracy on test pairs whose twin is *not* in training
(`test_acc_unseen`, smoothed over 10 logged points), not overall test accuracy.

**Paired split (`--split paired`).** Keeps (a,b) and (b,a) on the same side, so every test pair
is truly unseen. Compared against the random split by the number of distinct facts {a,b} seen in
training.

**Fourier metric.** A model that has learned modular addition represents each number a with
cos/sin(2πka/97) for a few key frequencies k (Nanda et al., 2023). Every 50 steps `grok.py`
takes the DFT of the token embeddings over a = 0..96 and logs the share of (non-constant) energy
in the 5 strongest frequencies (`emb_fourier_conc`; about 0.10 if spread evenly), plus the full
spectrum every 500 steps. `plot.py` also reports a parameter-free version, the effective number
of frequencies exp(entropy) (48 = evenly spread). The *onset* of Fourier structure is the first
step where the concentration exceeds the highest value any memorizing (weight decay 0) run ever
reaches, plus 0.02; its lead over the 90% test-accuracy step measures how early the general
solution forms.

## Compute
All runs used a Google Colab T4 GPU (the GPU model is saved in each result file as `gpu`). A
30,000-step run takes about 8 minutes with 30% data and 13 minutes with 50% data; runs that grok
early stop after 1 to 3 minutes. `experiments.py all --dry` prints an upper bound for whatever is
left to run.

## Acknowledgments
Setup follows Power et al. (2022), *Grokking: Generalization Beyond Overfitting on Small
Algorithmic Datasets*, and Nanda et al. (2023), *Progress Measures for Grokking via
Mechanistic Interpretability*. Code was written with help from Claude (Anthropic), a coding
LLM; all code was reviewed and run by the authors.
