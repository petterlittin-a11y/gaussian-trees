# Beyond One-Step Optimality

**Exact Speculative Tree Verification for Gaussian Diffusions**<br>
Xu Liu (刘旭) · University of Electronic Science and Technology of China · Preprint, December 2026

[Read the paper](Gaussian-Trees.pdf) · [Download PDF](https://github.com/petterlittin-a11y/gaussian-trees/releases/download/v1.0.0/Gaussian-Trees.pdf) · [Reproduce the results](docs/reproduction.md) · [BibTeX](CITATION.bib) · [中文](README.zh-CN.md)

A diffusion sampler can accept the first step more often and still need more denoiser calls. What should it do when a single call can check several possible futures?

**Pair** maximizes the chance of keeping one of several independent Gaussian proposals with the target covariance. **Merge** looks at the continuations before choosing a branch. Both preserve the target trajectory law under the paper's assumptions. The practical choice also depends on how much the device charges for a wider batch.

[![Figure 1. Exchanging priorities on one part of the CDF gap and correcting the other part recovers the target. The right panel compares the number of offers needed for 99% acceptance.](docs/pair.png)](paper/gaussian_rule.pdf)

## Try the two-step example

Each arm contains two independent standard normal proposals. The target steps have means `d` and 1, each with unit variance. Run the simulation on a CPU with Python 3.12.

```sh
git clone https://github.com/petterlittin-a11y/gaussian-trees.git
cd gaussian-trees
python -m pip install -r requirements.txt
python -m reference.two_steps
```

The table uses numerical integration from [Section 3.1](paper/frontier.tex). The simulation fluctuates around these values. **Mean kept** is the probability of keeping the first edge plus the probability of keeping both.

| First shift | Verifier | Keep first | Keep both | Mean kept |
|---:|:---|---:|---:|---:|
| 0.25 | Pair | **0.9997** | 0.6170 | 1.6167 |
| 0.25 | Merge | 0.9741 | **0.7261** | **1.7002** |
| 1.00 | Pair | **0.7920** | 0.5378 | **1.3298** |
| 1.00 | Merge | 0.7440 | **0.5577** | 1.3017 |

At `d = 0.25`, Merge gives up about 2.6 percentage points on the first edge and gains 10.9 points on completing both. At `d = 1` the first-edge loss outweighs the later gain. The [two-step frontier](paper/gaussian_frontier.pdf) studies the best possible tradeoff with access to the full tree.

## What changes on robot policies?

On nine fits evaluated offline on recorded Push-T, Lift and Can observations, Pair kept the first split edge 95.0% of the time, versus 93.0% for Merge. On the **same trees tuned for Merge**, Pair used 6.056 denoiser calls per request and Merge used 5.572. Race used slightly fewer calls than Merge but took longer. See [Table 1 and its protocol](paper/experiments.tex).

On a separate PushT policy with simulator inputs, concurrency changed the decision on an RTX 4090.

| Schedule | One request (ms) | Pack of 16 (ms per pack) |
|:---|---:|---:|
| Tuned path (Chain) | 6.39 | 72.67 |
| Original branching plan (Merge) | **6.13** | 77.77 |
| Repriced for 16 requests, no splits | — | **65.59** |

The columns come from different timing sessions. A [controlled regrouping experiment](docs/reproduction.md#concurrency) holds the engine, inputs and seeds fixed. The pooled gain across three simulated tasks was inconclusive. Repricing also increased the observed 99th percentile for packs of 16.

These measurements cover inference on recorded or simulated observations. They do not establish a change in closed-loop task success or physical robot performance. Exactness is a distributional statement in ideal arithmetic. Floating-point effects and AI assistance are discussed in [Section 7](paper/discussion.tex).

## Explore the materials

| Goal | Start here |
|:---|:---|
| Run the CPU checks | `python check.py` or `python check.py --full` for the interval checks and larger sample |
| Sample from a Gaussian list | [Pair implementation](reference/pair.py) · [usage](docs/reproduction.md#pair) |
| Verify a tree and choose widths | [Merge](reference/merge.py) · [calibration](reference/calibrate.py) · [length search](reference/lengths.py) |
| Check the three main tables | [Paired summaries, scripts and data dictionary](paper/anc/README.txt) |
| Rebuild the manuscript | [LaTeX source](paper/main.tex) · `python tools/build_paper.py` |
| Cite this version | [Citation metadata](CITATION.cff) · [Versioned snapshot](https://github.com/petterlittin-a11y/gaussian-trees/releases/tag/v1.0.0) |

The CPU examples illustrate the algorithms. The included data support numerical and statistical checks. The release excludes training checkpoints, raw recordings and the original GPU timing environment.
