# Reproducing the preprint

[Paper](../Gaussian-Trees.pdf) · [English](../README.md) · [中文](../README.zh-CN.md) · [Data dictionary](../paper/anc/README.txt)

The repository separates three tasks. You can **sample** toy trajectories, **check** numerical and statistical results from the paper, or **rebuild** the typeset manuscript. These tasks run locally and use no external model endpoints.

## Setup

From the root of the repository, create a Python 3.12 environment. The pinned configuration was tested with CPython 3.12.13, NumPy 2.5.5, SciPy 1.18.1 and python-flint 0.9.0. Keep Python assertions enabled.

```sh
python -m venv .venv
```

Activate the environment using `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. Then run

```sh
python -m pip install -r requirements.txt
python -m reference.two_steps
python check.py
python check.py --full
```

The last command includes the quick checks. It also tests 100,000 trajectories in the Merge sampler and verifies the interval calculations. A successful run ends with `All selected checks passed.` No GPU, robot or network access is required once dependencies are installed. For the three empirical tables alone, installing NumPy and running `python paper/anc/reproduce.py` is sufficient.

## Pair

[Section 2](../paper/pair.tex) reduces a Gaussian shift to its direction in whitened coordinates. [Pair](../reference/pair.py) implements the implicit priority test and the residual sampler in [Appendix A](../paper/lists.tex). The vector interface uses a positive isotropic standard deviation for each list. All candidates in a list must be independent draws from the proposal distribution. The target and proposal use the same covariance.

```python
import numpy as np
from reference.pair import verify

rng = np.random.default_rng(20)
n, k = 20_000, 4
proposal = np.zeros((n, 2))
target = np.tile([0.6, 0.8], (n, 1))
sigma = np.ones(n)
offers = rng.standard_normal((n, k, 2))
hit, slot, output, trials = verify(proposal, target, sigma, offers, rng)
assert np.array_equal(output[hit], offers[np.arange(n)[hit], slot[hit]])
print("hit rate", hit.mean(), "output mean", output.mean(0))
```

On rejection, `slot` identifies the attempt and `output` contains its correction. `trials` counts residual proposals. With one offer the sampler uses reflection. With identical target and proposal means it keeps the first offer. The floating-point implementation raises an exception on a detected envelope failure or an excessive number of trials. The theoretical guarantee concerns ideal arithmetic.

The [two-step simulation](../reference/two_steps.py) illustrates why committing to the first winner can lose progress. Change the first shift with `python -m reference.two_steps --shift 0.25 0.5 1 --draws 200000`. Compare with `python paper/anc/reproduce.py`, which uses quadrature at the two shifts in the paper. Sampling uncertainty and quadrature error have different sources.

## Merge

For the update `next = a*x + c*clean(x,t) + s*noise`, [Sampler](../reference/merge.py) holds a forecast fixed over each proposed tree. The denoiser must act deterministically on each row, independent of the other rows in its batch. The final transition can be deterministic. Use a new seed per request.

```python
import numpy as np
from reference import Sampler, choose, fan, path

def clean(x, t):
    return np.tanh(0.75 * x + 0.1 * t[:, None])

dynamics = np.array([[0.6, 0.35, 0.4]] * 7 + [[0., 1., 0.]])
n = len(dynamics)
layout = fan(n, prefix=1, branches=3, length=2)
draw = Sampler(dynamics, (2,), layout).draw(clean, seed=31, record=True)
assert sum(s.retained + 1 for s in draw.trace) == n
print("target calls", draw.calls, "evaluated rows", draw.rows)

# Illustrative costs per call, in arbitrary units, for a single request.
serial = Sampler(dynamics, (2,), path(n, 1))
bank = [serial.draw(clean, seed=j, record=True) for j in range(100, 132)]
prices = {1: 1.0, 4: 1.08, 8: 1.24}
plan, cost = choose(dynamics, bank, prices)
print("first layout", plan[0], "estimated charge", cost)
```

Each restart uses a triple `(p, k, h)` for a common prefix of `p` edges followed by `k` equal arms of `h` edges each. A path uses `(p, 1, 0)`. The denoiser sees `1 + p + k*h` rows including the root, up to the reference implementation's limit of 256. A call advances by the retained length plus one correction or fresh draw. The output trajectory has the specified law in ideal arithmetic. Two samplers using the same seed need not draw the same trajectory.

[Calibration](../reference/calibrate.py) evaluates a small menu at each restart using serial target trajectories. [Length search](../reference/lengths.py) considers every feasible path length and prefix/arm length for the given arm counts on a positive-variance prefix. The search is local to each restart. The separate cost calculation for a synchronous pack uses [layout.py](../paper/anc/layout.py).

The test suite compares the log-key verifier with a direct recursion on 2,880 cases. It checks the innovations of a linear target process and compares layout choices with scalar enumeration across 300 small problems. These finite checks can expose implementation errors. The proofs are in the paper.

## Map from results to files

Every measurement file is a summary. The sampling units and denominators are detailed in [README.txt](../paper/anc/README.txt) and [Appendix F](../paper/protocol.tex).

| Result | Input under [paper/anc](../paper/anc) | Command from the repository root |
|:---|:---|:---|
| Figure 1c, 28 minimum list sizes at 99% acceptance | `offers.csv`, `ranks.csv` | `python paper/anc/bounds.py offers` |
| Figure 2, 22 two-step intervals | `frontier.csv` | `python paper/anc/bounds.py frontier` |
| Table 1, nine policy fits | `recordings.csv`, `replay.csv` | `python paper/anc/reproduce.py` |
| Table 2, single requests and packs | `simulator.csv`, `packs.csv`, `devices.csv` | `python paper/anc/reproduce.py` |
| Figure 3, paired regrouping | `concurrency.csv` | `python paper/anc/reproduce.py` |
| Table 3, A100 transfer | `transfer.csv`, `forecast.csv` | `python paper/anc/reproduce.py` |
| Figure 4, device prices and gains | `widths.csv`, `devices.csv` | [Published figure](../paper/gaussian_hardware.pdf) and point estimates |
| Appendix E, 16-lane charge bounds | `layouts.csv`, `prices.csv`, `rounds.csv` | `python paper/anc/layout.py` |

The appendix calculations separate denoiser charges from end-to-end wall time. The 16-lane lower bound on the original layout's charge exceeds 40.290 ms. The repriced path's mean charge is at most 36.434 ms under the same price model. These values exclude host work.

## Concurrency

[![Figure 3. Measured gains and the price model for 1, 2, 4, 8 and 16 concurrent requests. The measured point estimate falls from plus 3.74 percent to minus 6.03 percent.](concurrency.png)](../paper/gaussian_regroup.pdf)

Figure 3 groups the same 16 requests at different concurrency levels on one engine. The gain is `100 × (Chain time / Merge time − 1)`. Positive values favor Merge. Error bars are paired pointwise 95% intervals. For a single concurrent request the interval crosses zero. At 16 it lies below zero. The measured data do not locate a precise crossover.

The controlled regrouping experiment is separate from the two timing sessions in Table 2. Table 2 also shows a practical tradeoff. Repricing lowers the mean time of a 16-request pack from 77.77 to 65.59 ms while raising its observed 99th percentile from 127.70 to 150.26 ms.

## Rebuild the paper

Use a full TeX Live installation with pdfLaTeX, CJKutf8, newtx, Source Sans Pro and the other packages listed in [main.tex](../paper/main.tex). No Python dependencies are needed for the build script.

```sh
python tools/build_paper.py
```

The script builds in a temporary directory with shell escape disabled, using the shipped `main.bbl`. Pass `--bibtex` to regenerate the bibliography. Both variants write `build/Gaussian-Trees.pdf` and `build/Gaussian-Trees-source.zip`. The ZIP contains the manuscript, bibliography, vector figures and ancillary material. The separate CPU examples are in the full repository.

The [versioned release](https://github.com/petterlittin-a11y/gaussian-trees/releases/tag/v1.0.0) includes the reference files and their SHA-256 checksums. Different TeX distributions, fonts and compression libraries can change file hashes. The reference PDF has 32 pages, with the bibliography on pages 14–15 and appendices on pages 16–32.

## Scope

This release provides checks on the archived statistics and interval bounds, together with small reference algorithms. The robot experiments used separate optimized implementations. Reproducing the training and hardware timings would require the original datasets, model checkpoints, timing software and hardware. The aggregate data here cannot reconstruct those runs or the single-lane relaxation from the full trajectory bank. See [Discussion and limitations](../paper/discussion.tex) for numerical assumptions and the use of AI tools.
