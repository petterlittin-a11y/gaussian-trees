Beyond One-Step Optimality
Exact Speculative Tree Verification for Gaussian Diffusions
Xu Liu, University of Electronic Science and Technology of China

Numerical material for the preprint
-----------------------------------

Run these commands in this directory with assertions enabled.

    python reproduce.py
    python bounds.py
    python layout.py

The scripts read only the accompanying CSV files and require no network,
GPU, pretrained models or private directory structure. The script reproduce.py uses
NumPy. The interval checks in bounds.py also require python-flint. The script layout.py
uses the standard library alone. Tested with Python 3.12.13, NumPy 2.5.5 and
python-flint 0.9.0. The optional commands "python bounds.py offers" and
"python bounds.py frontier" check one figure at a time. The latter runs a
sequence of integer dynamic programs.

Scope

The data permit independent arithmetic checks on the numerical examples,
list-size crossings, two-step frontier and main empirical summaries. The
measurements condition on the recorded inputs, trained networks, layouts
and sessions. Rerunning a summary does not retrain a model or remeasure a
GPU. The material excludes camera frames, robot command sequences, training
checkpoints and latent trajectories. Group numbers link paired summaries
within each study only. Confidence intervals resample entire paired units.

One-step budgets and two-step examples

offers.csv has one row per displacement and rule in the 99% acceptance
study. K is the minimum independent list size. Divide lower_before and
upper_at by denominator for the archived lower bound on risk at K-1 and
upper bound on risk at K. The script bounds.py independently checks all 28 crossings.
The independent integration algorithm can give slightly different outward
endpoints, especially for fixed rank lotteries.

ranks.csv contains the rational data for the fixed-rank comparison.
For kind=weight, index is the ascending rank from 1 to K. Omitted weights
are zero. For kind=test, K is one below the proposed budget. Each index
divided by index_scale is a normal-coordinate breakpoint. The row with
index=left gives the initial height. The test takes the new height at
each successive breakpoint. Heights and weights are numerator/denominator.

frontier.csv gives the 22 points in Figure 2. K, d, e, delta and bins are
fan-out, first displacement, second displacement, loss in first retention
and the reciprocal log-grid spacing, respectively. Divide each lo or hi
integer by den to obtain bounds for first retention, second retention and
their sum (joint). The script bounds.py recalculates the endpoints from the experiment
parameters alone. The script reproduce.py evaluates the Section 3.1 two-branch example
by numerical quadrature. The script bounds.py checks the strict inequality separately.

Robot policies

recordings.csv contains per-clip means for Table 1. The visits column counts matched
service repetitions per clip and fit. Remaining columns give milliseconds,
denoiser calls, rows, and counts of reached split parents, first edges kept
and full arms kept per request. Traversal is the original Merge implementation.
The optimized Merge is the denominator for all main comparisons. Weight clips
equally within fits and combine nine time ratios on a log scale.

replay.csv contains clip means on independent target trajectories. The unit
column pairs fits within the task. M and P designate Merge and Pair. Reached,
first and last counts use Merge visitation probabilities. The final four
columns give call differences attributed to the first split edge and later
edges under the two possible reference choices.

simulator.csv contains time in ms averaged over two passes of each reference
episode. Each row of packs.csv is one 16-request pack and pass. Time is
in ms per pack. The launch and row columns count denoiser calls and billed
rows for the whole pack. The schedule names follow Table 2. Share denotes
the split-enabled equal-share search. Priced is the common unbranched plan.

concurrency.csv contains times and prices in ms to produce 16 answers.
B is the number served together. The measurements average six passes per
group. Each predicted charge is common to groups at the same B. The script
pairs group indices across B when estimating the ratio of ratios in Figure 3.

transfer.csv contains totals for each group, method and tuning profile in
Table 3. Divide each sum by visits to get the corresponding per-request
value. sum_ns is in nanoseconds. forecast.csv supplies the A100 launch
price in ms and the expected counts on the independent trajectory bank.
The path is shared between profiles. The held-out timing runs for the
two path copies are separate.

widths.csv contains median device time in microseconds by width and its
running maximum relative to one row. devices.csv gives Figure 4b point
estimates and pointwise 95% intervals in percent. The recording conditions
of this figure use a different forecast from Table 1.

Synchronous cost comparison

layouts.csv gives one schedule entry per restart t of the 100-step sampler.
For the original Merge table the width is 1 + prefix + arms * length
and the maximum advance is 1 + prefix + length. The original and repriced
path columns count rows including the root. prices.csv gives the rational
median price plus the stated overhead in microseconds for each slot count.
rounds.csv contains integer lower and upper masses for the repriced table
on one lane in each round, after averaging over the 1,024-path bank.
Divide by denominator. A retired lane has width zero. Omitted cells have
zero mass. The script layout.py computes the original layout's best possible charge
and bounds the repriced path's expected charge with 16 independent lanes.
The per-trajectory arrays for the separate single-lane relaxation are
outside this compact data set.
