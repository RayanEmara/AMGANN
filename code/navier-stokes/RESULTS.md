# Navier–Stokes solver benchmarks

On six combinations of rectangular mesh size and wall grading, an exact tensor-product pressure solve roughly halved the runtime of the complete simulation in two independent GPU allocations. A conventional velocity correction brought the reduction to about 58%. The neural network has yet to show a repeatable additional saving over the strongest conventional settings on these suites.

The [machine-readable comparison](results/study-summary.json) records per-case median times, failed checks, paired wins and the mean and median time savings. The [frozen checkpoints](checkpoints/README.md) and [run instructions](CLUSTER.md) support reproduction on another account.

## Choosing the AMG threshold

In the threshold-only studies, both operators use CG with BoomerAMG preconditioning. The ANN supplies one strength threshold for velocity and one for pressure. Each timing includes assembly, AMG setup, model loading, feature extraction, inference, all velocity and pressure solves, and diagnostics. The baseline uses warm starts and AMG strength 0.5 for both operators. The table takes the median runtime over repeated runs of each physical case, calculates the percentage of baseline time saved, then weights every case equally. Training and PBS queue time are accounted for separately.

| Frozen model on the L4 | Cases held out of training | Mean time saved | Median time saved | Median seconds saved |
|---|---:|---:|---:|---:|
| Two AMG thresholds, uniform and wall-graded meshes (38363) | 9 | 0.81% | 0.88% | 0.123 s |
| Two AMG thresholds, warped meshes (38397) | 8 | 6.17% | 5.08% | 0.232 s |
| Independent repeat on the same eight warped cases (38408) | 8 | 3.49% | 3.73% | 0.037 s |
| Same threshold model, larger warped meshes (38405) | 8 | 2.92% | 3.04% | 0.342 s |
| AMG threshold and hierarchy options (38392) | 6 | 4.39% | 4.03% | 0.665 s |
| Same hierarchy model, fresh cases in a second allocation (38400) | 6 | 2.65% | 3.02% | 0.206 s |

On the eight warped cases, the threshold ANN had a lower median than warm 0.5 on every case. It selected the same velocity and pressure thresholds as the training-set constant on seven of eight, and split 80 paired rounds evenly against that constant. On the nine graded cases, the one-split rule took less time than the ANN on average.

An independent allocation repeated the original eight warped cases with frozen weights and a different execution order. All 400 timed simulations passed. The ANN beat warm 0.5 on all eight case medians and in 68 of 80 paired rounds. Across the two allocations, an analysis using within-round time ratios estimated 4.26% lower time than warm 0.5 (descriptive 95% interval 2.82% to 5.61%). Against the training-set constant, the estimate was 0.30% lower time, with an interval from 0.45% slower to 1.20% faster. Both allocations used the same eight physical cases, and the interval conditions on these two allocations. The [paired analysis](results/warped-paired-replication.json) reports the rule and nearest-neighbor comparisons as well.

The training measurements can therefore pay off by identifying reusable settings. For this warped GPU study, the best fixed pair learned from training was 0.025 for velocity and 0.3 for pressure. Using that pair directly avoids loading a network. Different operators, mesh families and AMG implementations can favor other values.

The 24 archived training cases also show how much room there was for an adaptive threshold. Picking the fastest of the six tested thresholds separately for each matrix in hindsight gave a projected extra saving over the fixed pair of 1.85% of baseline simulation time on average (median 0.40%). When two timing rounds picked the threshold and the third measured it, the projected extra saving fell to 0.23% (median 0.07%). This calculation rotates the held-out round, sums velocity and pressure replay time differences, and divides by each case's median warm-0.5 simulation time. It measures repeatability on the training matrices. The independent full simulations above measure generalization.

On 104×104 and 200×200 warped meshes, the frozen ANN picked that fixed pair on every combination of the two warps and two viscosities. The simple rule picked the same pair. The ANN beat warm 0.5 in 36 of 40 paired rounds and had a lower median on all eight cases. It split the direct comparison with the constant 21–19. All 200 measured simulations passed. The ANN's choices on these meshes were known before timing, so this follow-up measures the practical benefit of the settings and the cost of selecting them.

The median seconds saved across the four conditions grew from 0.158 s at 104×104 to 0.447 s at 200×200. The median percentage reductions were 2.83% and 3.04%, respectively.

During those 40 timed ANN simulations, constructing both input vectors and selecting both thresholds took a median **1.26 ms** on the L4 node. Full simulation times also included reading the weights. A separate microbenchmark on the Mac measured a **0.155 ms** median to load the warm-cached model, about **0.187 ms** to construct both inputs and about **0.006 ms** for both network predictions and choices. The small network takes little time to run. Its value depends on whether the resulting solver settings save work. [Timing details](results/threshold-inference-cost.json)

The only original warped case where the ANN differed from the learned constant was 52×52 at warp 0.28 and viscosity 0.035. Its apparent median advantage over the constant was large in the original allocation (6.335 s versus 7.146 s), although the ANN won only four of ten paired rounds. In a targeted independent allocation (38407), the medians were 0.772 s for the ANN, 0.773 s for the constant and 0.794 s for warm 0.5. The ANN won four of twelve pairs against the constant and split twelve pairs evenly against hard-coded thresholds of 0.3 for both operators. On both prespecified adjacent sizes, 46×46 and 58×58, the ANN again selected 0.3 for both operators. It split the paired comparison with that hard-coded setting three to three on each mesh. The original case was selected retrospectively and is excluded from the two fresh-case aggregate.

One 208×208 moderately graded case favored the broader hierarchy model in both allocations. In the separate repeat its median was 6.946 s, compared with 7.464 s for warm 0.5 and 7.273 s for the rule. Hard-coding the same hierarchy choices gave 7.004 s. That previously identified case is reported separately from the six fresh cases.

## Changing the pressure or velocity algorithm

The hybrid solver uses the tensor-product structure of a rectangle to solve the pinned pressure equation on the CPU. It checks the result against the assembled pressure matrix. Velocity continues to use PETSc, CUDA and BoomerAMG. Every arm assembles the finite-element problem on the CPU and includes host/device transfers in its wall time. Mesh sizes were 100×100 and 156×156, each with three wall gradings. Each allocation measured eight complete simulations per method per case. The figures below are reductions in the equal-case geometric mean runtime ratio.

| Method | First allocation (38403) | Independent repeat (38404) |
|---|---:|---:|
| Exact pressure with ordinary warm velocity | 51.08% | 51.29% |
| Exact pressure, sampled velocity correction, AMG 0.5 | 55.94% | 56.34% |
| Same correction with a fixed velocity hierarchy | 57.79% | 57.92% |
| Same correction with a one-split rule | 57.76% | 58.03% |
| Same correction with nearest-neighbor selection | 57.95% | 58.06% |
| Same correction with the hierarchy ANN | 57.52% | 57.93% |
| Exact pressure with the learned polynomial velocity correction | 54.17% | 54.97% |

All 768 timed simulations passed the field checks. The geometric runtime ratios put the hierarchy ANN 1.02% behind nearest neighbors in the first allocation and 0.30% behind in the repeat. The pressure algorithm accounts for most of the gain. The exact tensor pressure result applies to separable rectangular grids, including the wall gradings tested here.

![Mean full simulation times across six rectangular-grid cases in two independent allocations](results/rectangular-hybrid-times.png)

On all-GPU runs with ordinary pressure AMG, learning a velocity starting guess saved 6.87% on average over eight 92×92 and 148×148 cases (38365). A correction computed by sampled least squares was faster. On four 256×256 and 384×384 cases (38402), the ANN took 0.33% longer than warm 0.5 on average. A separate combination of sampled velocity correction and learned pressure/velocity hierarchies (38401) failed its prespecified pressure-field agreement check on one mesh in all six rounds. That suite has no aggregate ANN speedup.

The same four large physical cases were retimed in allocation 38406 with exact CPU pressure and GPU velocity corrections. Each case had four paired rounds. Using the prespecified geometric mean of case-level median **paired** runtime ratios, exact pressure alone saved **6.84%**, the velocity ANN saved **6.37%**, and full-residual GPU least squares saved **8.15%** against warm 0.5. Least squares beat the ANN in all 16 paired rounds. All 128 timed simulations passed the numerical checks. On the 384×384, viscosity-0.25 case, the original 14.41 s run spent 6.84 s in assembly and 1.15 s setting up and solving pressure. That time breakdown limits the total saving available from improving the pressure solve.

Across these four large cases, setting up and solving **both** linear systems consumed 18.8%–26.0% of the baseline simulation time. With the rest of the computation fixed, a 10% end-to-end saving would require cutting the combined linear-system time by about 39%–53%. Increasing mesh size helps only to the extent that the chosen algorithm accelerates the operations consuming that time. [Measured time breakdown](results/large-mesh-wall-times.json)

## Workstation training

The original warped threshold ANN can be fitted on a Mac using its 24 archived GPU timing cases. A local fit and export took 0.97 s and reproduced the original choices on all 48 training operators. I then rebuilt the velocity and pressure matrices for the eight original and eight larger held-out cases on the Mac. The locally fitted model reproduced **all 32 thresholds actually applied on the GPU**. The original GPU job spent about 101 minutes generating labels and fitting its policies. Once those timings exist, new fits can reuse them. [Held-out predictions](results/workstation-refit-predictions.json) · [Training commands](CLUSTER.md)

At the 0.232 s median saving observed on the eight original warped cases, recovering those 101 minutes would take roughly 26,000 similar simulations in serial wall time. This calculation assumes the same saving on future cases. It counts the entire initial timing campaign and uses warm 0.5 as the comparison.

Collecting timing labels locally answers a different question because PyAMG and GPU BoomerAMG have different costs. In CPU leave-one-mesh-size-out tests, the threshold ANN saved 6.81% on periodic channels, 8.02% across varied flow frequencies and 10.14% on a starting lid-driven cavity. The corresponding one-split rules saved 8.60%, 9.10% and 11.68%. These are measured full CPU runtimes. The reserved fresh meshes were left unused after the models missed the criterion for advancing.

Using the archived warped training records, we also compared pretraining on workstation timings with fitting only on GPU timings. With 18 GPU cases per fold, both models projected 1.65% lower full time than warm 0.5. With nine GPU cases per fold, pretraining raised that estimate from 2.42% to 2.88%. The uncertainty included zero incremental benefit, and a per-operator constant learned from those nine GPU cases projected 3.79%. These estimates come from replay timings on excluded GPU mesh sizes.

Training a separate velocity ANN on nine local trajectories at 208×208, 304×304 and 416×416 took about 95 s to collect 432 examples. On the three high-viscosity validation trajectories, ordinary warm starting used 270 velocity iterations, the retrained ANN used 266, a fitted table used 256 and full residual least squares used 208.

On the lid-driven cavity, a different ANN used the prescribed lid ramp and earlier computed velocities to predict the next velocity starting guess. With exact pressure shared by every method, it saved 13.0% against ordinary warm starting. A fitted linear predictor saved 12.6%, and least squares on 256 sampled residual entries saved 24.0%. The sampled numerical predictor beat the ANN on all 12 cross-validation cases. All 1,200 timed runs passed the field checks.
