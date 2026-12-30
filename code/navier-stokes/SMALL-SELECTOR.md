# Training the 142-parameter selector on more cases

On meshes up to 320×320, the model trained on 5,000 cases saved 0.876% of measured simulation time versus warm 0.5. The 500-case model saved 0.770%. Each was faster than the other in six of 12 cases.

In the replay study, the small model improved most between 100 and 500 training cases. Expanding the first 500 to 5,000 raised projected GPU savings by just 0.041 percentage points across 20 seeds. With a different balanced subset of 500 cases for each seed, the change was −0.012 points. These results give little evidence that collecting more cases in the same range will improve the solver.

## Full simulations on larger meshes

Polimi job 41242 measured the complete 24-step PETSc/BoomerAMG solve on an NVIDIA L4. Both models used 142 parameters and seed 7. We froze the weights from job 41198 before the test. The largest training mesh had 88 cells per side. The three larger sizes were used only for evaluation.

| Mesh | Fitted constants | Trained on 500 | Trained on 5,000 | Median seconds saved by the 5,000-case model |
|---|---:|---:|---:|---:|
| 104×104 | 1.271% | 1.143% | 1.269% | 0.038 |
| 200×200 | 0.510% | 0.695% | 0.723% | 0.086 |
| 320×320 | 0.097% | 0.469% | 0.634% | 0.159 |
| All 12 cases | 0.627% | 0.770% | 0.876% | — |

Each percentage measures time saved against warm-started AMG with threshold 0.5 for both operators. The constant control uses 0.1 for velocity and 0.3 for pressure. Each mesh had four combinations of warp (0.28 or 0.66) and viscosity (0.035 or 0.23). We ran each method once to warm up, then timed four rounds with balanced ordering. Timings include assembly, model loading, selection, setup, solves and diagnostics. We took the median per case and method, then the geometric mean of the case ratios. Seconds saved are the median of the four case differences per size.

The 5,000-case model beat warm 0.5 in 12 of 12 case medians and 40 of 48 paired rounds. It beat the fitted constants in 8 of 12 cases and the 500-case model in 6 of 12. The two networks selected identical thresholds on five cases. The 500-case network always chose 0.025 for velocity and 0.3 for pressure. The 5,000-case network chose five distinct pairs. Its overall advantage over the smaller dataset was 0.107% in a direct comparison. One seed, one allocation and four rounds per case leave that small difference uncertain.

Absolute savings grew with mesh size even as relative savings fell. The reported setup and solve times for the two operators accounted for a median 13.8%, 7.1% and 4.4% of the fixed run time at 104, 200 and 320 cells per side, respectively. That leaves less of the full simulation time for threshold selection to influence at larger sizes.

All 192 timed runs and 48 warm-ups passed the CUDA, convergence and physical field checks. Maximum absolute differences from the fixed solution were below 3.75 × 10⁻⁸ for velocity and 2.59 × 10⁻⁶ for pressure. The [case medians and comparisons](results/small-selector/large-mesh/summary.json) and [design with frozen weight checksums](results/small-selector/large-mesh/design.json) accompany the per-round records.

## Training data and GPU replays

We reused the L4 measurements from job 41198. The 10 inputs, 8 tanh units and 6 outputs stayed fixed. The same 100 validation cases determined early stopping. The same 100 test cases at 46 and 84 cells per side supplied the replay estimates. Training used ten other mesh sizes from 24 to 88. Each training case supplied two operator examples. The largest fit therefore saw 10,000 examples and 60,000 median threshold costs.

The first comparison uses the first N training cases in collection design order. The second draws a nested random subset without replacement within each mesh size for each seed. Both designs have equal numbers per training mesh and use seeds 7 through 26. The full set uses identical order in both comparisons. This gives 180 distinct fits. The scaled training procedure uses AdamW with validation stopping, so the number of optimizer updates can vary.

| Training cases | First N, mean gain | Across-seed SD, percentage points | Random subsets, mean gain | First N, mean absolute log-cost error |
|---:|---:|---:|---:|---:|
| 100 | 1.951% | 0.330 | 2.045% | 0.10088 |
| 500 | 2.209% | 0.114 | 2.262% | 0.08210 |
| 1,000 | 2.197% | 0.143 | 2.280% | 0.08091 |
| 2,500 | 2.233% | 0.087 | 2.221% | 0.08071 |
| 5,000 | 2.250% | 0.099 | 2.250% | 0.07619 |

For each seed we estimated the geometric mean reduction in wall time versus warm 0.5 from the saved replays, excluding inference. The table averages those 20 estimates. The full model beat the first 500 cases in 15 of 20 paired seeds and the random 500-case fits in 11 of 20. It beat the fitted constant pair (0.1 velocity, 0.3 pressure, 2.338% projected savings) in only 4 of 20. The previous seed-7 result of 2.381% was one of those four. The same cases are reused across seeds, so the spread measures training variability on this test set.

[Seed and mesh breakdown](results/small-selector/curve.json) and [original frozen GPU weights](checkpoints/warped-50k-cuda/baseline.npz).

## Workstation check

A separate PyAMG model trained on 5,000 small CPU cases saved 4.38% against warm 0.5. The constant pair saved 7.89%. These [100 fresh three-step cases](results/small-selector/cpu-timing.json) use a warm-up followed by three timed rounds and include model loading and selection. The two backends use different timing data, mesh sizes and models.

## Reproduction

From the repository root in an environment with the Navier–Stokes requirements installed, choose a fresh output directory.

```bash
export PYTHONPATH=code/navier-stokes
src=$PYTHONPATH/cluster
run=data/navier-stokes/small-curve
python "$src/small_data_curve.py" "$PYTHONPATH/checkpoints/warped-50k-cuda/data.npz" "$run"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$src/time_scaled_warped.py" "$PYTHONPATH/checkpoints/warped-50k" "$run/cpu-timing.json" --baseline
```

The large-mesh job uses the original seed-7 models from job 41198. Submit `qsub code/navier-stokes/cluster/small-large-mesh.pbs` from the cluster checkout with the original 5k and 50k fit folders available under `/work/$USER/amg-ann/runs/scaled-41198.login01`. The benchmark reads `baseline.npz` from each folder and verifies the weights against the original checksums.
