# Frozen Navier–Stokes checkpoints

These files reproduce the models and controls used in the GPU benchmarks. The study launchers validate the archived hashes before timing a run.

| Directory | Model output | Driver |
|---|---|---|
| `warped-threshold` | One scalar AMG strength threshold for each of velocity and pressure. Includes the 24 original GPU training cases so you can refit the ANN locally. | `cluster/benchmark_warped_gpu.py` and `cluster/warped.pbs` |
| `graded-hierarchy` | An AMG configuration for each operator, including strength threshold and hierarchy options. Includes the training labels needed to rebuild the nearest-neighbor control. | `cluster/hierarchy-followup.pbs` and `cluster/hybrid-tensor.pbs` |
| `velocity-polynomial` | Coefficients for a polynomial correction to the velocity starting guess. Includes the training metadata and matched interpolation table. | `cluster/large-device.pbs` and `cluster/large-hybrid.pbs` |

The original matrix-image CNN has its own export format and runs through `python -m ns_amg run --model`. See the [workstation and cluster commands](../CLUSTER.md) and [measured comparisons](../RESULTS.md).
