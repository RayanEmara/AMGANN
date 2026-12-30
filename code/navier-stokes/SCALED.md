# 50k warped-mesh selector

This branch uses **50,003 trainable parameters**. The ten graph and flow features feed 2,941 tanh units and six log-cost predictions. The count is `(10 + 1) × 2941 + (2941 + 1) × 6`. The 5k target follows the approximate size of the Caldana model. Both experiments retain the Navier–Stokes selector architecture.

The local [dataset and weights](checkpoints/warped-50k/) contain **5,000 training cases**, 10,000 operator examples and 60,000 median threshold costs. Each case contributes velocity and pressure, with one warm-up and three timed repeats per threshold. The 5k and 50k versions use the same first 500 training cases. The 50k version adds 4,500. Both reserve 100 cases on meshes 9 and 16 for validation and another 100 on meshes 12 and 19 for testing. All ten training mesh sizes are separate. Increasing the number of cases tenfold keeps the number of training examples per parameter roughly constant. This is an experimental budget, with generalization checked on unseen meshes.

Training uses train-only feature scaling, shuffled batches of 256, AdamW, smooth L1 loss and seed 7. We restore the lowest validation loss after 12 epochs without improvement or 100 epochs total. The selected epoch was 14. [Training history](checkpoints/warped-50k/training.json) includes a 142-parameter comparison trained on the same cases. The NumPy export is checked against PyTorch.

See the [142-parameter data study and full GPU timings up to 320×320](SMALL-SELECTOR.md) for the follow-up.

## Local PyAMG results

These are small, three-step warm-started simulations. Eight local processes collected replay labels concurrently. Fresh runs used a single process, one warm-up per method and three timed rounds rotating the order. The solver checked velocity and pressure field agreement against the fixed run. Gains are one minus the geometric mean of the per-case ratios to warm 0.5. Negative values indicate a slowdown.

| Selector | Projected gain from replays | Measured full simulation gain |
|---|---:|---:|
| Fitted constant per operator | 6.80% | 7.04% |
| 142 parameters | 7.30% | Unmeasured |
| 50,003 parameters | 7.04% | 2.80% |

[Full simulation timings](checkpoints/warped-50k/timing.json) include loading weights, extracting features and selecting thresholds. Replay estimates exclude those costs. Each branch was timed separately. Small differences can reflect workstation noise. These measurements do not establish CUDA performance.

## L4 timing study

Polimi job `41198.login01` completed on 30 December 2026 at 05:15 CET. Two NVIDIA L4s measured 24-step PETSc/BoomerAMG simulations. All six thresholds completed three timed repeats for both operators on all 5,200 cases. The [GPU dataset and weights](checkpoints/warped-50k-cuda/) cover 5,000 training cases, 100 validation cases and 100 test cases. Training ran on CPU. Validation selected epoch 3 for the 50,003-parameter selector and epoch 15 for the smaller network.

| Selector | Projected time saved vs warm 0.5 | Mean absolute log-cost error |
|---|---:|---:|
| Constant pair (0.1 velocity, 0.3 pressure) | 2.338% | — |
| 142 parameters | 2.381% | 0.08048 |
| 50,003 parameters | 2.239% | 0.09021 |

The 50k model beat the 142-parameter model on 38 test cases, tied on four and lost on 58. Both trained on the same 5,000 cases. The [5k experiment](https://github.com/RayanEmara/AMGANN/blob/f5311a52bc5b931cda92c02502f39f97722ae118/code/navier-stokes/SCALED.md) used the first 500 training cases and the same validation and test measurements. Increasing both model and dataset size raised projected savings from 2.137% to 2.239%. This comparison cannot isolate the effect of model size.

The [held-out estimates](checkpoints/warped-50k-cuda/training.json) use the geometric mean of 100 case ratios on meshes 46 and 84. Each ratio adds the change in median operator replay times to the measured warm 0.5 simulation time, then divides by that baseline. These figures exclude loading and inference. They come from one training seed and do not establish an end-to-end GPU speedup.

## Reproduce this branch

From the repository root with the dependencies in `code/navier-stokes/requirements.txt` installed, use a fresh destination for each fit. The packed dataset contains the case design, timing repeats, baseline times, features and software versions.

```bash
export PYTHONPATH=code/navier-stokes
src=$PYTHONPATH/cluster
run=data/navier-stokes/warped-50k
python "$src/fit_scaled_warped.py" "$PYTHONPATH/checkpoints/warped-50k/data.npz" "$run/refit"
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python "$src/time_scaled_warped.py" "$run/refit" "$run/timing.json"
```

To collect new local data, run these commands first and substitute `"$run/data.npz"` for the bundled input. Rerunning collection verifies completed cases before skipping them.

```bash
python "$src/scaled_warped.py" "$run/labels" --workers 8
python "$src/scaled_warped.py" "$run/labels" --pack "$run/data.npz"
```

For the separate 24-step PETSc/CUDA study, follow the [cluster setup](CLUSTER.md). Submit **once for both sizes** with `qsub code/navier-stokes/cluster/scaled-warped.pbs`. The two workers share a case directory. The job fits 5k first and reuses those measurements for 50k. Results go to `/work/$USER/amg-ann/runs/scaled-$PBS_JOBID`. After a walltime interruption, use `qsub -v NS_RUN=scaled-ORIGINAL_JOB_ID code/navier-stokes/cluster/scaled-warped.pbs` with the full original PBS ID including its server suffix. For a workstation refit of a downloaded CUDA dataset, pass `--backend petsc-cuda --size 50k` to the fit script. Keep the two backends separate.
