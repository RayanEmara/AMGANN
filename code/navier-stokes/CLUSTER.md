# Run Navier–Stokes on the Polimi students cluster

The commands assume your project is in `~/AMG-ANN` on the cluster. An NVIDIA L4 runs the double-precision CG and BoomerAMG solves for both velocity and pressure. The job uses one GPU with one solver process. Finite-element assembly, explicit convection, diagnostics, CNN training and the two threshold predictions run on CPU. Both baseline and ANN simulations use the same GPU backend and solver tolerance.

## From your workstation

Each colleague needs an active Polimi students-cluster account, DMAT VPN access and the SSH key registered for their own account. The cluster username is `u` followed by the eight-digit *codice persona*. Your workstation username can be different.

Choose an installed VPN client. Both use the department portal `gp-dmat-saml.vpn.polimi.it` and university browser sign-in. For first-time installation, see the [Polimi VPN instructions](https://www.ict.polimi.it/network/vpn/?lang=en) or the [gpclient installation guide](https://github.com/yuezk/GlobalProtect-openconnect#installation).

| Installed client | Connect from the local repository root | End the session |
|---|---|---|
| Terminal (`gpclient`, macOS/Linux) | `bash code/navier-stokes/cluster/vpn.sh cli connect` | In another terminal, `bash code/navier-stokes/cluster/vpn.sh cli disconnect` |
| Palo Alto GlobalProtect | Open the application, enter the portal and click **Connect**. On macOS, `bash code/navier-stokes/cluster/vpn.sh paloalto connect` opens it. | Click **Disconnect** in the application. |

From the **local repository root**, use a Bash or Zsh terminal with OpenSSH and rsync installed. On Windows, you can connect GlobalProtect in Windows and run the transfer commands in WSL if its network can reach the VPN. Enter your own cluster username at the prompt. This uses the login node directly and works with an empty SSH configuration. If you registered a key with a non-default filename, load it into your SSH agent first with `ssh-add /path/to/your/private-key`.

```bash
printf 'Polimi cluster username (u followed by your codice persona): '
IFS= read -r cluster_user
cluster_login="${cluster_user}@10.78.18.100"
ssh "$cluster_login" 'mkdir -p ~/AMG-ANN'
rsync -avR --exclude='__pycache__/' --exclude='.pytest_cache/' --exclude='.DS_Store' \
  code/navier-stokes/ environment/navier-stokes-gpu.def "$cluster_login:AMG-ANN/"
ssh "$cluster_login"
```

If you already use a working SSH alias for your cluster account, you can set `cluster_login` to that alias instead. On first login, verify the server fingerprint through the cluster administrator. A public-key rejection calls for checking your username and registered key. An account-expiration message calls for contacting the administrator.

## Once logged in

Start each new login shell with:

```bash
. /etc/profile.d/pbs.sh
cd ~/AMG-ANN
qstat -Qf gpu
```

Submit from this directory. The login node handles transfers and scheduling. PBS runs the build and simulations on compute nodes.

**First-time build.** This image pins CUDA 12.4.1, PETSc/petsc4py 3.22.5 and builds hypre with CUDA for the L4 (SM 89). It includes CPU PyTorch. Building needs outbound access to the package and source registries and cluster support for Apptainer fakeroot. Check the queue's walltime/resource limits before submitting. Build time depends on downloads and the cluster.

```bash
build_id=$(qsub code/navier-stokes/cluster/build.pbs)
echo "$build_id"
qstat -f "$build_id"
```

**Quick smoke test.** For a new image, submit with the dependency below. PBS will start it only after the build exits successfully. On subsequent visits with an existing image, use `smoke_id=$(qsub code/navier-stokes/cluster/smoke.pbs)` instead.

```bash
smoke_id=$(qsub -W "depend=afterok:$build_id" code/navier-stokes/cluster/smoke.pbs)
echo "$smoke_id"
```

The smoke job checks the numerical solver against direct and CPU references, exercises both GPU operators, collects small timing curves, trains a three-epoch CNN and executes a fixed-vs-ANN comparison on a held-out 12×12 mesh. Its purpose is to catch installation and correctness problems. The job requests ten minutes.

**Full run.** Queue this while the smoke job is pending or running:

```bash
full_id=$(qsub -W "depend=afterok:$smoke_id" code/navier-stokes/cluster/full.pbs)
echo "$full_id"
qstat -u "$(whoami)"
```

If the smoke job already finished and you verified its output, submit directly with `qsub code/navier-stokes/cluster/full.pbs`. The full preset benchmarks five thresholds with three repetitions per matrix, uses 24 time steps, and trains for 150 epochs with validation checkpoint selection. Training meshes have 24, 40 and 64 cells per side, validation uses 80, and five paired comparisons use a held-out 96×96 mesh. The final stage checks manufactured-solution convergence. The two-hour walltime is an initial request, not a measured runtime.

## Outputs and troubleshooting

PBS writes joined logs to the submission directory (for example `ns_smoke.o1234`). The first lines identify the compute node and absolute result directory. Each job derives the work path from the account running it and copies results from local scratch when it exits. A hard scheduler kill can prevent the copy. For a completed experiment, inspect `gpu.csv`, `dataset/metadata.json`, `model.training.json`, and `comparison/comparison.json`. The report records the actual GPU matrix/vector types, selected thresholds, solution differences, and median full simulation times. Full runs also produce `convergence/convergence.json`.

To download a run, return to your local terminal with `exit`. Use the same `cluster_login` as for the upload (set it again if you opened a new shell). Paste the full path printed after `outputs:` in your PBS log:

```bash
printf 'Absolute cluster result directory: '
IFS= read -r run_dir
scp -r "${cluster_login:?Set cluster_login to your cluster SSH destination}:${run_dir:?Enter the result directory}" .
```

Keep a copy of important data outside the cluster. Once PBS accepts a batch job it can continue after SSH and the VPN disconnect.

If the build queue rejects a request, inspect `qstat -Qf gpu` and adjust the PBS resource directive to an allowed value. If the site disallows fakeroot or outbound builds, build the same definition on an authorized x86-64 Linux Apptainer builder with NVIDIA support and copy the resulting SIF to `/work/$USER/amg-ann/ns-l4.sif`. If the site supplies an equivalent image, submit either job with `qsub -v NS_SIF=/absolute/path/image.sif ...`; the job expects Python at `/opt/ns/bin/python`. Check that the node driver supports the image's CUDA toolkit. CUDA jobs fail on missing GPU support. The threshold predictor checks which AMG backend produced its timing labels. You can fit the network on a CPU using GPU timing labels and then evaluate it on the GPU.

References: [PETSc BoomerAMG on GPUs](https://petsc.org/release/manualpages/PC/PCHYPRE/), [hypre GPU-supported options](https://hypre.readthedocs.io/en/latest/solvers-boomeramg.html), [Apptainer NVIDIA support](https://apptainer.org/docs/user/latest/gpu.html).

## Warm-started AMG experiments

For both experiments, submit from the repository root after sourcing the PBS environment. Both jobs use one GPU and write their timings under `/work/$USER/amg-ann/runs`. The ANN predicts solver settings separately for the velocity and pressure operators. All four comparison methods use the same batched finite-element quadrature, warm starts, solver tolerances and physical equations. The ANN timer includes loading its weights and making both predictions.

| Submit with | Training and evaluation |
|---|---|
| `qsub code/navier-stokes/cluster/graded.pbs` | Picks only the AMG strength threshold. Trains on 48, 96 and 192 cells per side, then tests 120, 176 and 240 on uniform and two wall-refined grids. |
| `qsub code/navier-stokes/cluster/hierarchy.pbs` | Also varies AMG interpolation and coarsening. Trains on 48, 88, 152 and 200 cells per side, then tests 132 and 208 on three grid geometries. |

Each study measures eight paired rounds per test case and checks agreement in both velocity components and pressure. Compare the ANN with warm-started 0.5, the best single training threshold or configuration for each operator, and a one-split rule fitted on the same training set. A speedup against 0.5 alone can also be available from a simpler setting.

To replicate a finished study in a fresh allocation, pass its **measurements** directory as `NS_CONFIRM_FROM` when submitting the same PBS script. For example, after setting `first_job` to the full ID of the original graded job:

```bash
qsub -v "NS_CONFIRM_FROM=/work/$USER/amg-ann/runs/graded-$first_job/measurements" code/navier-stokes/cluster/graded.pbs
```

The confirmation reuses the frozen weights and rule, runs every original test case, and changes the measurement order. Inspect the new allocation's `progress.log`, `gpu.csv`, `node.txt` and `measurements/case-*.json`.

The hierarchy job requests eight hours. One L4 allocation reached four hours with 47 of 48 training measurements saved. To resume an interrupted hierarchy study, run `qsub -v "NS_RESUME_FROM=$measurements" code/navier-stokes/cluster/hierarchy.pbs` with `measurements` set to its archived measurements directory. Recovery reuses the completed training measurements and runs every held-out comparison in the new allocation.

Run `python3 code/navier-stokes/cluster/summarize_amg_study.py "$measurements"` to see each method’s median full runtime, paired wins, and median percentage saved within paired rounds. Once all cases finish, `ann_case_savings` gives the arithmetic mean and median of case-level savings against each control, weighting each case equally. The confirmation criterion uses the geometric mean of the case-level runtime ratios.

## GPU velocity correction experiment

Submit `qsub code/navier-stokes/cluster/device-polynomial.pbs` from the repository root. This experiment keeps AMG at 0.5 for velocity and pressure. At the start of each simulation, a small ANN predicts three polynomial coefficients for each of three stages of velocity history. Each velocity solve reuses the coefficients for its stage. PETSc applies the correction on the GPU and checks convergence on the original system. The six arms include the ordinary warm start, a CPU fit on sampled residual rows, and GPU corrections with interpolated, analytic, least-squares, or neural coefficients.

The job trains on 32, 72, 112 and 160 cells per side. It then times six paired rounds on 92 and 148 cells per side, across two viscosities and two flow patterns. The directory `/work/$USER/amg-ann/runs/poly-native-$PBS_JOBID/measurements` contains the test design, frozen weights, training time and per-case wall times. To repeat on a fresh allocation, submit the same PBS script with `-v "NS_CONFIRM_FROM=$measurements"`, using the first job's measurements directory.

## Warped-mesh GPU threshold study

From the repository root, submit `qsub code/navier-stokes/cluster/warped.pbs`. This job trains on GPU timings for 24 warped-mesh cases. It times five methods on eight unseen cases over ten paired rounds, including model loading and feature extraction. Both velocity and pressure use warm-started CG with BoomerAMG. The comparison includes fixed 0.5, train-only per-operator constants, a one-split rule, nearest neighbors and the ANN.

Results go directly to `/work/$USER/amg-ann/runs/warped-$PBS_JOBID/measurements`. The job checkpoints each finished training case and each complete paired round. A resumed job keeps only complete test cases measured on a matching GPU model, driver, software stack and container image. It restarts an interrupted case so every paired round for that mesh and viscosity comes from one allocation. To continue after a walltime cut, submit `qsub -v NS_RESUME_FROM="$measurements" code/navier-stokes/cluster/warped.pbs` with `measurements` set to that directory. Use `NS_CONFIRM_FROM` instead to repeat the entire held-out study in a new allocation with the frozen selectors. A resumed confirmation also repeats all tests in its new allocation. Each submission writes its own result directory. An optional `NS_STOP_EPOCH` sets an absolute UTC Unix timestamp in seconds. The launcher reserves 20 seconds for shutdown and checks the actual time when PBS grants the allocation.

Read `held-out-summary.json` for per-case medians, failed runs, paired wins and equal-case reductions in full-simulation time. A method with a failed convergence or field check has no aggregate speedup. Each `test-*.json` preserves the successful timings, field agreement and PETSc matrix/vector types for its paired rounds.

To fit the **threshold-only ANN on your workstation**, use the archived GPU training measurements bundled with the checkout. The fitting command reads `design.json` and 24 files named `label-*.json`. It needs the project's Python environment with CPU PyTorch. You can also point it to the measurements directory downloaded from your own warped GPU training job.

```bash
export PYTHONPATH=code/navier-stokes
.venv/bin/python code/navier-stokes/cluster/benchmark_warped_gpu.py \
  data/navier-stokes/my-local-threshold-model \
  --fit-from code/navier-stokes/checkpoints/warped-threshold
```

The output includes the model, train-only controls and verified training records. Transfer that directory to the cluster under your own account and pass its absolute path as `NS_CONFIRM_FROM` to `warped.pbs` to time its frozen predictions on the GPU. For the original matrix-image CNN, use `python -m ns_amg train --dataset <downloaded-full-run>/dataset --output <new-model>.npz` with the same `PYTHONPATH`.

For the larger-mesh follow-up, use the frozen warped threshold model from study 38397 bundled in the checkout.

```bash
export NS_WARPED_SCALING_FROM="$PWD/code/navier-stokes/checkpoints/warped-threshold"
qsub -v NS_WARPED_SCALING_FROM code/navier-stokes/cluster/warped.pbs
```

The job times the ANN, constant, rule and nearest-neighbor models against warm 0.5 on all eight combinations of mesh size (104×104 or 200×200), warp and viscosity. The five timing rounds put every method in every position once. Results are under `/work/$USER/amg-ann/runs/warped-scaling-$PBS_JOBID/measurements`.

For the targeted threshold replication, submit `qsub code/navier-stokes/cluster/warped-anchor.pbs`. It uses the bundled 38397 checkpoint. The 52×52 case was chosen after reviewing the original results because its neural and constant settings differed. It runs first with twelve paired rounds. Two fresh neighboring mesh sizes, 46×46 and 58×58, get six rounds each. A sixth arm hard-codes 0.3 for both solves. The job checkpoints every round in `/work/$USER/amg-ann/runs/warped-anchor-$PBS_JOBID/measurements`.

## Reproduce the frozen hierarchy comparisons

From the repository root on the cluster, use the bundled model, training labels, controls and study design from hierarchy study 38392. Both launchers verify the four file hashes.

```bash
export NS_HIERARCHY_FROM="$PWD/code/navier-stokes/checkpoints/graded-hierarchy"
qsub -v NS_HIERARCHY_FROM code/navier-stokes/cluster/hierarchy-followup.pbs
qsub -v NS_HIERARCHY_FROM code/navier-stokes/cluster/sampled-hierarchy.pbs
```

The first job repeats the 208×208 moderately graded case, then evaluates six fresh cases on 184×184 and 232×232 meshes. It reports the repeated case separately. The second tests whether the ANN contributes additional savings when all five hierarchy selectors use a sampled least-squares velocity correction. A sixth arm uses the ordinary warm start and threshold 0.5. Both jobs accept an optional `NS_STOP_EPOCH` for a deadline. Export it and include it in the `qsub -v` variable list to set a cutoff for your submission.

## Larger velocity meshes and exact pressure on rectangles

The velocity weights, training metadata and design from study 38365 are bundled with the checkout. The launchers verify the original file hashes.

```bash
export NS_POLY_FROM="$PWD/code/navier-stokes/checkpoints/velocity-polynomial"
export NS_HIERARCHY_FROM="$PWD/code/navier-stokes/checkpoints/graded-hierarchy"
qsub -v NS_POLY_FROM code/navier-stokes/cluster/large-device.pbs
qsub -v NS_POLY_FROM,NS_HIERARCHY_FROM code/navier-stokes/cluster/hybrid-tensor.pbs
```

The first job times the frozen velocity model on 256×256 and 384×384 meshes, at two viscosities, with both linear solvers on the GPU. The second tests an exact pressure solve on rectangular grids with three levels of wall grading. It factors the pressure operator using its tensor structure on the CPU, checks the residual against the assembled system and solves velocity on the GPU. Its eight arms include the original AMG solver, exact pressure alone, a sampled least-squares velocity correction and two uses of an ANN. Use the comparisons with the same pressure solver to measure the ANN's contribution.

Look for `measurements/summary.json` under `/work/$USER/amg-ann/runs/large-device-$PBS_JOBID` or `/work/$USER/amg-ann/runs/hybrid-tensor-$PBS_JOBID`. Each script accepts an optional `NS_STOP_EPOCH`. To repeat all cases in another allocation, also pass `NS_CONFIRM_FROM` pointing to the first completed job's measurements.

To repeat the 256×256 and 384×384 cases with exact CPU pressure and native GPU velocity corrections, submit `qsub code/navier-stokes/cluster/large-hybrid.pbs`. This job uses the bundled checkpoints and times eight methods in four rounds per case. They include ordinary warm 0.5, the exact pressure solver alone, and matched corrections with neural, tabulated, Chebyshev or least-squares coefficients. It writes to `/work/$USER/amg-ann/runs/large-hybrid-$PBS_JOBID/measurements` and supports the same optional stop time and confirmation directory.

### Train the velocity model on a workstation

From the repository root, use the project's Python environment with NumPy, SciPy, scikit-fem and PyAMG installed. Choose a fresh output directory and run both stages.

```bash
export PYTHONPATH=code/navier-stokes
export NS_POLY_FROM="$PWD/code/navier-stokes/checkpoints/velocity-polynomial"
out=data/navier-stokes/my-large-velocity-training
python code/navier-stokes/cluster/train_large_velocity.py "$NS_POLY_FROM" "$out" --stage collect
python code/navier-stokes/cluster/train_large_velocity.py "$NS_POLY_FROM" "$out" --stage fit
```

Collection runs nine numerical trajectories on 208×208, 304×304 and 416×416 meshes and saves the residual data used for training. Fitting leaves each entire mesh size out in turn and writes `validation.json`. Smaller residuals describe a better starting guess for the next velocity solve. End-to-end GPU speedups require separately timed simulations.
