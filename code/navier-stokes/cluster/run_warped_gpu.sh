#!/bin/bash
set -euo pipefail
umask 077
src="$PBS_O_WORKDIR/code/navier-stokes"
project="/work/$(id -un)/amg-ann"
dest="$project/runs/warped-$PBS_JOBID"
if [[ -n "${NS_WARPED_SCALING_FROM:-}" ]]; then
    if [[ -n "${NS_RESUME_FROM:-}${NS_CONFIRM_FROM:-}" ]]; then
        echo "Select one archived study for scaling, resumption or confirmation." >&2
        exit 2
    fi
    dest="$project/runs/warped-scaling-$PBS_JOBID"
fi
mkdir -p "$project/runs"
mkdir "$dest"
bind="$src:/ns:ro,$dest:/results"
source_args=()
if [[ -n "${NS_RESUME_FROM:-}" && -n "${NS_CONFIRM_FROM:-}" ]]; then
    echo "Set either NS_RESUME_FROM or NS_CONFIRM_FROM." >&2
    exit 2
fi
source_dir="${NS_RESUME_FROM:-${NS_CONFIRM_FROM:-}}"
if [[ -n "$source_dir" ]]; then
    bind+=",$source_dir:/original:ro"
    mode=--resume
    if [[ -n "${NS_CONFIRM_FROM:-}" ]]; then mode=--confirm; fi
    source_args=("$mode" /original --source-name "$source_dir")
fi
if [[ -n "${NS_WARPED_SCALING_FROM:-}" ]]; then
    bind+=",$NS_WARPED_SCALING_FROM:/original:ro"
    source_args=(--larger-from /original)
fi
hostname > "$dest/node.txt"
nvidia-smi --query-gpu=name,driver_version,uuid --format=csv > "$dest/gpu.csv"
image="$project/ns-l4.sif"
image_hash=$(sha256sum "$image")
gpu_profile=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | sed 's/, */|/g' | sort -u | paste -sd ';' -)
exec apptainer exec --nv --bind "$bind" --env PYTHONPATH=/ns \
    --env "PETSC_OPTIONS=-use_gpu_aware_mpi 0" --env "NS_ALLOCATION=$PBS_JOBID" \
    --env "NS_GPU_PROFILE=$gpu_profile" --env "NS_IMAGE_SHA256=${image_hash%% *}" \
    "$image" /opt/ns/bin/python -u /ns/cluster/benchmark_warped_gpu.py \
    /results/measurements "${source_args[@]}" > "$dest/progress.log" 2>&1
