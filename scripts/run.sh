#!/bin/bash

# This script forwards all command-line arguments to the Python script
# Usage: ./run.sh [--gpu GPU_ID] [other arguments...]

# Check if any arguments were provided
if [ $# -eq 0 ]; then
    echo "No arguments provided"
    exit 1
fi

# Parse arguments for GPU specification
gpu_id=""
args=()
i=1

while [ $i -le $# ]; do
    arg="${!i}"
    
    if [ "$arg" = "--gpu" ] || [ "$arg" = "-g" ]; then
        # Get the next argument as GPU ID
        if [ $i -lt $# ]; then
            i=$((i + 1))
            gpu_id="${!i}"
        else
            echo "Error: --gpu requires a GPU ID"
            exit 1
        fi
    else
        args+=("$arg")
    fi
    
    i=$((i + 1))
done

# Set CUDA_VISIBLE_DEVICES if GPU is specified
if [ -n "$gpu_id" ]; then
    export CUDA_VISIBLE_DEVICES="$gpu_id"
    echo "Using GPU: $gpu_id"
fi

# Execute the Python script with the passed arguments
PYTHONHASHSEED=0 nohup python -m pidsmaker.main "${args[@]}" --wandb &
