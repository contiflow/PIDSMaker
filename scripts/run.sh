#!/bin/bash

# This script forwards all command-line arguments to the Python script

# Check if any arguments were provided
if [ $# -eq 0 ]; then
    echo "No arguments provided"
    exit 1
fi

# Construct the argument string to pass to the Python script
args=""
logname=""
for arg in "$@"; do
    args+="$arg "
    logname+="$arg-"
done

# Execute the Python script with the passed arguments
PYTHONHASHSEED=0 cd .. && nohup python -m pidsmaker.main $args --wandb >& run_${logname}.log 2>&1 &
echo "Command is running in the background with nohup."
echo "To monitor progress, check the run_${logname}.log file."