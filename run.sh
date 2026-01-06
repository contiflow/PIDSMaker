#!/bin/bash

# Script to run multiple methods on a dataset in parallel
# Usage:
#   ./run.sh --dataset CADETS_E3 --methods veloxplug1,veloxplug2,velox,veloxplug_both, velox_balanced
#   ./run.sh --dataset THEIA_E3 --methods veloxplug1,veloxplug2
#   ./run.sh --dataset CADETS_E3  # Uses default methods: veloxplug1,veloxplug2,velox,veloxplug_both
#   ./run.sh  # Uses default dataset: CADETS_E3 and default methods

# Default values
DEFAULT_DATASET="CADETS_E3"
DEFAULT_METHODS="veloxplug1,veloxplug2,velox,veloxplug_both, velox_balanced"
RESTART_FROM_SCRATCH="--restart_from_scratch"
USE_TUNED=false
FORCE_RESTART=""

# Parse command line arguments
DATASET=""
METHODS=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --dataset|-d)
            DATASET="$2"
            shift 2
            ;;
        --methods|-m)
            METHODS="$2"
            shift 2
            ;;
        --no-restart)
            RESTART_FROM_SCRATCH=""
            shift
            ;;
        --tuned|-t)
            USE_TUNED=true
            shift
            ;;
        --force_restart=*)
            # Handle --force_restart=value format
            FORCE_RESTART="${1#*=}"
            shift
            ;;
        --force_restart)
            # Handle --force_restart value format
            if [[ $# -lt 2 ]] || [[ "$2" == -* ]]; then
                echo "Error: --force_restart requires a value (e.g., --force_restart=gnn_training)"
                exit 1
            fi
            FORCE_RESTART="$2"
            shift 2
            ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  -d, --dataset DATASET    Dataset name (e.g., CADETS_E3, THEIA_E3, CLEARSCOPE_E3)"
            echo "                           Default: $DEFAULT_DATASET"
            echo "  -m, --methods METHODS     Comma-separated list of methods to run"
            echo "                           Default: $DEFAULT_METHODS"
            echo "  -t, --tuned              Use tuned hyperparameters from config/tuned_baselines/"
            echo "  --force_restart=TASK     Force restart specific subtask(s) (comma-separated)"
            echo "                           Available: gnn_training, evaluation, feat_training, etc."
            echo "  --no-restart             Don't use --restart_from_scratch flag"
            echo "  -h, --help               Show this help message"
            echo ""
            echo "Examples:"
            echo "  $0 --dataset CADETS_E3 --methods veloxplug1,veloxplug2"
            echo "  $0 --dataset THEIA_E3 --tuned"
            echo "  $0 --dataset CLEARSCOPE_E3 --methods velox --tuned --no-restart"
            echo "  $0 --dataset CADETS_E3 --force_restart=gnn_training"
            echo "  $0 --dataset CADETS_E3 --force_restart=gnn_training,evaluation"
            exit 0
            ;;
        *)
            # Treat unknown arguments as extra args to pass to main.py
            EXTRA_ARGS="$EXTRA_ARGS $1"
            shift
            ;;
    esac
done

# Use defaults if not specified
DATASET=${DATASET:-$DEFAULT_DATASET}
METHODS=${METHODS:-$DEFAULT_METHODS}

# Convert comma-separated methods to array
IFS=',' read -ra METHOD_ARRAY <<< "$METHODS"

# Convert dataset to lowercase for log file names
DATASET_LOWER=$(echo "$DATASET" | tr '[:upper:]' '[:lower:]')

echo "=========================================="
echo "Running experiments:"
echo "  Dataset: $DATASET"
echo "  Methods: ${METHOD_ARRAY[*]}"
echo "  Restart from scratch: $([ -n "$RESTART_FROM_SCRATCH" ] && echo "Yes" || echo "No")"
echo "  Use tuned hyperparameters: $([ "$USE_TUNED" = true ] && echo "Yes" || echo "No")"
[ -n "$FORCE_RESTART" ] && echo "  Force restart: $FORCE_RESTART"
[ -n "$EXTRA_ARGS" ] && echo "  Extra args: $EXTRA_ARGS"
echo "=========================================="
echo ""

# Run each method in parallel
for method in "${METHOD_ARRAY[@]}"; do
    method=$(echo "$method" | xargs)  # Trim whitespace
    log_file="${method}-${DATASET_LOWER}-scratch.logs"
    
    echo "Starting: $method on $DATASET (log: $log_file)"
    
    # Build command
    cmd="nohup python pidsmaker/main.py $method $DATASET"
    [ -n "$RESTART_FROM_SCRATCH" ] && cmd="$cmd $RESTART_FROM_SCRATCH"
    [ "$USE_TUNED" = true ] && cmd="$cmd --tuned"
    [ -n "$FORCE_RESTART" ] && cmd="$cmd --force_restart=$FORCE_RESTART"
    [ -n "$EXTRA_ARGS" ] && cmd="$cmd $EXTRA_ARGS"
    cmd="$cmd >> $log_file 2>&1 &"
    
    # Execute command
    eval $cmd
    
    # Store PID
    PID=$!
    echo "  PID: $PID"
    echo ""
done

echo "=========================================="
echo "All jobs started in background."
echo "Monitor logs with: tail -f <log_file>"
echo "Check running jobs with: ps aux | grep 'pidsmaker/main.py'"
echo "=========================================="