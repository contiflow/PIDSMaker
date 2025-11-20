#!/bin/bash
# Script to run plugin.py for multiple datasets and tasks
# All tasks run in background with proper logging

# Change to script directory to ensure relative paths work
cd "$(dirname "$0")/.." || exit 1

# Reduce concurrent LLM workers per task to avoid overwhelming the API
# 6 tasks × 4 workers = 24 concurrent requests (more manageable)
LLM_WORKERS=4

# Run all tasks in background
echo "Starting all tasks..."
echo "PID log: > plugin/runplugin.pids"

nohup python plugin/plugin.py --dataset CADETS_E3 --max-samples 20 --llm-workers "$LLM_WORKERS" --immediate-aggregate > plugin/plugin-edge-cadets-20.logs 2>&1 &
echo "$!" >> plugin/runplugin.pids
echo "Started CADETS_E3 edge task (PID: $!)"

nohup python plugin/plugin.py --task scores --dataset CADETS_E3 --max-samples 20 --llm-workers "$LLM_WORKERS" --immediate-aggregate > plugin/plugin-scores-cadets-20.logs 2>&1 &
echo "$!" >> plugin/runplugin.pids
echo "Started CADETS_E3 scores task (PID: $!)"

nohup python plugin/plugin.py --dataset THEIA_E3 --max-samples 20 --llm-workers "$LLM_WORKERS" --immediate-aggregate > plugin/plugin-edge-theia-20.logs 2>&1 &
echo "$!" >> plugin/runplugin.pids
echo "Started THEIA_E3 edge task (PID: $!)"

nohup python plugin/plugin.py --task scores --dataset THEIA_E3 --max-samples 20 --llm-workers "$LLM_WORKERS" --immediate-aggregate > plugin/plugin-scores-theia-20.logs 2>&1 &
echo "$!" >> plugin/runplugin.pids
echo "Started THEIA_E3 scores task (PID: $!)"

nohup python plugin/plugin.py --dataset CLEARSCOPE_E3 --max-samples 20 --llm-workers "$LLM_WORKERS" --immediate-aggregate > plugin/plugin-edge-clearscope-20.logs 2>&1 &
echo "$!" >> plugin/runplugin.pids
echo "Started CLEARSCOPE_E3 edge task (PID: $!)"

nohup python plugin/plugin.py --task scores --dataset CLEARSCOPE_E3 --max-samples 20 --llm-workers "$LLM_WORKERS" --immediate-aggregate > plugin/plugin-scores-clearscope-20.logs 2>&1 &
echo "$!" >> plugin/runplugin.pids
echo "Started CLEARSCOPE_E3 scores task (PID: $!)"

echo ""
echo "All 6 tasks started in background."
echo "Check status: ps -p \$(cat plugin/runplugin.pids)"
echo "Kill all: kill \$(cat plugin/runplugin.pids)"
echo "Monitor logs: tail -f plugin/plugin-*.logs" 