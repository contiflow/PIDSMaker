#!/usr/bin/env python3
import sys
import subprocess
import time
from datetime import datetime
from pathlib import Path
import os
# methods, datasets, lrs, force_restart=gnn_trainin 
METHODS = ["veloxplug_both"]
DATASETS = ["THEIA_E3"]
LRS = [0.00001, 0.000005, 0.000001]
EPOCHS = [12, 15, 20]
LOG_DIR = "exps3"
TEST_MODE = 0

def build_command(method: str, dataset: str, lr: float, epochs: int, restart_from_scratch: bool = False):
    cmd = ["python", "pidsmaker/main.py"]
    cmd.extend([method, dataset])
    cmd.append(f"--detection.gnn_training.lr={lr}")
    cmd.append(f"--detection.gnn_training.num_epochs={epochs}")
    if restart_from_scratch:
        cmd.append("--restart_from_scratch")
    else:
        cmd.append("--force_restart=gnn_training")
    cmd.append("--wandb")
    return cmd

def run_experiments(log_dir: str = "logs", test_mode: int = 0):
    if os.makedirs(log_dir, exist_ok=True):
        print(f"# log directory: {log_dir}")
    # print(f"# running from scratch experiments for base methods: {BASE_METHODS}")
    # for dataset in DATASETS:
    #     for method in BASE_METHODS:
    #         lr = 0.0001
    #         exp_name = f'from_scratch_run_{method}_{dataset}_lr{lr}' 
    #         log_file = f'{log_dir}/{exp_name}.log'
    #         if os.path.exists(log_file):
    #             print(f"# log file: {log_file} already exists")
    #             continue
    #         print(f"# log file: {log_file}")
    #         cmd = build_command(method, dataset, lr, restart_from_scratch=True)
    #         print(f'# command: {" ".join(cmd)}')
    #         print(f'# exp name: {exp_name}')
    #         print(f'# log file: {log_file}')
    #         if test_mode == 1:
    #             print(f"# test mode: {test_mode}")
    #             continue
    #         sys.stdout.flush()
    #         start_time = time.time()
    #         try:
    #             with open(log_file, 'w', encoding='utf-8') as f:
    #                 # 写入命令信息
    #                 f.write(f"exp name: {exp_name}\n")
    #                 f.write(f"command: {' '.join(cmd)}\n")
    #                 f.write(f"start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
    #                 f.write("="*80 + "\n\n")
    #                 f.flush()
                        
    #                 result = subprocess.run(
    #                     cmd,
    #                     stdout=f,
    #                     stderr=subprocess.STDOUT,
    #                     text=True,
    #                     cwd=Path(__file__).parent.parent
    #                 )
    #             duration = time.time() - start_time
    #             if result.returncode == 0:
    #                 print(f"OK! (duration: {duration:.2f}s)")
    #             else:
    #                 print(f"NO! Failed! (exit code: {result.returncode}, duration: {duration:.2f}s)")
    #         except Exception as e:
    #             duration = time.time() - start_time
    #             print(f"NO! Error! (error: {e}, duration: {duration:.2f}s)")
    #         time.sleep(3) 

    # 使用固定的 method 和 dataset
    method = METHODS[0] if METHODS else "veloxplug_both"
    dataset = DATASETS[0] if DATASETS else "THEIA_E3"
    
    print(f"# running experiments for lr and epochs")
    print(f"# method: {method}, dataset: {dataset}")
    success_count = 0
    failed_count = 0
    error_count = 0
    total_count = 0
    for lr in LRS:
        for epochs in EPOCHS:
            total_count += 1
            cmd = build_command(method, dataset, lr, epochs)
            exp_name = f'{method}_{dataset}_lr{lr}_epochs{epochs}' 
            print(f'# exp name: {exp_name}')
            print(f'# command: {" ".join(cmd)}')
            log_file = f'{log_dir}/{exp_name}.log'
            print(f'# log file: {log_file}') 
            if test_mode == 1:
                print(f"# test mode: {test_mode}")
                continue
            sys.stdout.flush()

            start_time = time.time()
            try:
                with open(log_file, 'w', encoding='utf-8') as f:
                    # 写入命令信息
                    f.write(f"exp name: {exp_name}\n")
                    f.write(f"command: {' '.join(cmd)}\n")
                    f.write(f"start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                    f.write("="*80 + "\n\n")
                    f.flush()
                    
                    result = subprocess.run(
                        cmd,
                        stdout=f,
                        stderr=subprocess.STDOUT,
                        text=True,
                        cwd=Path(__file__).parent.parent
                    )
                
                duration = time.time() - start_time
                if result.returncode == 0:
                    print(f"OK! (duration: {duration:.2f}s)")
                    success_count += 1
                else:
                    print(f"NO! Failed! (exit code: {result.returncode}, duration: {duration:.2f}s)")
                    failed_count += 1
            except Exception as e:
                duration = time.time() - start_time
                print(f"NO! Error! (error: {e})")
                error_count += 1
            time.sleep(3)
    print(f"Total: {total_count}, Success: {success_count}, Failed: {failed_count}, Error: {error_count}")

if __name__ == "__main__":
    run_experiments(log_dir=LOG_DIR, test_mode=TEST_MODE)
