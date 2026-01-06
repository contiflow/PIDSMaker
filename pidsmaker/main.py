import argparse
import copy
import os
import shutil
import time
from collections import defaultdict

import torch
import wandb

from pidsmaker.config import (
    get_runtime_required_args,
    get_uncertainty_methods_to_run,
    get_yml_cfg,
    set_task_to_done,
    update_task_paths_to_restart,
)
from pidsmaker.detection import (
    evaluation,
    gnn_training,
    graph_preprocessing,
)
from pidsmaker.experiments.tuning import (
    fuse_cfg_with_sweep_cfg,
    get_tuning_sweep_cfg,
)
from pidsmaker.experiments.uncertainty import (
    avg_std_metrics,
    fuse_hyperparameter_metrics,
    max_metrics,
    min_metrics,
    push_best_files_to_wandb,
    update_cfg_for_uncertainty_exp,
)
from pidsmaker.featurization import (
    feat_inference,
    feat_training,
)
from pidsmaker.preprocessing import (
    build_graphs,
    transformation,
)
from pidsmaker.triage import (
    tracing,
)
from pidsmaker.utils.utils import remove_underscore_keys, set_seed, listdir_sorted

import logging


class ShortNameFormatter(logging.Formatter):
    """Formatter that only shows the last part of the module name."""
    def format(self, record):
        # Temporarily store original name
        original_name = record.name
        # Extract only the last part of the module name (after the last dot)
        if record.name:
            record.name = record.name.split('.')[-1]
        # Format the message
        result = super().format(record)
        # Restore original name to avoid side effects
        record.name = original_name
        return result


logging.basicConfig(
    level=logging.INFO,
    format='[%(levelname)s]%(asctime)s:  %(message)s (%(name)s):%(lineno)d',
    handlers=[logging.StreamHandler()]
)
# Apply the custom formatter to the root logger
for handler in logging.root.handlers:
    handler.setFormatter(ShortNameFormatter('[%(levelname)s]%(asctime)s:  %(message)s (%(name)s):%(lineno)d'))
logger = logging.getLogger(__name__)

# Optional experiment manager import
try:
    from pidsmaker.experiments.experiment_manager import (
        ExperimentManager,
        clean_config_for_storage,
    )
    EXPERIMENT_MANAGER_AVAILABLE = True
except ImportError:
    EXPERIMENT_MANAGER_AVAILABLE = False
    logger.debug("Experiment manager not available")


def load_previous_evaluation_results(cfg):
    """
    Load previous evaluation results when evaluation task is not restarted.
    Returns the best stats based on best_model_selection configuration.
    """
    try:
        in_dir = cfg.detection.evaluation._precision_recall_dir
        test_losses_dir = os.path.join(cfg.detection.gnn_training._edge_losses_dir, "test")
        
        if not os.path.exists(in_dir) or not os.path.exists(test_losses_dir):
            return None
        
        # Get all model epoch directories
        sorted_files = listdir_sorted(test_losses_dir) if os.path.exists(test_losses_dir) else []
        if not sorted_files:
            return None
        
        # Initialize best metrics based on best_model_selection
        best_model_selection = cfg.detection.evaluation.best_model_selection
        best_metrics = {
            "adp_score": float("-inf"),
            "discrimination": float("-inf"),
            "best_stats": None,
        }
        
        # Iterate through all stats files to find the best one
        for model_epoch_dir in sorted_files:
            stats_file = os.path.join(in_dir, f"stats_{model_epoch_dir}.pth")
            if not os.path.exists(stats_file):
                continue
            
            try:
                stats = torch.load(stats_file)
                
                # Use the same logic as evaluation.py to pick best epoch
                if best_model_selection == "best_adp":
                    condition = (stats.get("adp_score", float("-inf")) > best_metrics["adp_score"]) or (
                        stats.get("adp_score", float("-inf")) == best_metrics["adp_score"]
                        and stats.get("discrimination", float("-inf")) > best_metrics["discrimination"]
                    )
                elif best_model_selection == "best_discrimination":
                    condition = stats.get("discrimination", float("-inf")) > best_metrics["discrimination"]
                else:
                    # Default to best_adp if unknown
                    condition = (stats.get("adp_score", float("-inf")) > best_metrics["adp_score"]) or (
                        stats.get("adp_score", float("-inf")) == best_metrics["adp_score"]
                        and stats.get("discrimination", float("-inf")) > best_metrics["discrimination"]
                    )
                
                if condition:
                    best_metrics["adp_score"] = stats.get("adp_score", float("-inf"))
                    best_metrics["discrimination"] = stats.get("discrimination", float("-inf"))
                    best_metrics["best_stats"] = stats
                    best_metrics["best_epoch"] = model_epoch_dir
            except Exception as e:
                logger.warning(f"Failed to load stats from {stats_file}: {e}")
                continue
        
        return best_metrics["best_stats"] if best_metrics["best_stats"] else None
    except Exception as e:
        logger.warning(f"Failed to load previous evaluation results: {e}")
        return None


def get_task_to_module(cfg):
    return {
        "build_graphs": {
            "module": build_graphs,
            "task_path": cfg.preprocessing.build_graphs._task_path,
        },
        "transformation": {
            "module": transformation,
            "task_path": cfg.preprocessing.transformation._task_path,
        },
        "feat_training": {
            "module": feat_training,
            "task_path": cfg.featurization.feat_training._task_path,
        },
        "feat_inference": {
            "module": feat_inference,
            "task_path": cfg.featurization.feat_inference._task_path,
        },
        "graph_preprocessing": {
            "module": graph_preprocessing,
            "task_path": cfg.detection.graph_preprocessing._task_path,
        },
        "gnn_training": {
            "module": gnn_training,
            "task_path": cfg.detection.gnn_training._task_path,
        },
        "evaluation": {
            "module": evaluation,
            "task_path": cfg.detection.evaluation._task_path,
        },
        "tracing": {
            "module": tracing,
            "task_path": cfg.triage.tracing._task_path,
        },
    }


def clean_cfg_for_log(cfg):
    return remove_underscore_keys(
        dict(cfg), keys_to_keep=["_task_path", "_exp", "_tuning_file_path"]
    )


def main(cfg, project=None, exp=None, sweep_id=None, **kwargs):
    set_seed(cfg)
    
    # Initialize experiment manager if available
    experiment_manager = None
    experiment_id = None
    if EXPERIMENT_MANAGER_AVAILABLE:
        try:
            # Get results directory from config or use default
            results_dir = getattr(cfg, "_experiment_results_dir", "experiment_results")
            experiment_manager = ExperimentManager(results_dir=results_dir)
            
            # Clean config for storage
            clean_cfg = clean_config_for_storage(cfg)
            
            # Start experiment
            exp_name = exp or f"{cfg.dataset.name}_{cfg._model}"
            experiment_id = experiment_manager.start_experiment(
                config=clean_cfg,
                description=f"Experiment: {exp_name} | Project: {project}",
            )
            logger.info(f"===MAIN===> Started experiment tracking: {experiment_id}")
        except Exception as e:
            logger.warning(f"===MAIN===> Fail: initialize experiment manager: {e}")
            experiment_manager = None

    def run_task(task: str, cfg, method=None, iteration=None):
        start = time.time()
        return_value = None

        # We add the iteration index to subtask to have a unique folder per iteration
        if method == "deep_ensemble":
            subtask_concat_value = {
                "subtask": cfg.experiment.uncertainty.deep_ensemble.restart_from,
                "concat_value": str(iteration),
            }
            logger.info(f"Subtask concat value: {subtask_concat_value}")
        else:
            subtask_concat_value = None
        # This updates all task paths
        should_restart = update_task_paths_to_restart(
            cfg, subtask_concat_value=subtask_concat_value
        )
        task_to_module = get_task_to_module(cfg)
        module = task_to_module[task]["module"]
        task_path = task_to_module[task]["task_path"]
        logger.info(f"######## Task {task}")
        logger.info(f"######## Task path: {task_path}")
        logger.info(f"######## Should restart: {should_restart[task]}")
        if should_restart[task]:
            # Pass experiment_manager to evaluation task
            if task == "evaluation" and experiment_manager:
                return_value = module.main(cfg, experiment_manager=experiment_manager)
            else:
                return_value = module.main(cfg)
            logger.info(f"######## Return value: {return_value}")
            set_task_to_done(task_path)
            logger.info(f"######## Set task to done")
        elif task == "evaluation":
            # Load previous evaluation results if task is not restarted
            return_value = load_previous_evaluation_results(cfg)
            if return_value:
                logger.info(f"######## Loaded previous evaluation results")
                logger.info(f"######## Best evaluation stats:")
                for k, v in return_value.items():
                    if not isinstance(v, (wandb.Image, str)) and not k.endswith("_img") and not k.endswith("_file"):
                        logger.info(f"  {k}: {v}")
            else:
                logger.info(f"######## No previous evaluation results found")

        return {"time": time.time() - start, "return": return_value}

    def run_pipeline(cfg, method=None, iteration=None):
        all_tasks = get_task_to_module(cfg).keys()
        logger.info("===MAIN===> run_pipeline")
        # If --run_task is specified, only run that task
        if cfg._run_task:
            if cfg._run_task not in all_tasks:
                raise ValueError(
                    f"Invalid task name '{cfg._run_task}'. "
                    f"Valid tasks are: {', '.join(all_tasks)}"
                )
            tasks = [cfg._run_task]
            logger.info(f"===MAIN===> Running task: {cfg._run_task}")
        else:
            tasks = list(all_tasks)
            logger.info(f"===MAIN===> Running all tasks: {tasks}")
        
        task_results = {task: run_task(task, cfg, method, iteration) for task in tasks}
        logger.info(f"===MAIN===> All Tasks Completed")
        
        # Only try to get metrics if the relevant tasks were run
        metrics = {}
        if "evaluation" in task_results:
            metrics = task_results["evaluation"]["return"] or {}
        if "gnn_training" in task_results:
            metrics = {
                **metrics,
                "val_score": task_results["gnn_training"]["return"],
            }

        times = {
            f"time_{task}": round(results["time"], 2) for task, results in task_results.items()
        }
        return metrics, times

    def run_pipeline_with_experiments(cfg):
        # Standard behavior: we run the whole pipeline
        if cfg.experiment.used_method == "none":
            logger.info("Running pipeline in 'Standard' mode.")
            metrics, times = run_pipeline(cfg)
            wandb.log(metrics)
            wandb.log(times)
            
            # Update experiment manager with final results
            if experiment_manager and experiment_id:
                try:
                    experiment_manager.update_results({
                        "final_metrics": metrics,
                        "execution_times": times,
                    })
                except Exception as e:
                    logger.warning(f"Failed to update experiment manager with final results: {e}")

        elif cfg.experiment.used_method == "uncertainty":
            logger.info("Running pipeline in 'Uncertainty' mode.")
            method_to_metrics = defaultdict(list)
            original_cfg = copy.deepcopy(cfg)

            uncertainty_methods = get_uncertainty_methods_to_run(cfg)
            for method in uncertainty_methods:
                iterations = getattr(cfg.experiment.uncertainty, method).iterations
                logger.info(f"[@method {method}] - Started")

                if method == "hyperparameter":
                    hyperparameters = cfg.experiment.uncertainty.hyperparameter.hyperparameters
                    hyperparameters = map(lambda x: x.strip(), hyperparameters.split(","))
                    assert iterations % 2 != 0, (
                        f"The number of iterations for hyperparameters should be odd, found {iterations}"
                    )

                    hyper_to_metrics = defaultdict(list)
                    for hyper in hyperparameters:
                        logger.info(
                            f"[@hyperparameter {hyper}] - Started",
                            pre_return_line=True,
                        )

                        for i in range(iterations):
                            logger.info(f"[@iteration {i}]")
                            cfg = update_cfg_for_uncertainty_exp(
                                method,
                                i,
                                iterations,
                                copy.deepcopy(original_cfg),
                                hyperparameter=hyper,
                            )
                            metrics, times = run_pipeline(cfg, method=method, iteration=i)
                            hyper_to_metrics[hyper].append({**metrics, **times})

                    metrics = fuse_hyperparameter_metrics(hyper_to_metrics)
                    method_to_metrics[method] = metrics

                else:
                    if method == "deep_ensemble":
                        new_tag = f"from_{cfg.experiment.uncertainty.deep_ensemble.restart_from}"
                        wandb.run.tags = list(wandb.run.tags) + [str(new_tag)]

                    for i in range(iterations):
                        logger.info(f"[@iteration {i}]")
                        cfg = update_cfg_for_uncertainty_exp(
                            method,
                            i,
                            iterations,
                            copy.deepcopy(original_cfg),
                            hyperparameter=None,
                        )
                        metrics, times = run_pipeline(cfg, method=method, iteration=i)
                        method_to_metrics[method].append({**metrics, **times})

                        # We force restart in some methods so we avoid forced restart for other methods
                        cfg._force_restart = ""
                        cfg._is_running_mc_dropout = False

            # Save metrics to disk for future analysis and plots
            out_dir = cfg.detection.evaluation._uncertainty_exp_dir
            os.makedirs(out_dir, exist_ok=True)
            method_to_metrics_path = os.path.join(out_dir, "method_to_metrics.pkl")
            torch.save(method_to_metrics, method_to_metrics_path)
            wandb.save(method_to_metrics_path, out_dir)

            averaged_metrics = avg_std_metrics(method_to_metrics)
            minimum_metrics = min_metrics(method_to_metrics)
            maximum_metrics = max_metrics(method_to_metrics)

            wandb.log(averaged_metrics)
            wandb.log(minimum_metrics)
            wandb.log(maximum_metrics)

            push_best_files_to_wandb(method_to_metrics, cfg)

        else:
            raise ValueError(f"Invalid experiment {cfg.experiment.used_method}")

    # Normal mode
    if cfg._tuning_mode == "none":
        run_pipeline_with_experiments(cfg)

    # Sweep  mode
    else:
        logger.info("Running pipeline in 'Tuning' mode.")
        sweep_config = get_tuning_sweep_cfg(cfg)
        if not sweep_id:
            sweep_config["name"] = exp
            sweep_id = wandb.sweep(sweep_config, project=project)
            print(f"Sweep ID: YOUR_ORG/{project}/{sweep_id}")

        def run_pipeline_from_sweep(cfg):
            with wandb.init(name=exp):
                sweep_cfg = wandb.config
                cfg = fuse_cfg_with_sweep_cfg(cfg, sweep_cfg)

                wandb.run.name = exp
                wandb.run.save()
                wandb.log({"dataset": cfg.dataset.name, "exp": exp})

                run_pipeline_with_experiments(cfg)

        count = sweep_config["count"] if "count" in sweep_config else None
        wandb.agent(sweep_id, lambda: run_pipeline_from_sweep(cfg), count=count)

    # Finish experiment tracking
    if experiment_manager and experiment_id:
        try:
            # Record final metrics and times if available
            if "metrics" in locals() and "times" in locals():
                experiment_manager.update_results({
                    "final_metrics": metrics,
                    "execution_times": times,
                })
            experiment_manager.finish_experiment(status="completed", experiment_id=experiment_id)
            logger.info(f"Finished experiment tracking: {experiment_id}")
        except Exception as e:
            logger.warning(f"Failed to finish experiment tracking: {e}")
    
    logger.info("==" * 30)
    logger.info("Run finished.")
    logger.info("==" * 30)


if __name__ == "__main__":
    logger.info("===MAIN===> Starting...")
    args, unknown_args = get_runtime_required_args(return_unknown_args=True)
    logger.info("===MAIN===> args")

    exp_name = (
        args.exp.replace("dataset", args.dataset)
        if args.exp != ""
        else f"{args.dataset}_{args.model}"
    )
    tags = args.tags.split(",") if args.tags != "" else [args.model]

    wandb.init(
        mode=("online" if (args.wandb and args.tuning_mode == "none") else "disabled"),
        project=args.project,
        name=exp_name,
        tags=tags,
    )
    logger.info("===MAIN===> Wandb")
    if len(unknown_args) > 0:
        raise argparse.ArgumentTypeError(f"Unknown args {unknown_args}")

    cfg = get_yml_cfg(args)
    logger.info("===MAIN===> cfg")
    
    wandb.config.update(clean_cfg_for_log(cfg))

    main(cfg, project=args.project, exp=exp_name, sweep_id=args.sweep_id)

    wandb.finish()
    logger.info("===MAIN===> DONE")
    # If it's a one-time run, we delete the files as we can't leverage them in future
    if cfg._restart_from_scratch:
        shutil.rmtree(cfg.preprocessing.build_graphs._task_path, ignore_errors=True)
