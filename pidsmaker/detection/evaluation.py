import os

import wandb

from pidsmaker.detection.evaluation_methods import (
    edge_evaluation,
    node_evaluation,
    node_tw_evaluation,
    queue_evaluation,
    tw_evaluation,
)
from pidsmaker.detection.evaluation_methods.evaluation_utils import (
    compute_tw_labels,
    listdir_sorted,
)
import logging

logger = logging.getLogger(__name__)

# Optional experiment manager import
try:
    from pidsmaker.experiments.experiment_manager import ExperimentManager
    EXPERIMENT_MANAGER_AVAILABLE = True
except ImportError:
    EXPERIMENT_MANAGER_AVAILABLE = False
    logger.debug("Experiment manager not available")


def standard_evaluation(cfg, evaluation_fn, experiment_manager=None):
    test_losses_dir = os.path.join(cfg.detection.gnn_training._edge_losses_dir, "test")
    val_losses_dir = os.path.join(cfg.detection.gnn_training._edge_losses_dir, "val")

    tw_to_malicious_nodes = compute_tw_labels(cfg)

    best_metrics = {
        "adp_score": float("-inf"),
        "discrimination": float("-inf"),
        "ap": float("-inf"),
        "fscore": float("-inf"),
        "best_stats": None,
    }

    sorted_files = (
        listdir_sorted(test_losses_dir) if os.path.exists(test_losses_dir) else ["epoch_0"]
    )
    out_dir = cfg.detection.evaluation._precision_recall_dir

    save_files_to_wandb = cfg._experiment != "uncertainty"

    # Collect all stats from all epochs for aggregated output
    all_epochs_stats = []

    for model_epoch_dir in sorted_files:
        logger.info(f"[@{model_epoch_dir}] - Starting Evaluation")

        test_tw_path = os.path.join(test_losses_dir, model_epoch_dir)
        val_tw_path = os.path.join(val_losses_dir, model_epoch_dir)

        stats = evaluation_fn(
            val_tw_path,
            test_tw_path,
            model_epoch_dir,
            cfg,
            tw_to_malicious_nodes=tw_to_malicious_nodes,
        )
        logger.info(f"[@{model_epoch_dir}] - Finished Evaluation")
        stats["epoch"] = int(model_epoch_dir.split("_")[-1])
        
        # Store stats for aggregated output (exclude image/wandb objects and file paths)
        epoch_stats_for_aggregation = {
            k: v for k, v in stats.items() 
            if not isinstance(v, wandb.Image) and not k.endswith("_img") and not k.endswith("_file")
        }
        all_epochs_stats.append(epoch_stats_for_aggregation)

        if save_files_to_wandb:
            # stats["simple_scores_img"] = wandb.Image(os.path.join(out_dir, f"simple_scores_{model_epoch_dir}.png"))

            scores = os.path.join(out_dir, f"scores_{model_epoch_dir}.png")
            if os.path.exists(scores):
                stats["scores_img"] = wandb.Image(scores)

            # pr = os.path.join(out_dir, f"pr_curve_{model_epoch_dir}.png")
            # if os.path.exists(pr):
            #     stats["precision_recall_img"] = wandb.Image(pr)

            adp = os.path.join(out_dir, f"adp_curve_{model_epoch_dir}.png")
            if os.path.exists(adp):
                stats["adp_img"] = wandb.Image(adp)

            seen_scores = os.path.join(out_dir, f"seen_score_{model_epoch_dir}.png")
            if os.path.exists(seen_scores):
                stats["seen_scores_img"] = wandb.Image(seen_scores)

            discrim = os.path.join(out_dir, f"discrim_curve_{model_epoch_dir}.png")
            if os.path.exists(discrim):
                stats["discrim_img"] = wandb.Image(discrim)

        wandb.log(stats)

        best_metrics = best_metric_pick_best_epoch(stats, best_metrics, cfg)

    # Aggregate and output all epochs stats
    if all_epochs_stats:
        logger.info("=" * 80)
        logger.info("Aggregated Stats Across All Epochs:")
        logger.info("=" * 80)
        
        # Get all unique keys from all epochs
        all_keys = set()
        for epoch_stats in all_epochs_stats:
            all_keys.update(epoch_stats.keys())
        
        # Aggregate values for each key
        for key in sorted(all_keys):
            values = []
            for epoch_stats in all_epochs_stats:
                if key in epoch_stats:
                    values.append(epoch_stats[key])
            
            # Format output: key: v1, v2, v3...
            values_str = ", ".join(str(v) for v in values)
            logger.info(f"{key}: {values_str}")
        
        logger.info("=" * 80)

    if save_files_to_wandb:
        # We only store the scores for the best run
        # wandb.save(best_metrics["stats"]["scores_file"], out_dir)
        if best_metrics["stats"] and "neat_scores_img_file" in best_metrics["stats"]:
            wandb.save(best_metrics["stats"]["neat_scores_img_file"], out_dir)

    # Record results to experiment manager if available
    if experiment_manager and best_metrics["stats"]:
        try:
            # Clean stats for storage (remove non-serializable items)
            clean_stats = {
                k: v for k, v in best_metrics["stats"].items()
                if not isinstance(v, wandb.Image) and not k.endswith("_img") and not k.endswith("_file")
            }
            experiment_manager.update_metrics(clean_stats)
            logger.debug("Updated experiment manager with evaluation metrics")
        except Exception as e:
            logger.warning(f"Failed to update experiment manager: {e}")

    return best_metrics["stats"]


def best_metric_pick_best_epoch(stats, best_metrics, cfg):
    best_model_selection = cfg.detection.evaluation.best_model_selection
    evaluation_method = cfg.detection.evaluation.used_method.strip()

    # Check if adp_score and discrimination exist in stats
    has_adp_score = "adp_score" in stats
    has_discrimination = "discrimination" in stats

    if best_model_selection == "best_adp":
        if has_adp_score and has_discrimination:
            # Use adp_score and discrimination for node_evaluation and edge_evaluation
            condition = (stats["adp_score"] > best_metrics["adp_score"]) or (
                stats["adp_score"] == best_metrics["adp_score"]
                and stats["discrimination"] > best_metrics["discrimination"]
            )
        elif "ap" in stats:
            # Fallback to AP (Average Precision) for tw_evaluation and other methods
            # Initialize best_metrics["ap"] if not exists
            if "ap" not in best_metrics:
                best_metrics["ap"] = float("-inf")
            condition = stats["ap"] > best_metrics["ap"]
        else:
            # Fallback to fscore if ap is not available
            if "fscore" not in best_metrics:
                best_metrics["fscore"] = float("-inf")
            condition = stats.get("fscore", 0) > best_metrics["fscore"]
    elif best_model_selection == "best_discrimination":
        if has_discrimination:
            condition = stats["discrimination"] > best_metrics["discrimination"]
        elif "ap" in stats:
            # Fallback to AP if discrimination is not available
            if "ap" not in best_metrics:
                best_metrics["ap"] = float("-inf")
            condition = stats["ap"] > best_metrics["ap"]
        else:
            # Fallback to fscore if neither discrimination nor ap is available
            if "fscore" not in best_metrics:
                best_metrics["fscore"] = float("-inf")
            condition = stats.get("fscore", 0) > best_metrics["fscore"]
    else:
        raise ValueError(f"Invalid best model selection {best_model_selection}")

    if condition:
        # Update best_metrics with available metrics
        if has_adp_score:
            best_metrics["adp_score"] = stats["adp_score"]
        if has_discrimination:
            best_metrics["discrimination"] = stats["discrimination"]
        if "ap" in stats:
            best_metrics["ap"] = stats["ap"]
        if "fscore" in stats:
            best_metrics["fscore"] = stats["fscore"]
        best_metrics["stats"] = stats
    return best_metrics


def main(cfg, experiment_manager=None):
    method = cfg.detection.evaluation.used_method.strip()
    if method == "node_evaluation":
        return standard_evaluation(cfg, evaluation_fn=node_evaluation.main, experiment_manager=experiment_manager)
    elif method == "tw_evaluation":
        return standard_evaluation(cfg, evaluation_fn=tw_evaluation.main, experiment_manager=experiment_manager)
    elif method == "node_tw_evaluation":
        return standard_evaluation(cfg, evaluation_fn=node_tw_evaluation.main, experiment_manager=experiment_manager)
    elif method == "queue_evaluation":
        return queue_evaluation.main(cfg)
    elif method == "edge_evaluation":
        return standard_evaluation(cfg, evaluation_fn=edge_evaluation.main, experiment_manager=experiment_manager)
    else:
        raise ValueError(f"Invalid evaluation method {cfg.detection.evaluation.used_method}")
