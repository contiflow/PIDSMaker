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
from pidsmaker.utils.utils import log


def standard_evaluation(cfg, evaluation_fn):
    test_losses_dir = os.path.join(cfg.detection.gnn_training._edge_losses_dir, "test")
    val_losses_dir = os.path.join(cfg.detection.gnn_training._edge_losses_dir, "val")

    tw_to_malicious_nodes = compute_tw_labels(cfg)

    best_metrics = {
        "adp_score": float("-inf"),
        "discrimination": float("-inf"),
        "best_stats": None,
    }

    sorted_files = (
        listdir_sorted(test_losses_dir) if os.path.exists(test_losses_dir) else ["epoch_0"]
    )
    out_dir = cfg.detection.evaluation._precision_recall_dir

    save_files_to_wandb = cfg._experiment != "uncertainty"
    
    # Wandb upload settings
    upload_images = getattr(cfg.detection.evaluation.wandb, "upload_images", True)
    upload_images_only_best = getattr(cfg.detection.evaluation.wandb, "upload_images_only_best", False)
    upload_key_metrics_only = getattr(cfg.detection.evaluation.wandb, "upload_key_metrics_only", False)
    
    # Key metrics to keep if upload_key_metrics_only is True
    key_metrics = {
        "adp_score", "discrimination", "precision", "recall", "fscore", 
        "epoch", "val_score", "test_loss", "val_loss"
    }

    for model_epoch_dir in sorted_files:
        log(f"[@{model_epoch_dir}] - Test Evaluation", pre_return_line=True)

        test_tw_path = os.path.join(test_losses_dir, model_epoch_dir)
        val_tw_path = os.path.join(val_losses_dir, model_epoch_dir)

        stats = evaluation_fn(
            val_tw_path,
            test_tw_path,
            model_epoch_dir,
            cfg,
            tw_to_malicious_nodes=tw_to_malicious_nodes,
        )
        log(f"[@{model_epoch_dir}] - Stats")
        for k, v in stats.items():
            log(f"{k}: {v}")

        stats["epoch"] = int(model_epoch_dir.split("_")[-1])

        if save_files_to_wandb:
            # Upload images only if enabled and not in best-only mode
            # (best-only images will be uploaded after loop)
            should_upload_images = upload_images and not upload_images_only_best
            
            if should_upload_images:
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

        # Filter stats to only key metrics if enabled
        if upload_key_metrics_only:
            filtered_stats = {k: v for k, v in stats.items() if k in key_metrics}
            # Also include image keys if they exist
            for img_key in ["scores_img", "adp_img", "seen_scores_img", "discrim_img"]:
                if img_key in stats:
                    filtered_stats[img_key] = stats[img_key]
            stats = filtered_stats

        wandb.log(stats)

        best_metrics = best_metric_pick_best_epoch(stats, best_metrics, cfg)

    if save_files_to_wandb:
        # Upload best epoch images if upload_images_only_best is enabled
        if upload_images and upload_images_only_best and best_metrics["stats"] is not None:
            best_epoch = best_metrics["stats"].get("epoch", None)
            if best_epoch is not None:
                best_epoch_str = f"model_epoch_{best_epoch}"
                
                # Upload best epoch images
                best_stats = {}
                scores = os.path.join(out_dir, f"scores_{best_epoch_str}.png")
                if os.path.exists(scores):
                    best_stats["best_scores_img"] = wandb.Image(scores)
                
                adp = os.path.join(out_dir, f"adp_curve_{best_epoch_str}.png")
                if os.path.exists(adp):
                    best_stats["best_adp_img"] = wandb.Image(adp)
                
                seen_scores = os.path.join(out_dir, f"seen_score_{best_epoch_str}.png")
                if os.path.exists(seen_scores):
                    best_stats["best_seen_scores_img"] = wandb.Image(seen_scores)
                
                discrim = os.path.join(out_dir, f"discrim_curve_{best_epoch_str}.png")
                if os.path.exists(discrim):
                    best_stats["best_discrim_img"] = wandb.Image(discrim)
                
                if best_stats:
                    wandb.log(best_stats)
        
        # We only store the scores for the best run (if enabled)
        if upload_images:
            # wandb.save(best_metrics["stats"]["scores_file"], out_dir)
            if best_metrics["stats"] and "neat_scores_img_file" in best_metrics["stats"]:
                wandb.save(best_metrics["stats"]["neat_scores_img_file"], out_dir)

    return best_metrics["stats"]


def best_metric_pick_best_epoch(stats, best_metrics, cfg):
    best_model_selection = cfg.detection.evaluation.best_model_selection

    if best_model_selection == "best_adp":
        condition = (stats["adp_score"] > best_metrics["adp_score"]) or (
            stats["adp_score"] == best_metrics["adp_score"]
            and stats["discrimination"] > best_metrics["discrimination"]
        )

    elif best_model_selection == "best_discrimination":
        condition = stats["discrimination"] > best_metrics["discrimination"]

    else:
        raise ValueError(f"Invalid best model selection {best_model_selection}")

    if condition:
        best_metrics["adp_score"] = stats["adp_score"]
        best_metrics["discrimination"] = stats["discrimination"]
        best_metrics["stats"] = stats
    return best_metrics


def main(cfg):
    method = cfg.detection.evaluation.used_method.strip()
    if method == "node_evaluation":
        return standard_evaluation(cfg, evaluation_fn=node_evaluation.main)
    elif method == "tw_evaluation":
        return standard_evaluation(cfg, evaluation_fn=tw_evaluation.main)
    elif method == "node_tw_evaluation":
        return standard_evaluation(cfg, evaluation_fn=node_tw_evaluation.main)
    elif method == "queue_evaluation":
        return queue_evaluation.main(cfg)
    elif method == "edge_evaluation":
        return standard_evaluation(cfg, evaluation_fn=edge_evaluation.main)
    else:
        raise ValueError(f"Invalid evaluation method {cfg.detection.evaluation.used_method}")
