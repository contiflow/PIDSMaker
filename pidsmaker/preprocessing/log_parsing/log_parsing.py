import os

from pidsmaker.config import update_cfg_for_multi_dataset
from pidsmaker.preprocessing.log_parsing.methods import action_based, event_based
from pidsmaker.utils.utils import get_multi_datasets, log_start


def main_from_config(cfg):
    """从配置执行日志解析"""
    method = cfg.preprocessing.log_parsing.used_method
    
    if method == "action_based":
        action_based.main(cfg)
    elif method == "event_based":
        event_based.main(cfg)
    else:
        raise ValueError(f"Unrecognized log parsing method: {method}")


def main(cfg):
    """主入口函数，支持多数据集模式"""
    log_start(__file__)
    
    multi_datasets = get_multi_datasets(cfg)
    if "none" in multi_datasets:
        main_from_config(cfg)
    else:
        # Multi-dataset mode
        for dataset in multi_datasets:
            updated_cfg, should_restart = update_cfg_for_multi_dataset(cfg, dataset)
            
            if should_restart.get("log_parsing", True):
                main_from_config(updated_cfg)

