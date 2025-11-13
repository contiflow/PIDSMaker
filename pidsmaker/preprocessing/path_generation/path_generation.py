import os

from pidsmaker.config import update_cfg_for_multi_dataset
from pidsmaker.preprocessing.path_generation.methods import random_walk
from pidsmaker.utils.utils import get_multi_datasets, log_start


def main_from_config(cfg):
    """从配置执行路径生成"""
    method = cfg.preprocessing.path_generation.used_method
    
    # 如果log_parsing启用了，使用它的输出目录作为输入
    if hasattr(cfg.preprocessing, 'log_parsing') and cfg.preprocessing.log_parsing.enabled:
        cfg.preprocessing.path_generation.input_dir = cfg.preprocessing.log_parsing._output_dir
    
    if method == "random_walk":
        random_walk.main(cfg)
    else:
        raise ValueError(f"Unrecognized path generation method: {method}")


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
            
            if should_restart.get("path_generation", True):
                main_from_config(updated_cfg)

