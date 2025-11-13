import json
import os

from pidsmaker.utils.utils import log, log_start


def parse_log_file(input_path, actions_set, deduplicate=True):
    """
    解析日志文件，提取subject-event-object三元组
    
    Args:
        input_path: 输入文件路径
        actions_set: 动作集合
        deduplicate: 是否去重
    
    Returns:
        list: 包含三元组的字典列表
    """
    data = []
    seen_entries = set() if deduplicate else None
    
    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                event = None
                subject_part = []
                object_part = []
                in_subject = True
                
                for part in parts:
                    if part in actions_set and in_subject:
                        event = part
                        in_subject = False
                    elif event:
                        object_part.append(part)
                    else:
                        subject_part.append(part)
                
                if event is None:
                    continue  # 跳过没有找到event的行
                
                subject = " ".join(subject_part)
                obj = " ".join(object_part)
                
                # 去重检查
                if deduplicate:
                    entry_identifier = (subject, event, obj)
                    if entry_identifier in seen_entries:
                        continue
                    seen_entries.add(entry_identifier)
                
                data.append({
                    "subject": subject,
                    "event": event,
                    "object": obj
                })
    except Exception as e:
        log(f"Error parsing file {input_path}: {e}")
        raise
    
    return data


def main(cfg):
    """主函数：使用action-based方法解析日志"""
    log_start(__file__)
    
    # 获取配置
    input_dir = cfg.preprocessing.log_parsing.input_dir
    output_dir = cfg.preprocessing.log_parsing._output_dir
    
    # 默认动作集合
    default_actions = {
        "CREATE", "DELETE", "MODIFY", "READ", "RENAME", "WRITE",
        "MESSAGE", "OPEN", "START", "LOAD", "TERMINATE", "ADD",
        "EDIT", "REMOVE", "COMMAND", "REMOTE_CREATE", "GRANT",
        "INTERACTIVE", "LOGIN", "LOGOUT", "RDP", "REMOTE", "UNLOCK"
    }
    
    # 从配置获取动作集合，如果没有则使用默认值
    if hasattr(cfg.preprocessing.log_parsing, 'actions_set'):
        actions_set = set(cfg.preprocessing.log_parsing.actions_set)
    else:
        actions_set = default_actions
    
    deduplicate = getattr(cfg.preprocessing.log_parsing, 'deduplicate', True)
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 处理输入目录中的所有文件
    if not os.path.exists(input_dir):
        log(f"Input directory does not exist: {input_dir}")
        return
    
    processed_files = 0
    total_entries = 0
    
    for filename in os.listdir(input_dir):
        input_path = os.path.join(input_dir, filename)
        
        # 只处理文件，跳过目录
        if not os.path.isfile(input_path):
            continue
        
        log(f"Processing file: {filename}")
        
        # 解析文件
        data = parse_log_file(input_path, actions_set, deduplicate)
        
        if not data:
            log(f"No valid entries found in {filename}, skipping")
            continue
        
        # 生成输出文件名
        name_without_ext = os.path.splitext(filename)[0]
        output_filename = f"{name_without_ext}.jsonl"
        output_path = os.path.join(output_dir, output_filename)
        
        # 写入JSONL文件
        with open(output_path, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')
        
        processed_files += 1
        total_entries += len(data)
        log(f"Converted {filename} -> {output_filename} ({len(data)} entries)")
    
    log(f"Log parsing completed: {processed_files} files processed, {total_entries} total entries")

