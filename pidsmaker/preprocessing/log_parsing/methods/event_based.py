import json
import os
import re

from pidsmaker.utils.utils import log, log_start


def process_line(line):
    """
    处理单行文本，提取subject、event和object
    
    Args:
        line: 输入行文本
    
    Returns:
        dict: 包含subject, event, object的字典，如果解析失败返回None
    """
    # 正则表达式分组：
    # group1: subject部分（EVENT_前的内容）
    # group2: event部分（EVENT_开头的token）
    # group3: object部分（EVENT_后的内容）
    pattern = r'(.*?)\s+(EVENT_\w+)\s+(.*)'
    match = re.match(pattern, line.strip())
    
    if not match:
        return None  # 没有找到符合格式的行忽略
    
    # 直接使用三个分组结果
    subject = match.group(1).strip()
    event = match.group(2)[6:]  # 去掉"EVENT_"前缀
    object_ = match.group(3).strip()
    
    return {
        "subject": subject,
        "event": event,
        "object": object_
    }


def main(cfg):
    """主函数：使用event-based方法解析日志"""
    log_start(__file__)
    
    # 获取配置
    input_dir = cfg.preprocessing.log_parsing.input_dir
    output_dir = cfg.preprocessing.log_parsing._output_dir
    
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
        
        # 读取文件内容并处理
        name_without_ext = os.path.splitext(filename)[0]
        output_filename = f"{name_without_ext}.jsonl"
        output_path = os.path.join(output_dir, output_filename)
        
        entries_count = 0
        
        try:
            with open(input_path, 'r', encoding='utf-8') as infile, \
                 open(output_path, 'w', encoding='utf-8') as outfile:
                
                for line in infile:
                    processed = process_line(line)
                    if processed:
                        # 每个JSON对象单独写入一行，不添加缩进
                        json.dump(processed, outfile, ensure_ascii=False)
                        outfile.write('\n')
                        entries_count += 1
        except Exception as e:
            log(f"Error processing file {filename}: {e}")
            continue
        
        if entries_count > 0:
            processed_files += 1
            total_entries += entries_count
            log(f"Converted {filename} -> {output_filename} ({entries_count} entries)")
        else:
            log(f"No valid entries found in {filename}, skipping")
    
    log(f"Log parsing completed: {processed_files} files processed, {total_entries} total entries")

