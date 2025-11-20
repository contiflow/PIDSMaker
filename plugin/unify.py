import os
import json
import re

def process_line(line):
    """处理单行文本，提取subject、event和object"""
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
    event = match.group(2)[6:]
    object_ = match.group(3).strip()
    
    return {
        "subject": subject,
        "event": event,
        "object": object_
    }

def convert_files_to_jsonl(input_dir, output_dir):
    """将输入目录中的所有文件转换为JSONL格式并保存到输出目录"""
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 遍历输入目录中的所有文件
    for filename in os.listdir(input_dir):
        input_path = os.path.join(input_dir, filename)
        
        # 只处理文件，不处理目录
        if not os.path.isfile(input_path):
            continue
        
        # 读取文件内容并处理
        name_without_ext = os.path.splitext(filename)[0]
        output_filename = f"{name_without_ext}.jsonl"  # 改为jsonl扩展名
        output_path = os.path.join(output_dir, output_filename)
        
        # 写入JSONL文件，每个JSON对象占一行
        with open(input_path, 'r', encoding='utf-8') as infile, \
             open(output_path, 'w', encoding='utf-8') as outfile:
            
            for line in infile:
                processed = process_line(line)
                if processed:
                    # 每个JSON对象单独写入一行，不添加缩进
                    json.dump(processed, outfile, ensure_ascii=False)
                    outfile.write('\n')  # 每行一个JSON对象
        
        print(f"已转换: {filename} -> {output_filename}")

if __name__ == "__main__":
    # 输入和输出目录设置
    input_directory = "./darpa/removed"   # 存放原始文件的目录
    output_directory = "./darpa/jsonl"  # 输出JSONL文件的目录
    
    # 执行转换
    convert_files_to_jsonl(input_directory, output_directory)
    print("所有文件转换完成！")
