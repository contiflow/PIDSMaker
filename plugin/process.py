import os
import re

def process_file(input_path, output_path):
    """
    处理单个文件：删除重复行，同时过滤掉包含特定关键字的行
    
    参数:
        input_path: 输入文件路径
        output_path: 输出文件路径
    """
    seen = set()  # 用于跟踪已见过的行
    lines = []    # 用于保存最终的行（保留首次出现的顺序）
    filtered_lines = 0  # 统计被过滤掉的行
    hashed_lines = 0
    
    try:
        # 读取输入文件
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                # 检查是否包含需要过滤的关键字
                if "EVENT_MMAP" in line or "EVENT_MPROTECT" in line:
                    filtered_lines += 1
                    continue
                
                # pattern = r"(run shm org chromium )[a-zA-Z0-9]+"
                # if re.search(pattern, line):
                #     hashed_lines += 1
                #     line = re.sub(pattern, r"\1*", line)

                # pattern = r'(\bhome\b\s+admin\s+cache\s+mozilla\s+firefox\s+pe11scpa\s+default\s+cache2\s+entries\s+)(\S+)'
                # if re.search(pattern, line):
                #     hashed_lines += 1
                #     line = re.sub(pattern, r"\1*", line)
                
                # pattern = r'(\bbin\b\s+dash\s+EVENT_OPEN\s+data\s+replay_logdb\s+)(\S+)'
                # if re.search(pattern, line):
                #     hashed_lines += 1
                #     line = re.sub(pattern, r"\1*", line)
                
                
                # if re.match(r'^\s*bin bash', line):
                #     # 对符合开头的行，替换proc中间的token
                #     # 匹配模式：proc + 中间token + 下下个token
                #     pattern = r'(\bproc\b)\s+(\S+)\s+(\S+)'
                #     if re.search(pattern, line):
                #         line = re.sub(pattern, r'\1 * \3', line)
                #         hashed_lines += 1
                
                # 检查行是否已出现过
                if line not in seen:
                    seen.add(line)
                    lines.append(line)
        
        # 写入输出文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.writelines(lines)
            
        original_line_count = sum(1 for _ in open(input_path, 'r', encoding='utf-8'))
        duplicate_lines = original_line_count - filtered_lines - len(lines)
        
        print(f"处理完成：{os.path.basename(input_path)} "
              f"(原行: {original_line_count}, "
              f"过滤行: {filtered_lines}, "
              f"哈希行: {hashed_lines}, "
              f"重复行: {duplicate_lines}, "
              f"保留行: {len(lines)})")
        
        return True
            
    except UnicodeDecodeError:
        print(f"警告：无法以UTF-8编码读取 {os.path.basename(input_path)}，已跳过该文件")
        return False
    except Exception as e:
        print(f"处理 {os.path.basename(input_path)} 时发生错误：{str(e)}")
        return False

def process_folder(input_folder, output_folder):
    """
    处理输入文件夹中的所有文件，删除重复行和特定内容行后保存到输出文件夹
    
    参数:
        input_folder: 输入文件夹路径
        output_folder: 输出文件夹路径
    """
    # 检查输入文件夹是否存在
    if not os.path.exists(input_folder):
        print(f"错误：输入文件夹 '{input_folder}' 不存在")
        return
    
    # 创建输出文件夹（如果不存在）
    os.makedirs(output_folder, exist_ok=True)
    
    # 获取输入文件夹中的所有文件
    for filename in os.listdir(input_folder):
        input_path = os.path.join(input_folder, filename)
        
        # 只处理文件，跳过子文件夹
        if os.path.isfile(input_path):
            output_path = os.path.join(output_folder, filename)
            process_file(input_path, output_path)
    
    print("\n所有文件处理完成！")

if __name__ == "__main__":
    # 示例用法
    input_folder = "./darpa/origin"    # 输入文件夹路径
    output_folder = "./darpa/removed"  # 输出文件夹路径
    
    process_folder(input_folder, output_folder)
    