import os
import re
import csv

def extract_scores_from_file(file_path):
    """从单个文件中提取评分"""
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
            
            # 使用正则表达式匹配评分模式
            pattern = r'因果分：(\d+\.\d+)\s+逻辑分：(\d+\.\d+)\s+主题分：(\d+\.\d+)\s+综合分：(\d+\.\d+)'
            match = re.search(pattern, content)
            
            if match:
                return {
                    'filename': os.path.basename(file_path),
                    '因果分': match.group(1),
                    '逻辑分': match.group(2),
                    '主题分': match.group(3),
                    '综合分': match.group(4)
                }
            else:
                print(f"警告：在文件 {file_path} 中未找到评分")
                return None
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {str(e)}")
        return None

def process_folder(input_folder, output_file):
    """处理文件夹中的所有文件并生成CSV"""
    # 获取文件夹中所有文件
    all_files = [f for f in os.listdir(input_folder) if os.path.isfile(os.path.join(input_folder, f))]
    
    # 提取所有评分
    scores_list = []
    for file_name in all_files:
        file_path = os.path.join(input_folder, file_name)
        scores = extract_scores_from_file(file_path)
        if scores:
            scores_list.append(scores)
    
    # 写入CSV文件
    if scores_list:
        with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['filename', '因果分', '逻辑分', '主题分', '综合分']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for score_data in scores_list:
                writer.writerow(score_data)
        
        print(f"成功提取 {len(scores_list)} 个文件的评分，已保存到 {output_file}")
    else:
        print("未提取到任何评分数据")

if __name__ == "__main__":
    # 输入文件夹路径（包含所有文本文件）
    input_folder = "/home/wuyj/llm/optc2-results/751-775"  # 请替换为实际文件夹路径
    # 输出CSV文件路径
    output_file = "./rq2-plus-csv/optc_normal.csv"
    
    # 处理文件夹并生成CSV
    process_folder(input_folder, output_file)
