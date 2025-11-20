import os
import json

def process_files(input_dir, output_dir):
    """
    处理输入目录中的所有文件，提取JSON列表中的subject、event、object字段，
    并保存到输出目录的同名文件中
    
    参数:
        input_dir: 输入文件夹路径
        output_dir: 输出文件夹路径
    """
    # 创建输出目录（如果不存在）
    os.makedirs(output_dir, exist_ok=True)
    
    # 遍历输入目录中的所有文件
    for filename in os.listdir(input_dir):
        input_path = os.path.join(input_dir, filename)
        
        # 只处理文件，跳过目录
        if not os.path.isfile(input_path):
            continue
        
        output_path = os.path.join(output_dir, filename).replace('.jsonl', '.txt')
        
        try:
            # 读取输入文件并处理
            with open(input_path, 'r', encoding='utf-8') as infile, \
                 open(output_path, 'w', encoding='utf-8') as outfile:
                
                # 处理文件的每一行
                for line_num, line in enumerate(infile, 1):
                    line = line.strip()
                    if not line:  # 跳过空行
                        continue
                    
                    try:
                        # 解析JSON列表
                        json_list = json.loads(line)
                        
                        # 确保解析结果是一个列表
                        if not isinstance(json_list, list):
                            print(f"警告: 文件 {filename} 第 {line_num} 行不是列表，已跳过")
                            continue
                        
                        # 处理列表中的每一项
                        for item in json_list:
                            # 提取所需字段
                            subject = item.get('subject', '')
                            event = item.get('event', '')
                            object_val = item.get('object', '')
                            
                            # 写入结果，格式为: subject, event, object
                            outfile.write(f"{subject},{event},{object_val}\n")
                        outfile.write('\n')
                            
                    except json.JSONDecodeError as e:
                        print(f"错误: 文件 {filename} 第 {line_num} 行JSON解析失败 - {str(e)}")
                    except Exception as e:
                        print(f"错误: 处理文件 {filename} 第 {line_num} 行时出错 - {str(e)}")
            
            print(f"已成功处理文件: {filename}")
            
        except IOError as e:
            print(f"文件操作错误: 处理 {filename} 时出错 - {str(e)}")
        except Exception as e:
            print(f"意外错误: 处理 {filename} 时出错 - {str(e)}")

if __name__ == "__main__":
    # 输入和输出文件夹路径（可以根据需要修改）
    input_directory = "./sysdig/less-seq-2"
    output_directory = "./sysdig/outllm-less-seq-2"
    
    # 执行处理函数
    process_files(input_directory, output_directory)
    print("所有文件处理完成！")
