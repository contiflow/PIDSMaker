import os
import shutil

def add_prefix_to_paragraphs(input_path, output_path):
    """
    给单个文件的每个段落添加前缀并保存到输出路径
    """
    # 定义需要添加的前缀文本
#     prefix = """下述文本由一些句子构成，它们可能描述了多个事件，请问文本的语义自然性如何？请根据下述三个维度为语义自然性打1-5分，精确到小数点后1位，并以三个维度的平均分给出综合分。输出格式为“因果分：{}\t逻辑分：{} 主题分：{} 综合分：{}”，最后说明给分理由。评分的三个维度：1、因果维度，句子之间是否存在引起或被引起的关系。2、逻辑维度，句子间的引起、被引起关系的逻辑是否合理。3、主题维度，句子所描述事件的主题是否集中。注意：1、文本的语义自然性侧重于深层语义，和内容表象频率、内容表达形式无关。2、只需要关注给定文本的语义自然性，文本外的语义关系无需考虑，即不需要考虑文本前置的因果背景和文本后续的因果影响。3、三个维度要求独立给分，不能互相干扰，不要给中立分。
# 文本格式为：Subject/Account/Application,Process/Event,Object。文本为："""
    prefix = """下述文本由一些句子构成，它们可能描述了多个事件，请问文本的语义自然性如何？请根据下述三个维度为语义自然性打1-5分，精确到小数点后1位，并以三个维度的平均分给出综合分。输出格式为“因果分：{}\t逻辑分：{} 主题分：{} 综合分：{}”，最后说明给分理由。评分的三个维度：1、因果维度，句子之间是否存在引起或被引起的关系。2、逻辑维度，句子间的引起、被引起关系的逻辑是否合理。3、主题维度，句子所描述事件的主题是否集中。注意：1、文本的语义自然性侧重于深层语义，和内容表象频率、内容表达形式无关。2、只需要关注给定文本的语义自然性，文本外的语义关系无需考虑，即不需要考虑文本前置的因果背景和文本后续的因果影响。3、三个维度要求独立给分，不能互相干扰，不要给中立分。"""
    
    try:
        # 读取输入文件内容
        with open(input_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        # 按两个换行符分割段落（处理可能的空行情况）
        paragraphs = content.split('\n\n')
        
        # 过滤空段落（若存在）
        paragraphs = [para.strip() for para in paragraphs if para.strip()]
        
        # 给每个段落添加前缀
        processed_paragraphs = []
        for para in paragraphs:
            processed = f"{prefix}\n{para}"
            processed_paragraphs.append(processed)
        
        # 将处理后的段落合并并写入输出文件
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write('\n\n'.join(processed_paragraphs))
        
        return True, f"处理成功：{os.path.basename(input_path)}"
    
    except UnicodeDecodeError:
        return False, f"编码错误，跳过二进制文件：{os.path.basename(input_path)}"
    except Exception as e:
        return False, f"处理失败 {os.path.basename(input_path)}：{str(e)}"

def batch_process_files(input_dir, output_dir):
    """
    批量处理输入文件夹中的所有文件，输出到指定文件夹
    """
    # 检查输入文件夹是否存在
    if not os.path.exists(input_dir):
        print(f"错误：输入文件夹不存在 - {input_dir}")
        return
    
    # 创建输出文件夹（若不存在）
    os.makedirs(output_dir, exist_ok=True)
    print(f"输出文件夹已准备：{output_dir}")
    
    # 遍历输入文件夹中的所有文件
    for filename in os.listdir(input_dir):
        input_path = os.path.join(input_dir, filename)
        
        # 只处理文件，跳过文件夹
        if not os.path.isfile(input_path):
            continue
        
        # 构建输出文件路径
        output_path = os.path.join(output_dir, filename)
        
        # 处理文件
        success, msg = add_prefix_to_paragraphs(input_path, output_path)
        print(msg)

# 示例调用（可根据实际路径修改）
if __name__ == "__main__":
    # 输入文件夹路径（存放待处理的文件）
    INPUT_DIRECTORY = "./atlas_all"
    # 输出文件夹路径（存放处理后的文件）
    OUTPUT_DIRECTORY = "./atlas_all-prefix"
    
    # 执行批量处理
    batch_process_files(INPUT_DIRECTORY, OUTPUT_DIRECTORY)
    print("批量处理完成！")