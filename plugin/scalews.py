import numpy as np

# 原始数据
data_cadets_e3 = np.array([4.750521, 4.763095, 4.761452, 4.756944, 4.744975, 4.750260, 4.716667, 4.750778, 4.763833, 4.750260])

data_theia_e3 = np.array([4.705263, 4.714067, 4.708592, 4.708477, 4.706410, 4.739130, 4.700000, 4.724691, 4.718561, 4.729545])

data_clearscope_e3 = np.array([4.688888, 4.688888, 4.706230, 4.705395, 4.701667, 4.688888, 4.688888, 4.626768, 4.704381, 4.688888])

for data_name, data in [("CADETS_E3", data_cadets_e3), ("THEIA_E3", data_theia_e3), ("CLEARSCOPE_E3", data_clearscope_e3)]:
    print("Dataset name: ", data_name)
    # Step 1: 反转尺度（输入越大 → 数越小）
    rev = -data

    # Step 2: MinMax 缩放到 1~4
    scaled = 1 + 3 * (rev - rev.min()) / (rev.max() - rev.min())

    # 打印结果（可直接复制到代码中）
    print(f"Original data: {repr(data)}")
    print(f"Scaled data: {repr(scaled)}")
    # 或者打印为列表格式（更易读）
    print(f"Scaled data (list): [{', '.join(f'{x:.6f}' for x in scaled)}]")
    print("--------------------------------")