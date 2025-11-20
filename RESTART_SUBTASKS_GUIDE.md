# 如何只重复运行某些子任务

PIDSMaker 支持通过多种方式只重复运行特定的子任务，而不需要重新执行整个流程。

## 方法1：使用 `--force_restart` 命令行参数（推荐）

### 基本用法

```bash
python pidsmaker/main.py <model> <dataset> --force_restart=<subtask_name>
```

### 可用的子任务名称

根据 `TASK_DEPENDENCIES`，可用的子任务包括：

1. **`build_graphs`** - 图构建
2. **`transformation`** - 图转换
3. **`feat_training`** - Embedding训练
4. **`feat_inference`** - Embedding推理
5. **`graph_preprocessing`** - 图预处理
6. **`gnn_training`** - GNN训练
7. **`evaluation`** - 评估
8. **`tracing`** - 溯源（可选）

### 示例

#### 只重新训练GNN模型：
```bash
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=gnn_training
```

这会：
- ✅ 重新执行：`gnn_training` 和 `evaluation`（因为evaluation依赖gnn_training）
- ❌ 跳过：`build_graphs`, `transformation`, `feat_training`, `feat_inference`, `graph_preprocessing`

#### 只重新进行图预处理：
```bash
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=graph_preprocessing
```

这会：
- ✅ 重新执行：`graph_preprocessing`, `gnn_training`, `evaluation`
- ❌ 跳过：`build_graphs`, `transformation`, `feat_training`, `feat_inference`

#### 只重新生成embedding：
```bash
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=feat_training
```

这会：
- ✅ 重新执行：`feat_training`, `feat_inference`, `graph_preprocessing`, `gnn_training`, `evaluation`
- ❌ 跳过：`build_graphs`, `transformation`

#### 强制重启多个子任务（用逗号分隔）：
```bash
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=gnn_training,evaluation
```

### 依赖关系说明

当使用 `--force_restart` 时，系统会自动处理依赖关系：

- **向下传播**：如果重启某个任务，它的所有下游依赖任务也会被重启
  - 例如：重启 `feat_training` → 自动重启 `feat_inference`, `graph_preprocessing`, `gnn_training`, `evaluation`
  
- **不会向上传播**：重启某个任务不会影响它的上游任务
  - 例如：重启 `gnn_training` → 不会重启 `graph_preprocessing` 之前的任务

### 任务依赖链

```
build_graphs
  ↓
transformation
  ↓
feat_training
  ↓
feat_inference
  ↓
graph_preprocessing
  ↓
gnn_training
  ↓
evaluation
  ↓
tracing
```

## 方法2：删除任务的 finished 文件

每个任务完成后会在其 `_task_path` 目录下创建一个 `done.txt` 文件。删除这个文件可以强制该任务重新执行。

### 查找任务路径

任务路径通常在：
```
artifacts/<task>/<dataset>/<subtask>/<hash>/
```

例如：
- `artifacts/preprocessing/CADETS_E3/build_graphs/<hash>/done.txt`
- `artifacts/featurization/CADETS_E3/feat_training/<hash>/done.txt`
- `artifacts/detection/gnn_training/<hash>/CADETS_E3/done.txt`

### 删除 finished 文件

```bash
# 删除特定任务的finished文件
rm artifacts/detection/gnn_training/*/CADETS_E3/done.txt

# 或者删除整个任务目录（会重新执行该任务）
rm -rf artifacts/detection/gnn_training/*/CADETS_E3/
```

## 方法3：使用 `--restart_from_scratch`

这会创建一个全新的任务路径（使用随机hash），完全隔离于之前的运行：

```bash
python pidsmaker/main.py veloxplug1 CADETS_E3 --restart_from_scratch
```

**注意**：这会重新执行所有任务，但不会覆盖之前的结果（因为路径不同）。

## 实际应用场景

### 场景1：只调整训练超参数
```bash
# 修改了 lr, num_epochs 等参数
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=gnn_training
```

### 场景2：只调整decoder架构
```bash
# 修改了 decoder.architecture_str
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=gnn_training
```

### 场景3：只重新评估
```bash
# 想用不同的评估方法重新评估
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=evaluation
```

### 场景4：调整图预处理参数
```bash
# 修改了 batch_size 等参数
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=graph_preprocessing
```

### 场景5：调整embedding参数
```bash
# 修改了 emb_dim 等参数
python pidsmaker/main.py veloxplug1 CADETS_E3 --force_restart=feat_training
```

## 注意事项

1. **依赖传播**：重启某个任务会自动重启其下游依赖任务
2. **不会覆盖**：使用 `--force_restart` 会覆盖相同配置的旧结果
3. **配置不变**：如果配置参数没有变化，即使强制重启，结果应该是一样的
4. **路径查找**：任务路径基于配置参数的hash生成，相同配置会使用相同路径

## 查看哪些任务会被重启

运行时会输出哪些任务需要重启的信息。你也可以在代码中查看：

```python
# 在代码中查看
should_restart = update_task_paths_to_restart(cfg)
for task, restart in should_restart.items():
    if restart:
        print(f"{task}: 需要重启")
```

## 总结

- ✅ **推荐使用** `--force_restart` 参数，简单直接
- ✅ **灵活控制** 可以指定单个或多个子任务
- ✅ **自动处理依赖** 系统会自动处理任务依赖关系
- ✅ **节省时间** 只重新执行需要的任务，避免重复计算

