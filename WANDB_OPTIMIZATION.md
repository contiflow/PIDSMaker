# WandB 上传优化指南

## 概述

为了加快运行速度，减少 wandb 上传的数据量，我们添加了多个配置选项来控制 wandb 的上传行为。

## 优化内容

### 1. 配置选项（`detection.evaluation.wandb`）

在配置文件中可以设置以下选项：

```yaml
detection:
  evaluation:
    wandb:
      upload_images: False  # 是否上传评估图片（scores, ADP, discrimination曲线）
      upload_images_only_best: True  # 如果upload_images=True，是否只上传最佳epoch的图片
      upload_key_metrics_only: True  # 是否只上传关键指标（而不是所有stats）
```

#### 选项说明

- **`upload_images`** (默认: `True`)
  - `True`: 上传所有评估图片（每个epoch的scores_img, adp_img, seen_scores_img, discrim_img）
  - `False`: 不上传任何图片，显著减少上传数据量
  - **影响**: 图片文件通常很大（每个几MB），禁用后可以大幅减少上传时间

- **`upload_images_only_best`** (默认: `False`)
  - `True`: 只上传最佳epoch的图片（需要`upload_images=True`）
  - `False`: 上传所有epoch的图片
  - **影响**: 如果训练12个epoch，可以节省11/12的图片上传时间

- **`upload_key_metrics_only`** (默认: `False`)
  - `True`: 只上传关键指标：`adp_score`, `discrimination`, `precision`, `recall`, `fscore`, `epoch`, `val_score`, `test_loss`, `val_loss`
  - `False`: 上传所有stats（包括每个攻击的tps、discrim_tp等详细信息）
  - **影响**: 减少每个epoch上传的数据量，加快同步速度

### 2. WandB 同步设置优化

在 `main.py` 中，我们配置了 wandb 的同步设置以减少系统开销：

```python
wandb.Settings(
    _disable_stats=True,  # 禁用系统统计信息收集
    _disable_meta=True,   # 禁用元数据收集
    sync_tensorboard=False,  # 禁用TensorBoard同步
)
```

这些设置会：
- 减少系统资源监控开销
- 减少元数据收集和上传
- 加快wandb同步速度

## 使用示例

### 示例1：最快速度（推荐用于快速实验）

```yaml
detection:
  evaluation:
    wandb:
      upload_images: False  # 不上传图片
      upload_key_metrics_only: True  # 只上传关键指标
```

**效果**：
- 不上传任何图片（节省最多时间）
- 只上传关键性能指标
- 适合快速迭代和调参

### 示例2：平衡模式（推荐用于正式实验）

```yaml
detection:
  evaluation:
    wandb:
      upload_images: True
      upload_images_only_best: True  # 只上传最佳epoch的图片
      upload_key_metrics_only: True  # 只上传关键指标
```

**效果**：
- 保留最佳epoch的可视化结果
- 减少上传数据量
- 平衡速度和可视化需求

### 示例3：完整上传（默认，用于最终结果）

```yaml
detection:
  evaluation:
    wandb:
      upload_images: True
      upload_images_only_best: False
      upload_key_metrics_only: False
```

**效果**：
- 上传所有epoch的图片和完整stats
- 适合最终结果分析和报告

## 性能对比

假设训练12个epoch，每个图片约2MB：

| 配置 | 图片上传 | Stats上传 | 预计节省时间 |
|------|---------|----------|------------|
| 默认（全部上传） | 12 epochs × 4 images × 2MB = 96MB | 完整stats | 基准 |
| 只上传最佳epoch | 1 epoch × 4 images × 2MB = 8MB | 完整stats | ~90%图片上传时间 |
| 禁用图片上传 | 0MB | 完整stats | ~95%图片上传时间 |
| 禁用图片+关键指标 | 0MB | 关键指标（~10%数据量） | ~95%+上传时间 |

## 关键指标列表

当 `upload_key_metrics_only: True` 时，只上传以下指标：

- `adp_score` - Average Detection Precision
- `discrimination` - Discrimination score
- `precision` - Precision
- `recall` - Recall
- `fscore` - F1 Score
- `epoch` - Epoch number
- `val_score` - Validation score
- `test_loss` - Test loss
- `val_loss` - Validation loss

其他指标（如每个攻击的tps、discrim_tp等）不会上传，但会保存在本地文件中。

## 注意事项

1. **本地文件不受影响**：所有stats和图片仍然会保存在本地 `artifacts/` 目录中，只是不上传到wandb
2. **最佳epoch判断**：`upload_images_only_best` 基于 `best_model_selection` 配置（`best_adp` 或 `best_discrimination`）
3. **向后兼容**：如果不设置这些选项，默认行为与之前相同（全部上传）

## 配置文件位置

在 `veloxplug1.yml` 中已添加优化配置：

```yaml
detection:
  evaluation:
    wandb:
      upload_images: False
      upload_images_only_best: True
      upload_key_metrics_only: True
```

可以根据需要调整这些设置。

## 验证优化效果

运行后可以观察：

1. **wandb同步速度**：应该明显加快
2. **网络使用**：上传数据量显著减少
3. **运行时间**：整体运行时间减少（特别是网络较慢时）

可以通过wandb界面查看实际上传的数据量，对比优化前后的差异。

