# Docker GPU 故障排查指南

## 问题：`nvidia-smi: Failed to initialize NVML: Unknown Error`

这个错误表示Docker容器无法访问GPU。以下是诊断和修复步骤。

## 什么情况下会出现这个问题？

### 常见场景

#### 1. **首次使用Docker GPU支持**
- 新安装的Docker环境，还没有安装NVIDIA Container Toolkit
- 从零开始配置GPU容器环境
- **触发条件**：Docker已安装，但未配置GPU运行时

#### 2. **系统升级后**
- 系统更新（如Ubuntu更新）后，Docker配置可能丢失
- NVIDIA驱动更新后，需要重新配置Container Toolkit
- Docker服务重启后配置未生效
- **触发条件**：系统更新、驱动更新、Docker服务重启

#### 3. **Docker Compose配置问题**
- 使用旧版本的Docker Compose（V1），不支持新的GPU配置语法
- `compose-pidsmaker.yml` 中的GPU配置格式不正确
- 容器启动时未正确传递GPU设备
- **触发条件**：配置错误、版本不兼容

#### 4. **容器启动方式错误**
- 使用 `docker run` 启动容器，但未添加 `--gpus all` 参数
- 使用 `docker-compose`（旧版本）而不是 `docker compose`（V2）
- 容器在安装NVIDIA Container Toolkit之前就已经启动
- **触发条件**：启动命令不正确、容器已存在

#### 5. **权限和配置问题**
- Docker daemon的 `/etc/docker/daemon.json` 配置缺失或错误
- `nvidia-ctk runtime configure` 命令未执行或执行失败
- Docker服务未重启，配置未生效
- **触发条件**：配置文件缺失、配置命令未执行、服务未重启

#### 6. **环境迁移**
- 从一台机器迁移到另一台机器，新机器未配置GPU支持
- 从虚拟机迁移到物理机，或反之
- 更换了操作系统或Docker版本
- **触发条件**：环境变化、系统迁移

#### 7. **Docker服务异常**
- Docker服务异常停止后重启，配置丢失
- Docker daemon配置被意外修改
- 多个Docker版本冲突
- **触发条件**：服务异常、配置被修改、版本冲突

### 根本原因

这个错误的根本原因是：**容器无法访问主机的NVIDIA驱动和设备**。

具体来说：
1. **NVML (NVIDIA Management Library)** 是NVIDIA驱动提供的管理接口
2. 容器内需要访问主机的NVIDIA驱动才能使用GPU
3. 如果没有正确配置，容器无法访问这些资源，导致NVML初始化失败

### 触发条件总结

| 场景 | 触发条件 | 概率 |
|------|---------|------|
| 首次配置 | 未安装NVIDIA Container Toolkit | ⭐⭐⭐⭐⭐ |
| 系统更新 | 更新后配置丢失 | ⭐⭐⭐ |
| 配置错误 | Docker Compose配置不正确 | ⭐⭐⭐ |
| 启动方式 | 使用错误的启动命令 | ⭐⭐ |
| 服务未重启 | 配置后未重启Docker | ⭐⭐⭐⭐ |
| 环境迁移 | 新环境未配置 | ⭐⭐⭐ |

### 如何判断是哪种情况？

快速诊断流程：

```bash
# 1. 检查主机GPU是否正常
nvidia-smi
# ✅ 正常 → 问题在Docker配置
# ❌ 失败 → 问题在NVIDIA驱动

# 2. 检查NVIDIA Container Toolkit
dpkg -l | grep nvidia-container-toolkit
# ✅ 已安装 → 检查配置
# ❌ 未安装 → 需要安装

# 3. 检查Docker配置
cat /etc/docker/daemon.json
# ✅ 有nvidia配置 → 检查容器启动方式
# ❌ 无配置 → 需要配置runtime

# 4. 检查容器启动方式
docker compose ps
# ✅ 使用compose → 检查compose配置
# ❌ 使用docker run → 检查是否添加--gpus参数
```

## 诊断步骤

### 1. 检查主机上的GPU是否可用

在**主机**（不是容器内）运行：

```bash
nvidia-smi
```

如果主机上也无法运行，说明是NVIDIA驱动问题，需要先修复驱动。

### 2. 检查NVIDIA Container Toolkit是否安装

在**主机**上运行：

```bash
# 检查是否安装
dpkg -l | grep nvidia-container-toolkit

# 或者
which nvidia-container-runtime
```

如果没有安装，需要安装NVIDIA Container Toolkit。

### 3. 检查Docker daemon配置

在**主机**上检查Docker daemon配置：

```bash
# 检查Docker daemon配置
cat /etc/docker/daemon.json
```

应该包含类似以下内容：

```json
{
    "runtimes": {
        "nvidia": {
            "path": "nvidia-container-runtime",
            "runtimeArgs": []
        }
    }
}
```

### 4. 检查容器启动方式

确认容器是通过 `docker compose` 启动的，而不是直接使用 `docker run`。

## 解决方案

### 方案1：安装/重新配置NVIDIA Container Toolkit

在**主机**上执行：

```bash
# 1. 添加NVIDIA包仓库
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

# 2. 更新并安装
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 3. 配置Docker runtime
sudo nvidia-ctk runtime configure --runtime=docker

# 4. 重启Docker服务
sudo systemctl restart docker
```

### 方案2：重新启动容器

如果NVIDIA Container Toolkit已安装，尝试重新启动容器：

```bash
# 停止容器
docker compose -f compose-pidsmaker.yml down

# 重新启动
docker compose -f compose-pidsmaker.yml up -d

# 进入容器
docker compose -f compose-pidsmaker.yml exec pids bash
```

### 方案3：使用 `--gpus` 标志（如果使用docker run）

如果直接使用 `docker run`，需要添加GPU标志：

```bash
docker run --gpus all -it your_image bash
```

但**推荐使用docker compose**，因为它已经配置好了。

### 方案4：检查Docker Compose版本

确保使用Docker Compose V2（`docker compose`）而不是旧版本（`docker-compose`）：

```bash
# 检查版本
docker compose version

# 应该显示 v2.x.x
```

如果使用的是旧版本，需要升级或使用 `docker compose` 命令。

### 方案5：验证GPU访问

在容器内运行以下命令验证：

```bash
# 在容器内
nvidia-smi

# 或者
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.device_count())"
```

## 快速检查清单

在**主机**上运行以下命令进行快速诊断：

```bash
# 1. 检查NVIDIA驱动
nvidia-smi

# 2. 检查NVIDIA Container Toolkit
dpkg -l | grep nvidia-container-toolkit

# 3. 检查Docker daemon配置
cat /etc/docker/daemon.json | grep -i nvidia

# 4. 检查Docker运行时
docker info | grep -i runtime

# 5. 测试nvidia runtime
docker run --rm --gpus all nvidia/cuda:11.7.0-base-ubuntu22.04 nvidia-smi
```

如果第5步成功，说明Docker GPU配置正确，问题可能在容器配置上。

## 常见问题

### Q: 为什么容器内看不到GPU？

A: 可能的原因：
1. NVIDIA Container Toolkit未安装
2. Docker daemon未配置nvidia runtime
3. 容器启动时未传递GPU设备
4. 权限问题

### Q: 已经安装了NVIDIA Container Toolkit，还是不行？

A: 尝试：
1. 重启Docker服务：`sudo systemctl restart docker`
2. 重新配置runtime：`sudo nvidia-ctk runtime configure --runtime=docker`
3. 重新构建并启动容器

### Q: 如何确认容器有GPU访问权限？

A: 在容器内运行：
```bash
nvidia-smi
python -c "import torch; print(torch.cuda.is_available())"
```

## 验证修复

修复后，在容器内应该能够：

```bash
# 1. 运行nvidia-smi
nvidia-smi
# 应该显示GPU信息，而不是错误

# 2. 在Python中检查CUDA
python -c "import torch; print('CUDA available:', torch.cuda.is_available()); print('GPU count:', torch.cuda.device_count())"
# 应该输出: CUDA available: True, GPU count: <你的GPU数量>
```

## 参考

- [NVIDIA Container Toolkit文档](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html)
- [Docker GPU支持文档](https://docs.docker.com/config/containers/resource_constraints/#gpu)


