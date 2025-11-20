# 快速修复大文件问题

## 问题
GitHub 拒绝推送，因为有两个大文件超过限制。

## 快速解决方案（使用 git filter-branch）

### 步骤 1: 从 Git 历史中移除大文件

```bash
cd /home/gaojb/PIDSMaker

# 从所有提交中移除这两个文件
git filter-branch --force --index-filter \
  "git rm --cached --ignore-unmatch plugin/random-seq/cadets_e3_10.jsonl plugin/random-seq/clearscope_e3_10.jsonl" \
  --prune-empty --tag-name-filter cat -- --all
```

### 步骤 2: 清理引用

```bash
# 删除备份引用
git for-each-ref --format="%(refname)" refs/original/ | xargs -n 1 git update-ref -d

# 清理和压缩
git reflog expire --expire=now --all
git gc --prune=now --aggressive
```

### 步骤 3: 验证

```bash
# 检查文件是否还在历史中（应该没有输出）
git log --all -- plugin/random-seq/cadets_e3_10.jsonl
git log --all -- plugin/random-seq/clearscope_e3_10.jsonl

# 检查仓库大小
git count-objects -vH
```

### 步骤 4: 强制推送

```bash
git push origin devs --force
```

## 注意事项

⚠️ **重要**：
1. 这会重写 Git 历史
2. 本地文件不会被删除（只是从 Git 中移除）
3. 其他协作者需要重新克隆或重置分支
4. 确保 `.gitignore` 已包含 `plugin/random-seq/*.jsonl`（已完成）

## 如果使用脚本

也可以运行我创建的脚本：

```bash
./remove_large_files.sh
```

脚本会引导你完成整个过程。

