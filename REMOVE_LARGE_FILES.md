# 移除大文件指南

## 问题
GitHub 拒绝推送包含大文件的提交：
- `plugin/random-seq/cadets_e3_10.jsonl` - 103.88 MB（超过 100MB 硬限制）
- `plugin/random-seq/clearscope_e3_10.jsonl` - 77.43 MB（超过 50MB 推荐限制）

## 解决方案

### 方案1：使用 git filter-repo（推荐）

```bash
# 1. 安装 git-filter-repo（如果未安装）
pip install git-filter-repo

# 2. 从 Git 历史中移除大文件
git filter-repo --path plugin/random-seq/cadets_e3_10.jsonl --invert-paths
git filter-repo --path plugin/random-seq/clearscope_e3_10.jsonl --invert-paths

# 3. 强制推送（注意：这会重写历史）
git push origin devs --force
```

### 方案2：使用 git filter-branch（如果 filter-repo 不可用）

```bash
# 从所有提交中移除文件
git filter-branch --force --index-filter \
  "git rm --cached --ignore-unmatch plugin/random-seq/cadets_e3_10.jsonl plugin/random-seq/clearscope_e3_10.jsonl" \
  --prune-empty --tag-name-filter cat -- --all

# 清理引用
git for-each-ref --format="%(refname)" refs/original/ | xargs -n 1 git update-ref -d

# 强制推送
git push origin devs --force
```

### 方案3：使用 BFG Repo-Cleaner（最快）

```bash
# 1. 下载 BFG（如果未安装）
# wget https://repo1.maven.org/maven2/com/madgag/bfg/1.14.0/bfg-1.14.0.jar

# 2. 移除大文件
java -jar bfg.jar --strip-blobs-bigger-than 50M

# 3. 清理
git reflog expire --expire=now --all && git gc --prune=now --aggressive

# 4. 强制推送
git push origin devs --force
```

## 推荐步骤（使用 git filter-repo）

```bash
# 1. 确保已添加到 .gitignore（已完成）
# plugin/random-seq/*.jsonl 已在 .gitignore 中

# 2. 从 Git 历史中移除文件
cd /home/gaojb/PIDSMaker
git filter-repo --path plugin/random-seq/cadets_e3_10.jsonl --invert-paths
git filter-repo --path plugin/random-seq/clearscope_e3_10.jsonl --invert-paths

# 3. 验证文件已从历史中移除
git log --all -- plugin/random-seq/cadets_e3_10.jsonl
git log --all -- plugin/random-seq/clearscope_e3_10.jsonl
# 应该没有输出

# 4. 强制推送
git push origin devs --force
```

## 注意事项

⚠️ **警告**：这些操作会重写 Git 历史！

1. **备份**：在操作前确保有备份
2. **协作**：如果其他人也在使用这个分支，需要通知他们：
   ```bash
   # 其他开发者需要：
   git fetch origin
   git reset --hard origin/devs
   ```
3. **本地文件**：这些操作不会删除本地文件，只是从 Git 历史中移除
4. **替代方案**：如果这些文件需要版本控制，考虑使用 Git LFS

## 如果文件需要版本控制

如果这些文件确实需要版本控制，使用 Git LFS：

```bash
# 1. 安装 Git LFS
git lfs install

# 2. 跟踪大文件
git lfs track "plugin/random-seq/*.jsonl"

# 3. 添加 .gitattributes
git add .gitattributes

# 4. 提交并推送
git commit -m "Add large JSONL files to Git LFS"
git push origin devs
```

## 验证

推送后，检查文件大小：

```bash
# 检查仓库大小
git count-objects -vH

# 检查是否还有大文件
git rev-list --objects --all | git cat-file --batch-check='%(objecttype) %(objectname) %(objectsize) %(rest)' | awk '/^blob/ {print substr($0,6)}' | sort --numeric-sort --key=2 | tail -10
```

