#!/bin/bash
# 从 Git 历史中移除大文件的脚本

set -e

echo "⚠️  警告：此操作会重写 Git 历史！"
echo "请确保："
echo "1. 已备份重要数据"
echo "2. 已通知其他协作者"
echo "3. 已确认要移除以下文件："
echo "   - plugin/random-seq/cadets_e3_10.jsonl (103.88 MB)"
echo "   - plugin/random-seq/clearscope_e3_10.jsonl (77.43 MB)"
echo ""
read -p "继续？(yes/no): " confirm

if [ "$confirm" != "yes" ]; then
    echo "已取消操作"
    exit 1
fi

cd "$(dirname "$0")"

# 检查 git-filter-repo
if ! command -v git-filter-repo &> /dev/null; then
    if [ -f ~/.local/bin/git-filter-repo ]; then
        export PATH="$HOME/.local/bin:$PATH"
    else
        echo "错误：未找到 git-filter-repo"
        echo "请运行: pip install git-filter-repo"
        exit 1
    fi
fi

echo ""
echo "步骤 1: 从 Git 历史中移除 cadets_e3_10.jsonl..."
git filter-repo --path plugin/random-seq/cadets_e3_10.jsonl --invert-paths --force

echo ""
echo "步骤 2: 从 Git 历史中移除 clearscope_e3_10.jsonl..."
git filter-repo --path plugin/random-seq/clearscope_e3_10.jsonl --invert-paths --force

echo ""
echo "步骤 3: 验证文件已从历史中移除..."
if git log --all -- plugin/random-seq/cadets_e3_10.jsonl 2>/dev/null | grep -q .; then
    echo "⚠️  警告：cadets_e3_10.jsonl 仍在历史中"
else
    echo "✅ cadets_e3_10.jsonl 已从历史中移除"
fi

if git log --all -- plugin/random-seq/clearscope_e3_10.jsonl 2>/dev/null | grep -q .; then
    echo "⚠️  警告：clearscope_e3_10.jsonl 仍在历史中"
else
    echo "✅ clearscope_e3_10.jsonl 已从历史中移除"
fi

echo ""
echo "步骤 4: 检查仓库大小..."
git count-objects -vH

echo ""
echo "✅ 完成！"
echo ""
echo "下一步："
echo "1. 检查更改: git log --oneline -5"
echo "2. 强制推送: git push origin devs --force"
echo ""
echo "⚠️  注意：强制推送会重写远程历史，其他协作者需要："
echo "   git fetch origin"
echo "   git reset --hard origin/devs"

