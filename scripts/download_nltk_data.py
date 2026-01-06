#!/usr/bin/env python
"""
NLTK 数据下载辅助脚本
支持多种网络环境下的下载方式
"""
import os
import sys
import argparse

def download_with_proxy():
    """使用代理下载"""
    proxy = os.environ.get("HTTP_PROXY") or os.environ.get("HTTPS_PROXY")
    if proxy:
        print(f"使用代理: {proxy}")
    else:
        print("未设置代理，使用默认网络")
    
    try:
        import nltk
        nltk.download("punkt", quiet=False)
        print("✓ NLTK punkt 数据下载成功！")
        return True
    except Exception as e:
        print(f"✗ 下载失败: {e}")
        return False

def download_manual_instructions():
    """提供手动下载说明"""
    print("\n=== 手动下载 NLTK punkt 数据的方法 ===\n")
    
    print("方法 1: 使用 Python 直接下载")
    print("  python -c \"import nltk; nltk.download('punkt')\"")
    print()
    
    print("方法 2: 使用代理下载")
    print("  export HTTP_PROXY=http://your-proxy:port")
    print("  export HTTPS_PROXY=http://your-proxy:port")
    print("  python -c \"import nltk; nltk.download('punkt')\"")
    print()
    
    print("方法 3: 手动下载并放置文件")
    print("  1. 从 https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt.zip 下载")
    print("  2. 解压到 ~/nltk_data/tokenizers/punkt/ 目录")
    print("  3. 或者设置 NLTK_DATA 环境变量指向数据目录")
    print()
    
    print("方法 4: 使用国内镜像（如果有）")
    print("  可以尝试使用镜像站点下载")
    print()

def check_nltk_data():
    """检查 NLTK 数据是否存在"""
    try:
        import nltk
        nltk.data.find("tokenizers/punkt")
        print("✓ NLTK punkt 数据已存在")
        print(f"  数据路径: {nltk.data.find('tokenizers/punkt')}")
        return True
    except LookupError:
        print("✗ NLTK punkt 数据不存在")
        return False
    except ImportError:
        print("✗ NLTK 未安装")
        return False

def main():
    parser = argparse.ArgumentParser(description="NLTK 数据下载辅助工具")
    parser.add_argument("--check", action="store_true", help="检查数据是否存在")
    parser.add_argument("--download", action="store_true", help="尝试下载数据")
    parser.add_argument("--help-manual", action="store_true", help="显示手动下载说明")
    
    args = parser.parse_args()
    
    if args.check:
        check_nltk_data()
    elif args.help_manual:
        download_manual_instructions()
    elif args.download:
        if not check_nltk_data():
            download_with_proxy()
    else:
        # 默认行为：先检查，不存在则尝试下载
        if not check_nltk_data():
            print("\n尝试下载...")
            if not download_with_proxy():
                print("\n自动下载失败，请查看手动下载说明：")
                download_manual_instructions()

if __name__ == "__main__":
    main()

