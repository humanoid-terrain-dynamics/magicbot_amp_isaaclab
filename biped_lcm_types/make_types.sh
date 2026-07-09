#!/bin/bash

GREEN='\033[0;32m'
NC='\033[0m' # No Color

echo -e "${GREEN} Starting LCM type generation...${NC}"

# Clean - 添加错误抑制，避免无匹配文件时报错
rm */*.jar 2>/dev/null
rm */*.java 2>/dev/null
rm */*.hpp 2>/dev/null
rm */*.class 2>/dev/null
rm */*.py 2>/dev/null
rm */*.pyc 2>/dev/null

# Make
# 使用 find 命令递归查找所有 .lcm 文件并处理
find src -name "*.lcm" | while read -r file; do
    lcm-gen -jxp "$file"
done

# ============================================================
# 清理 src/ 下 lcm-gen 可能生成的 __init__.py 文件
# 直接删除，不恢复 git 版本（保留用户可能的修改）
# ============================================================
echo -e "${GREEN} Cleaning up generated __init__.py in src/...${NC}"
find src -name "__init__.py" -delete 2>/dev/null

cp /usr/local/share/java/lcm.jar .
javac -cp lcm.jar */*.java  */*/*.java
jar cf my_types.jar */*.class */*/*.class
mkdir -p java
mv my_types.jar java
mv lcm.jar java

# ============================================================
# 动态整理生成的 hpp/py 文件到 cpp/ 和 python/ 目录下
# 自动发现所有 lcm-gen 生成的子目录，无需手动枚举
# ============================================================
mkdir -p cpp
mkdir -p python

# 移动顶层的 hpp/py 文件 (如果有的话，排除 dotfile 如 .cmake-format.py)
find . -maxdepth 1 -name "*.hpp" ! -name ".*" -exec mv {} cpp/ \;
find . -maxdepth 1 -name "*.py"  ! -name ".*" -exec mv {} python/ \;

# 遍历所有生成的子目录（排除 src、cpp、python、java、lcm-log2smat、__pycache__）
for dir in */; do
    # 去除末尾斜杠
    dir_name="${dir%/}"
    
    # 跳过不需要处理的目录
    case "$dir_name" in
        src|cpp|python|java|lcm-log2smat|__pycache__) continue ;;
    esac

    # 查找该目录下所有的 .hpp 文件（排除 dotfile）
    find "$dir_name" -name "*.hpp" ! -name ".*" | while read -r hpp_file; do
        # 获取相对路径，例如 magic/joint/Header.hpp
        rel_path="$hpp_file"
        # 目标路径 cpp/magic/joint/Header.hpp
        dest_dir="cpp/$(dirname "$rel_path")"
        mkdir -p "$dest_dir"
        mv "$hpp_file" "$dest_dir/"
    done

    # 查找该目录下所有的 .py 文件（排除 dotfile）
    find "$dir_name" -name "*.py" ! -name ".*" | while read -r py_file; do
        rel_path="$py_file"
        dest_dir="python/$(dirname "$rel_path")"
        mkdir -p "$dest_dir"
        mv "$py_file" "$dest_dir/"
    done
done

# # 收集 class 文件列表
rm -f file_list.txt 2>/dev/null
ls */*.class */*/*.class > file_list.txt

# ============================================================
# 清理中间生成的目录，只保留 cpp/、java/、python/、src/
# ============================================================
echo -e "${GREEN} Cleaning up intermediate generated directories...${NC}"
for dir in */; do
    dir_name="${dir%/}"
    case "$dir_name" in
        src|cpp|python|java|lcm-log2smat) continue ;;
        *) 
            echo "  Removing: $dir_name"
            rm -rf "$dir_name"
            ;;
    esac
done

echo -e "${GREEN} Done with LCM type generation${NC}"
echo -e "${GREEN} Final structure: src/ cpp/ java/ python/${NC}"
