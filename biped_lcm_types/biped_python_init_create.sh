#!/bin/bash

# 设置目标目录
#TARGET_DIR="biped_lcm_types"
TARGET_DIR="./"
rm -rf ./__init__.py

# 检查目标目录是否存在
if [ ! -d "$TARGET_DIR" ]; then
  echo "目录 $TARGET_DIR 不存在。"
  exit 1
fi

# 清空或创建 __init__.py 文件
INIT_FILE="$TARGET_DIR/__init__.py"
> "$INIT_FILE"  # 清空文件内容，如果文件不存在则创建

# 写入初始注释（可选）
echo "# 自动生成的 __init__.py 文件" >> "$INIT_FILE"
echo "# 此文件由脚本生成，请勿手动修改。" >> "$INIT_FILE"
echo "" >> "$INIT_FILE"

# 查找所有 .py 文件并处理
find "$TARGET_DIR" -type f -name "*.py" | while read -r file; do
  # 获取文件名（不包括路径）
  filename=$(basename "$file")
  
  # 排除 __init__.py 自身
  if [ "$filename" == "__init__.py" ]; then
    continue
  fi

  # 提取模块名（去掉 .py 后缀）
  module_name="${filename%.py}"

  # 计算相对导入路径
  # 这里假设当前脚本与 TARGET_DIR 在同一级目录，否则需要调整相对路径
  # 使用 Python 的 os.path.relpath 可以更准确地计算相对路径，但在纯 Shell 脚本中较复杂
  # 这里简单假设 TARGET_DIR 是包的根目录
  import_path="$TARGET_DIR.$module_name"

  # 写入导入语句到 __init__.py
  echo "from biped_lcm_types.python.$module_name import $module_name" >> "$INIT_FILE"
done
echo "__all__ = [" >> "$INIT_FILE"
# 可选：如果需要导出特定的符号，可以取消下面的注释并修改
# echo "" >> "$INIT_FILE"
# echo "__all__ = [" >> "$INIT_FILE"
find "$TARGET_DIR" -type f -name "*.py" | while read -r file; do
  filename=$(basename "$file")
  if [ "$filename" == "__init__.py" ]; then
    continue
  fi
  module_name="${filename%.py}"
  echo "    '$module_name'," >> "$INIT_FILE"
done
echo "]" >> "$INIT_FILE"
cp ./setup.py.txt ./setup.py
touch  ./python/__init__.py
echo "__init__.py 已生成。"

echo "开始创建biped_lcm_types包"
mkdir biped_lcm_types
cp -r ./__init__.py ./biped_lcm_types/
cp -r ./python ./biped_lcm_types/
cp -r ./lcmtypes ./biped_lcm_types/
pip3 install .

