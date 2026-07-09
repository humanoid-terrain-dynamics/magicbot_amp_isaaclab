#!/bin/bash
# sudo apt install clang-format cmake-format 
# cmake-format, apt install cmake-format
{ find . -maxdepth 1 -name "CMakeLists.txt"; find ./ -name "CMakeLists.txt"; } | xargs cmake-format -c ./.cmake-format.py -i
{ find ./ -name "*.cmake"; } | xargs cmake-format -c ./.cmake-format.py -i
echo "cmake-format done"