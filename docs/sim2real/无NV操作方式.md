无NVIDIA GPU看这边（没有显卡的话直接看这一节就行）
1.克隆代码，拷贝并加载镜像
git clone <your-repo-url> lite_humanoid_controller
cd lite_humanoid_controller
xz -dc extras/humanoid_x11.tar.xz | docker load
docker images humanoid_x11:gpu
2.启动容器
xhost +local:docker

docker run -it --rm --name humanoid \
  --network host \
  -e DISPLAY="$DISPLAY" \
  -v /tmp/.X11-unix:/tmp/.X11-unix:rw \
  -v "$(pwd)":/ws/ \
  -w /ws \
  humanoid_x11:gpu \
  /bin/bash
3.编译
cd /ws/third_party/biped_lcm_types
./make_types.sh

cd /ws/build
cmake .. && make -j"$(nproc)"

补充：上面的 `/ws/third_party/biped_lcm_types` 是 `lite_humanoid_controller` 工程里的路径。当前仓库根目录下的 `biped_lcm_types/` 也有对应的 LCM 类型定义和 `make_types.sh`；如果用当前仓库这份内容做编译输入，需要把路径按实际挂载位置改成 `/ws/biped_lcm_types`，或者把它放到外部控制器工程期望的 `third_party/biped_lcm_types` 位置。
