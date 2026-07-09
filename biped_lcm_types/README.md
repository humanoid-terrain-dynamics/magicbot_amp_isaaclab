# biped_lcm_types

双足的LCM库

0. 安装lcm
参考https://github.com/lcm-proj/lcm 源码地址
https://lcm-proj.github.io/lcm/content/build-instructions.html#ubuntu-and-debian

1. 生成头文件
./make_types.sh

2. 配网
设置IP，本电脑设置为192.168.54.xxx段， xxx不要设置110和119的地址
ifconfig查询得到本电脑的在192.168.54.xxx段的IP，假设是enp2s0
./config_network_lcm.sh -I enp2s0（替换成你自己的）

3. 打开监测数据窗口
./launch_lcm_spy.sh

4. 安装本地的biped_lcm_types python库
```s
# 安装
./clean.sh
./make_types.sh
./biped_python_init_create.sh

# 安装情况测试
pip3 list|grep "biped_lcm_types"

# python测试
cd ~
python3
import biped_lcm_types

# 卸载
pip3 uninstall biped_lcm_types
```