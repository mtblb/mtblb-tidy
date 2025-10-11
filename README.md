# TiDy-Fusion ROS Workspace

本仓库提供 TiDy-Fusion 多传感器 SLAM 系统的 ROS Catkin 工作空间，并根据蓝图实现了关键模块：时间偏移建模、前端预处理、紧耦合后端与多模态回环检测。代码以可编译的参考实现形式呈现，方便继续扩展算法细节或连接真实传感器。

## 目录结构

```
tidy_fusion_ws/
  src/
    tidy_fusion/
      CMakeLists.txt
      package.xml
      configs/
      launch/
      src/
        tidy_core/
        tidy_backend/
        tidy_lidar/
        tidy_vision/
        tidy_loop/
        nodes/
```

## 核心组件概览

- `tidy_core`
  - `state.h`：系统状态与历史记录管理。
  - `factors/`：实现 LiDAR 平面-时间偏移因子、视觉重投影-时间偏移因子以及总变差正则化。
  - `observability_analyzer` 与 `tau_scheduler`：基于 Fisher 信息的可观测性评分与自适应门控。
  - `consistency_weight`：双域一致性权重自适应策略。
- `tidy_lidar`
  - `LidarFrontend`：点云去畸变、距离过滤、平面提取与 Scan Context 构建。
- `tidy_vision`
  - `VisionFrontend`：ORB 特征提取、描述子计算以及时间偏移补偿。
- `tidy_loop`
  - `LoopManager`：多模态回环候选检索、权重融合与阈值判定，并基于带鲁棒性的 EPnP-RANSAC 求取候选帧间的相对位姿约束。
- `tidy_backend`
  - `TightCouplingBackend`：交替优化位姿与时间偏移，结合可观测性门控与正则化。
- `nodes/tidy_fusion_node.cpp`
  - 完整的 ROS 节点，订阅 IMU、LiDAR、相机话题，执行 IMU 预积分与紧耦合图优化，驱动前端处理、回环检测与里程计发布。

## 配置与运行

1. 在 `tidy_fusion_ws` 目录下执行构建：
   ```bash
   catkin_make
   ```
2. Source 工作空间并启动示例节点：
   ```bash
   source devel/setup.bash
   roslaunch tidy_fusion tidy_fusion.launch
   ```
3. `configs/tidy_fusion_default.yaml` 提供所有参数，包括时间偏移初值、IMU 噪声与偏置随机游走、前端配置、可观测性门控、回环阈值与 ROS 话题名称，可根据实际传感器进行调整。

该实现侧重于展示五大创新点的工程化落地，包含可运行的前端/后端管线与多模态回环逻辑，现已在闭环阶段融合 EPnP-RANSAC 估计的相对位姿，可作为集成真实数据与进一步优化的基础。
