# TiDy-Fusion 项目完善建议

## 后端图优化
- **添加初始位姿先验**：`tidy_fusion_node.cpp` 在 `PointCloudCallback` 中为每帧创建新的位姿并直接加入图，但从未对第一帧施加 `PriorFactor` 约束，导致整个图缺少参考框架，优化会漂移甚至在求解器中出现自由度。【F:tidy_fusion_ws/src/tidy_fusion/src/nodes/tidy_fusion_node.cpp†L201-L236】建议在插入首个位姿时添加单位姿态先验并设置合理协方差。
- **区分姿态/τ变量的优化阶段**：当前 `OptimizeTauFixedPoses` 会对整张图再线性化一次，但图中仍含有位姿和路标因子；考虑为 τ 创建独立子图或使用参数遮罩（如 GTSAM 的 `Values::filter`），减少重复优化并提升稳定性。【F:tidy_fusion_ws/src/tidy_fusion/src/tidy_backend/tight_coupling_backend.cpp†L47-L94】
- **改进观测信息评估**：`ObservabilityAnalyzer` 仅对第一个 τ key 求边缘信息，无法处理多传感器或多时间片场景。【F:tidy_fusion_ws/src/tidy_fusion/src/tidy_core/observability_analyzer.cpp†L9-L35】应遍历所有 τ 变量并构建完整的信息子块，再计算分数。

## 前端感知模块
- **完善 LiDAR 去畸变模型**：目前对所有点统一使用帧间平均速度进行补偿，未考虑点云行列或时间戳，易在剧烈运动中残留畸变。【F:tidy_fusion_ws/src/tidy_fusion/src/tidy_lidar/lidar_frontend.cpp†L16-L86】建议结合 IMU 预积分或点级时间比例进行插值。
- **改进视觉路标管理**：视觉前端对每个关键点都假设固定深度并立即生成新路标，缺乏与已有地图的关联，容易产生严重尺度误差。【F:tidy_fusion_ws/src/tidy_fusion/src/nodes/tidy_fusion_node.cpp†L237-L287】可引入特征跟踪与三角化流程，并维护路标的生命周期与重复观测。

## 回环检测
- **加入候选验证步骤**：`LoopManager` 直接依据描述子得分选择回环，缺少姿态一致性验证与重复检测抑制。【F:tidy_fusion_ws/src/tidy_fusion/src/tidy_loop/loop_manager.cpp†L12-L80】建议结合 RANSAC 或 PnP 验证，并对融合权重进行自适应调节。

## 系统集成
- **强化 ROS 数据流**：节点当前未发布/记录校正后的点云或关键帧，也未提供服务接口触发地图保存。可补充 TF 发布、关键帧消息以及调试话题，方便与其它模块联调。
- **补充单元与集成测试**：为核心模块（如 τ 因子、可观测性门控）编写离线测试，确保数学推导在实现中得到验证，并降低未来重构风险。
