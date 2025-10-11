#pragma once

#include "tidy_fusion/tidy_core/consistency_weight.h"

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <ros/time.h>
#include <vector>

namespace tidy_fusion::loop {

struct LoopCandidate {
  size_t id = 0;
  double fused_score = 0.0;
  double visual_score = 0.0;
  double geometric_score = 0.0;
};

struct MultiModalDescriptor {
  cv::Mat visual_descriptor;
  Eigen::MatrixXd scan_context;
  double timestamp = 0.0;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
};

struct LoopManagerConfig {
  bool enable = true;
  double threshold = 0.35;
  double min_time_difference = 5.0;
};

class LoopManager {
 public:
  LoopManager(core::ConsistencyWeightConfig weight_config = {}, LoopManagerConfig loop_config = {});

  void AddDescriptor(size_t id, const MultiModalDescriptor& descriptor);
  std::vector<LoopCandidate> DetectLoops(const MultiModalDescriptor& query);

 private:
  double ComputeSceneComplexity(const MultiModalDescriptor& query) const;
  double ComputeVisualScore(const cv::Mat& lhs, const cv::Mat& rhs) const;
  double ComputeGeometricScore(const Eigen::MatrixXd& lhs, const Eigen::MatrixXd& rhs) const;

  core::ConsistencyWeight weight_helper_;
  LoopManagerConfig config_;
  mutable cv::BFMatcher matcher_;
  std::vector<std::pair<size_t, MultiModalDescriptor>> database_;
};

}  // namespace tidy_fusion::loop
