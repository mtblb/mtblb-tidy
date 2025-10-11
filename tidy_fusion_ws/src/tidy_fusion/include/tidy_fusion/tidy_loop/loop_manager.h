#pragma once

#include "tidy_fusion/tidy_core/consistency_weight.h"

#include <Eigen/Dense>
#include <cstdint>
#include <gtsam/geometry/Pose3.h>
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
  double inlier_ratio = 0.0;
  size_t inlier_count = 0;
  double reprojection_error = 0.0;
  bool has_relative_pose = false;
  gtsam::Pose3 relative_pose = gtsam::Pose3::identity();
};

struct MultiModalDescriptor {
  cv::Mat visual_descriptor;
  Eigen::MatrixXd scan_context;
  double timestamp = 0.0;
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  std::vector<cv::KeyPoint> keypoints;
  std::vector<int64_t> landmark_ids;
  std::vector<Eigen::Vector3d> landmark_positions;
  gtsam::Pose3 pose = gtsam::Pose3::identity();
};

struct LoopManagerConfig {
  bool enable = true;
  double threshold = 0.35;
  double min_time_difference = 5.0;
  double verification_inlier_ratio = 0.3;
  int verification_min_inliers = 15;
  double max_position_distance = 50.0;
};

class LoopManager {
 public:
  LoopManager(core::ConsistencyWeightConfig weight_config = {}, LoopManagerConfig loop_config = {});

  void AddDescriptor(size_t id, const MultiModalDescriptor& descriptor);
  std::vector<LoopCandidate> DetectLoops(const MultiModalDescriptor& query);
  void SetCameraIntrinsics(const Eigen::Matrix3d& intrinsics);

 private:
  double ComputeSceneComplexity(const MultiModalDescriptor& query) const;
  double ComputeVisualScore(const cv::Mat& lhs, const cv::Mat& rhs) const;
  double ComputeGeometricScore(const Eigen::MatrixXd& lhs, const Eigen::MatrixXd& rhs) const;
  bool VerifyCandidate(const MultiModalDescriptor& query,
                       const MultiModalDescriptor& candidate,
                       double& inlier_ratio,
                       size_t& inlier_count,
                       gtsam::Pose3& relative_pose,
                       double& reprojection_error) const;

  core::ConsistencyWeight weight_helper_;
  LoopManagerConfig config_;
  mutable cv::BFMatcher matcher_;
  std::vector<std::pair<size_t, MultiModalDescriptor>> database_;
  Eigen::Matrix3d camera_intrinsics_ = Eigen::Matrix3d::Identity();
  bool has_intrinsics_ = false;
};

}  // namespace tidy_fusion::loop
