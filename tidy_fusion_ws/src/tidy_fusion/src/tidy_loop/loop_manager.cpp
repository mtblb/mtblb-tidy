#include "tidy_fusion/tidy_loop/loop_manager.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>

namespace tidy_fusion::loop {

LoopManager::LoopManager(core::ConsistencyWeightConfig weight_config, LoopManagerConfig loop_config)
    : weight_helper_(core::ConsistencyWeight(std::move(weight_config))),
      config_(loop_config),
      matcher_(cv::NORM_HAMMING, false) {}

void LoopManager::AddDescriptor(size_t id, const MultiModalDescriptor& descriptor) {
  database_.emplace_back(id, descriptor);
}

void LoopManager::SetCameraIntrinsics(const Eigen::Matrix3d& intrinsics) {
  camera_intrinsics_ = intrinsics;
  has_intrinsics_ = true;
}

std::vector<LoopCandidate> LoopManager::DetectLoops(const MultiModalDescriptor& query) {
  std::vector<LoopCandidate> candidates;
  if (!config_.enable || database_.empty()) {
    return candidates;
  }

  double scene_complexity = ComputeSceneComplexity(query);
  auto [w_geo, w_vis] = weight_helper_.ComputeAdaptiveWeights(scene_complexity);

  for (const auto& [id, descriptor] : database_) {
    if (std::abs(query.timestamp - descriptor.timestamp) < config_.min_time_difference) {
      continue;
    }

    double visual_score = ComputeVisualScore(query.visual_descriptor, descriptor.visual_descriptor);
    double geometric_score = ComputeGeometricScore(query.scan_context, descriptor.scan_context);
    double fused_score = w_vis * visual_score + w_geo * geometric_score;

    if (fused_score < config_.threshold) {
      continue;
    }

    double inlier_ratio = 0.0;
    size_t inlier_count = 0;
    gtsam::Pose3 relative_pose;
    double reprojection_error = 0.0;
    if (!VerifyCandidate(query, descriptor, inlier_ratio, inlier_count, relative_pose, reprojection_error)) {
      continue;
    }

    LoopCandidate candidate;
    candidate.id = id;
    candidate.visual_score = visual_score;
    candidate.geometric_score = geometric_score;
    candidate.inlier_ratio = inlier_ratio;
    candidate.inlier_count = inlier_count;
    candidate.reprojection_error = reprojection_error;
    candidate.has_relative_pose = true;
    candidate.relative_pose = relative_pose;
    candidate.fused_score = fused_score * inlier_ratio;
    candidates.push_back(candidate);
  }

  std::sort(candidates.begin(), candidates.end(), [](const LoopCandidate& lhs, const LoopCandidate& rhs) {
    return lhs.fused_score > rhs.fused_score;
  });
  return candidates;
}

double LoopManager::ComputeSceneComplexity(const MultiModalDescriptor& query) const {
  double geo_complexity = query.scan_context.size() > 0 ? query.scan_context.cwiseAbs().mean() : 0.0;
  double vis_complexity = static_cast<double>(query.visual_descriptor.rows);
  double motion_complexity = query.position.norm();
  return weight_helper_.ComputeSceneComplexity(geo_complexity, vis_complexity, motion_complexity);
}

double LoopManager::ComputeVisualScore(const cv::Mat& lhs, const cv::Mat& rhs) const {
  if (lhs.empty() || rhs.empty()) {
    return 0.0;
  }

  std::vector<cv::DMatch> matches;
  matcher_.match(lhs, rhs, matches);
  if (matches.empty()) {
    return 0.0;
  }

  double max_distance = 0.0;
  for (const auto& match : matches) {
    max_distance = std::max(max_distance, static_cast<double>(match.distance));
  }
  if (max_distance < 1e-6) {
    max_distance = 1.0;
  }

  double score = 0.0;
  for (const auto& match : matches) {
    score += 1.0 - static_cast<double>(match.distance) / max_distance;
  }
  return score / static_cast<double>(matches.size());
}

double LoopManager::ComputeGeometricScore(const Eigen::MatrixXd& lhs, const Eigen::MatrixXd& rhs) const {
  if (lhs.size() == 0 || rhs.size() == 0 || lhs.rows() != rhs.rows() || lhs.cols() != rhs.cols()) {
    return 0.0;
  }

  double numerator = (lhs.array() * rhs.array()).sum();
  double denom = std::sqrt(lhs.array().square().sum() * rhs.array().square().sum());
  if (denom < 1e-6) {
    return 0.0;
  }
  return numerator / denom;
}

bool LoopManager::VerifyCandidate(const MultiModalDescriptor& query,
                                  const MultiModalDescriptor& candidate,
                                  double& inlier_ratio,
                                  size_t& inlier_count,
                                  gtsam::Pose3& relative_pose,
                                  double& reprojection_error) const {
  inlier_ratio = 0.0;
  inlier_count = 0;
  reprojection_error = std::numeric_limits<double>::infinity();
  if (query.visual_descriptor.empty() || candidate.visual_descriptor.empty()) {
    return false;
  }
  if (query.keypoints.empty() || candidate.keypoints.empty()) {
    return false;
  }
  if ((query.position - candidate.position).norm() > config_.max_position_distance) {
    return false;
  }
  if (!has_intrinsics_) {
    return false;
  }
  if (candidate.landmark_ids.size() != candidate.keypoints.size() ||
      candidate.landmark_positions.size() != candidate.keypoints.size()) {
    return false;
  }

  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher_.knnMatch(query.visual_descriptor, candidate.visual_descriptor, knn_matches, 2);
  std::vector<cv::Point2f> pts_query;
  std::vector<cv::Point3f> pts_world;
  pts_query.reserve(knn_matches.size());

  const double ratio_threshold = 0.75;
  for (const auto& knn : knn_matches) {
    if (knn.size() < 2) {
      continue;
    }
    if (knn[0].distance >= ratio_threshold * knn[1].distance) {
      continue;
    }
    int candidate_idx = knn[0].trainIdx;
    if (candidate_idx < 0 || candidate_idx >= static_cast<int>(candidate.landmark_ids.size())) {
      continue;
    }
    int64_t landmark_id = candidate.landmark_ids[candidate_idx];
    if (landmark_id < 0) {
      continue;
    }
    const Eigen::Vector3d& landmark_world = candidate.landmark_positions[candidate_idx];
    if (!std::isfinite(landmark_world.x()) || !std::isfinite(landmark_world.y()) ||
        !std::isfinite(landmark_world.z())) {
      continue;
    }
    const auto& kp_query = query.keypoints[knn[0].queryIdx];
    pts_query.emplace_back(kp_query.pt);
    pts_world.emplace_back(static_cast<float>(landmark_world.x()), static_cast<float>(landmark_world.y()),
                          static_cast<float>(landmark_world.z()));
  }

  if (pts_world.size() < static_cast<size_t>(config_.verification_min_inliers)) {
    return false;
  }

  cv::Mat camera_matrix = cv::Mat::zeros(3, 3, CV_64F);
  camera_matrix.at<double>(0, 0) = camera_intrinsics_(0, 0);
  camera_matrix.at<double>(1, 1) = camera_intrinsics_(1, 1);
  camera_matrix.at<double>(0, 2) = camera_intrinsics_(0, 2);
  camera_matrix.at<double>(1, 2) = camera_intrinsics_(1, 2);
  camera_matrix.at<double>(2, 2) = 1.0;

  cv::Mat rvec, tvec;
  std::vector<int> inliers;
  bool success = cv::solvePnPRansac(pts_world, pts_query, camera_matrix, cv::Mat(), rvec, tvec, false, 100, 8.0, 0.99, inliers,
                                    cv::SOLVEPNP_EPNP);
  if (!success) {
    return false;
  }

  if (inliers.size() < static_cast<size_t>(config_.verification_min_inliers)) {
    return false;
  }

  inlier_count = inliers.size();
  inlier_ratio = static_cast<double>(inliers.size()) / static_cast<double>(pts_world.size());
  if (inlier_ratio < config_.verification_inlier_ratio) {
    return false;
  }

  std::vector<cv::Point3f> inlier_world;
  std::vector<cv::Point2f> inlier_pixels;
  inlier_world.reserve(inliers.size());
  inlier_pixels.reserve(inliers.size());
  for (int idx : inliers) {
    inlier_world.push_back(pts_world[idx]);
    inlier_pixels.push_back(pts_query[idx]);
  }

  std::vector<cv::Point2f> reprojected;
  cv::projectPoints(inlier_world, rvec, tvec, camera_matrix, cv::Mat(), reprojected);
  double total_error = 0.0;
  for (size_t i = 0; i < reprojected.size(); ++i) {
    total_error += cv::norm(reprojected[i] - inlier_pixels[i]);
  }
  reprojection_error = reprojected.empty() ? 0.0 : total_error / static_cast<double>(reprojected.size());

  cv::Mat Rcw;
  cv::Rodrigues(rvec, Rcw);
  cv::Mat Rwc = Rcw.t();
  cv::Mat twc = -Rwc * tvec;

  Eigen::Matrix3d Rwc_eigen;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      Rwc_eigen(r, c) = Rwc.at<double>(r, c);
    }
  }
  Eigen::Vector3d twc_eigen;
  for (int r = 0; r < 3; ++r) {
    twc_eigen(r) = twc.at<double>(r, 0);
  }

  gtsam::Pose3 query_pose(gtsam::Rot3(Rwc_eigen), gtsam::Point3(twc_eigen));
  relative_pose = candidate.pose.inverse() * query_pose;
  return true;
}

}  // namespace tidy_fusion::loop
