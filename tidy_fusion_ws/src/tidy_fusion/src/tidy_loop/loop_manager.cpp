#include "tidy_fusion/tidy_loop/loop_manager.h"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>

namespace tidy_fusion::loop {

LoopManager::LoopManager(core::ConsistencyWeightConfig weight_config, LoopManagerConfig loop_config)
    : weight_helper_(core::ConsistencyWeight(std::move(weight_config))),
      config_(loop_config),
      matcher_(cv::NORM_HAMMING, false) {}

void LoopManager::AddDescriptor(size_t id, const MultiModalDescriptor& descriptor) {
  database_.emplace_back(id, descriptor);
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
    if (!VerifyCandidate(query, descriptor, inlier_ratio)) {
      continue;
    }

    LoopCandidate candidate;
    candidate.id = id;
    candidate.visual_score = visual_score;
    candidate.geometric_score = geometric_score;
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
                                  double& inlier_ratio) const {
  inlier_ratio = 0.0;
  if (query.visual_descriptor.empty() || candidate.visual_descriptor.empty()) {
    return false;
  }
  if (query.keypoints.empty() || candidate.keypoints.empty()) {
    return false;
  }
  if ((query.position - candidate.position).norm() > config_.max_position_distance) {
    return false;
  }

  std::vector<std::vector<cv::DMatch>> knn_matches;
  matcher_.knnMatch(query.visual_descriptor, candidate.visual_descriptor, knn_matches, 2);
  std::vector<cv::Point2f> pts_query;
  std::vector<cv::Point2f> pts_candidate;
  pts_query.reserve(knn_matches.size());
  pts_candidate.reserve(knn_matches.size());

  const double ratio_threshold = 0.75;
  for (const auto& knn : knn_matches) {
    if (knn.size() < 2) {
      continue;
    }
    if (knn[0].distance >= ratio_threshold * knn[1].distance) {
      continue;
    }
    const auto& kp_query = query.keypoints[knn[0].queryIdx];
    const auto& kp_candidate = candidate.keypoints[knn[0].trainIdx];
    pts_query.emplace_back(kp_query.pt);
    pts_candidate.emplace_back(kp_candidate.pt);
  }

  if (pts_query.size() < static_cast<size_t>(config_.verification_min_inliers)) {
    return false;
  }

  cv::Mat inlier_mask;
  cv::findFundamentalMat(pts_query, pts_candidate, cv::RANSAC, 3.0, 0.99, inlier_mask);
  if (inlier_mask.empty()) {
    return false;
  }

  int inliers = 0;
  for (int i = 0; i < inlier_mask.rows; ++i) {
    if (inlier_mask.at<unsigned char>(i)) {
      ++inliers;
    }
  }

  if (inliers < config_.verification_min_inliers) {
    return false;
  }

  inlier_ratio = static_cast<double>(inliers) / static_cast<double>(pts_query.size());
  return inlier_ratio >= config_.verification_inlier_ratio;
}

}  // namespace tidy_fusion::loop
