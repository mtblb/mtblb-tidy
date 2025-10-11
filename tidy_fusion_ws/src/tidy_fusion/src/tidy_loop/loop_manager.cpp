#include "tidy_fusion/tidy_loop/loop_manager.h"

#include <algorithm>
#include <cmath>

namespace tidy_fusion::loop {

LoopManager::LoopManager(core::ConsistencyWeightConfig weight_config, LoopManagerConfig loop_config)
    : weight_helper_(core::ConsistencyWeight(std::move(weight_config))),
      config_(loop_config),
      matcher_(cv::NORM_HAMMING, true) {}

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

    LoopCandidate candidate;
    candidate.id = id;
    candidate.visual_score = visual_score;
    candidate.geometric_score = geometric_score;
    candidate.fused_score = fused_score;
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

}  // namespace tidy_fusion::loop
