#include "tidy_fusion/tidy_core/consistency_weight.h"

#include <algorithm>
#include <cmath>

namespace tidy_fusion::core {

ConsistencyWeight::ConsistencyWeight(ConsistencyWeightConfig config) : config_(config) {}

double ConsistencyWeight::ComputeSceneComplexity(double geometric_complexity,
                                                 double visual_complexity,
                                                 double motion_complexity) const {
  constexpr double kGeoWeight = 0.4;
  constexpr double kVisWeight = 0.3;
  constexpr double kMotionWeight = 0.3;
  return kGeoWeight * geometric_complexity + kVisWeight * visual_complexity +
         kMotionWeight * motion_complexity;
}

std::pair<double, double> ConsistencyWeight::ComputeAdaptiveWeights(double scene_complexity) const {
  if (!config_.enabled) {
    return {config_.beta, 1.0 - config_.beta};
  }

  double sigmoid_value = 1.0 / (1.0 + std::exp(-config_.k * (scene_complexity - config_.s0)));
  double w_geometry = config_.beta + (1.0 - config_.beta) * sigmoid_value;
  w_geometry = std::clamp(w_geometry, config_.min_weight, config_.max_weight);
  double w_visual = std::clamp(1.0 - w_geometry, config_.min_weight, config_.max_weight);
  return {w_geometry, w_visual};
}

}  // namespace tidy_fusion::core
