#pragma once

#include <utility>

namespace tidy_fusion::core {

struct ConsistencyWeightConfig {
  bool enabled = true;
  double beta = 0.6;
  double k = 8.0;
  double s0 = 0.5;
  double min_weight = 0.1;
  double max_weight = 0.9;
};

class ConsistencyWeight {
 public:
  explicit ConsistencyWeight(ConsistencyWeightConfig config = {});

  double ComputeSceneComplexity(double geometric_complexity,
                                double visual_complexity,
                                double motion_complexity) const;
  std::pair<double, double> ComputeAdaptiveWeights(double scene_complexity) const;

 private:
  ConsistencyWeightConfig config_;
};

}  // namespace tidy_fusion::core
