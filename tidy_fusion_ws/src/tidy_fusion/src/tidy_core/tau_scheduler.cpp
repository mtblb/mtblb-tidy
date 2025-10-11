#include "tidy_fusion/tidy_core/tau_scheduler.h"

#include <algorithm>

namespace tidy_fusion::core {

TauScheduler::TauScheduler(TauSchedulerConfig config) : config_(config) {}

double TauScheduler::ComputeGateWeight(double observability_score) const {
  if (!config_.enabled) {
    return 1.0;
  }

  if (observability_score <= config_.low_threshold) {
    return 0.0;
  }
  if (observability_score >= config_.high_threshold) {
    return 1.0;
  }

  double range = config_.high_threshold - config_.low_threshold;
  if (range <= 1e-6) {
    return 1.0;
  }

  double normalized = (observability_score - config_.low_threshold) / range;
  return std::clamp(normalized, 0.0, 1.0);
}

}  // namespace tidy_fusion::core
