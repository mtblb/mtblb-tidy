#pragma once

namespace tidy_fusion::core {

struct TauSchedulerConfig {
  bool enabled = true;
  double low_threshold = 0.3;
  double high_threshold = 0.7;
};

class TauScheduler {
 public:
  explicit TauScheduler(TauSchedulerConfig config = {});

  double ComputeGateWeight(double observability_score) const;

 private:
  TauSchedulerConfig config_;
};

}  // namespace tidy_fusion::core
