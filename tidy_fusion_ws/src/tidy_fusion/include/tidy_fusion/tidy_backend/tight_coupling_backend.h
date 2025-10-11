#pragma once

#include "tidy_fusion/tidy_core/observability_analyzer.h"
#include "tidy_fusion/tidy_core/state.h"
#include "tidy_fusion/tidy_core/tau_scheduler.h"

#include <gtsam/geometry/Point3.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <memory>
#include <set>
#include <type_traits>
#include <vector>

namespace tidy_fusion::backend {

struct BackendConfig {
  int max_iterations = 10;
  int tau_update_interval = 2;
};

class TightCouplingBackend {
 public:
  TightCouplingBackend();

  void SetConfig(const BackendConfig& config);
  void SetObservabilityAnalyzer(std::shared_ptr<core::ObservabilityAnalyzer> analyzer);
  void SetTauScheduler(std::shared_ptr<core::TauScheduler> scheduler);

  void AddFactor(const gtsam::NonlinearFactor::shared_ptr& factor);
  template <typename ValueType>
  void AddInitialValue(gtsam::Key key, const ValueType& value) {
    if (initial_values_.exists(key)) {
      initial_values_.update(key, value);
    } else {
      initial_values_.insert(key, value);

      if constexpr (std::is_same_v<ValueType, gtsam::Pose3>) {
        pose_keys_.insert(key);
      } else if constexpr (std::is_same_v<ValueType, gtsam::Vector2>) {
        tau_keys_.insert(key);
        if (observability_analyzer_) {
          observability_analyzer_->SetTauKeys(std::vector<gtsam::Key>(tau_keys_.begin(), tau_keys_.end()));
        }
      } else if constexpr (std::is_same_v<ValueType, gtsam::Vector3>) {
        velocity_keys_.insert(key);
      } else if constexpr (std::is_same_v<ValueType, gtsam::imuBias::ConstantBias>) {
        bias_keys_.insert(key);
      } else if constexpr (std::is_same_v<ValueType, gtsam::Point3>) {
        landmark_keys_.insert(key);
      }
    }
  }
  void RunOptimization();

  [[nodiscard]] const gtsam::NonlinearFactorGraph& Graph() const;
  [[nodiscard]] const gtsam::Values& InitialValues() const;
  [[nodiscard]] const std::set<gtsam::Key>& TauKeys() const { return tau_keys_; }

 private:
  void OptimizePosesFixedTau();
  void OptimizeTauFixedPoses();
  bool CheckConvergence(int iteration) const;

  BackendConfig config_{};
  gtsam::NonlinearFactorGraph graph_;
  gtsam::Values initial_values_;
  std::shared_ptr<core::ObservabilityAnalyzer> observability_analyzer_;
  std::shared_ptr<core::TauScheduler> tau_scheduler_;
  std::set<gtsam::Key> pose_keys_;
  std::set<gtsam::Key> velocity_keys_;
  std::set<gtsam::Key> bias_keys_;
  std::set<gtsam::Key> tau_keys_;
  std::set<gtsam::Key> landmark_keys_;
  mutable double last_tau_update_norm_ = 0.0;
};

}  // namespace tidy_fusion::backend
