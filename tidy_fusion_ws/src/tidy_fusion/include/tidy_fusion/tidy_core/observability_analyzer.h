#pragma once

#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/Values.h>
#include <Eigen/Dense>
#include <mutex>
#include <vector>

namespace tidy_fusion::core {

class ObservabilityAnalyzer {
 public:
  ObservabilityAnalyzer();

  void Update(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& values);
  void SetAlpha(double alpha);
  void SetTauKeys(const std::vector<gtsam::Key>& tau_keys);
  [[nodiscard]] Eigen::MatrixXd FisherInfoTau() const;
  [[nodiscard]] double ObservabilityScore() const;

 private:
  Eigen::MatrixXd fisher_info_tau_;
  double obs_score_ema_ = 0.0;
  double alpha_ = 0.7;
  std::vector<gtsam::Key> tau_keys_;
  mutable std::mutex mutex_;
};

}  // namespace tidy_fusion::core
