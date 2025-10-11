#include "tidy_fusion/tidy_core/observability_analyzer.h"

#include <algorithm>
#include <gtsam/nonlinear/Marginals.h>

namespace tidy_fusion::core {

ObservabilityAnalyzer::ObservabilityAnalyzer() : fisher_info_tau_(Eigen::MatrixXd::Zero(2, 2)) {}

void ObservabilityAnalyzer::Update(const gtsam::NonlinearFactorGraph& graph, const gtsam::Values& values) {
  std::scoped_lock lock(mutex_);
  if (tau_keys_.empty()) {
    fisher_info_tau_.setZero();
    return;
  }

  try {
    gtsam::Marginals marginals(graph, values);
    std::vector<Eigen::MatrixXd> info_blocks;
    info_blocks.reserve(tau_keys_.size());
    size_t total_dim = 0;

    for (gtsam::Key key : tau_keys_) {
      Eigen::MatrixXd block = marginals.marginalInformation(key);
      if (block.size() == 0) {
        continue;
      }
      total_dim += static_cast<size_t>(block.rows());
      info_blocks.push_back(block);
    }

    fisher_info_tau_ = Eigen::MatrixXd::Zero(total_dim, total_dim);
    size_t offset = 0;
    for (const auto& block : info_blocks) {
      const size_t dim = static_cast<size_t>(block.rows());
      fisher_info_tau_.block(offset, offset, dim, dim) = block;
      offset += dim;
    }
  } catch (const std::exception&) {
    fisher_info_tau_.setZero();
  }

  const int dim = static_cast<int>(fisher_info_tau_.rows());
  double obs_score = dim > 0 ? fisher_info_tau_.trace() / static_cast<double>(dim) : 0.0;
  obs_score_ema_ = alpha_ * obs_score + (1.0 - alpha_) * obs_score_ema_;
}

void ObservabilityAnalyzer::SetAlpha(double alpha) {
  std::scoped_lock lock(mutex_);
  alpha_ = std::clamp(alpha, 0.0, 1.0);
}

void ObservabilityAnalyzer::SetTauKeys(const std::vector<gtsam::Key>& tau_keys) {
  std::scoped_lock lock(mutex_);
  tau_keys_ = tau_keys;
}

Eigen::MatrixXd ObservabilityAnalyzer::FisherInfoTau() const {
  std::scoped_lock lock(mutex_);
  return fisher_info_tau_;
}

double ObservabilityAnalyzer::ObservabilityScore() const {
  std::scoped_lock lock(mutex_);
  return obs_score_ema_;
}

}  // namespace tidy_fusion::core
