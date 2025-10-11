#include "tidy_fusion/tidy_backend/tight_coupling_backend.h"

#include <algorithm>
#include <gtsam/base/GenericValue.h>
#include <gtsam/nonlinear/LevenbergMarquardtOptimizer.h>
#include <gtsam/nonlinear/NonlinearFactorGraph.h>
#include <gtsam/nonlinear/PriorFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/slam/PriorFactor.h>

namespace tidy_fusion::backend {

TightCouplingBackend::TightCouplingBackend() = default;

void TightCouplingBackend::SetConfig(const BackendConfig& config) { config_ = config; }

void TightCouplingBackend::SetObservabilityAnalyzer(std::shared_ptr<core::ObservabilityAnalyzer> analyzer) {
  observability_analyzer_ = std::move(analyzer);
}

void TightCouplingBackend::SetTauScheduler(std::shared_ptr<core::TauScheduler> scheduler) {
  tau_scheduler_ = std::move(scheduler);
}

void TightCouplingBackend::AddFactor(const gtsam::NonlinearFactor::shared_ptr& factor) {
  graph_.add(factor);
}

void TightCouplingBackend::RunOptimization() {
  for (int iteration = 0; iteration < config_.max_iterations; ++iteration) {
    OptimizePosesFixedTau();
    if ((iteration + 1) % config_.tau_update_interval == 0) {
      OptimizeTauFixedPoses();
    }
    if (CheckConvergence(iteration)) {
      break;
    }
  }
}

const gtsam::NonlinearFactorGraph& TightCouplingBackend::Graph() const { return graph_; }

const gtsam::Values& TightCouplingBackend::InitialValues() const { return initial_values_; }

void TightCouplingBackend::OptimizePosesFixedTau() {
  if (graph_.empty()) {
    return;
  }
  gtsam::NonlinearFactorGraph pose_graph = graph_;
  for (gtsam::Key tau_key : tau_keys_) {
    const gtsam::Vector2& tau_value = initial_values_.at<gtsam::Vector2>(tau_key);
    auto prior = boost::make_shared<gtsam::PriorFactor<gtsam::Vector2>>(tau_key, tau_value,
                                                                       gtsam::noiseModel::Constrained::All(2));
    pose_graph.add(prior);
  }

  gtsam::LevenbergMarquardtParams params;
  gtsam::LevenbergMarquardtOptimizer optimizer(pose_graph, initial_values_, params);
  initial_values_ = optimizer.optimize();
}

void TightCouplingBackend::OptimizeTauFixedPoses() {
  if (tau_keys_.empty()) {
    return;
  }

  gtsam::NonlinearFactorGraph tau_graph = graph_;
  for (gtsam::Key pose_key : pose_keys_) {
    const gtsam::Pose3& pose_value = initial_values_.at<gtsam::Pose3>(pose_key);
    auto prior = boost::make_shared<gtsam::PriorFactor<gtsam::Pose3>>(pose_key, pose_value,
                                                                      gtsam::noiseModel::Constrained::All(gtsam::Pose3::dimension));
    tau_graph.add(prior);
  }

  gtsam::LevenbergMarquardtParams params;
  gtsam::LevenbergMarquardtOptimizer optimizer(tau_graph, initial_values_, params);
  gtsam::Values optimized = optimizer.optimize();

  double weight = 1.0;
  if (observability_analyzer_) {
    observability_analyzer_->Update(graph_, optimized);
    weight = tau_scheduler_ ? tau_scheduler_->ComputeGateWeight(observability_analyzer_->ObservabilityScore()) : 1.0;
  }

  weight = std::clamp(weight, 0.0, 1.0);
  last_tau_update_norm_ = 0.0;
  for (gtsam::Key tau_key : tau_keys_) {
    const gtsam::Vector2& current_tau = initial_values_.at<gtsam::Vector2>(tau_key);
    const gtsam::Vector2& optimized_tau = optimized.at<gtsam::Vector2>(tau_key);
    gtsam::Vector2 delta = optimized_tau - current_tau;
    last_tau_update_norm_ = std::max(last_tau_update_norm_, delta.norm() * weight);
    gtsam::Vector2 updated = current_tau + weight * delta;
    initial_values_.update(tau_key, updated);
  }

  if (observability_analyzer_) {
    observability_analyzer_->Update(graph_, initial_values_);
  }
}

bool TightCouplingBackend::CheckConvergence(int /*iteration*/) const {
  return last_tau_update_norm_ < 1e-5;
}

}  // namespace tidy_fusion::backend
