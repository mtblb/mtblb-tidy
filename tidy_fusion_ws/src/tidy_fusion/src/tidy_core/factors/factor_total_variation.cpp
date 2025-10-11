#include "tidy_fusion/tidy_core/factors/factor_total_variation.h"

#include <Eigen/Dense>
#include <cmath>

namespace tidy_fusion::core {

TotalVariationFactor::TotalVariationFactor(const gtsam::SharedNoiseModel& noise_model,
                                           gtsam::Key tau_key,
                                           double lambda)
    : gtsam::NoiseModelFactor1<gtsam::Vector2>(noise_model, tau_key), lambda_(lambda) {}

gtsam::Vector TotalVariationFactor::evaluateError(const gtsam::Vector2& tau,
                                                   boost::optional<gtsam::Matrix&> H) const {
  const double norm = tau.norm();
  gtsam::Vector1 error;
  error(0) = std::sqrt(lambda_) * norm;

  if (H) {
    if (norm < 1e-6) {
      *H = gtsam::Matrix::Zero(1, 2);
    } else {
      Eigen::RowVector2d jac = std::sqrt(lambda_) * tau.transpose() / norm;
      *H = jac;
    }
  }
  return error;
}

}  // namespace tidy_fusion::core
