#pragma once

#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/base/Vector.h>

namespace tidy_fusion::core {

class TotalVariationFactor : public gtsam::NoiseModelFactor1<gtsam::Vector2> {
 public:
  TotalVariationFactor(const gtsam::SharedNoiseModel& noise_model,
                       gtsam::Key tau_key,
                       double lambda);

  gtsam::Vector evaluateError(const gtsam::Vector2& tau,
                              boost::optional<gtsam::Matrix&> H = boost::none) const override;

 private:
  double lambda_ = 1.0;
};

}  // namespace tidy_fusion::core
