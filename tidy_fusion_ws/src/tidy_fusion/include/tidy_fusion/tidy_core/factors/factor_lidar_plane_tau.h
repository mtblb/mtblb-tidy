#pragma once

#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/nonlinear/Values.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/base/Vector.h>

#include <Eigen/Dense>

namespace tidy_fusion::core {

class LidarPlaneTauFactor : public gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector2> {
 public:
  LidarPlaneTauFactor(const gtsam::SharedNoiseModel& noise_model,
                      gtsam::Key pose_key,
                      gtsam::Key tau_key,
                      const Eigen::Vector3d& point_body,
                      const Eigen::Vector3d& plane_normal,
                      double plane_d,
                      const Eigen::Vector3d& linear_velocity,
                      const Eigen::Vector3d& angular_velocity,
                      double relative_time);

  gtsam::Vector evaluateError(const gtsam::Pose3& pose,
                              const gtsam::Vector2& tau,
                              boost::optional<gtsam::Matrix&> H1 = boost::none,
                              boost::optional<gtsam::Matrix&> H2 = boost::none) const override;

 private:
  double ComputeResidual(const gtsam::Pose3& pose, const gtsam::Vector2& tau) const;

  Eigen::Vector3d point_body_;
  Eigen::Vector3d plane_normal_;
  double plane_d_;
  Eigen::Vector3d linear_velocity_;
  Eigen::Vector3d angular_velocity_;
  double relative_time_;
};

}  // namespace tidy_fusion::core
