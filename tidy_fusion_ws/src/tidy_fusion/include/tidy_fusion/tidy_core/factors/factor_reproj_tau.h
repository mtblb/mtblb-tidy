#pragma once

#include <gtsam/nonlinear/NonlinearFactor.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/geometry/Point3.h>
#include <gtsam/base/Vector.h>

#include <Eigen/Dense>

namespace tidy_fusion::core {

class VisionReprojectionTauFactor
    : public gtsam::NoiseModelFactor3<gtsam::Pose3, gtsam::Point3, gtsam::Vector2> {
 public:
  VisionReprojectionTauFactor(const gtsam::SharedNoiseModel& noise_model,
                              gtsam::Key pose_key,
                              gtsam::Key landmark_key,
                              gtsam::Key tau_key,
                              const Eigen::Vector2d& measurement,
                              const Eigen::Matrix3d& intrinsics,
                              const Eigen::Vector3d& linear_velocity,
                              const Eigen::Vector3d& angular_velocity,
                              double relative_time);

  gtsam::Vector evaluateError(const gtsam::Pose3& pose,
                              const gtsam::Point3& landmark,
                              const gtsam::Vector2& tau,
                              boost::optional<gtsam::Matrix&> H1 = boost::none,
                              boost::optional<gtsam::Matrix&> H2 = boost::none,
                              boost::optional<gtsam::Matrix&> H3 = boost::none) const override;

 private:
  Eigen::Vector2d Project(const gtsam::Pose3& pose,
                          const gtsam::Point3& landmark,
                          const gtsam::Vector2& tau) const;

  Eigen::Vector2d measurement_;
  Eigen::Matrix3d intrinsics_;
  Eigen::Vector3d linear_velocity_;
  Eigen::Vector3d angular_velocity_;
  double relative_time_;
};

}  // namespace tidy_fusion::core
