#include "tidy_fusion/tidy_core/factors/factor_lidar_plane_tau.h"

#include <gtsam/base/numericalDerivative.h>

namespace tidy_fusion::core {

LidarPlaneTauFactor::LidarPlaneTauFactor(const gtsam::SharedNoiseModel& noise_model,
                                         gtsam::Key pose_key,
                                         gtsam::Key tau_key,
                                         const Eigen::Vector3d& point_body,
                                         const Eigen::Vector3d& plane_normal,
                                         double plane_d,
                                         const Eigen::Vector3d& linear_velocity,
                                         const Eigen::Vector3d& angular_velocity,
                                         double relative_time)
    : gtsam::NoiseModelFactor2<gtsam::Pose3, gtsam::Vector2>(noise_model, pose_key, tau_key),
      point_body_(point_body),
      plane_normal_(plane_normal.normalized()),
      plane_d_(plane_d),
      linear_velocity_(linear_velocity),
      angular_velocity_(angular_velocity),
      relative_time_(relative_time) {}

gtsam::Vector LidarPlaneTauFactor::evaluateError(const gtsam::Pose3& pose,
                                                  const gtsam::Vector2& tau,
                                                  boost::optional<gtsam::Matrix&> H1,
                                                  boost::optional<gtsam::Matrix&> H2) const {
  gtsam::Vector1 error;
  error(0) = ComputeResidual(pose, tau);

  if (H1) {
    auto f = [this](const gtsam::Pose3& pose_, const gtsam::Vector2& tau_) {
      gtsam::Vector1 e;
      e(0) = ComputeResidual(pose_, tau_);
      return e;
    };
    *H1 = gtsam::numericalDerivative21<gtsam::Vector1, gtsam::Pose3, gtsam::Vector2>(f, pose, tau);
  }

  if (H2) {
    auto f = [this](const gtsam::Pose3& pose_, const gtsam::Vector2& tau_) {
      gtsam::Vector1 e;
      e(0) = ComputeResidual(pose_, tau_);
      return e;
    };
    *H2 = gtsam::numericalDerivative22<gtsam::Vector1, gtsam::Pose3, gtsam::Vector2>(f, pose, tau);
  }

  return error;
}

double LidarPlaneTauFactor::ComputeResidual(const gtsam::Pose3& pose, const gtsam::Vector2& tau) const {
  const double compensated_dt = relative_time_ + tau(0);
  gtsam::Rot3 rotation_delta = gtsam::Rot3::Expmap(angular_velocity_ * compensated_dt);
  gtsam::Rot3 rotation = pose.rotation() * rotation_delta;
  gtsam::Point3 translation = pose.translation() + gtsam::Point3(linear_velocity_ * compensated_dt);

  gtsam::Point3 body_point(point_body_);
  gtsam::Point3 point_world = rotation.rotate(body_point) + translation;

  Eigen::Vector3d point_vector(point_world.x(), point_world.y(), point_world.z());
  return plane_normal_.dot(point_vector) + plane_d_;
}

}  // namespace tidy_fusion::core
