#include "tidy_fusion/tidy_core/factors/factor_reproj_tau.h"

#include <gtsam/base/numericalDerivative.h>

#include <cmath>

namespace tidy_fusion::core {

VisionReprojectionTauFactor::VisionReprojectionTauFactor(
    const gtsam::SharedNoiseModel& noise_model,
    gtsam::Key pose_key,
    gtsam::Key landmark_key,
    gtsam::Key tau_key,
    const Eigen::Vector2d& measurement,
    const Eigen::Matrix3d& intrinsics,
    const Eigen::Vector3d& linear_velocity,
    const Eigen::Vector3d& angular_velocity,
    double relative_time)
    : gtsam::NoiseModelFactor3<gtsam::Pose3, gtsam::Point3, gtsam::Vector2>(noise_model,
                                                                            pose_key,
                                                                            landmark_key,
                                                                            tau_key),
      measurement_(measurement),
      intrinsics_(intrinsics),
      linear_velocity_(linear_velocity),
      angular_velocity_(angular_velocity),
      relative_time_(relative_time) {}

gtsam::Vector VisionReprojectionTauFactor::evaluateError(const gtsam::Pose3& pose,
                                                          const gtsam::Point3& landmark,
                                                          const gtsam::Vector2& tau,
                                                          boost::optional<gtsam::Matrix&> H1,
                                                          boost::optional<gtsam::Matrix&> H2,
                                                          boost::optional<gtsam::Matrix&> H3) const {
  Eigen::Vector2d predicted = Project(pose, landmark, tau);
  gtsam::Vector2 error;
  error << predicted.x() - measurement_.x(), predicted.y() - measurement_.y();

  if (H1) {
    auto f = [this](const gtsam::Pose3& pose_, const gtsam::Point3& landmark_, const gtsam::Vector2& tau_) {
      Eigen::Vector2d proj = Project(pose_, landmark_, tau_);
      gtsam::Vector2 err;
      err << proj.x() - measurement_.x(), proj.y() - measurement_.y();
      return err;
    };
    *H1 = gtsam::numericalDerivative31<gtsam::Vector2, gtsam::Pose3, gtsam::Point3, gtsam::Vector2>(f, pose, landmark, tau);
  }

  if (H2) {
    auto f = [this](const gtsam::Pose3& pose_, const gtsam::Point3& landmark_, const gtsam::Vector2& tau_) {
      Eigen::Vector2d proj = Project(pose_, landmark_, tau_);
      gtsam::Vector2 err;
      err << proj.x() - measurement_.x(), proj.y() - measurement_.y();
      return err;
    };
    *H2 = gtsam::numericalDerivative32<gtsam::Vector2, gtsam::Pose3, gtsam::Point3, gtsam::Vector2>(f, pose, landmark, tau);
  }

  if (H3) {
    auto f = [this](const gtsam::Pose3& pose_, const gtsam::Point3& landmark_, const gtsam::Vector2& tau_) {
      Eigen::Vector2d proj = Project(pose_, landmark_, tau_);
      gtsam::Vector2 err;
      err << proj.x() - measurement_.x(), proj.y() - measurement_.y();
      return err;
    };
    *H3 = gtsam::numericalDerivative33<gtsam::Vector2, gtsam::Pose3, gtsam::Point3, gtsam::Vector2>(f, pose, landmark, tau);
  }

  return error;
}

Eigen::Vector2d VisionReprojectionTauFactor::Project(const gtsam::Pose3& pose,
                                                     const gtsam::Point3& landmark,
                                                     const gtsam::Vector2& tau) const {
  const double compensated_dt = relative_time_ + tau(1);
  gtsam::Rot3 rotation_delta = gtsam::Rot3::Expmap(angular_velocity_ * compensated_dt);
  gtsam::Rot3 rotation = pose.rotation() * rotation_delta;
  gtsam::Point3 translation = pose.translation() + gtsam::Point3(linear_velocity_ * compensated_dt);

  Eigen::Matrix3d R = rotation.matrix();
  Eigen::Vector3d t(translation.x(), translation.y(), translation.z());
  Eigen::Vector3d landmark_vec(landmark.x(), landmark.y(), landmark.z());
  Eigen::Vector3d point = R.transpose() * (landmark_vec - t);

  Eigen::Vector3d projected = intrinsics_ * point;
  if (std::abs(projected.z()) < 1e-6) {
    projected.z() = 1e-6;
  }
  return Eigen::Vector2d(projected.x() / projected.z(), projected.y() / projected.z());
}

}  // namespace tidy_fusion::core
