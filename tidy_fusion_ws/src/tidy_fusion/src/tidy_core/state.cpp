#include "tidy_fusion/tidy_core/state.h"

namespace tidy_fusion::core {

Eigen::VectorXd SystemState::ToVector() const {
  Eigen::VectorXd vector(kPoseSize + kSpeedBiasSize + kTauSize);
  vector.segment<3>(0) = position;
  vector.segment<4>(3) = Eigen::Vector4d(orientation.x(), orientation.y(), orientation.z(), orientation.w());
  vector.segment<3>(7) = velocity;
  vector.segment<3>(10) = accel_bias;
  vector.segment<3>(13) = gyro_bias;
  vector.segment<2>(16) = Eigen::Map<const Eigen::Vector2d>(tau.data());
  return vector;
}

void SystemState::FromVector(const Eigen::VectorXd& state_vector) {
  if (state_vector.size() < kPoseSize + kSpeedBiasSize + kTauSize) {
    return;
  }
  position = state_vector.segment<3>(0);
  orientation = Eigen::Quaterniond(state_vector.segment<4>(3)).normalized();
  velocity = state_vector.segment<3>(7);
  accel_bias = state_vector.segment<3>(10);
  gyro_bias = state_vector.segment<3>(13);
  Eigen::Vector2d tau_vector = state_vector.segment<2>(16);
  tau[0] = tau_vector.x();
  tau[1] = tau_vector.y();
}

}  // namespace tidy_fusion::core
