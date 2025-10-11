#pragma once

#include <Eigen/Dense>
#include <array>
#include <vector>

namespace tidy_fusion::core {

constexpr int kPoseSize = 7;          // [x, y, z, qx, qy, qz, qw]
constexpr int kSpeedBiasSize = 9;     // [vx, vy, vz, bax, bay, baz, bgx, bgy, bgz]
constexpr int kTauSize = 2;           // [tau_lidar, tau_camera]

struct SystemState {
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Quaterniond orientation = Eigen::Quaterniond::Identity();
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  Eigen::Vector3d accel_bias = Eigen::Vector3d::Zero();
  Eigen::Vector3d gyro_bias = Eigen::Vector3d::Zero();
  std::array<double, kTauSize> tau{0.0, 0.0};

  [[nodiscard]] Eigen::VectorXd ToVector() const;
  void FromVector(const Eigen::VectorXd& state_vector);
};

struct StateHistoryEntry {
  double timestamp = 0.0;
  SystemState state;
};

using StateHistory = std::vector<StateHistoryEntry>;

}  // namespace tidy_fusion::core
