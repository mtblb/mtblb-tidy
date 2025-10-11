#include "tidy_fusion/tidy_backend/tight_coupling_backend.h"
#include "tidy_fusion/tidy_core/factors/factor_lidar_plane_tau.h"
#include "tidy_fusion/tidy_core/factors/factor_reproj_tau.h"
#include "tidy_fusion/tidy_core/factors/factor_total_variation.h"
#include "tidy_fusion/tidy_core/observability_analyzer.h"
#include "tidy_fusion/tidy_core/tau_scheduler.h"
#include "tidy_fusion/tidy_lidar/lidar_frontend.h"
#include "tidy_fusion/tidy_loop/loop_manager.h"
#include "tidy_fusion/tidy_vision/vision_frontend.h"

#include <Eigen/Dense>
#include <boost/make_shared.hpp>
#include <gtsam/base/Vector.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/navigation/NavState.h>
#include <gtsam/navigation/PreintegrationCombinedParams.h>
#include <gtsam/noiseModel/Diagonal.h>
#include <gtsam/noiseModel/Isotropic.h>
#include <gtsam/slam/BetweenFactor.h>

#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/TransformStamped.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <ros/ros.h>
#include <sensor_msgs/Imu.h>
#include <sensor_msgs/PointCloud2.h>
#include <sensor_msgs/image_encodings.h>
#include <pcl_conversions/pcl_conversions.h>
#include <tf2_ros/transform_broadcaster.h>
#include <opencv2/features2d.hpp>

#include <algorithm>
#include <optional>
#include <memory>
#include <vector>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tidy_fusion::nodes {

class TidyFusionNode {
 public:
  explicit TidyFusionNode(const ros::NodeHandle& nh);
  void Spin();

 private:
  void LoadParameters();
  void PointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg);
  void ImageCallback(const sensor_msgs::ImageConstPtr& msg);
  void ImuCallback(const sensor_msgs::ImuConstPtr& msg);
  void PublishOdometry(const ros::Time& stamp, const gtsam::Pose3& pose);
  void PublishTf(const ros::Time& stamp, const gtsam::Pose3& pose);

  struct LandmarkInfo {
    gtsam::Key key = 0;
    Eigen::Vector3d position = Eigen::Vector3d::Zero();
    int observations = 0;
    cv::Mat descriptor;
    ros::Time last_seen;
  };

  ros::NodeHandle nh_;
  ros::Subscriber cloud_sub_;
  ros::Subscriber image_sub_;
  ros::Subscriber imu_sub_;
  ros::Publisher odom_pub_;
  ros::Publisher deskewed_cloud_pub_;
  ros::Publisher path_pub_;

  nav_msgs::Path path_msg_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_broadcaster_;

  backend::TightCouplingBackend backend_;
  std::shared_ptr<core::ObservabilityAnalyzer> analyzer_;
  std::shared_ptr<core::TauScheduler> tau_scheduler_;
  lidar::LidarFrontend lidar_frontend_;
  vision::VisionFrontend vision_frontend_;
  loop::LoopManager loop_manager_;

  Eigen::Vector3d body_velocity_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity_world_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d angular_velocity_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d last_accel_measurement_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d last_gyro_measurement_ = Eigen::Vector3d::Zero();
  ros::Time last_imu_stamp_;
  ros::Time last_lidar_stamp_;
  ros::Time last_pose_stamp_;

  gtsam::imuBias::ConstantBias imu_bias_;
  std::shared_ptr<gtsam::PreintegrationCombinedParams> imu_params_;
  std::unique_ptr<gtsam::PreintegratedCombinedMeasurements> imu_preintegrator_;
  double accel_noise_density_ = 0.1;
  double gyro_noise_density_ = 0.01;
  double accel_bias_rw_ = 1e-3;
  double gyro_bias_rw_ = 1e-3;
  double velocity_prior_sigma_ = 0.1;
  double bias_prior_sigma_ = 1e-2;
  bool velocity_prior_added_ = false;
  bool bias_prior_added_ = false;

  gtsam::Pose3 current_pose_ = gtsam::Pose3::identity();
  gtsam::Key tau_key_ = gtsam::Symbol('t', 0);
  Eigen::Vector2d tau_state_ = Eigen::Vector2d::Zero();
  size_t pose_index_ = 0;
  size_t next_landmark_id_ = 0;
  bool pose_prior_added_ = false;
  cv::BFMatcher vision_matcher_ = cv::BFMatcher(cv::NORM_HAMMING, false);

  std::unordered_map<size_t, gtsam::Key> pose_key_by_id_;
  std::unordered_map<size_t, gtsam::Key> velocity_key_by_id_;
  std::unordered_map<size_t, gtsam::Key> bias_key_by_id_;
  std::unordered_map<size_t, gtsam::Pose3> pose_history_;
  gtsam::Key latest_pose_key_ = gtsam::Symbol('x', 0);

  std::unordered_map<size_t, LandmarkInfo> landmarks_;
  std::optional<vision::VisionFrame> last_frame_;

  gtsam::SharedNoiseModel lidar_noise_ = gtsam::noiseModel::Isotropic::Sigma(1, 0.1);
  gtsam::SharedNoiseModel vision_noise_ = gtsam::noiseModel::Isotropic::Sigma(2, 1.5);
  double tv_lambda_ = 1.0;
  bool loop_enable_ = true;
  double imu_gravity_ = 9.81;
  Eigen::Matrix3d camera_intrinsics_ = Eigen::Matrix3d::Identity();
  int max_landmarks_per_frame_ = 50;

  std::string lidar_topic_ = "/points_raw";
  std::string image_topic_ = "/camera/image_gray";
  std::string imu_topic_ = "/imu";
  std::string odom_topic_ = "tidy_fusion/odometry";
  std::string deskewed_cloud_topic_ = "/tidy_fusion/deskewed_cloud";
  std::string path_topic_ = "/tidy_fusion/path";
  size_t max_path_length_ = 2000;
};

TidyFusionNode::TidyFusionNode(const ros::NodeHandle& nh) : nh_(nh) {
  analyzer_ = std::make_shared<core::ObservabilityAnalyzer>();
  tau_scheduler_ = std::make_shared<core::TauScheduler>();

  LoadParameters();
  backend_.SetObservabilityAnalyzer(analyzer_);
  backend_.SetTauScheduler(tau_scheduler_);

  backend::BackendConfig backend_config;
  nh_.param("backend/max_iterations", backend_config.max_iterations, backend_config.max_iterations);
  nh_.param("backend/tau_update_interval", backend_config.tau_update_interval, backend_config.tau_update_interval);
  backend_.SetConfig(backend_config);

  std::vector<double> tau_init{0.0, 0.0};
  nh_.param("temporal/tau_init", tau_init, tau_init);
  if (tau_init.size() >= 2) {
    tau_state_ << tau_init[0], tau_init[1];
  }
  nh_.param("temporal/tv_lambda", tv_lambda_, tv_lambda_);

  backend_.AddInitialValue(tau_key_, gtsam::Vector2(tau_state_));
  analyzer_->SetTauKeys({tau_key_});

  auto tv_noise = gtsam::noiseModel::Isotropic::Sigma(1, 1.0);
  auto tv_factor = boost::make_shared<core::TotalVariationFactor>(tv_noise, tau_key_, tv_lambda_);
  backend_.AddFactor(tv_factor);

  double obs_alpha = 0.7;
  nh_.param("obs_gate/alpha", obs_alpha, obs_alpha);
  analyzer_->SetAlpha(obs_alpha);

  core::TauSchedulerConfig tau_config;
  nh_.param("obs_gate/enable", tau_config.enabled, tau_config.enabled);
  nh_.param("obs_gate/low", tau_config.low_threshold, tau_config.low_threshold);
  nh_.param("obs_gate/high", tau_config.high_threshold, tau_config.high_threshold);
  tau_scheduler_ = std::make_shared<core::TauScheduler>(tau_config);
  backend_.SetTauScheduler(tau_scheduler_);

  lidar::LidarFrontend::Config lidar_config;
  nh_.param("lidar/min_range", lidar_config.min_range, lidar_config.min_range);
  nh_.param("lidar/max_range", lidar_config.max_range, lidar_config.max_range);
  nh_.param("lidar/enable_deskew", lidar_config.enable_deskew, lidar_config.enable_deskew);
  nh_.param("lidar/enable_plane_segmentation", lidar_config.enable_plane_segmentation,
            lidar_config.enable_plane_segmentation);
  nh_.param("lidar/plane_distance_threshold", lidar_config.plane_distance_threshold, lidar_config.plane_distance_threshold);
  nh_.param("lidar/plane_max_iterations", lidar_config.plane_max_iterations, lidar_config.plane_max_iterations);
  nh_.param("lidar/scan_period", lidar_config.scan_period, lidar_config.scan_period);
  lidar_frontend_ = lidar::LidarFrontend(lidar_config);

  vision::VisionFrontend::Config vision_config;
  nh_.param("vision/num_features", vision_config.num_features, vision_config.num_features);
  nh_.param("vision/scale_factor", vision_config.scale_factor, vision_config.scale_factor);
  nh_.param("vision/levels", vision_config.levels, vision_config.levels);
  nh_.param("vision/default_depth", vision_config.default_depth, vision_config.default_depth);
  vision_frontend_ = vision::VisionFrontend(vision_config);
  nh_.param("vision/max_landmarks_per_frame", max_landmarks_per_frame_, max_landmarks_per_frame_);

  nh_.param("imu/gravity", imu_gravity_, imu_gravity_);
  nh_.param("imu/accel_noise", accel_noise_density_, accel_noise_density_);
  nh_.param("imu/gyro_noise", gyro_noise_density_, gyro_noise_density_);
  nh_.param("imu/accel_bias_rw", accel_bias_rw_, accel_bias_rw_);
  nh_.param("imu/gyro_bias_rw", gyro_bias_rw_, gyro_bias_rw_);
  nh_.param("imu/velocity_prior_sigma", velocity_prior_sigma_, velocity_prior_sigma_);
  nh_.param("imu/bias_prior_sigma", bias_prior_sigma_, bias_prior_sigma_);

  imu_params_ = gtsam::PreintegrationCombinedParams::MakeSharedU(imu_gravity_);
  imu_params_->accelerometerCovariance = accel_noise_density_ * accel_noise_density_ * Eigen::Matrix3d::Identity();
  imu_params_->gyroscopeCovariance = gyro_noise_density_ * gyro_noise_density_ * Eigen::Matrix3d::Identity();
  imu_params_->biasAccCovariance = accel_bias_rw_ * accel_bias_rw_ * Eigen::Matrix3d::Identity();
  imu_params_->biasOmegaCovariance = gyro_bias_rw_ * gyro_bias_rw_ * Eigen::Matrix3d::Identity();
  imu_params_->integrationCovariance = 1e-8 * Eigen::Matrix3d::Identity();
  imu_params_->biasAccOmegaInt = 1e-8 * Eigen::Matrix<double, 6, 6>::Identity();
  imu_preintegrator_ = std::make_unique<gtsam::PreintegratedCombinedMeasurements>(imu_params_, imu_bias_);

  nh_.param("topics/lidar", lidar_topic_, lidar_topic_);
  nh_.param("topics/image", image_topic_, image_topic_);
  nh_.param("topics/imu", imu_topic_, imu_topic_);
  nh_.param("topics/odometry", odom_topic_, odom_topic_);
  nh_.param("topics/deskewed_cloud", deskewed_cloud_topic_, deskewed_cloud_topic_);
  nh_.param("topics/path", path_topic_, path_topic_);

  nh_.param("loop_closure/enable", loop_enable_, loop_enable_);
  loop::LoopManagerConfig loop_config;
  nh_.param("loop_closure/threshold", loop_config.threshold, loop_config.threshold);
  nh_.param("loop_closure/min_time_difference", loop_config.min_time_difference, loop_config.min_time_difference);
  nh_.param("loop_closure/verification_inlier_ratio", loop_config.verification_inlier_ratio,
            loop_config.verification_inlier_ratio);
  nh_.param("loop_closure/verification_min_inliers", loop_config.verification_min_inliers,
            loop_config.verification_min_inliers);
  nh_.param("loop_closure/max_position_distance", loop_config.max_position_distance,
            loop_config.max_position_distance);

  core::ConsistencyWeightConfig weight_config;
  nh_.param("weights/dual_domain/enable", weight_config.enabled, weight_config.enabled);
  nh_.param("weights/dual_domain/beta", weight_config.beta, weight_config.beta);
  nh_.param("weights/dual_domain/k", weight_config.k, weight_config.k);
  nh_.param("weights/dual_domain/s0", weight_config.s0, weight_config.s0);
  loop_manager_ = loop::LoopManager(weight_config, loop_config);

  std::vector<double> intrinsics{500.0, 500.0, 320.0, 240.0};
  nh_.param("vision/intrinsics", intrinsics, intrinsics);
  if (intrinsics.size() >= 4) {
    camera_intrinsics_.setZero();
    camera_intrinsics_(0, 0) = intrinsics[0];
    camera_intrinsics_(1, 1) = intrinsics[1];
    camera_intrinsics_(0, 2) = intrinsics[2];
    camera_intrinsics_(1, 2) = intrinsics[3];
    camera_intrinsics_(2, 2) = 1.0;
  }
  loop_manager_.SetCameraIntrinsics(camera_intrinsics_);

  cloud_sub_ = nh_.subscribe(lidar_topic_, 10, &TidyFusionNode::PointCloudCallback, this);
  image_sub_ = nh_.subscribe(image_topic_, 10, &TidyFusionNode::ImageCallback, this);
  imu_sub_ = nh_.subscribe(imu_topic_, 100, &TidyFusionNode::ImuCallback, this);
  odom_pub_ = nh_.advertise<nav_msgs::Odometry>(odom_topic_, 5);
  deskewed_cloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>(deskewed_cloud_topic_, 3);
  path_pub_ = nh_.advertise<nav_msgs::Path>(path_topic_, 1, true);
  path_msg_.header.frame_id = "world";
  tf_broadcaster_ = std::make_unique<tf2_ros::TransformBroadcaster>();
}

void TidyFusionNode::LoadParameters() {}

void TidyFusionNode::Spin() {
  ros::Rate rate(100.0);
  while (ros::ok()) {
    ros::spinOnce();
    rate.sleep();
  }
}

void TidyFusionNode::ImuCallback(const sensor_msgs::ImuConstPtr& msg) {
  Eigen::Vector3d accel(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);
  Eigen::Vector3d gyro(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);

  if (!imu_preintegrator_) {
    last_imu_stamp_ = msg->header.stamp;
    last_accel_measurement_ = accel;
    last_gyro_measurement_ = gyro;
    angular_velocity_ = gyro - imu_bias_.gyroscope();
    return;
  }

  if (!last_imu_stamp_.isZero()) {
    double dt = (msg->header.stamp - last_imu_stamp_).toSec();
    if (dt > 1e-6) {
      imu_preintegrator_->integrateMeasurement(accel, gyro, dt);

      Eigen::Vector3d accel_unbiased = accel - imu_bias_.accelerometer();
      Eigen::Matrix3d Rwb = current_pose_.rotation().matrix();
      Eigen::Vector3d gravity_world(0.0, 0.0, -imu_gravity_);
      Eigen::Vector3d accel_world = Rwb * accel_unbiased + gravity_world;
      velocity_world_ += accel_world * dt;
      Eigen::Matrix3d Rbw = Rwb.transpose();
      body_velocity_ = Rbw * velocity_world_;
    }
  }

  angular_velocity_ = gyro - imu_bias_.gyroscope();
  last_imu_stamp_ = msg->header.stamp;
  last_accel_measurement_ = accel;
  last_gyro_measurement_ = gyro;
}

void TidyFusionNode::PointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
  double dt = last_lidar_stamp_.isZero() ? 0.0 : (msg->header.stamp - last_lidar_stamp_).toSec();
  last_lidar_stamp_ = msg->header.stamp;
  last_pose_stamp_ = msg->header.stamp;

  gtsam::Pose3 motion(gtsam::Rot3::Expmap(angular_velocity_ * dt), gtsam::Point3(body_velocity_ * dt));
  current_pose_ = current_pose_.compose(motion);

  auto result = lidar_frontend_.Process(*msg, body_velocity_, angular_velocity_, tau_state_(0));

  if (deskewed_cloud_pub_.getNumSubscribers() > 0 && result.cloud) {
    sensor_msgs::PointCloud2 deskewed_msg;
    pcl::toROSMsg(*result.cloud, deskewed_msg);
    deskewed_msg.header = msg->header;
    deskewed_msg.header.stamp = result.stamp;
    deskewed_cloud_pub_.publish(deskewed_msg);
  }

  const size_t current_index = pose_index_;
  gtsam::Symbol pose_symbol('x', current_index);
  gtsam::Symbol velocity_symbol('v', current_index);
  gtsam::Symbol bias_symbol('b', current_index);
  ++pose_index_;
  latest_pose_key_ = pose_symbol.key();

  backend_.AddInitialValue(pose_symbol.key(), current_pose_);
  gtsam::Vector3 velocity_guess;
  velocity_guess << velocity_world_.x(), velocity_world_.y(), velocity_world_.z();
  backend_.AddInitialValue(velocity_symbol.key(), velocity_guess);
  backend_.AddInitialValue(bias_symbol.key(), imu_bias_);

  pose_key_by_id_[current_index] = pose_symbol.key();
  velocity_key_by_id_[current_index] = velocity_symbol.key();
  bias_key_by_id_[current_index] = bias_symbol.key();
  pose_history_[current_index] = current_pose_;

  if (!pose_prior_added_) {
    gtsam::Vector6 sigmas;
    sigmas << 0.1, 0.1, 0.1, 0.05, 0.05, 0.05;
    auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
    auto prior = boost::make_shared<gtsam::PriorFactor<gtsam::Pose3>>(pose_symbol.key(), gtsam::Pose3::identity(), prior_noise);
    backend_.AddFactor(prior);
    pose_prior_added_ = true;
  }

  if (!velocity_prior_added_) {
    gtsam::Vector3 velocity_sigma;
    velocity_sigma << velocity_prior_sigma_, velocity_prior_sigma_, velocity_prior_sigma_;
    auto velocity_prior_noise = gtsam::noiseModel::Diagonal::Sigmas(velocity_sigma);
    backend_.AddFactor(
        boost::make_shared<gtsam::PriorFactor<gtsam::Vector3>>(velocity_symbol.key(), gtsam::Vector3::Zero(), velocity_prior_noise));
    velocity_prior_added_ = true;
  }

  if (!bias_prior_added_) {
    gtsam::Vector bias_sigmas(6);
    bias_sigmas << bias_prior_sigma_, bias_prior_sigma_, bias_prior_sigma_, bias_prior_sigma_, bias_prior_sigma_, bias_prior_sigma_;
    auto bias_prior_noise = gtsam::noiseModel::Diagonal::Sigmas(bias_sigmas);
    backend_.AddFactor(
        boost::make_shared<gtsam::PriorFactor<gtsam::imuBias::ConstantBias>>(bias_symbol.key(), imu_bias_, bias_prior_noise));
    bias_prior_added_ = true;
  }

  if (current_index > 0 && imu_preintegrator_ && imu_preintegrator_->deltaTij() > 1e-6) {
    gtsam::Symbol prev_pose('x', current_index - 1);
    gtsam::Symbol prev_velocity('v', current_index - 1);
    gtsam::Symbol prev_bias('b', current_index - 1);
    auto imu_factor = boost::make_shared<gtsam::CombinedImuFactor>(prev_pose, prev_velocity, pose_symbol, velocity_symbol,
                                                                   prev_bias, bias_symbol, *imu_preintegrator_);
    backend_.AddFactor(imu_factor);

    gtsam::Vector bias_sigmas(6);
    bias_sigmas << accel_bias_rw_, accel_bias_rw_, accel_bias_rw_, gyro_bias_rw_, gyro_bias_rw_, gyro_bias_rw_;
    auto bias_between_noise = gtsam::noiseModel::Diagonal::Sigmas(bias_sigmas);
    backend_.AddFactor(boost::make_shared<gtsam::BetweenFactor<gtsam::imuBias::ConstantBias>>(prev_bias.key(), bias_symbol.key(),
                                                                                            gtsam::imuBias::ConstantBias(),
                                                                                            bias_between_noise));
  }

  if (result.has_plane) {
    Eigen::Vector3d plane_normal_body = result.dominant_plane.head<3>();
    Eigen::Matrix3d Rwb = current_pose_.rotation().matrix();
    Eigen::Vector3d plane_normal_world = Rwb * plane_normal_body;
    Eigen::Vector3d translation_world(current_pose_.translation().x(), current_pose_.translation().y(), current_pose_.translation().z());
    Eigen::Vector3d centroid_world = Rwb * result.centroid + translation_world;
    double plane_d = -plane_normal_world.dot(centroid_world);
    auto factor = boost::make_shared<core::LidarPlaneTauFactor>(
        lidar_noise_, pose_symbol.key(), tau_key_, result.centroid, plane_normal_world, plane_d, velocity_world_,
        angular_velocity_, dt);
    backend_.AddFactor(factor);
  }

  backend_.RunOptimization();
  if (backend_.InitialValues().exists(pose_symbol.key())) {
    current_pose_ = backend_.InitialValues().at<gtsam::Pose3>(pose_symbol.key());
    pose_history_[current_index] = current_pose_;
  }
  if (backend_.InitialValues().exists(tau_key_)) {
    tau_state_ = backend_.InitialValues().at<gtsam::Vector2>(tau_key_);
  }

  if (backend_.InitialValues().exists(velocity_symbol.key())) {
    gtsam::Vector3 velocity_opt = backend_.InitialValues().at<gtsam::Vector3>(velocity_symbol.key());
    velocity_world_ = Eigen::Vector3d(velocity_opt.x(), velocity_opt.y(), velocity_opt.z());
    Eigen::Matrix3d Rwb = current_pose_.rotation().matrix();
    body_velocity_ = Rwb.transpose() * velocity_world_;
  }
  if (backend_.InitialValues().exists(bias_symbol.key())) {
    imu_bias_ = backend_.InitialValues().at<gtsam::imuBias::ConstantBias>(bias_symbol.key());
  }

  if (imu_preintegrator_) {
    imu_preintegrator_->resetIntegrationAndSetBias(imu_bias_);
  }

  if (last_frame_) {
    for (int64_t landmark_id : last_frame_->landmark_ids) {
      if (landmark_id < 0) {
        continue;
      }
      auto landmark_it = landmarks_.find(static_cast<size_t>(landmark_id));
      if (landmark_it == landmarks_.end()) {
        continue;
      }
      if (backend_.InitialValues().exists(landmark_it->second.key)) {
        gtsam::Point3 optimized = backend_.InitialValues().at<gtsam::Point3>(landmark_it->second.key);
        landmark_it->second.position =
            Eigen::Vector3d(optimized.x(), optimized.y(), optimized.z());
      }
    }

    loop::MultiModalDescriptor descriptor;
    descriptor.visual_descriptor = last_frame_->descriptors.clone();
    descriptor.keypoints = last_frame_->keypoints;
    descriptor.landmark_ids = last_frame_->landmark_ids;
    descriptor.landmark_positions.assign(descriptor.keypoints.size(), Eigen::Vector3d::Zero());
    for (size_t idx = 0; idx < last_frame_->landmark_ids.size(); ++idx) {
      int64_t landmark_id = last_frame_->landmark_ids[idx];
      if (landmark_id < 0) {
        continue;
      }
      auto landmark_it = landmarks_.find(static_cast<size_t>(landmark_id));
      if (landmark_it == landmarks_.end()) {
        descriptor.landmark_ids[idx] = -1;
        continue;
      }
      descriptor.landmark_positions[idx] = landmark_it->second.position;
    }
    descriptor.scan_context = result.scan_context;
    descriptor.timestamp = msg->header.stamp.toSec();
    descriptor.position = Eigen::Vector3d(current_pose_.translation().x(), current_pose_.translation().y(),
                                          current_pose_.translation().z());
    descriptor.pose = current_pose_;
    loop_manager_.AddDescriptor(current_index, descriptor);

    if (loop_enable_) {
      auto candidates = loop_manager_.DetectLoops(descriptor);
      if (!candidates.empty()) {
        const auto& candidate = candidates.front();
        auto it = pose_key_by_id_.find(candidate.id);
        if (it != pose_key_by_id_.end() && candidate.has_relative_pose) {
          double rot_sigma = std::max(0.01, candidate.reprojection_error * 0.001 + (1.0 - candidate.inlier_ratio) * 0.1);
          double trans_sigma = std::max(0.05, candidate.reprojection_error * 0.01 + (1.0 - candidate.inlier_ratio) * 0.5);
          gtsam::Vector6 sigmas;
          sigmas << rot_sigma, rot_sigma, rot_sigma, trans_sigma, trans_sigma, trans_sigma;
          auto noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
          backend_.AddFactor(boost::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(it->second, pose_symbol.key(),
                                                                                   candidate.relative_pose, noise));
        }
      }
    }
  }

  PublishOdometry(msg->header.stamp, current_pose_);
}

void TidyFusionNode::ImageCallback(const sensor_msgs::ImageConstPtr& msg) {
  auto frame = vision_frontend_.Process(*msg, tau_state_(1));
  frame.pose_key = latest_pose_key_;

  if (!backend_.InitialValues().exists(frame.pose_key)) {
    last_frame_ = frame;
    return;
  }

  double relative_time = (msg->header.stamp - last_pose_stamp_).toSec();
  const double fx = camera_intrinsics_(0, 0);
  const double fy = camera_intrinsics_(1, 1);
  const double cx = camera_intrinsics_(0, 2);
  const double cy = camera_intrinsics_(1, 2);

  if (last_frame_) {
    std::vector<std::vector<cv::DMatch>> knn_matches;
    vision_matcher_.knnMatch(last_frame_->descriptors, frame.descriptors, knn_matches, 2);
    const double ratio_threshold = 0.75;
    std::unordered_set<int> used_current_indices;
    for (const auto& knn : knn_matches) {
      if (knn.size() < 2) {
        continue;
      }
      if (knn[0].distance >= ratio_threshold * knn[1].distance) {
        continue;
      }
      int previous_idx = knn[0].queryIdx;
      int current_idx = knn[0].trainIdx;
      if (previous_idx < 0 || current_idx < 0 || used_current_indices.count(current_idx) > 0) {
        continue;
      }
      if (previous_idx >= static_cast<int>(last_frame_->landmark_ids.size())) {
        continue;
      }
      int64_t landmark_id = last_frame_->landmark_ids[previous_idx];
      if (landmark_id < 0) {
        continue;
      }
      frame.landmark_ids[current_idx] = landmark_id;
      used_current_indices.insert(current_idx);
    }
  }

  int new_landmarks = 0;
  for (size_t idx = 0; idx < frame.keypoints.size(); ++idx) {
    if (frame.landmark_ids[idx] >= 0) {
      auto landmark_it = landmarks_.find(static_cast<size_t>(frame.landmark_ids[idx]));
      if (landmark_it == landmarks_.end()) {
        continue;
      }
      const auto& kp = frame.keypoints[idx];
      Eigen::Vector2d measurement(kp.pt.x, kp.pt.y);
      auto factor = boost::make_shared<core::VisionReprojectionTauFactor>(
          vision_noise_, frame.pose_key, landmark_it->second.key, tau_key_, measurement, camera_intrinsics_,
          velocity_world_, angular_velocity_, relative_time);
      backend_.AddFactor(factor);

      landmark_it->second.descriptor = frame.descriptors.row(static_cast<int>(idx)).clone();
      landmark_it->second.observations += 1;
      landmark_it->second.last_seen = frame.stamp;
      continue;
    }

    if (new_landmarks >= max_landmarks_per_frame_) {
      continue;
    }

    const auto& kp = frame.keypoints[idx];
    double depth = vision_frontend_.DefaultDepth();
    double x = (kp.pt.x - cx) * depth / fx;
    double y = (kp.pt.y - cy) * depth / fy;
    Eigen::Vector3d landmark_cam(x, y, depth);
    Eigen::Matrix3d R = current_pose_.rotation().matrix();
    Eigen::Vector3d t(current_pose_.translation().x(), current_pose_.translation().y(), current_pose_.translation().z());
    Eigen::Vector3d landmark_world = R * landmark_cam + t;

    size_t landmark_id = next_landmark_id_++;
    gtsam::Symbol landmark_symbol('l', landmark_id);
    backend_.AddInitialValue(landmark_symbol.key(), gtsam::Point3(landmark_world));

    Eigen::Vector2d measurement(kp.pt.x, kp.pt.y);
    auto factor = boost::make_shared<core::VisionReprojectionTauFactor>(
        vision_noise_, frame.pose_key, landmark_symbol.key(), tau_key_, measurement, camera_intrinsics_, velocity_world_,
        angular_velocity_, relative_time);
    backend_.AddFactor(factor);

    LandmarkInfo info;
    info.key = landmark_symbol.key();
    info.position = landmark_world;
    info.observations = 1;
    info.descriptor = frame.descriptors.row(static_cast<int>(idx)).clone();
    info.last_seen = frame.stamp;
    landmarks_[landmark_id] = std::move(info);
    frame.landmark_ids[idx] = static_cast<int64_t>(landmark_id);
    ++new_landmarks;
  }

  last_frame_ = frame;
}

void TidyFusionNode::PublishOdometry(const ros::Time& stamp, const gtsam::Pose3& pose) {
  nav_msgs::Odometry odom;
  odom.header.stamp = stamp;
  odom.header.frame_id = "world";
  odom.child_frame_id = "base_link";
  odom.pose.pose.position.x = pose.translation().x();
  odom.pose.pose.position.y = pose.translation().y();
  odom.pose.pose.position.z = pose.translation().z();
  auto q = pose.rotation().toQuaternion();
  odom.pose.pose.orientation.x = q.x();
  odom.pose.pose.orientation.y = q.y();
  odom.pose.pose.orientation.z = q.z();
  odom.pose.pose.orientation.w = q.w();
  odom_pub_.publish(odom);

  geometry_msgs::PoseStamped pose_msg;
  pose_msg.header = odom.header;
  pose_msg.pose = odom.pose.pose;
  if (path_msg_.poses.size() >= max_path_length_) {
    path_msg_.poses.erase(path_msg_.poses.begin());
  }
  path_msg_.header.stamp = stamp;
  path_msg_.poses.push_back(pose_msg);
  path_pub_.publish(path_msg_);

  PublishTf(stamp, pose);
}

void TidyFusionNode::PublishTf(const ros::Time& stamp, const gtsam::Pose3& pose) {
  if (!tf_broadcaster_) {
    return;
  }
  geometry_msgs::TransformStamped transform;
  transform.header.stamp = stamp;
  transform.header.frame_id = "world";
  transform.child_frame_id = "base_link";
  transform.transform.translation.x = pose.translation().x();
  transform.transform.translation.y = pose.translation().y();
  transform.transform.translation.z = pose.translation().z();
  auto q = pose.rotation().toQuaternion();
  transform.transform.rotation.x = q.x();
  transform.transform.rotation.y = q.y();
  transform.transform.rotation.z = q.z();
  transform.transform.rotation.w = q.w();
  tf_broadcaster_->sendTransform(transform);
}

}  // namespace tidy_fusion::nodes

int main(int argc, char** argv) {
  ros::init(argc, argv, "tidy_fusion_node");
  ros::NodeHandle nh("~");
  tidy_fusion::nodes::TidyFusionNode node(nh);
  node.Spin();
  return 0;
}
