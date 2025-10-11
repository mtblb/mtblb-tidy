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
#include <gtsam/geometry/Pose3.h>
#include <gtsam/inference/Symbol.h>
#include <gtsam/base/Vector.h>
#include <gtsam/noiseModel/Isotropic.h>
#include <gtsam/noiseModel/Diagonal.h>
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

  Eigen::Vector3d linear_velocity_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d angular_velocity_ = Eigen::Vector3d::Zero();
  ros::Time last_imu_stamp_;
  ros::Time last_lidar_stamp_;
  ros::Time last_pose_stamp_;

  gtsam::Pose3 current_pose_ = gtsam::Pose3::identity();
  gtsam::Key tau_key_ = gtsam::Symbol('t', 0);
  Eigen::Vector2d tau_state_ = Eigen::Vector2d::Zero();
  size_t pose_index_ = 0;
  size_t next_landmark_id_ = 0;
  bool pose_prior_added_ = false;
  cv::BFMatcher vision_matcher_ = cv::BFMatcher(cv::NORM_HAMMING, false);

  std::unordered_map<size_t, gtsam::Key> pose_key_by_id_;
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
  if (!last_imu_stamp_.isZero()) {
    double dt = (msg->header.stamp - last_imu_stamp_).toSec();
    Eigen::Vector3d accel(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);
    accel.z() -= imu_gravity_;
    linear_velocity_ += accel * dt;
    angular_velocity_ = Eigen::Vector3d(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);
  }
  last_imu_stamp_ = msg->header.stamp;
}

void TidyFusionNode::PointCloudCallback(const sensor_msgs::PointCloud2ConstPtr& msg) {
  double dt = last_lidar_stamp_.isZero() ? 0.0 : (msg->header.stamp - last_lidar_stamp_).toSec();
  last_lidar_stamp_ = msg->header.stamp;
  last_pose_stamp_ = msg->header.stamp;

  gtsam::Pose3 motion(gtsam::Rot3::Expmap(angular_velocity_ * dt), gtsam::Point3(linear_velocity_ * dt));
  current_pose_ = current_pose_.compose(motion);

  auto result = lidar_frontend_.Process(*msg, linear_velocity_, angular_velocity_, tau_state_(0));

  if (deskewed_cloud_pub_.getNumSubscribers() > 0 && result.cloud) {
    sensor_msgs::PointCloud2 deskewed_msg;
    pcl::toROSMsg(*result.cloud, deskewed_msg);
    deskewed_msg.header = msg->header;
    deskewed_msg.header.stamp = result.stamp;
    deskewed_cloud_pub_.publish(deskewed_msg);
  }

  gtsam::Symbol pose_symbol('x', pose_index_);
  ++pose_index_;
  latest_pose_key_ = pose_symbol;
  backend_.AddInitialValue(pose_symbol.key(), current_pose_);
  pose_key_by_id_[pose_index_ - 1] = pose_symbol.key();
  pose_history_[pose_index_ - 1] = current_pose_;

  if (!pose_prior_added_) {
    gtsam::Vector6 sigmas;
    sigmas << 0.1, 0.1, 0.1, 0.05, 0.05, 0.05;
    auto prior_noise = gtsam::noiseModel::Diagonal::Sigmas(sigmas);
    auto prior = boost::make_shared<gtsam::PriorFactor<gtsam::Pose3>>(pose_symbol.key(), gtsam::Pose3::identity(), prior_noise);
    backend_.AddFactor(prior);
    pose_prior_added_ = true;
  }

  if (result.has_plane) {
    Eigen::Vector3d plane_normal = result.dominant_plane.head<3>();
    double plane_d = result.dominant_plane(3);
    auto factor = boost::make_shared<core::LidarPlaneTauFactor>(
        lidar_noise_, pose_symbol.key(), tau_key_, result.centroid, plane_normal, plane_d, linear_velocity_,
        angular_velocity_, dt);
    backend_.AddFactor(factor);
  }

  backend_.RunOptimization();
  if (backend_.InitialValues().exists(pose_symbol.key())) {
    current_pose_ = backend_.InitialValues().at<gtsam::Pose3>(pose_symbol.key());
    pose_history_[pose_index_ - 1] = current_pose_;
  }
  if (backend_.InitialValues().exists(tau_key_)) {
    tau_state_ = backend_.InitialValues().at<gtsam::Vector2>(tau_key_);
  }

  if (last_frame_) {
    loop::MultiModalDescriptor descriptor;
    descriptor.visual_descriptor = last_frame_->descriptors.clone();
    descriptor.keypoints = last_frame_->keypoints;
    descriptor.scan_context = result.scan_context;
    descriptor.timestamp = msg->header.stamp.toSec();
    descriptor.position = Eigen::Vector3d(current_pose_.translation().x(), current_pose_.translation().y(),
                                          current_pose_.translation().z());
    loop_manager_.AddDescriptor(pose_index_ - 1, descriptor);

    if (loop_enable_) {
      auto candidates = loop_manager_.DetectLoops(descriptor);
      if (!candidates.empty()) {
        const auto& candidate = candidates.front();
        auto it = pose_key_by_id_.find(candidate.id);
        if (it != pose_key_by_id_.end()) {
          gtsam::Pose3 other_pose = pose_history_[candidate.id];
          gtsam::Pose3 between = other_pose.between(current_pose_);
          auto noise = gtsam::noiseModel::Isotropic::Sigma(6, 0.5);
          backend_.AddFactor(boost::make_shared<gtsam::BetweenFactor<gtsam::Pose3>>(it->second, pose_symbol.key(),
                                                                                   between, noise));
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
          linear_velocity_, angular_velocity_, relative_time);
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
        vision_noise_, frame.pose_key, landmark_symbol.key(), tau_key_, measurement, camera_intrinsics_, linear_velocity_,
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
