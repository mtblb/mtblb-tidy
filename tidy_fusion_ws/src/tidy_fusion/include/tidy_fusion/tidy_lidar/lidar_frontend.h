#pragma once

#include <Eigen/Dense>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <ros/time.h>
#include <sensor_msgs/PointCloud2.h>

#include <optional>

namespace tidy_fusion::lidar {

struct LidarDeskewResult {
  ros::Time stamp;
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
  Eigen::Vector4d dominant_plane = Eigen::Vector4d::Zero();  // [nx, ny, nz, d]
  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  Eigen::MatrixXd scan_context;
  bool has_plane = false;
};

class LidarFrontend {
 public:
  struct Config {
    double min_range = 0.5;
    double max_range = 120.0;
    bool enable_deskew = true;
    bool enable_plane_segmentation = true;
    double plane_distance_threshold = 0.1;
    int plane_max_iterations = 100;
    int scan_context_rows = 20;
    int scan_context_cols = 60;
    double scan_period = 0.1;  // seconds
  };

  explicit LidarFrontend(const Config& config = Config());

  [[nodiscard]] LidarDeskewResult Process(const sensor_msgs::PointCloud2& msg,
                                          const Eigen::Vector3d& linear_velocity,
                                          const Eigen::Vector3d& angular_velocity,
                                          double tau_lidar) const;

 private:
  [[nodiscard]] pcl::PointCloud<pcl::PointXYZI>::Ptr FilterRange(
      const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) const;
  void DeskewPointCloud(const sensor_msgs::PointCloud2& msg,
                        const Eigen::Vector3d& linear_velocity,
                        const Eigen::Vector3d& angular_velocity,
                        double tau_lidar,
                        pcl::PointCloud<pcl::PointXYZI>* cloud) const;
  [[nodiscard]] std::optional<std::pair<Eigen::Vector4d, Eigen::Vector3d>> ExtractDominantPlane(
      const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) const;
  [[nodiscard]] Eigen::MatrixXd BuildScanContext(
      const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) const;

  Config config_;
};

}  // namespace tidy_fusion::lidar
