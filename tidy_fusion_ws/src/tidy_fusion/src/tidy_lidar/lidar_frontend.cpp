#include "tidy_fusion/tidy_lidar/lidar_frontend.h"

#include <pcl/common/transforms.h>
#include <pcl/conversions.h>
#include <pcl/filters/filter.h>
#include <pcl/filters/passthrough.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl_conversions/pcl_conversions.h>

#include <cmath>

namespace tidy_fusion::lidar {

LidarFrontend::LidarFrontend(const Config& config) : config_(config) {}

LidarDeskewResult LidarFrontend::Process(const sensor_msgs::PointCloud2& msg,
                                         const Eigen::Vector3d& linear_velocity,
                                         const Eigen::Vector3d& angular_velocity,
                                         double tau_lidar) const {
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>());
  pcl::fromROSMsg(msg, *cloud);

  std::vector<int> index;
  pcl::removeNaNFromPointCloud(*cloud, *cloud, index);

  auto filtered = FilterRange(cloud);
  if (config_.enable_deskew) {
    DeskewPointCloud(linear_velocity, angular_velocity, tau_lidar, filtered.get());
  }

  LidarDeskewResult result;
  result.stamp = msg.header.stamp;
  result.cloud = filtered;
  result.scan_context = BuildScanContext(filtered);

  if (config_.enable_plane_segmentation) {
    auto plane = ExtractDominantPlane(filtered);
    if (plane) {
      result.dominant_plane = plane->first;
      result.centroid = plane->second;
      result.has_plane = true;
    }
  }
  return result;
}

pcl::PointCloud<pcl::PointXYZI>::Ptr LidarFrontend::FilterRange(
    const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) const {
  pcl::PointCloud<pcl::PointXYZI>::Ptr filtered(new pcl::PointCloud<pcl::PointXYZI>());
  pcl::PassThrough<pcl::PointXYZI> pass;
  pass.setInputCloud(cloud);
  pass.setFilterFieldName("x");
  pass.setFilterLimits(-config_.max_range, config_.max_range);
  pass.filter(*filtered);

  pass.setInputCloud(filtered);
  pass.setFilterFieldName("y");
  pass.setFilterLimits(-config_.max_range, config_.max_range);
  pass.filter(*filtered);

  pass.setInputCloud(filtered);
  pass.setFilterFieldName("z");
  pass.setFilterLimits(-config_.max_range, config_.max_range);
  pass.filter(*filtered);

  pcl::PointCloud<pcl::PointXYZI>::Ptr range_filtered(new pcl::PointCloud<pcl::PointXYZI>());
  range_filtered->reserve(filtered->size());
  for (const auto& point : filtered->points) {
    double range = std::sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
    if (range >= config_.min_range && range <= config_.max_range) {
      range_filtered->push_back(point);
    }
  }
  return range_filtered;
}

void LidarFrontend::DeskewPointCloud(const Eigen::Vector3d& linear_velocity,
                                     const Eigen::Vector3d& angular_velocity,
                                     double tau_lidar,
                                     pcl::PointCloud<pcl::PointXYZI>* cloud) const {
  if (!cloud || cloud->empty()) {
    return;
  }

  const double dt = tau_lidar;
  Eigen::Matrix3d rotation_delta = Eigen::Matrix3d::Identity();
  double angular_norm = angular_velocity.norm() * std::abs(dt);
  if (angular_norm > 1e-6) {
    Eigen::Vector3d axis = angular_velocity.normalized();
    rotation_delta = Eigen::AngleAxisd(angular_norm, axis).toRotationMatrix();
  }

  Eigen::Vector3d translation_delta = linear_velocity * dt;

  for (auto& point : cloud->points) {
    Eigen::Vector3d p(point.x, point.y, point.z);
    Eigen::Vector3d compensated = rotation_delta * p + translation_delta;
    point.x = static_cast<float>(compensated.x());
    point.y = static_cast<float>(compensated.y());
    point.z = static_cast<float>(compensated.z());
  }
}

std::optional<std::pair<Eigen::Vector4d, Eigen::Vector3d>> LidarFrontend::ExtractDominantPlane(
    const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) const {
  if (!cloud || cloud->size() < 50) {
    return std::nullopt;
  }

  pcl::SACSegmentation<pcl::PointXYZI> seg;
  seg.setOptimizeCoefficients(true);
  seg.setModelType(pcl::SACMODEL_PLANE);
  seg.setMethodType(pcl::SAC_RANSAC);
  seg.setDistanceThreshold(config_.plane_distance_threshold);
  seg.setMaxIterations(config_.plane_max_iterations);
  seg.setInputCloud(cloud);

  pcl::ModelCoefficients coefficients;
  pcl::PointIndices inliers;
  seg.segment(inliers, coefficients);
  if (coefficients.values.size() < 4 || inliers.indices.empty()) {
    return std::nullopt;
  }

  Eigen::Vector4d plane;
  plane << coefficients.values[0], coefficients.values[1], coefficients.values[2], coefficients.values[3];
  plane.head<3>().normalize();

  Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
  for (int idx : inliers.indices) {
    const auto& pt = cloud->points[idx];
    centroid += Eigen::Vector3d(pt.x, pt.y, pt.z);
  }
  centroid /= static_cast<double>(inliers.indices.size());

  return std::make_pair(plane, centroid);
}

Eigen::MatrixXd LidarFrontend::BuildScanContext(
    const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) const {
  Eigen::MatrixXd context = Eigen::MatrixXd::Zero(config_.scan_context_rows, config_.scan_context_cols);
  if (!cloud || cloud->empty()) {
    return context;
  }

  const double max_range = config_.max_range;
  const double ring_step = max_range / static_cast<double>(config_.scan_context_rows);
  const double sector_step = 2.0 * M_PI / static_cast<double>(config_.scan_context_cols);

  for (const auto& pt : cloud->points) {
    double radius = std::sqrt(pt.x * pt.x + pt.y * pt.y);
    double theta = std::atan2(pt.y, pt.x);
    if (theta < 0.0) {
      theta += 2.0 * M_PI;
    }

    int ring = static_cast<int>(radius / ring_step);
    int sector = static_cast<int>(theta / sector_step);
    if (ring < 0 || ring >= config_.scan_context_rows || sector < 0 || sector >= config_.scan_context_cols) {
      continue;
    }
    context(ring, sector) = std::max(context(ring, sector), static_cast<double>(pt.z));
  }
  return context;
}

}  // namespace tidy_fusion::lidar
