#pragma once

#include <Eigen/Dense>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <ros/time.h>
#include <sensor_msgs/Image.h>

#include <vector>

namespace tidy_fusion::vision {

struct VisionFrame {
  ros::Time stamp;
  cv::Mat image_gray;
  std::vector<cv::KeyPoint> keypoints;
  cv::Mat descriptors;
};

class VisionFrontend {
 public:
  struct Config {
    int num_features = 800;
    float scale_factor = 1.2f;
    int levels = 8;
    double default_depth = 5.0;
  };

  explicit VisionFrontend(const Config& config = Config());

  [[nodiscard]] VisionFrame Process(const sensor_msgs::Image& msg, double tau_camera) const;

  [[nodiscard]] double DefaultDepth() const { return config_.default_depth; }

 private:
  Config config_;
  mutable cv::Ptr<cv::ORB> orb_;
};

}  // namespace tidy_fusion::vision
