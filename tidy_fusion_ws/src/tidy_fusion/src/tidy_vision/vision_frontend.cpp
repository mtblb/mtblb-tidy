#include "tidy_fusion/tidy_vision/vision_frontend.h"

#include <cv_bridge/cv_bridge.h>
#include <opencv2/imgproc.hpp>
#include <sensor_msgs/image_encodings.h>

namespace tidy_fusion::vision {

VisionFrontend::VisionFrontend(const Config& config) : config_(config) {
  orb_ = cv::ORB::create(config_.num_features, config_.scale_factor, config_.levels);
}

VisionFrame VisionFrontend::Process(const sensor_msgs::Image& msg, double tau_camera) const {
  cv_bridge::CvImageConstPtr cv_ptr;
  try {
    cv_ptr = cv_bridge::toCvShare(msg, sensor_msgs::image_encodings::MONO8);
  } catch (const cv_bridge::Exception&) {
    cv_ptr = cv_bridge::toCvShare(msg, msg.encoding);
  }

  VisionFrame frame;
  frame.stamp = msg.header.stamp + ros::Duration(tau_camera);
  if (cv_ptr->image.channels() == 1) {
    frame.image_gray = cv_ptr->image.clone();
  } else {
    cv::cvtColor(cv_ptr->image, frame.image_gray, cv::COLOR_BGR2GRAY);
  }

  orb_->detectAndCompute(frame.image_gray, cv::noArray(), frame.keypoints, frame.descriptors);
  frame.landmark_ids.assign(frame.keypoints.size(), -1);
  return frame;
}

}  // namespace tidy_fusion::vision
