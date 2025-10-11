cmake_minimum_required(VERSION 3.0.2)
project(tidy_fusion)

add_compile_options(-std=c++17)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  sensor_msgs
  nav_msgs
  std_msgs
  geometry_msgs
  tf2_ros
  pcl_ros
  cv_bridge
  image_transport
)

find_package(Eigen3 REQUIRED)
find_package(PCL REQUIRED)
find_package(OpenCV REQUIRED)
find_package(GTSAM REQUIRED)
find_package(yaml-cpp REQUIRED)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES tidy_fusion_core
  CATKIN_DEPENDS roscpp sensor_msgs nav_msgs std_msgs geometry_msgs tf2_ros pcl_ros cv_bridge image_transport
  DEPENDS Eigen3 PCL OpenCV GTSAM yaml-cpp
)

include_directories(
  include
  ${catkin_INCLUDE_DIRS}
  ${EIGEN3_INCLUDE_DIR}
  ${PCL_INCLUDE_DIRS}
  ${OpenCV_INCLUDE_DIRS}
  ${GTSAM_INCLUDE_DIR}
  ${YAML_CPP_INCLUDE_DIR}
)

file(GLOB_RECURSE TIDY_FUSION_CORE_SOURCES
  src/tidy_core/*.cpp
  src/tidy_backend/*.cpp
  src/tidy_loop/*.cpp
  src/tidy_lidar/*.cpp
  src/tidy_vision/*.cpp
)

add_library(tidy_fusion_core ${TIDY_FUSION_CORE_SOURCES})
add_dependencies(tidy_fusion_core ${catkin_EXPORTED_TARGETS})
target_link_libraries(tidy_fusion_core
  ${catkin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${OpenCV_LIBRARIES}
  ${GTSAM_LIBRARIES}
  yaml-cpp
)

add_executable(tidy_fusion_node src/nodes/tidy_fusion_node.cpp)
add_dependencies(tidy_fusion_node ${catkin_EXPORTED_TARGETS})
target_link_libraries(tidy_fusion_node tidy_fusion_core ${catkin_LIBRARIES})

install(TARGETS tidy_fusion_core tidy_fusion_node
  ARCHIVE DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY include/ DESTINATION ${CATKIN_PACKAGE_INCLUDE_DESTINATION})
install(DIRECTORY launch configs DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})
