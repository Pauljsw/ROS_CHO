/**
 * @file crack_analyzer_node.cpp
 * @brief ROS node for real-time crack analysis with point cloud processing
 * 
 * This C++ node handles:
 * - Real-time RGB-D image alignment
 * - Point cloud generation and processing
 * - 3D crack width measurement
 * - Integration with Python YOLO detection
 */

 #include <ros/ros.h>
 #include <message_filters/subscriber.h>
 #include <message_filters/synchronizer.h>
 #include <message_filters/sync_policies/approximate_time.h>
 
 #include <sensor_msgs/Image.h>
 #include <sensor_msgs/CameraInfo.h>
 #include <sensor_msgs/PointCloud2.h>
 #include <geometry_msgs/Point.h>
 #include <std_msgs/Header.h>
 
 #include <cv_bridge/cv_bridge.h>
 #include <image_transport/image_transport.h>
 
 #include <pcl_conversions/pcl_conversions.h>
 #include <pcl/point_cloud.h>
 #include <pcl/point_types.h>
 #include <pcl/filters/statistical_outlier_removal.h>
 #include <pcl/filters/voxel_grid.h>
 #include <pcl/segmentation/extract_clusters.h>
 #include <pcl/io/pcd_io.h>
 
 #include <opencv2/opencv.hpp>
 #include <opencv2/imgproc.hpp>
 
 #include <tf2_ros/transform_listener.h>
 #include <tf2_geometry_msgs/tf2_geometry_msgs.h>
 
 #include <yaml-cpp/yaml.h>
 #include <managegoal/operation_cmd.h>
 
 // Custom message types (if needed)
 // #include <managegoal/CrackDetection.h>
 // #include <managegoal/CrackAnalysis.h>
 
 class CrackAnalyzerNode {
 private:
     ros::NodeHandle nh_;
     ros::NodeHandle pnh_;
     
     // Message filters for synchronized RGB-D processing
     typedef message_filters::sync_policies::ApproximateTime<
         sensor_msgs::Image, sensor_msgs::Image, sensor_msgs::CameraInfo, sensor_msgs::CameraInfo
     > SyncPolicy;
     
     message_filters::Subscriber<sensor_msgs::Image> rgb_sub_;
     message_filters::Subscriber<sensor_msgs::Image> depth_sub_;
     message_filters::Subscriber<sensor_msgs::CameraInfo> rgb_info_sub_;
     message_filters::Subscriber<sensor_msgs::CameraInfo> depth_info_sub_;
     
     boost::shared_ptr<message_filters::Synchronizer<SyncPolicy>> sync_;
     
     // Publishers
     ros::Publisher pointcloud_pub_;
     ros::Publisher crack_pointcloud_pub_;
     ros::Publisher aligned_rgb_pub_;
     ros::Publisher aligned_depth_pub_;
     image_transport::ImageTransport it_;
     image_transport::Publisher crack_mask_pub_;
     
     // Subscribers for YOLO results (from Python node)
     ros::Subscriber crack_mask_sub_;
     
     // TF listener
     tf2_ros::Buffer tf_buffer_;
     tf2_ros::TransformListener tf_listener_;
     
     // Camera parameters
     cv::Mat rgb_K_, depth_K_;
     cv::Mat rgb_D_, depth_D_;
     cv::Size rgb_size_, depth_size_;
     
     // Processing parameters (from config)
     struct Config {
         double depth_scale;
         double max_depth;
         double min_depth;
         int outlier_neighbors;
         double outlier_std_ratio;
         double min_crack_area;
         std::string output_dir;
         bool save_pointclouds;
         bool save_aligned_images;
     } config_;
     
     // Current data holders
     cv::Mat current_rgb_, current_depth_, current_crack_mask_;
     bool has_crack_mask_;
     
 public:
     CrackAnalyzerNode() : 
         nh_(""), pnh_("~"), it_(nh_), tf_listener_(tf_buffer_), has_crack_mask_(false) {
         
         // Load configuration
         loadConfig();
         
         // Initialize subscribers with message filters
         rgb_sub_.subscribe(nh_, "/camera_FR/color/image_raw", 1);
         depth_sub_.subscribe(nh_, "/camera_FR/depth/image_raw", 1);
         rgb_info_sub_.subscribe(nh_, "/camera_FR/rgb/camera_info", 1);
         depth_info_sub_.subscribe(nh_, "/camera_FR/depth/camera_info", 1);
         
         // Initialize synchronized callback
         sync_.reset(new message_filters::Synchronizer<SyncPolicy>(
             SyncPolicy(10), rgb_sub_, depth_sub_, rgb_info_sub_, depth_info_sub_));
         sync_->registerCallback(boost::bind(&CrackAnalyzerNode::syncCallback, this, _1, _2, _3, _4));
         
         // Initialize publishers
         pointcloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/crack_analyzer/full_pointcloud", 1);
         crack_pointcloud_pub_ = nh_.advertise<sensor_msgs::PointCloud2>("/crack_analyzer/crack_pointcloud", 1);
         aligned_rgb_pub_ = nh_.advertise<sensor_msgs::Image>("/crack_analyzer/aligned_rgb", 1);
         aligned_depth_pub_ = nh_.advertise<sensor_msgs::Image>("/crack_analyzer/aligned_depth", 1);
         crack_mask_pub_ = it_.advertise("/crack_analyzer/crack_mask_overlay", 1);
         
         // Subscribe to YOLO crack detection results
         crack_mask_sub_ = nh_.subscribe("/yolo_crack_detector/crack_mask", 1, 
                                        &CrackAnalyzerNode::crackMaskCallback, this);
         
         ROS_INFO("CrackAnalyzerNode initialized");
         ROS_INFO("Waiting for synchronized RGB-D data...");
     }
     
     void loadConfig() {
         // Load configuration from ROS parameters or YAML file
         pnh_.param("depth_scale", config_.depth_scale, 1000.0);
         pnh_.param("max_depth", config_.max_depth, 10.0);
         pnh_.param("min_depth", config_.min_depth, 0.1);
         pnh_.param("outlier_neighbors", config_.outlier_neighbors, 20);
         pnh_.param("outlier_std_ratio", config_.outlier_std_ratio, 2.0);
         pnh_.param("min_crack_area", config_.min_crack_area, 100.0);
         pnh_.param("output_dir", config_.output_dir, std::string("/tmp/crack_analysis"));
         pnh_.param("save_pointclouds", config_.save_pointclouds, true);
         pnh_.param("save_aligned_images", config_.save_aligned_images, false);
         
         ROS_INFO("Configuration loaded:");
         ROS_INFO("  - Depth scale: %.1f", config_.depth_scale);
         ROS_INFO("  - Depth range: %.1f - %.1f m", config_.min_depth, config_.max_depth);
         ROS_INFO("  - Output dir: %s", config_.output_dir.c_str());
     }
     
     void syncCallback(const sensor_msgs::ImageConstPtr& rgb_msg,
                      const sensor_msgs::ImageConstPtr& depth_msg,
                      const sensor_msgs::CameraInfoConstPtr& rgb_info_msg,
                      const sensor_msgs::CameraInfoConstPtr& depth_info_msg) {
         
         try {
             // Convert ROS images to OpenCV
             cv_bridge::CvImagePtr rgb_ptr = cv_bridge::toCvCopy(rgb_msg, sensor_msgs::image_encodings::BGR8);
             cv_bridge::CvImagePtr depth_ptr = cv_bridge::toCvCopy(depth_msg, sensor_msgs::image_encodings::TYPE_16UC1);
             
             current_rgb_ = rgb_ptr->image;
             current_depth_ = depth_ptr->image;
             
             // Update camera parameters
             updateCameraParameters(rgb_info_msg, depth_info_msg);
             
             // Align depth to RGB coordinate system
             cv::Mat aligned_depth = alignDepthToRGB(current_depth_);
             
             // Generate full point cloud
             pcl::PointCloud<pcl::PointXYZRGB>::Ptr full_cloud = generatePointCloud(current_rgb_, aligned_depth);
             
             if (full_cloud && full_cloud->size() > 0) {
                 // Publish full point cloud
                 publishPointCloud(full_cloud, pointcloud_pub_, rgb_msg->header);
                 
                 // If we have crack mask, process crack-specific point cloud
                 if (has_crack_mask_ && !current_crack_mask_.empty()) {
                     processCrackPointCloud(full_cloud, current_crack_mask_, rgb_msg->header);
                 }
                 
                 // Publish aligned images
                 if (config_.save_aligned_images) {
                     publishAlignedImages(current_rgb_, aligned_depth, rgb_msg->header);
                 }
             }
             
         } catch (cv_bridge::Exception& e) {
             ROS_ERROR("cv_bridge exception: %s", e.what());
         } catch (std::exception& e) {
             ROS_ERROR("Exception in syncCallback: %s", e.what());
         }
     }
     
     void crackMaskCallback(const sensor_msgs::ImageConstPtr& mask_msg) {
         try {
             cv_bridge::CvImagePtr mask_ptr = cv_bridge::toCvCopy(mask_msg, sensor_msgs::image_encodings::MONO8);
             current_crack_mask_ = mask_ptr->image;
             has_crack_mask_ = true;
             
             ROS_INFO("Received crack mask with %d crack pixels", cv::countNonZero(current_crack_mask_));
             
         } catch (cv_bridge::Exception& e) {
             ROS_ERROR("cv_bridge exception in crack mask: %s", e.what());
         }
     }
     
     void updateCameraParameters(const sensor_msgs::CameraInfoConstPtr& rgb_info,
                                const sensor_msgs::CameraInfoConstPtr& depth_info) {
         // RGB camera matrix
         rgb_K_ = (cv::Mat_<double>(3, 3) << 
             rgb_info->K[0], rgb_info->K[1], rgb_info->K[2],
             rgb_info->K[3], rgb_info->K[4], rgb_info->K[5],
             rgb_info->K[6], rgb_info->K[7], rgb_info->K[8]);
         
         // Depth camera matrix
         depth_K_ = (cv::Mat_<double>(3, 3) << 
             depth_info->K[0], depth_info->K[1], depth_info->K[2],
             depth_info->K[3], depth_info->K[4], depth_info->K[5],
             depth_info->K[6], depth_info->K[7], depth_info->K[8]);
         
         // Distortion coefficients
         rgb_D_ = cv::Mat(rgb_info->D);
         depth_D_ = cv::Mat(depth_info->D);
         
         // Image sizes
         rgb_size_ = cv::Size(rgb_info->width, rgb_info->height);
         depth_size_ = cv::Size(depth_info->width, depth_info->height);
     }
     
     cv::Mat alignDepthToRGB(const cv::Mat& depth_image) {
         cv::Mat aligned_depth = cv::Mat::zeros(rgb_size_, CV_16UC1);
         
         // Get camera parameters
         double fx_rgb = rgb_K_.at<double>(0, 0);
         double fy_rgb = rgb_K_.at<double>(1, 1);
         double cx_rgb = rgb_K_.at<double>(0, 2);
         double cy_rgb = rgb_K_.at<double>(1, 2);
         
         double fx_depth = depth_K_.at<double>(0, 0);
         double fy_depth = depth_K_.at<double>(1, 1);
         double cx_depth = depth_K_.at<double>(0, 2);
         double cy_depth = depth_K_.at<double>(1, 2);
         
         // Process each depth pixel
         for (int v_depth = 0; v_depth < depth_image.rows; v_depth++) {
             for (int u_depth = 0; u_depth < depth_image.cols; u_depth++) {
                 uint16_t depth_mm = depth_image.at<uint16_t>(v_depth, u_depth);
                 
                 if (depth_mm == 0) continue;
                 
                 double depth_m = depth_mm / config_.depth_scale;
                 
                 if (depth_m < config_.min_depth || depth_m > config_.max_depth) continue;
                 
                 // Convert depth pixel to 3D point
                 double x = (u_depth - cx_depth) * depth_m / fx_depth;
                 double y = (v_depth - cy_depth) * depth_m / fy_depth;
                 double z = depth_m;
                 
                 // Project 3D point to RGB image coordinates
                 int u_rgb = static_cast<int>((x * fx_rgb / z) + cx_rgb);
                 int v_rgb = static_cast<int>((y * fy_rgb / z) + cy_rgb);
                 
                 // Check if projection is within RGB image bounds
                 if (u_rgb >= 0 && u_rgb < rgb_size_.width && 
                     v_rgb >= 0 && v_rgb < rgb_size_.height) {
                     aligned_depth.at<uint16_t>(v_rgb, u_rgb) = depth_mm;
                 }
             }
         }
         
         return aligned_depth;
     }
     
     pcl::PointCloud<pcl::PointXYZRGB>::Ptr generatePointCloud(const cv::Mat& rgb_image, 
                                                                const cv::Mat& depth_image) {
         pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
         
         // Get RGB camera parameters
         double fx = rgb_K_.at<double>(0, 0);
         double fy = rgb_K_.at<double>(1, 1);
         double cx = rgb_K_.at<double>(0, 2);
         double cy = rgb_K_.at<double>(1, 2);
         
         cloud->width = rgb_image.cols;
         cloud->height = rgb_image.rows;
         cloud->is_dense = false;
         cloud->points.resize(cloud->width * cloud->height);
         
         for (int v = 0; v < rgb_image.rows; v++) {
             for (int u = 0; u < rgb_image.cols; u++) {
                 pcl::PointXYZRGB& point = cloud->at(u, v);
                 
                 uint16_t depth_mm = depth_image.at<uint16_t>(v, u);
                 
                 if (depth_mm == 0) {
                     point.x = point.y = point.z = std::numeric_limits<float>::quiet_NaN();
                 } else {
                     double depth_m = depth_mm / config_.depth_scale;
                     
                     point.x = (u - cx) * depth_m / fx;
                     point.y = (v - cy) * depth_m / fy;
                     point.z = depth_m;
                     
                     // Add color information
                     cv::Vec3b color = rgb_image.at<cv::Vec3b>(v, u);
                     point.b = color[0];
                     point.g = color[1];
                     point.r = color[2];
                 }
             }
         }
         
         return cloud;
     }
     
     void processCrackPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr full_cloud,
                                const cv::Mat& crack_mask,
                                const std_msgs::Header& header) {
         
         // Extract crack region points
         pcl::PointCloud<pcl::PointXYZRGB>::Ptr crack_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
         
         for (int v = 0; v < crack_mask.rows; v++) {
             for (int u = 0; u < crack_mask.cols; u++) {
                 if (crack_mask.at<uint8_t>(v, u) > 0) {
                     pcl::PointXYZRGB point = full_cloud->at(u, v);
                     if (!std::isnan(point.x) && !std::isnan(point.y) && !std::isnan(point.z)) {
                         crack_cloud->points.push_back(point);
                     }
                 }
             }
         }
         
         if (crack_cloud->points.size() < config_.min_crack_area) {
             ROS_WARN("Crack point cloud too small: %zu points", crack_cloud->points.size());
             return;
         }
         
         // Apply statistical outlier removal
         pcl::StatisticalOutlierRemoval<pcl::PointXYZRGB> sor;
         sor.setInputCloud(crack_cloud);
         sor.setMeanK(config_.outlier_neighbors);
         sor.setStddevMulThresh(config_.outlier_std_ratio);
         sor.filter(*crack_cloud);
         
         ROS_INFO("Crack point cloud generated: %zu points after filtering", crack_cloud->points.size());
         
         // Analyze crack geometry
         analyzeCrackGeometry(crack_cloud);
         
         // Publish crack point cloud
         publishPointCloud(crack_cloud, crack_pointcloud_pub_, header);
         
         // Save point cloud if configured
         if (config_.save_pointclouds) {
             saveCrackPointCloud(crack_cloud, header);
         }
     }
     
     void analyzeCrackGeometry(pcl::PointCloud<pcl::PointXYZRGB>::Ptr crack_cloud) {
         if (crack_cloud->points.size() < 10) return;
         
         // Calculate crack statistics
         double min_x = std::numeric_limits<double>::max();
         double max_x = std::numeric_limits<double>::lowest();
         double min_y = std::numeric_limits<double>::max();
         double max_y = std::numeric_limits<double>::lowest();
         double min_z = std::numeric_limits<double>::max();
         double max_z = std::numeric_limits<double>::lowest();
         
         for (const auto& point : crack_cloud->points) {
             min_x = std::min(min_x, static_cast<double>(point.x));
             max_x = std::max(max_x, static_cast<double>(point.x));
             min_y = std::min(min_y, static_cast<double>(point.y));
             max_y = std::max(max_y, static_cast<double>(point.y));
             min_z = std::min(min_z, static_cast<double>(point.z));
             max_z = std::max(max_z, static_cast<double>(point.z));
         }
         
         double crack_width = std::min(max_x - min_x, max_y - min_y) * 1000.0; // Convert to mm
         double crack_length = std::max(max_x - min_x, max_y - min_y) * 1000.0; // Convert to mm
         double crack_depth = (max_z - min_z) * 1000.0; // Convert to mm
         
         ROS_INFO("Crack geometry analysis:");
         ROS_INFO("  - Width: %.2f mm", crack_width);
         ROS_INFO("  - Length: %.2f mm", crack_length);
         ROS_INFO("  - Depth variation: %.2f mm", crack_depth);
         ROS_INFO("  - Volume: %zu points", crack_cloud->points.size());
     }
     
     void publishPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud,
                           ros::Publisher& publisher,
                           const std_msgs::Header& header) {
         sensor_msgs::PointCloud2 cloud_msg;
         pcl::toROSMsg(*cloud, cloud_msg);
         cloud_msg.header = header;
         cloud_msg.header.frame_id = "camera_optical_frame";
         
         publisher.publish(cloud_msg);
     }
     
     void publishAlignedImages(const cv::Mat& rgb_image, const cv::Mat& depth_image,
                              const std_msgs::Header& header) {
         // Publish aligned RGB
         cv_bridge::CvImage aligned_rgb_bridge;
         aligned_rgb_bridge.header = header;
         aligned_rgb_bridge.encoding = sensor_msgs::image_encodings::BGR8;
         aligned_rgb_bridge.image = rgb_image;
         aligned_rgb_pub_.publish(aligned_rgb_bridge.toImageMsg());
         
         // Publish aligned depth
         cv_bridge::CvImage aligned_depth_bridge;
         aligned_depth_bridge.header = header;
         aligned_depth_bridge.encoding = sensor_msgs::image_encodings::TYPE_16UC1;
         aligned_depth_bridge.image = depth_image;
         aligned_depth_pub_.publish(aligned_depth_bridge.toImageMsg());
     }
     
     void saveCrackPointCloud(pcl::PointCloud<pcl::PointXYZRGB>::Ptr crack_cloud,
                             const std_msgs::Header& header) {
         std::string timestamp = std::to_string(header.stamp.sec) + "_" + 
                                std::to_string(header.stamp.nsec);
         std::string filename = config_.output_dir + "/crack_pointcloud_" + timestamp + ".pcd";
         
         if (pcl::io::savePCDFileASCII(filename, *crack_cloud) == 0) {
             ROS_INFO("Saved crack point cloud: %s", filename.c_str());
         } else {
             ROS_ERROR("Failed to save crack point cloud: %s", filename.c_str());
         }
     }
 };
 
 int main(int argc, char** argv) {
     ros::init(argc, argv, "crack_analyzer_node");
     
     try {
         CrackAnalyzerNode node;
         ros::spin();
     } catch (std::exception& e) {
         ROS_ERROR("Exception in crack_analyzer_node: %s", e.what());
         return 1;
     }
     
     return 0;
 }