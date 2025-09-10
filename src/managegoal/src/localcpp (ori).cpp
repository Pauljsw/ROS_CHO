#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <pcl_ros/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/passthrough.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/buffer.h>
#include <geometry_msgs/TransformStamped.h>
#include <pcl/common/transforms.h>
#include <managegoal/operation_cmd.h>
#include <tf2_eigen/tf2_eigen.h>
#include <managegoal/NeedMoreInfo.h>
#include <mutex>

class PointCloudProcessor {
public:
    PointCloudProcessor() 
        : nh()
        , tf_listener_(tf_buffer_)
        , rotating_(false)
        , completed_once_(false)
        , normal_flag_(1)         // 초기에는 normal_flag = 1
        , opening_state_(false)   // 아직 '열림 유지' 상태 아님
    {
        pointcloud_sub_ = nh.subscribe("/master/points2", 1, 
            &PointCloudProcessor::pointcloudCallback, this);

        operation_pub_ = nh.advertise<managegoal::operation_cmd>("local_cmd", 1);

        rotation_service_ = nh.advertiseService(
            "needmoreinfo", 
            &PointCloudProcessor::handleNeedMoreInfo,
            this);

        ROS_INFO("PointCloudProcessor initialized and ready.");
    }

private:
    ros::NodeHandle nh;
    ros::Subscriber pointcloud_sub_;
    ros::Publisher operation_pub_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;

    ros::ServiceServer rotation_service_;
    ros::Timer rotate_timer_;

    std::mutex lock_;

    // 기존 제어 변수
    bool rotating_;
    bool completed_once_;

    // 사용자 요구사항에 따른 normal_flag
    int normal_flag_;

    // “열림 상태 유지” 플래그
    bool opening_state_;
    ros::Time opening_start_time_;

    void pointcloudCallback(const sensor_msgs::PointCloud2ConstPtr &msg) {
        // 1) PointCloud2 → PCL 변환
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_in(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_transformed(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::fromROSMsg(*msg, *cloud_in);

        // 2) TF 변환 (camera_base ← master_depth_camera_link)
        try {
            geometry_msgs::TransformStamped transform_stamped = 
                tf_buffer_.lookupTransform(
                    "camera_base", "master_depth_camera_link", ros::Time(0));
            Eigen::Affine3d transformD = tf2::transformToEigen(transform_stamped.transform);
            Eigen::Affine3f master_transform = transformD.cast<float>();
            pcl::transformPointCloud(*cloud_in, *cloud_transformed, master_transform);
        } catch (const tf2::TransformException &ex) {
            ROS_WARN_THROTTLE(1, "Transform error: %s", ex.what());
            return;
        }

        // 3) Passthrough 필터 (x, y 제한)
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_filtered(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PassThrough<pcl::PointXYZ> pass;
        pass.setInputCloud(cloud_transformed);

        pass.setFilterFieldName("x");
        pass.setFilterLimits(-1.0, 1.0);
        pass.filter(*cloud_filtered);

        pass.setInputCloud(cloud_filtered);
        pass.setFilterFieldName("y");
        pass.setFilterLimits(-1.0, 1.0);
        pass.filter(*cloud_filtered);

        // 4) Z < -0.8 인 점들의 개수를 센다
        int count = 0;
        for (const auto &point : cloud_filtered->points) {
            if (point.z < -0.8) {
                count++;
            }
        }

        // 5) 열림 상태를 유지 중인지 확인
        if (opening_state_) {
            // 이미 opening 상태라면, 5초가 지났는지만 체크
            ros::Duration elapsed = ros::Time::now() - opening_start_time_;
            if (elapsed < ros::Duration(2.5)) {
                // 아직 5초 안 됨 → 계속 normal_flag_ = 0 유지
                normal_flag_ = 0;
            } else {
                // 5초 경과 → normal_flag_ = 1로 되돌리고, opening_state_ 해제
                normal_flag_ = 1;
                opening_state_ = false;
            }
        }
        else {
            // opening_state_가 false인 상태에서 count를 확인
            if (count > 1000) {
                // 처음으로 'opening' 감지 → 5초 동안 유지할 상태로 전환
                ROS_WARN("Opening detected: locking to normal_flag=0 for 5 seconds.");
                opening_state_ = true;
                opening_start_time_ = ros::Time::now();
                normal_flag_ = 0;
            } 
            else {
                // 그 외에는 항상 normal_flag_ = 1 유지
                // (개발자가 필요하다면 다른 로직을 추가할 수도 있음)
                normal_flag_ = 1;
            }
        }

        // 6) normal_flag_에 따른 명령 퍼블리시
        //    priority: normal_flag=0 → priority=1, normal_flag=1 → priority=0
        int priority = (normal_flag_ == 0) ? 1 : 0;
        float forwardspeed = 0.0;
        if (normal_flag_ == 0) {
            // 문 열림 시에는 후진 혹은 특정 속도를 낼 수도 있음
            forwardspeed = -0.15; 
        }

        // 회전 중이 아닐 때만 Publish
        if (!rotating_) {
            managegoal::operation_cmd cmd_msg;
            cmd_msg.header.stamp = ros::Time::now();
            cmd_msg.forwardspeed = forwardspeed;
            cmd_msg.sidespeed = 0.0;
            cmd_msg.roll = 0.0;
            cmd_msg.pitch = 0.0;
            cmd_msg.rotatespeed = 0.0;
            cmd_msg.trotType = 0;
            cmd_msg.priority = priority;
            cmd_msg.normal_flag = normal_flag_;

            operation_pub_.publish(cmd_msg);
        }
    }

    // needmoreinfo 서비스 처리
    bool handleNeedMoreInfo(managegoal::NeedMoreInfo::Request &req,
                            managegoal::NeedMoreInfo::Response &res) 
    {
        std::lock_guard<std::mutex> lock(lock_);
        if (req.input) {
            if (!rotating_ && !completed_once_) {
                ROS_WARN("Starting rotation.");
                rotating_ = true;
                startRotating();
                // 35초 후 회전 정지(원샷 타이머)
                rotate_timer_ = nh.createTimer(
                    ros::Duration(35.0),
                    &PointCloudProcessor::rotationTimerCallback,
                    this, true
                );
            } else {
                ROS_INFO("Rotation already in progress or completed. Ignoring input true.");
            }
        } else {
            ROS_INFO("Received input false. No action taken.");
        }
        res.success = true;
        return true;
    }

    void startRotating() {
        ROS_INFO("Rotation started.");
        managegoal::operation_cmd cmd_msg;
        cmd_msg.forwardspeed = 0.0;
        cmd_msg.sidespeed = 0.0;
        cmd_msg.roll = 0.0;
        cmd_msg.pitch = 0.0;
        cmd_msg.rotatespeed = 0.2; // 회전 속도
        cmd_msg.trotType = 0;
        cmd_msg.priority = 1;
        cmd_msg.normal_flag = 1;
        operation_pub_.publish(cmd_msg);
    }

    void rotationTimerCallback(const ros::TimerEvent &event) {
        ROS_INFO("35 seconds elapsed. Stopping rotation.");
        managegoal::operation_cmd cmd_msg;
        cmd_msg.forwardspeed = 0.01;
        cmd_msg.sidespeed = 0.0;
        cmd_msg.roll = 0.0;
        cmd_msg.pitch = 0.0;
        cmd_msg.rotatespeed = 0.0;
        cmd_msg.trotType = 0;
        cmd_msg.priority = 1;
        cmd_msg.normal_flag = 1;
        operation_pub_.publish(cmd_msg);

        rotating_ = false;
        completed_once_ = true; // 회전은 한 번만
    }
};

int main(int argc, char **argv) {
    ros::init(argc, argv, "pointcloud_processor");
    PointCloudProcessor node;
    ros::spin();
    return 0;
}
