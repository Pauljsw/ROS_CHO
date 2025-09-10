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
        : nh_()
        , tf_listener_(tf_buffer_)
        , rotating_(false)
        , completed_once_(false)
        , normal_flag_(1)
        , opening_state_(false)
    {
        pointcloud_sub_ = nh_.subscribe("/master/points2", 1, 
            &PointCloudProcessor::pointcloudCallback, this);

        operation_pub_ = nh_.advertise<managegoal::operation_cmd>("local_cmd", 1);

        rotation_service_ = nh_.advertiseService(
            "needmoreinfo", 
            &PointCloudProcessor::handleNeedMoreInfo,
            this);
            
        // 10Hz (0.1초마다) 주기로 publishCmdCallback 함수를 실행할 타이머 생성
        cmd_publish_timer_ = nh_.createTimer(ros::Duration(0.1), 
            &PointCloudProcessor::publishCmdCallback, this);

        ROS_INFO("PointCloudProcessor initialized and ready.");
    }

private:
    ros::NodeHandle nh_;
    ros::Subscriber pointcloud_sub_;
    ros::Publisher operation_pub_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    ros::ServiceServer rotation_service_;
    ros::Timer rotate_timer_;
    ros::Timer cmd_publish_timer_;

    std::mutex cloud_mutex_; // 데이터 접근 동기화를 위한 뮤텍스
    pcl::PointCloud<pcl::PointXYZ>::Ptr latest_cloud_; // 최신 포인트클라우드를 저장할 변수

    // 제어 변수
    bool rotating_;
    bool completed_once_;
    int normal_flag_;
    bool opening_state_;
    ros::Time opening_start_time_;

    // 포인트클라우드 데이터를 수신하고 저장하는 역할만 수행
    void pointcloudCallback(const sensor_msgs::PointCloud2ConstPtr &msg) {
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_in(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::fromROSMsg(*msg, *cloud_in);

        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_transformed(new pcl::PointCloud<pcl::PointXYZ>());
        try {
            geometry_msgs::TransformStamped transform_stamped = 
                tf_buffer_.lookupTransform("camera_base", "master_depth_camera_link", ros::Time(0));
            Eigen::Affine3d transformD = tf2::transformToEigen(transform_stamped.transform);
            Eigen::Affine3f master_transform = transformD.cast<float>();
            pcl::transformPointCloud(*cloud_in, *cloud_transformed, master_transform);
        } catch (const tf2::TransformException &ex) {
            ROS_WARN_THROTTLE(1, "Transform error: %s", ex.what());
            return;
        }

        // 변환된 데이터를 멤버 변수에 저장 (뮤텍스로 보호)
        std::lock_guard<std::mutex> lock(cloud_mutex_);
        latest_cloud_ = cloud_transformed;
    }

    // 타이머에 의해 주기적으로 호출되어 명령을 발행하는 함수
    void publishCmdCallback(const ros::TimerEvent& event) {
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_to_process;

        // 최신 클라우드 데이터를 지역 변수로 복사 (뮤텍스로 보호)
        {
            std::lock_guard<std::mutex> lock(cloud_mutex_);
            if (!latest_cloud_) {
                ROS_INFO_THROTTLE(1, "Waiting for point cloud data...");
                return; // 아직 데이터가 없으면 함수 종료
            }
            cloud_to_process = latest_cloud_;
        }

        // Passthrough 필터 (x, y 제한)
        pcl::PointCloud<pcl::PointXYZ>::Ptr cloud_filtered(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::PassThrough<pcl::PointXYZ> pass;
        pass.setInputCloud(cloud_to_process);
        pass.setFilterFieldName("x");
        pass.setFilterLimits(-1.0, 1.0);
        pass.filter(*cloud_filtered);
        pass.setInputCloud(cloud_filtered);
        pass.setFilterFieldName("y");
        pass.setFilterLimits(-1.0, 1.0);
        pass.filter(*cloud_filtered);

        // Z < -0.8 인 점들의 개수 계산
        int count = 0;
        for (const auto &point : cloud_filtered->points) {
            if (point.z < -0.8) {
                count++;
            }
        }

        // 열림 상태 유지 로직
        if (opening_state_) {
            ros::Duration elapsed = ros::Time::now() - opening_start_time_;
            if (elapsed < ros::Duration(2.5)) {
                normal_flag_ = 0;
            } else {
                normal_flag_ = 1;
                opening_state_ = false;
            }
        } else {
            if (count > 1000) {
                ROS_WARN("Opening detected: locking to normal_flag=0 for 2.5 seconds.");
                opening_state_ = true;
                opening_start_time_ = ros::Time::now();
                normal_flag_ = 0;
            } else {
                normal_flag_ = 1;
            }
        }

        // normal_flag_에 따른 명령 퍼블리시
        int priority = (normal_flag_ == 0) ? 1 : 0;
        float forwardspeed = (normal_flag_ == 0) ? -0.15 : 0.0;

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

    bool handleNeedMoreInfo(managegoal::NeedMoreInfo::Request &req,
                            managegoal::NeedMoreInfo::Response &res) 
    {
        std::lock_guard<std::mutex> lock(cloud_mutex_);
        if (req.input && !rotating_ && !completed_once_) {
            ROS_WARN("Starting rotation.");
            rotating_ = true;
            startRotating();
            rotate_timer_ = nh_.createTimer(
                ros::Duration(35.0), &PointCloudProcessor::rotationTimerCallback, this, true);
        } else {
            ROS_INFO("Rotation already in progress or completed. Ignoring input.");
        }
        res.success = true;
        return true;
    }

    void startRotating() {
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
        completed_once_ = true;
    }
};

int main(int argc, char **argv) {
    ros::init(argc, argv, "pointcloud_processor");
    PointCloudProcessor node;
    ros::spin();
    return 0;
}