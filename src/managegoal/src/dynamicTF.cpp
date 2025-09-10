#include <ros/ros.h>
#include <tf2_ros/transform_listener.h>
#include <tf2_ros/transform_broadcaster.h>
#include <geometry_msgs/TransformStamped.h>
#include <tf2/LinearMath/Quaternion.h>

class DynamicTFCreator {
public:
    DynamicTFCreator() :
        nh_(),
        tf_listener_(tf_buffer_)
    {
        timer_ = nh_.createTimer(ros::Duration(0.02), &DynamicTFCreator::timerCallback, this);
        ROS_INFO("DynamicTF node started. Broadcasting 'camera_init_dynamic' frame relative to 'camera_init'.");
    }

private:
    void timerCallback(const ros::TimerEvent& event)
    {
        geometry_msgs::TransformStamped transform_body;

        try {
            // 월드 좌표계(camera_init)를 기준으로 로봇(body)의 위치를 가져옵니다.
            transform_body = tf_buffer_.lookupTransform("camera_init", "body", ros::Time(0));
        }
        catch (tf2::TransformException &ex) {
            ROS_WARN_THROTTLE(1.0, "Could not get transform from 'camera_init' to 'body': %s", ex.what());
            return;
        }

        // 새로운 dynamic TF 메시지를 생성합니다.
        geometry_msgs::TransformStamped dynamic_transform;

        // Header 설정
        dynamic_transform.header.stamp = ros::Time::now();
        dynamic_transform.header.frame_id = "camera_init"; // *** 수정: 부모 프레임을 'camera_init'으로 변경
        dynamic_transform.child_frame_id = "camera_init_dynamic";

        // 데이터 조합
        // XY 위치와 방향(Rotation)은 월드 좌표계인 camera_init 자체를 따릅니다.
        // 즉, 위치는 (0,0)이고 회전은 없습니다.
        dynamic_transform.transform.translation.x = 0.0;
        dynamic_transform.transform.translation.y = 0.0;
        dynamic_transform.transform.rotation.w = 1.0; // 회전이 없는 항등 쿼터니언
        dynamic_transform.transform.rotation.x = 0.0;
        dynamic_transform.transform.rotation.y = 0.0;
        dynamic_transform.transform.rotation.z = 0.0;


        // Z 위치만 body의 Z 위치에서 가져옵니다.
        dynamic_transform.transform.translation.z = transform_body.transform.translation.z;

        // 생성된 TF를 브로드캐스팅합니다.
        tf_broadcaster_.sendTransform(dynamic_transform);
    }

    ros::NodeHandle nh_;
    tf2_ros::Buffer tf_buffer_;
    tf2_ros::TransformListener tf_listener_;
    tf2_ros::TransformBroadcaster tf_broadcaster_;
    ros::Timer timer_;
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "dynamicTF");
    DynamicTFCreator dtc;
    ros::spin();
    return 0;
}