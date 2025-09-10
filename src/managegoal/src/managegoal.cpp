#include <ros/ros.h>
#include <actionlib/server/simple_action_server.h>
#include <move_base_msgs/MoveBaseAction.h>
#include <actionlib_msgs/GoalID.h>
#include <actionlib/client/simple_action_client.h>
#include <geometry_msgs/Twist.h>
#include <std_msgs/String.h>
#include <thread>
#include <atomic>
#include "std_srvs/Empty.h"
#include <utility> 
#include <nav_msgs/Path.h>
#include <std_msgs/Int32.h>
#include <managegoal/remember.h>
#include <geometry_msgs/Pose.h>
#include <tf/transform_datatypes.h>
#include <angles/angles.h>
#include <managegoal/tryloop.h>
#include <managegoal/localtryloop.h>
#include <managegoal/pause_explore.h>
#include <visualization_msgs/MarkerArray.h>
#include <geometry_msgs/Point.h>

/* [주석 처리] rtabmap 의존성 헤더 */
// #include <rtabmap_msgs/MapData.h>
// #include <rtabmap_msgs/OdomInfo.h>
// #include <rtabmap_msgs/Info.h>

/* [주석 처리] managegoal 의존성 헤더 */
 #include <managegoal/operation_cmd.h>

class ManageGoalActionServer {
private:
    ros::NodeHandle nh_;
    actionlib::SimpleActionServer<move_base_msgs::MoveBaseAction> frontier_server_;
    actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction> move_base_client_;
    
    /* [주석 처리] rtabmap 및 managegoal 관련 구독자 멤버 변수 */
    // ros::Subscriber main_vel_sub_, map_graph_sub_, local_cmd_sub_, odomsub_, infosub;
    ros::Subscriber main_vel_sub_, loop_sub_, odomsub_, local_cmd_sub_ ; // rtabmap 및 managegoal 구독자 제외

    std::deque<geometry_msgs::Twist> main_vel_history_;
    std::deque<std_msgs::String> main_mode_history_;
    std::atomic<bool> opening_trigger{false};
    std::atomic<bool> odom_trigger{false};
    size_t previous_nodes_size_ = 0;
    static const size_t MAX_SIZE = 120;
    ros::Publisher operation_cmd_pub_, frontier_trigger_pub_; 
    ros::ServiceServer staircall_server_;
    ros::ServiceServer remember_service_;
    ros::ServiceServer  global_tryloop_service_;
    ros::ServiceClient pause_explore_client_;
    ros::ServiceClient clear_client;
    ros::Time localtryloop_gap = ros::Time(0);
    std::pair<int, geometry_msgs::Pose> current_posevec;
    std::vector<std::pair<int, geometry_msgs::Pose>> remember_goal;
    std::vector<geometry_msgs::Pose> stair_goal;
    std::vector<std::pair<int, geometry_msgs::Pose>>local_loop_vector;
    geometry_msgs::Pose current_pose;
    geometry_msgs::Point global_goal_;
    geometry_msgs::Pose global_goal;

    /* [주석 처리] rtabmap 콜백에서 사용되던 변수 */
    // int loopClosureId;
    // int proximityDetectionId;
    size_t previous_points_count_= 0;
    std::atomic<bool> publish_dummy_{true};
    std::atomic<bool> replay_allowed_{true};
    std::atomic<bool> recovery_{false};
    std::thread replay_manager_;
    int lost_count = 0; 
    const int lost_threshold = 5;
    ros::Timer replay_timer_;
    int frontier_trigger = 0;
    int odom_countdown = 0;
    int replay_count = 0;
    const int max_replays = 120;
    bool goal_active_ = true;
    std::atomic<bool> pause_trigger{false};
    int abort_count = 0;
    ros::Timer remember_timer_, junction_timer_;

public:
    ManageGoalActionServer(ros::NodeHandle& nh) :
        nh_(nh),
        frontier_server_(nh, "manage_goal", boost::bind(&ManageGoalActionServer::executeCallback, this, _1), false),
        move_base_client_("move_base", true)
    {
        global_goal_.x = std::numeric_limits<double>::quiet_NaN();
        global_goal_.y = std::numeric_limits<double>::quiet_NaN();
        global_goal_.z = std::numeric_limits<double>::quiet_NaN();
        
        ROS_INFO("Waiting for move_base action server...");
        move_base_client_.waitForServer();
        ROS_INFO("move_base action server is up!");
        frontier_server_.start();

        /* [주석 처리] rtabmap 토픽 구독 */
        // infosub  = nh_.subscribe("/rtabmap/rtabmap/info",1, &ManageGoalActionServer::infocallback, this);
        // map_graph_sub_ = nh_.subscribe("/rtabmap/rtabmap/mapData", 1, &ManageGoalActionServer::mapGraphCallback, this);

        /* [주석 처리] managegoal 토픽 구독 */
        local_cmd_sub_ = nh_.subscribe("/local_cmd",1, &ManageGoalActionServer::localCmdCallback, this);
        loop_sub_ = nh_.subscribe("/loop_closure_constraints", 10, &ManageGoalActionServer::loopCallback, this);
        global_tryloop_service_ = nh_.advertiseService("/tryloop", &ManageGoalActionServer::globaltryloopCallback, this);
        pause_explore_client_ = nh_.serviceClient<managegoal::pause_explore>("/explore/pause_explore");
        remember_timer_ = nh.createTimer(ros::Duration(5.0), &ManageGoalActionServer::remember_timer_callback, this);
        junction_timer_ = nh.createTimer(ros::Duration(5.0), &ManageGoalActionServer::junction_check_callback, this);
    }

    ~ManageGoalActionServer() {}

    /* [주석 처리] managegoal 의존 콜백 함수. 이제 호출되지 않음. */
    
    void localCmdCallback(const managegoal::operation_cmd& msg){
        if (msg.normal_flag == 0 && pause_trigger) {
            ROS_WARN("opening");
            if(vectraking_goal(stair_goal,global_goal)){
                stair_goal.push_back(global_goal);
                ROS_ERROR("stair goals size: %lu", static_cast<unsigned long>(stair_goal.size()));
            }
            PauseExploreCallback(pause_explore_client_, global_goal_, false);
            pause_trigger = false;
        }
        else if(msg.normal_flag == 1 && !pause_trigger){
            ROS_WARN("resume");
            PauseExploreCallback(pause_explore_client_, global_goal_, true);
            pause_trigger = true;
        }
    }
    

    /* [주석 처리] rtabmap 의존 콜백 함수. 이제 호출되지 않음. */
    /*
    void mapGraphCallback(const rtabmap_msgs::MapData::ConstPtr& msg) {
        if (!msg->graph.poses.empty()) {
            int current_pose_id = msg->graph.posesId.back();
            geometry_msgs::Pose original_pose = msg->graph.poses.back();
            geometry_msgs::Pose modified_pose;
            modified_pose.position.x = original_pose.position.x;
            modified_pose.position.y = original_pose.position.y;
            modified_pose.position.z = 0.0;
            double roll, pitch, yaw;
            tf::Quaternion quat(
                original_pose.orientation.x,
                original_pose.orientation.y,
                original_pose.orientation.z,
                original_pose.orientation.w
            );
            tf::Matrix3x3(quat).getRPY(roll, pitch, yaw);
            tf::Quaternion new_quat = tf::createQuaternionFromYaw(yaw);
            modified_pose.orientation.x = new_quat.x();
            modified_pose.orientation.y = new_quat.y();
            modified_pose.orientation.z = new_quat.z();
            modified_pose.orientation.w = new_quat.w();
            current_posevec = std::make_pair(current_pose_id, modified_pose);
        }
    }

    void infocallback(const rtabmap_msgs::Info::ConstPtr& msg){
        loopClosureId = msg->loopClosureId;
        proximityDetectionId = msg->proximityDetectionId;
    }
    */

    /* [주석 처리] rtabmap 데이터 없이는 이 함수의 로직이 의미가 없으므로 내부 로직을 주석 처리 */
    void remember_timer_callback(const ros::TimerEvent&) {
        /*
        if(goal_active_){
            if (remember_goal.empty()) {
                remember_goal.push_back(current_posevec);
                ROS_INFO("Remember_goal is empty. Added the first pose.");
                return;
            }

            double min_distance = 10000000000000;
            for (const auto& posevec : remember_goal) {
                double dx = current_posevec.second.position.x - posevec.second.position.x;
                double dy = current_posevec.second.position.y - posevec.second.position.y;
                double distance = sqrt(dx * dx + dy * dy);
                if (distance < min_distance) {
                    min_distance = distance;
                }
            }

            if (min_distance >= 1.0) {
                remember_goal.push_back(current_posevec);
                ROS_WARN("New pose added to remember_goal.");
            } else {
                ROS_WARN("Current pose is too close to existing poses.");
            }
        }
        */
    }

    /* [주석 처리] rtabmap 데이터 없이는 이 함수의 로직이 의미가 없으므로 내부 로직을 주석 처리 */
    void junction_check_callback(const ros::TimerEvent&) {
        /*
        const double distance_threshold = 1.5;
        const int id_threshold = 100;
        const ros::Duration ignore_duration(100.0);
        if(goal_active_){
            if ((ros::Time::now() - localtryloop_gap) < ignore_duration) {
                ROS_WARN_THROTTLE(1, "Ignoring localTryLoop calls due to recent success.");
                return;
            }
            for (const auto& remembered_pose : remember_goal) {
                double dx = current_posevec.second.position.x - remembered_pose.second.position.x;
                double dy = current_posevec.second.position.y - remembered_pose.second.position.y;
                double distance = sqrt(dx * dx + dy * dy);

                if (distance < distance_threshold) {
                    int id_difference = abs(current_posevec.first - remembered_pose.first);
                }
            }
        }
        */
    }

    bool tracking_goal(const geometry_msgs::Point& new_goal) {
        if (std::isnan(global_goal_.x) && std::isnan(global_goal_.y) && std::isnan(global_goal_.z)) {
            ROS_INFO("Initial global goal, accepting new goal");
            return true;
        }

        double dx = new_goal.x - global_goal_.x;
        double dy = new_goal.y - global_goal_.y;
        double distance = sqrt(dx * dx + dy * dy);
        const double threshold = 0.01;

        if (distance < threshold) {
            ROS_INFO_THROTTLE(1,"Same goal");
            return false;
        } else {
            ROS_INFO("New goal");
            return true;
        }
    }

    bool vectraking_goal(const std::vector<geometry_msgs::Pose>& goals, const geometry_msgs::Pose& new_goal) {
        if (goals.empty()) {
            return true;
        }
        const double threshold = 0.5;
        for (const auto& goal : goals) {
            double dx = new_goal.position.x - goal.position.x;
            double dy = new_goal.position.y - goal.position.y;
            double distance = sqrt(dx * dx + dy * dy);
            if (distance < threshold) {
                ROS_WARN("Distance between new_goal and existing goal: %.3f", distance);
                return false;
            }
        }
        return true;
    }

    void executeCallback(const move_base_msgs::MoveBaseGoalConstPtr& goal) {
        if (opening_trigger == true) {
            ROS_WARN("open true");
            if(vectraking_goal(stair_goal,current_pose)){
                stair_goal.push_back(current_pose);
                ROS_ERROR("stair goals size: %lu", static_cast<unsigned long>(stair_goal.size()));
            }
            return;
        } 

        if(!pause_trigger){
            ROS_WARN("pause");
            frontier_server_.setAborted();
            return;
        }

        global_goal = goal->target_pose.pose;
        bool stair_check = vectraking_goal(stair_goal,global_goal);
        if(!stair_check && pause_trigger){
            frontier_server_.setAborted();
            ROS_ERROR("revisit opening");
        }

        bool tracking = tracking_goal(goal->target_pose.pose.position);

        if (tracking && goal_active_) {
            ROS_WARN("sendgoal");
            move_base_client_.sendGoal(*goal);
            actionlib::SimpleClientGoalState state = move_base_client_.getState();
            ROS_INFO("Move base status: %s", state.toString().c_str());
        }
            
        global_goal_ = goal->target_pose.pose.position;
        global_goal = goal->target_pose.pose;
    
        actionlib::SimpleClientGoalState state = move_base_client_.getState();

        if(state == actionlib::SimpleClientGoalState::ABORTED){
            ROS_WARN("current frontier is aborted.");
            frontier_server_.setAborted();
            std_srvs::Empty clear_srv;
            if (clear_client.call(clear_srv)) {
                ROS_INFO("Cleared costmaps successfully in!!!!!!!!!!!!!!!!!!!!!!");
            } else {
                ROS_ERROR("Failed to clear costmaps.");
            }
            return;
        }
        
        else {
            frontier_server_.setSucceeded();
            abort_count = 0;
            return;
        }
    }

    void PauseExploreCallback(ros::ServiceClient& client, geometry_msgs::Point goal, bool flag){
        managegoal::pause_explore srv;
        srv.request.pose = goal;
        srv.request.flag = flag;
        if (!client.call(srv)) {
            ROS_ERROR("Failed to call service");
        }   
    }

    bool globaltryloopCallback(managegoal::tryloop::Request &req, managegoal::tryloop::Response &res) {
        goal_active_ = false;
        ROS_WARN("globaltryloop called");

        move_base_msgs::MoveBaseGoal new_goal;
        new_goal.target_pose.header.frame_id = "camera_init";
        new_goal.target_pose.header.stamp = ros::Time::now();
        new_goal.target_pose.pose.position.x = 0.0;
        new_goal.target_pose.pose.position.y = 0.0;
        new_goal.target_pose.pose.position.z = 0.0;
        new_goal.target_pose.pose.orientation.w = 1.0;

        actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction> ac("move_base", true);
        ac.waitForServer();
        ac.sendGoal(new_goal);

        bool finished_before_timeout = ac.waitForResult(ros::Duration(50.0));
        
        /* [주석 처리] rtabmap ID 기반의 루프 클로저 확인 로직. 대신 goal 성공 여부로 판단. */
        if (finished_before_timeout) {
            if (ac.getState() == actionlib::SimpleClientGoalState::SUCCEEDED) {
                ROS_WARN("full succeed");
                res.success = true;
            } else {
                res.success = false;
            }
        } else {
            res.success = false;
        }

        goal_active_ = false;
        ROS_ERROR("Terminate all scanning");
        return true;
    }
    void loopCallback(const visualization_msgs::MarkerArray::ConstPtr& msg)
{
    // 1. Find the 'loop_edges' marker from the array.
    const visualization_msgs::Marker* edges_marker = nullptr;
    for (const auto& marker : msg->markers)
    {
      if (marker.ns == "loop_edges" && marker.type == visualization_msgs::Marker::LINE_LIST)
      {
        edges_marker = &marker;
        break;
      }
    }

    // If the marker is not found, exit the function.
    if (!edges_marker)
    {
      return;
    }

    // 3. Get the total number of points that make up the edges.
    size_t current_points_count = edges_marker->points.size();

    // 4. Detect a new loop closure by checking if the number of points has increased.
    // The point count must be even for a LINE_LIST.
    if (current_points_count > previous_points_count_ && current_points_count % 2 == 0)
    {
      ROS_INFO("-----------------------------------------");
      ROS_INFO("New Loop Closure Event Detected: true");

      // 5. Extract the primary "new node" for this event.
      // This is the common endpoint for all new edges, representing the current robot pose.
      geometry_msgs::Point new_node_point = edges_marker->points[previous_points_count_ + 1];
      ROS_INFO("New Loop Closure Node at: [%.4f, %.4f, %.4f]",
               new_node_point.x, new_node_point.y, new_node_point.z);

      // 6. For debugging, log all newly added edges.
      ROS_INFO("Newly Added Edges:");
      for (size_t i = previous_points_count_; i < current_points_count; i += 2)
      {
        const auto& start_point = edges_marker->points[i];
        const auto& end_point = edges_marker->points[i+1];
        ROS_INFO("  - Edge: Start[%.4f, %.4f, %.4f] -> End[%.4f, %.4f, %.4f]",
                 start_point.x, start_point.y, start_point.z,
                 end_point.x, end_point.y, end_point.z);
      }
      ROS_INFO("-----------------------------------------");

      // After processing, update the point count for the next callback.
      previous_points_count_ = current_points_count;
    }
    else if (current_points_count < previous_points_count_)
    {
      // Handle cases where the marker array might be reset.
      ROS_WARN("MarkerArray point count decreased. Resetting count.");
      previous_points_count_ = current_points_count;
    }
    else
    {
      // No new edges were detected in this message.
      ROS_DEBUG("Received loop closure markers. No new edges detected.");
    }
}


    bool localTryLoop(int target_id, const geometry_msgs::Pose& target_pose) {
        goal_active_ = false;
        ROS_WARN("localTryLoop called");

        move_base_msgs::MoveBaseGoal new_goal;
        new_goal.target_pose.header.frame_id = "camera_init";
        new_goal.target_pose.header.stamp = ros::Time::now();
        new_goal.target_pose.pose = target_pose;

        actionlib::SimpleActionClient<move_base_msgs::MoveBaseAction> ac("move_base", true);
        ac.waitForServer();
        ac.sendGoal(new_goal);
        
        bool loopdetection = false;
        ros::Time start_time = ros::Time::now();
        bool finished_before_timeout = ac.waitForResult(ros::Duration(20.0));

        if(finished_before_timeout && ac.getState() == actionlib::SimpleClientGoalState::SUCCEEDED) {
             ROS_INFO("Goal succeeded.");
             loopdetection = true;
        }

        /* [주석 처리] rtabmap ID 기반의 루프 클로저 확인 로직 */
        /*
        while (ros::ok()) {
            ros::spinOnce();
            actionlib::SimpleClientGoalState state = ac.getState();

            if (state == actionlib::SimpleClientGoalState::SUCCEEDED) {
                ROS_INFO("Goal succeeded.");
                loopdetection = true;
                break;
            } else if (state == actionlib::SimpleClientGoalState::ABORTED) {
                ROS_WARN("Goal aborted.");
                break;
            }

            if (loopClosureId > target_id - 10 && loopClosureId < target_id + 10) {
                ROS_WARN("Global loop succeeded.");
                loopdetection = true;
                break;
            } else if (proximityDetectionId > target_id - 50 && proximityDetectionId < target_id + 50) {
                localloopcounter++;
            }

            if (localloopcounter > 3) {
                ROS_WARN("3 local loops succeeded.");
                loopdetection = true;
                break;
            }

            if (ros::Time::now() - start_time > ros::Duration(20.0)) {
                ROS_ERROR("localTryLoop timeout.");
                break;
            }

            ros::Duration(0.1).sleep();
        }
        */

        if (loopdetection) {
            // [주석 처리] current_posevec은 더 이상 유효한 ID를 가지지 않음
            // local_loop_vector.push_back(std::make_pair(current_posevec.first, current_posevec.second));
            // local_loop_vector.push_back(std::make_pair(target_id, target_pose));
            localtryloop_gap = ros::Time::now();
            goal_active_ = true;
            return true;
        }

        goal_active_ = true;
        return false;
    }
};

int main(int argc, char** argv)
{
    ros::init(argc, argv, "managegoal");
    ros::NodeHandle nh;

    ROS_INFO("Starting ManageGoalActionServer...");
    ManageGoalActionServer server(nh);

    ros::Rate loop_rate(10);
    ros::spin();

    return 0;
}