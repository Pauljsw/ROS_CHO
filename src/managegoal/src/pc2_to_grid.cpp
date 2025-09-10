#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <nav_msgs/OccupancyGrid.h>
#include <pcl/filters/voxel_grid.h> // VoxelGrid 필터 헤더 추가
// PCL 관련 헤더
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>

class PointCloudToGridConverter {
public:
    PointCloudToGridConverter() : nh_("~") {
        // 파라미터 로드
        loadParams();

        // Publisher와 Subscriber 설정
        pub_ = nh_.advertise<nav_msgs::OccupancyGrid>("/projected_map", 1);
        sub_ = nh_.subscribe("/velodyne_points", 1, &PointCloudToGridConverter::cloudCallback, this);

        // OccupancyGrid 메시지 초기화
        initializeGrid();
    }

private:
    // 파라미터 로드 함수
    void loadParams() {
        nh_.param<double>("resolution", resolution_, 0.05); // 그리드 해상도 (m/cell)
        nh_.param<int>("width", width_, 5000); // 그리드 너비 (cells)
        nh_.param<int>("height", height_, 5000); // 그리드 높이 (cells)
        nh_.param<double>("min_height", min_height_, -0.4); // 장애물로 간주할 최소 높이
        nh_.param<double>("max_height", max_height_, 1.0); // 장애물로 간주할 최대 높이
        nh_.param<std::string>("map_frame", map_frame_, "base_link");
    }

    // 그리드 초기화 함수
    void initializeGrid() {
        grid_.header.frame_id = map_frame_;
        grid_.info.resolution = resolution_;
        grid_.info.width = width_;
        grid_.info.height = height_;
        
        // 그리드의 원점 설정 (맵의 중앙을 (0,0)으로 설정)
        grid_.info.origin.position.x = - (width_ / 2.0) * resolution_;
        grid_.info.origin.position.y = - (height_ / 2.0) * resolution_;
        grid_.info.origin.position.z = 0.0;
        grid_.info.origin.orientation.w = 1.0;

        // 그리드 데이터 배열 크기 조절 및 초기화 (0: free)
        grid_.data.resize(width_ * height_, 0);
    }

    // PointCloud2 콜백 함수
    void cloudCallback(const sensor_msgs::PointCloud2ConstPtr& input_msg) {
        // PointCloud2 메시지를 PCL PointCloud로 변환
        pcl::PointCloud<pcl::PointXYZ> cloud;
        pcl::fromROSMsg(*input_msg, cloud);



        // ==================== 다운샘플링 추가 시작 ====================
        // 2. VoxelGrid 필터를 적용하여 포인트 클라우드 다운샘플링
        pcl::PointCloud<pcl::PointXYZ>::Ptr downsampled_cloud(new pcl::PointCloud<pcl::PointXYZ>());
        pcl::VoxelGrid<pcl::PointXYZ> sor;
        sor.setInputCloud(cloud.makeShared());
        sor.setLeafSize(0.01f, 0.01f, 0.01f); // 1cm 단위로 다운샘플링
        sor.filter(cloud);
        // ===================== 다운샘플링 추가 끝 ======================




        // 그리드 데이터 초기화 (모든 셀을 'free' 상태인 0으로 설정)
        std::fill(grid_.data.begin(), grid_.data.end(), 0);

        // 그리드 헤더 정보 업데이트
        grid_.header.stamp = ros::Time::now();

        for (const auto& point : cloud.points) {
            // Z축 높이 필터링: 지정된 높이 범위 내의 포인트만 장애물로 간주
            if (point.z > min_height_ && point.z < max_height_) {
                // 포인트의 월드 좌표를 그리드 셀 인덱스로 변환
                int grid_x = (point.x - grid_.info.origin.position.x) / resolution_;
                int grid_y = (point.y - grid_.info.origin.position.y) / resolution_;

                // 그리드 범위 내에 있는지 확인
                if (grid_x >= 0 && grid_x < width_ && grid_y >= 0 && grid_y < height_) {
                    int index = grid_y * width_ + grid_x;
                    grid_.data[index] = 100; // 점유(occupied) 상태로 표시
                }
            }
        }

        // 변환된 OccupancyGrid 메시지 발행
        pub_.publish(grid_);
    }

    ros::NodeHandle nh_;
    ros::Subscriber sub_;
    ros::Publisher pub_;
    nav_msgs::OccupancyGrid grid_;

    // 파라미터 변수
    double resolution_;
    int width_, height_;
    double min_height_, max_height_;
    std::string map_frame_;
};

int main(int argc, char** argv) {
    ros::init(argc, argv, "pc2_to_grid");
    PointCloudToGridConverter converter;
    ros::spin();
    return 0;
}

