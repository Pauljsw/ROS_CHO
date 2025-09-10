#!/usr/bin/env python3
"""
Bag 파일에서 RGB와 Depth 카메라의 camera_info 추출
"""

import rospy
import rosbag
import json
import os
from sensor_msgs.msg import CameraInfo

class CameraInfoExtractor:
    def __init__(self, bag_path, output_dir):
        self.bag_path = bag_path
        self.output_dir = os.path.expanduser(output_dir)
        
        # 출력 디렉토리 생성
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Created directory: {self.output_dir}")
        
        self.rgb_camera_info = None
        self.depth_camera_info = None
        
    def extract_camera_info(self):
        """Bag 파일에서 camera info 추출"""
        print(f"Opening bag file: {self.bag_path}")
        
        try:
            bag = rosbag.Bag(self.bag_path, 'r')
            
            # Bag 정보 출력
            info = bag.get_type_and_topic_info()
            print(f"\n=== Bag Topics ===")
            for topic, topic_info in info.topics.items():
                if 'camera_info' in topic:
                    print(f"  {topic}: {topic_info.message_count} messages")
            
            # Camera info 토픽들 찾기
            rgb_info_topic = None
            depth_info_topic = None
            
            for topic in info.topics.keys():
                if 'camera_info' in topic:
                    if 'rgb' in topic or 'color' in topic:
                        rgb_info_topic = topic
                    elif 'depth' in topic:
                        depth_info_topic = topic
            
            print(f"\nFound topics:")
            print(f"  RGB camera info: {rgb_info_topic}")
            print(f"  Depth camera info: {depth_info_topic}")
            
            # Camera info 메시지 읽기
            for topic, msg, t in bag.read_messages():
                if topic == rgb_info_topic and self.rgb_camera_info is None:
                    self.rgb_camera_info = msg
                    print(f"✓ RGB camera info extracted")
                    
                elif topic == depth_info_topic and self.depth_camera_info is None:
                    self.depth_camera_info = msg  
                    print(f"✓ Depth camera info extracted")
                
                # 둘 다 찾았으면 종료
                if self.rgb_camera_info and self.depth_camera_info:
                    break
            
            bag.close()
            
        except Exception as e:
            print(f"Error reading bag file: {e}")
            return False
        
        return True
    
    def camera_info_to_dict(self, camera_info):
        """CameraInfo 메시지를 딕셔너리로 변환"""
        return {
            'width': camera_info.width,
            'height': camera_info.height,
            'distortion_model': camera_info.distortion_model,
            'D': list(camera_info.D),  # 왜곡 계수
            'K': list(camera_info.K),  # 내부 행렬 (3x3을 1x9로 저장)
            'R': list(camera_info.R),  # 회전 행렬  
            'P': list(camera_info.P),  # 투영 행렬
            'frame_id': camera_info.header.frame_id,
            # 3x3 행렬 형태로도 저장
            'K_matrix': [
                [camera_info.K[0], camera_info.K[1], camera_info.K[2]],
                [camera_info.K[3], camera_info.K[4], camera_info.K[5]], 
                [camera_info.K[6], camera_info.K[7], camera_info.K[8]]
            ],
            # 주요 파라미터 별도 추출
            'fx': camera_info.K[0],
            'fy': camera_info.K[4], 
            'cx': camera_info.K[2],
            'cy': camera_info.K[5]
        }
    
    def save_camera_info(self):
        """추출한 camera info를 JSON 파일로 저장"""
        if not self.rgb_camera_info or not self.depth_camera_info:
            print("Error: Camera info not extracted properly")
            return False
        
        # RGB camera info 저장
        rgb_data = self.camera_info_to_dict(self.rgb_camera_info)
        rgb_path = os.path.join(self.output_dir, 'rgb_camera_info.json')
        with open(rgb_path, 'w') as f:
            json.dump(rgb_data, f, indent=2)
        print(f"✓ RGB camera info saved to: {rgb_path}")
        
        # Depth camera info 저장  
        depth_data = self.camera_info_to_dict(self.depth_camera_info)
        depth_path = os.path.join(self.output_dir, 'depth_camera_info.json')
        with open(depth_path, 'w') as f:
            json.dump(depth_data, f, indent=2)
        print(f"✓ Depth camera info saved to: {depth_path}")
        
        # 통합 정보 출력
        print(f"\n=== Camera Parameters Comparison ===")
        print(f"RGB  - Size: {rgb_data['width']}x{rgb_data['height']}, fx={rgb_data['fx']:.1f}, fy={rgb_data['fy']:.1f}")
        print(f"Depth- Size: {depth_data['width']}x{depth_data['height']}, fx={depth_data['fx']:.1f}, fy={depth_data['fy']:.1f}")
        
        return True

def main():
    # 파라미터 설정
    bag_path = "/home/sungwoo/ros_bridge_seunghun/2025-09-09-13-53-13.bag"
    output_dir = "~/camera_calibration_data"
    
    print("=== Camera Info Extractor ===")
    print(f"Bag file: {bag_path}")
    print(f"Output dir: {output_dir}")
    
    # Camera info 추출
    extractor = CameraInfoExtractor(bag_path, output_dir)
    
    if extractor.extract_camera_info():
        if extractor.save_camera_info():
            print("\n✅ Camera info extraction completed successfully!")
        else:
            print("\n❌ Failed to save camera info")
    else:
        print("\n❌ Failed to extract camera info from bag")

if __name__ == "__main__":
    main()
