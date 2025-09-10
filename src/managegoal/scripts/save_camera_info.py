#!/usr/bin/env python3

import rospy
import json
import os
from sensor_msgs.msg import CameraInfo

class CameraInfoSaver:
    def __init__(self):
        rospy.init_node('camera_info_saver', anonymous=True)
        
        # 저장 경로 설정
        self.save_dir = os.path.expanduser("~/result")
        if not os.path.exists(self.save_dir):
            os.makedirs(self.save_dir)
        
        self.saved = False
        
        # 구독자 설정
        self.camera_info_sub = rospy.Subscriber('/k4a/rgb/camera_info', CameraInfo, self.camera_info_callback)
        
        rospy.loginfo("Camera Info Saver started")
        rospy.loginfo(f"Will save to: {self.save_dir}/camera_info.json")

    def camera_info_callback(self, msg):
        """Camera Info 콜백 - 1번만 저장"""
        if self.saved:
            return
            
        try:
            # CameraInfo를 딕셔너리로 변환
            camera_data = {
                'width': msg.width,
                'height': msg.height,
                'distortion_model': msg.distortion_model,
                'D': list(msg.D),  # 왜곡 계수
                'K': list(msg.K),  # 내부 행렬 (3x3을 1x9로 저장)
                'R': list(msg.R),  # 회전 행렬  
                'P': list(msg.P),  # 투영 행렬
                'frame_id': msg.header.frame_id,
                # 3x3 행렬 형태로도 저장 (사용하기 편하게)
                'K_matrix': [
                    [msg.K[0], msg.K[1], msg.K[2]],
                    [msg.K[3], msg.K[4], msg.K[5]], 
                    [msg.K[6], msg.K[7], msg.K[8]]
                ],
                # 주요 파라미터 별도 추출
                'fx': msg.K[0],
                'fy': msg.K[4], 
                'cx': msg.K[2],
                'cy': msg.K[5]
            }
            
            # JSON 파일로 저장
            json_path = os.path.join(self.save_dir, 'camera_info.json')
            with open(json_path, 'w') as f:
                json.dump(camera_data, f, indent=2)
            
            rospy.loginfo(f"Camera info saved to: {json_path}")
            rospy.loginfo(f"Image size: {msg.width} x {msg.height}")
            rospy.loginfo(f"Focal length: fx={camera_data['fx']:.2f}, fy={camera_data['fy']:.2f}")
            rospy.loginfo(f"Principal point: cx={camera_data['cx']:.2f}, cy={camera_data['cy']:.2f}")
            
            self.saved = True
            rospy.loginfo("Camera info collection complete! Shutting down...")
            rospy.signal_shutdown("Camera info saved successfully")
            
        except Exception as e:
            rospy.logerr(f"Error saving camera info: {e}")

if __name__ == '__main__':
    try:
        saver = CameraInfoSaver()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
