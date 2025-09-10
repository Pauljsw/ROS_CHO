#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
from sensor_msgs.msg import Image, PointCloud2
from cv_bridge import CvBridge
import cv2
import os
import numpy as np
from datetime import datetime
import message_filters
import threading
import shutil

class MultiCameraSaver:
    # __init__ 메서드가 전체 토픽 이름을 직접 받도록 수정합니다.
    def __init__(self, camera_name, rgb_topic, depth_topic):
        """
        하나의 카메라에 대한 데이터 저장을 담당하는 클래스.
        camera_name: 'FR', 'BX' 등 카메라의 고유 이름
        rgb_topic, depth_topic: 구독할 전체 토픽 이름
        """
        self.camera_name = camera_name
        rospy.loginfo(f"[{self.camera_name}] 카메라 세이버 초기화 중...")

        self.bridge = CvBridge()
        
        # 기본 저장 경로 설정
        self.base_save_dir = "/home/sungwoo/ros_bridge_seunghun/RGBDresult_0826_manual"
        
        # 각 카메라의 최상위 폴더 경로를 정의합니다.
        camera_specific_dir = os.path.join(self.base_save_dir, self.camera_name)
        
        # 만약 해당 폴더가 이미 존재하면, 폴더와 그 안의 모든 내용을 삭제합니다.
        if os.path.exists(camera_specific_dir):
            rospy.logwarn(f"[{self.camera_name}] 기존 데이터 폴더를 삭제합니다: {camera_specific_dir}")
            shutil.rmtree(camera_specific_dir)
        
        # 각 데이터 타입별 저장 경로를 카메라 이름에 따라 동적으로 생성
        self.rgb_save_dir = os.path.join(self.base_save_dir, self.camera_name, "rgb")
        self.depth_save_dir = os.path.join(self.base_save_dir, self.camera_name, "depth")
        
        # 필요한 모든 디렉토리 생성 (이제 항상 새로 생성됩니다)
        for directory in [self.rgb_save_dir, self.depth_save_dir]:
            os.makedirs(directory)
        
        self.rgb_topic = rgb_topic
        self.depth_topic = depth_topic
        
        self.save_count = 0
        
        self.latest_data = None
        self.data_lock = threading.Lock()
        
        # --- <<<<<<<<<<<< 수정된 부분: RGB와 Depth 2개 토픽만 동기화 >>>>>>>>>>>>> ---
        rgb_sub = message_filters.Subscriber(self.rgb_topic, Image)
        depth_sub = message_filters.Subscriber(self.depth_topic, Image)
        
        self.ts = message_filters.ApproximateTimeSynchronizer(
            [rgb_sub, depth_sub], 
            queue_size=10, 
            slop=0.2
        )
        # 동기화된 메시지가 도착하면 최신 데이터를 업데이트하는 콜백을 호출
        self.ts.registerCallback(self.update_latest_data_callback)
        
        # 1Hz 주기로 데이터를 저장하는 타이머 생성
        self.save_timer = rospy.Timer(rospy.Duration(0.5), self.save_data_callback)
        
        rospy.loginfo(f"=== [{self.camera_name}] 카메라 저장 노드 설정 완료 (저장 주기: 1 Hz) ===")
        rospy.loginfo(f"  - RGB 토픽: {self.rgb_topic}")
        rospy.loginfo(f"  - Depth 토픽: {self.depth_topic}")
        rospy.loginfo(f"  - 저장 경로: {os.path.join(self.base_save_dir, self.camera_name)}")

    def generate_filename(self, image_type, timestamp, count):
        timestamp_str = f"{timestamp.secs:010d}_{timestamp.nsecs:09d}"
        dt = datetime.fromtimestamp(timestamp.to_sec())
        datetime_str = dt.strftime('%Y%m%d_%H%M%S')
        filename = f"{self.camera_name}_{image_type}_{timestamp_str}_{datetime_str}_{count}"
        return filename

    def update_latest_data_callback(self, rgb_msg, depth_msg):
        """동기화된 최신 메시지들을 클래스 변수에 저장합니다."""
        with self.data_lock:
            self.latest_data = (rgb_msg, depth_msg)

    def save_data_callback(self, event):
        """타이머에 의해 주기적으로 호출되어 데이터를 저장합니다."""
        current_data_to_save = None
        with self.data_lock:
            if self.latest_data is not None:
                current_data_to_save = self.latest_data
                self.latest_data = None

        if current_data_to_save is None:
            rospy.logwarn(f"[{self.camera_name}] 1초 동안 저장할 새로운 동기화 데이터가 없습니다.")
            return

        # --- <<<<<<<<<<<< 수정된 부분: PointCloud 메시지 제거 >>>>>>>>>>>>> ---
        rgb_msg, depth_msg = current_data_to_save
        timestamp = rgb_msg.header.stamp
        
        # 1. RGB 이미지 저장
        try:
            cv_image = self.bridge.imgmsg_to_cv2(rgb_msg, "bgr8")
            filename = self.generate_filename("rgb", timestamp, self.save_count)
            filepath = os.path.join(self.rgb_save_dir, f"{filename}.png")
            cv2.imwrite(filepath, cv_image)
            rospy.loginfo(f"RGB 저장: {filename}.png")
        except Exception as e:
            rospy.logerr(f"[{self.camera_name}] RGB 저장 오류: {e}")
        
        # 2. Depth 이미지 저장
        try:
            # ROS 메시지를 16비트 단일 채널 Numpy 배열로 변환
            if depth_msg.encoding == "16UC1":
                cv_depth_16u = self.bridge.imgmsg_to_cv2(depth_msg, "16UC1")
            elif depth_msg.encoding == "Y16":
                cv_depth_16u = self.bridge.imgmsg_to_cv2(depth_msg, "mono16")
            elif depth_msg.encoding == "32FC1":
                cv_depth_32f = self.bridge.imgmsg_to_cv2(depth_msg, "32FC1")
                cv_depth_16u = (cv_depth_32f * 1000).astype(np.uint16)
            else:
                # 다른 인코딩일 경우를 대비한 예외 처리
                cv_depth_16u = self.bridge.imgmsg_to_cv2(depth_msg, "passthrough").astype(np.uint16)
            
            # 원본 16비트 데이터를 손실 없이 그대로 파일에 저장합니다.
            filename = self.generate_filename("depth", timestamp, self.save_count)
            filepath = os.path.join(self.depth_save_dir, f"{filename}.png")
            cv2.imwrite(filepath, cv_depth_16u) # 16비트 원본 데이터를 저장
            rospy.loginfo(f"Depth (16-bit raw) 저장: {filename}.png")
        except Exception as e:
            rospy.logerr(f"[{self.camera_name}] Depth 저장 오류: {e}")
        
        self.save_count += 1

def main():
    rospy.init_node('multi_camera_data_saver', anonymous=True)
    
    # --- <<<<<<<<<<<< 수정된 부분: PointCloud 토픽 인자 제거 >>>>>>>>>>>>> ---
    saver_fr = MultiCameraSaver(
        camera_name='FR',
        rgb_topic='/camera_FR/color/image_raw',
        depth_topic='/camera_FR/depth/image_raw'
    )
    
    saver_bx = MultiCameraSaver(
        camera_name='BX',
        rgb_topic='/camera_BX/color/image_raw',
        depth_topic='/camera_BX/depth/image_raw'
    )
    
    rospy.loginfo("모든 카메라 세이버가 실행되었습니다. 데이터 저장을 시작합니다.")
    
    rospy.spin()

if __name__ == '__main__':
    try:
        main()
    except rospy.ROSInterruptException:
        rospy.loginfo("프로그램이 종료되었습니다.")
    except Exception as e:
        rospy.logerr(f"치명적인 오류 발생: {e}")
