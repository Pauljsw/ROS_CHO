#!/usr/bin/env python3

import cv2
import numpy as np
import open3d as o3d
import json
import os
import glob
from pathlib import Path

class RGBDToPointCloud:
    def __init__(self, result_dir="~/result"):
        self.result_dir = os.path.expanduser(result_dir)
        self.rgb_dir = os.path.join(self.result_dir, "rgb")
        self.depth_dir = os.path.join(self.result_dir, "depth")
        self.pointcloud_dir = os.path.join(self.result_dir, "pointclouds")
        self.camera_info_path = os.path.join(self.result_dir, "camera_info.json")
        
        # Point Cloud 저장 디렉토리 생성
        if not os.path.exists(self.pointcloud_dir):
            os.makedirs(self.pointcloud_dir)
            print(f"Created directory: {self.pointcloud_dir}")
        
        # Camera info 로드
        self.load_camera_info()
        
    def load_camera_info(self):
        """Camera info JSON 파일 로드"""
        try:
            with open(self.camera_info_path, 'r') as f:
                self.camera_info = json.load(f)
            
            # 카메라 내부 파라미터 추출
            self.fx = self.camera_info['fx']
            self.fy = self.camera_info['fy'] 
            self.cx = self.camera_info['cx']
            self.cy = self.camera_info['cy']
            self.width = self.camera_info['width']
            self.height = self.camera_info['height']
            
            print(f"Camera parameters loaded:")
            print(f"  Image size: {self.width} x {self.height}")
            print(f"  Focal length: fx={self.fx:.2f}, fy={self.fy:.2f}")
            print(f"  Principal point: cx={self.cx:.2f}, cy={self.cy:.2f}")
            
        except FileNotFoundError:
            print(f"Error: Camera info file not found at {self.camera_info_path}")
            print("Please run save_camera_info.py first!")
            exit(1)
        except Exception as e:
            print(f"Error loading camera info: {e}")
            exit(1)
    
    def get_image_pairs(self):
        """RGB-Depth 이미지 쌍 찾기"""
        rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        depth_files = sorted(glob.glob(os.path.join(self.depth_dir, "*.png")))
        
        print(f"Found {len(rgb_files)} RGB images and {len(depth_files)} depth images")
        
        # 타임스탬프 기반으로 매칭
        pairs = []
        for rgb_file in rgb_files:
            rgb_name = os.path.basename(rgb_file)
            # 파일명에서 타임스탬프 추출 (rgb_timestamp_datetime_count.png)
            parts = rgb_name.split('_')
            if len(parts) >= 4:
                timestamp_secs = parts[1]
                timestamp_nsecs = parts[2] 
                
                # 해당하는 depth 파일 찾기
                depth_pattern = f"depth_{timestamp_secs}_{timestamp_nsecs}_*.png"
                depth_matches = glob.glob(os.path.join(self.depth_dir, depth_pattern))
                
                if depth_matches:
                    pairs.append((rgb_file, depth_matches[0]))
                    
        print(f"Found {len(pairs)} matching RGB-Depth pairs")
        return pairs
    
    def create_pointcloud(self, rgb_path, depth_path, save_path=None):
        """RGB-D 이미지로부터 Point Cloud 생성"""
        print(f"Processing: {os.path.basename(rgb_path)} + {os.path.basename(depth_path)}")
        
        # 이미지 로드
        rgb_image = cv2.imread(rgb_path)
        depth_image = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)  # 16-bit depth
        
        if rgb_image is None or depth_image is None:
            print(f"Error: Could not load images")
            return None
            
        # BGR to RGB 변환
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        
        # Open3D 이미지 객체 생성
        o3d_rgb = o3d.geometry.Image(rgb_image)
        o3d_depth = o3d.geometry.Image(depth_image)
        
        # RGBD 이미지 생성
        rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d_rgb, 
            o3d_depth,
            depth_scale=1000.0,  # 밀리미터를 미터로 변환
            depth_trunc=10.0,    # 10미터 이상 제거
            convert_rgb_to_intensity=False
        )
        
        # 카메라 내부 파라미터 설정
        intrinsic = o3d.camera.PinholeCameraIntrinsic(
            width=self.width,
            height=self.height, 
            fx=self.fx,
            fy=self.fy,
            cx=self.cx,
            cy=self.cy
        )
        
        # Point Cloud 생성
        pointcloud = o3d.geometry.PointCloud.create_from_rgbd_image(
            rgbd_image, 
            intrinsic
        )
        
        # 통계 정보 출력
        num_points = len(pointcloud.points)
        print(f"  Generated {num_points:,} points")
        
        if num_points == 0:
            print("  Warning: No points generated!")
            return None
        
        # 이상치 제거 (선택사항)
        pointcloud, _ = pointcloud.remove_statistical_outlier(
            nb_neighbors=20, 
            std_ratio=2.0
        )
        
        num_points_cleaned = len(pointcloud.points)
        print(f"  After cleaning: {num_points_cleaned:,} points")
        
        # 파일 저장
        if save_path:
            # PLY 형식으로 저장 (색상 포함)
            ply_path = save_path.replace('.pcd', '.ply')
            o3d.io.write_point_cloud(ply_path, pointcloud)
            print(f"  Saved to: {ply_path}")
            
            # PCD 형식으로도 저장
            o3d.io.write_point_cloud(save_path, pointcloud)
            print(f"  Saved to: {save_path}")
        
        return pointcloud
    
    def process_all_images(self):
        """모든 RGB-D 이미지 쌍을 Point Cloud로 변환"""
        pairs = self.get_image_pairs()
        
        if not pairs:
            print("No image pairs found!")
            return
        
        print(f"\nStarting Point Cloud generation for {len(pairs)} pairs...")
        print("="*60)
        
        successful = 0
        for i, (rgb_path, depth_path) in enumerate(pairs, 1):
            # 출력 파일명 생성
            rgb_basename = os.path.basename(rgb_path)
            timestamp_parts = rgb_basename.split('_')[1:3]  # secs, nsecs 추출
            output_name = f"pointcloud_{timestamp_parts[0]}_{timestamp_parts[1]}.pcd"
            output_path = os.path.join(self.pointcloud_dir, output_name)
            
            print(f"\n[{i}/{len(pairs)}] Processing pair:")
            
            try:
                pointcloud = self.create_pointcloud(rgb_path, depth_path, output_path)
                if pointcloud is not None:
                    successful += 1
                    
            except Exception as e:
                print(f"  Error processing pair: {e}")
                continue
        
        print(f"\n" + "="*60)
        print(f"Point Cloud generation complete!")
        print(f"Successfully processed: {successful}/{len(pairs)} pairs")
        print(f"Point clouds saved to: {self.pointcloud_dir}")
        
        # 첫 번째 Point Cloud 시각화 제안
        if successful > 0:
            first_pcd = glob.glob(os.path.join(self.pointcloud_dir, "*.pcd"))[0]
            print(f"\nTo visualize the first point cloud, run:")
            print(f"python3 -c \"import open3d as o3d; pcd = o3d.io.read_point_cloud('{first_pcd}'); o3d.visualization.draw_geometries([pcd])\"")

def main():
    print("RGB-D to Point Cloud Converter")
    print("="*40)
    
    # Point Cloud 변환기 초기화
    converter = RGBDToPointCloud()
    
    # 모든 이미지 처리
    converter.process_all_images()

if __name__ == "__main__":
    main()