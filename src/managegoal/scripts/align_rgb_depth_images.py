#!/usr/bin/env python3
"""
RGB와 Depth 이미지를 올바르게 정렬하는 스크립트
Camera calibration parameters를 고려한 정확한 alignment
"""

import cv2
import numpy as np
import json
import os
import glob
from pathlib import Path

class RGBDepthAligner:
    def __init__(self, calibration_dir, rgb_dir, depth_dir, output_dir):
        self.calibration_dir = os.path.expanduser(calibration_dir)
        self.rgb_dir = rgb_dir
        self.depth_dir = depth_dir
        self.output_dir = output_dir
        
        # 출력 디렉토리 생성
        self.aligned_rgb_dir = os.path.join(output_dir, "aligned_rgb")
        self.aligned_depth_dir = os.path.join(output_dir, "aligned_depth")
        
        for dir_path in [self.aligned_rgb_dir, self.aligned_depth_dir]:
            if not os.path.exists(dir_path):
                os.makedirs(dir_path)
                print(f"Created directory: {dir_path}")
        
        # Camera info 로드
        self.load_camera_info()
        
    def load_camera_info(self):
        """RGB와 Depth 카메라 정보 로드"""
        try:
            # RGB camera info
            rgb_info_path = os.path.join(self.calibration_dir, "rgb_camera_info.json")
            with open(rgb_info_path, 'r') as f:
                self.rgb_info = json.load(f)
            
            # Depth camera info  
            depth_info_path = os.path.join(self.calibration_dir, "depth_camera_info.json")
            with open(depth_info_path, 'r') as f:
                self.depth_info = json.load(f)
            
            print("✓ Camera info loaded successfully")
            print(f"  RGB: {self.rgb_info['width']}x{self.rgb_info['height']}")
            print(f"  Depth: {self.depth_info['width']}x{self.depth_info['height']}")
            
            # RGB 카메라 매트릭스 및 왜곡 계수
            self.rgb_K = np.array(self.rgb_info['K_matrix'], dtype=np.float32)
            self.rgb_D = np.array(self.rgb_info['D'], dtype=np.float32)
            
            # Depth 카메라 매트릭스 및 왜곡 계수  
            self.depth_K = np.array(self.depth_info['K_matrix'], dtype=np.float32)
            self.depth_D = np.array(self.depth_info['D'], dtype=np.float32)
            
            # 타겟 해상도 (RGB 해상도)
            self.target_width = self.rgb_info['width']
            self.target_height = self.rgb_info['height']
            
        except Exception as e:
            print(f"Error loading camera info: {e}")
            raise
    
    def get_image_pairs(self):
        """매칭되는 RGB-Depth 이미지 쌍 찾기"""
        rgb_files = sorted(glob.glob(os.path.join(self.rgb_dir, "*.png")))
        depth_files = sorted(glob.glob(os.path.join(self.depth_dir, "*.png")))
        
        print(f"Found {len(rgb_files)} RGB images and {len(depth_files)} depth images")
        
        # 파일명 기반 매칭 (동일한 타임스탬프)
        pairs = []
        for rgb_file in rgb_files:
            rgb_name = os.path.basename(rgb_file)
            # 파일명에서 타임스탬프 부분 추출
            rgb_parts = rgb_name.split('_')
            if len(rgb_parts) >= 4:
                timestamp_part = f"{rgb_parts[2]}_{rgb_parts[3]}_{rgb_parts[4]}"  # timestamp_datetime_count
                
                # 해당하는 depth 파일 찾기
                for depth_file in depth_files:
                    if timestamp_part in os.path.basename(depth_file):
                        pairs.append((rgb_file, depth_file))
                        break
        
        print(f"Found {len(pairs)} matching RGB-Depth pairs")
        return pairs
    
    def align_depth_to_rgb(self, depth_image):
        """Depth 이미지를 RGB 좌표계로 정렬"""
        h_depth, w_depth = depth_image.shape
        h_rgb, w_rgb = self.target_height, self.target_width
        
        # 1. Depth 이미지의 모든 픽셀 좌표 생성
        u_depth, v_depth = np.meshgrid(np.arange(w_depth), np.arange(h_depth))
        
        # 2. Depth 카메라에서 3D 포인트로 변환
        depth_values = depth_image.astype(np.float32) / 1000.0  # mm -> m
        
        # 유효한 depth가 있는 포인트만 처리
        valid_mask = depth_values > 0
        
        if not np.any(valid_mask):
            print("  Warning: No valid depth values found")
            return np.zeros((h_rgb, w_rgb), dtype=np.uint16)
        
        u_valid = u_depth[valid_mask]
        v_valid = v_depth[valid_mask]
        z_valid = depth_values[valid_mask]
        
        # 3. Depth 카메라 좌표계에서 3D 포인트 계산
        x_depth = (u_valid - self.depth_K[0, 2]) * z_valid / self.depth_K[0, 0]
        y_depth = (v_valid - self.depth_K[1, 2]) * z_valid / self.depth_K[1, 1]
        
        # 4. 3D 포인트를 RGB 카메라로 투영 (같은 좌표계라고 가정)
        # 실제로는 extrinsic calibration이 필요할 수 있음
        x_rgb = x_depth
        y_rgb = y_depth
        z_rgb = z_valid
        
        # 5. RGB 카메라 좌표계에서 이미지 좌표로 투영
        u_rgb = (x_rgb * self.rgb_K[0, 0] / z_rgb) + self.rgb_K[0, 2]
        v_rgb = (y_rgb * self.rgb_K[1, 1] / z_rgb) + self.rgb_K[1, 2]
        
        # 6. RGB 이미지 크기 내의 좌표만 유효
        valid_proj_mask = (
            (u_rgb >= 0) & (u_rgb < w_rgb) & 
            (v_rgb >= 0) & (v_rgb < h_rgb)
        )
        
        if not np.any(valid_proj_mask):
            print("  Warning: No valid projections found")
            return np.zeros((h_rgb, w_rgb), dtype=np.uint16)
        
        # 7. 정렬된 depth 이미지 생성
        aligned_depth = np.zeros((h_rgb, w_rgb), dtype=np.uint16)
        
        u_rgb_valid = u_rgb[valid_proj_mask].astype(int)
        v_rgb_valid = v_rgb[valid_proj_mask].astype(int)
        z_rgb_valid = z_rgb[valid_proj_mask] * 1000  # m -> mm
        
        aligned_depth[v_rgb_valid, u_rgb_valid] = z_rgb_valid.astype(np.uint16)
        
        return aligned_depth
    
    def process_image_pair(self, rgb_path, depth_path):
        """RGB-Depth 이미지 쌍 처리"""
        print(f"Processing: {os.path.basename(rgb_path)} + {os.path.basename(depth_path)}")
        
        # 이미지 로드
        rgb_image = cv2.imread(rgb_path)
        depth_image = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        
        if rgb_image is None or depth_image is None:
            print(f"  Error: Could not load images")
            return False
        
        print(f"  Original sizes - RGB: {rgb_image.shape[:2]}, Depth: {depth_image.shape}")
        
        # Depth 이미지를 RGB 좌표계로 정렬
        aligned_depth = self.align_depth_to_rgb(depth_image)
        
        # RGB 이미지는 그대로 복사 (이미 타겟 해상도)
        aligned_rgb = rgb_image.copy()
        
        # 파일명 생성 (타임스탬프 부분 추출)
        rgb_basename = os.path.basename(rgb_path)
        base_name = rgb_basename.replace('rgb_', '').replace('.png', '')
        
        # 정렬된 이미지 저장
        aligned_rgb_path = os.path.join(self.aligned_rgb_dir, f"aligned_rgb_{base_name}.png")
        aligned_depth_path = os.path.join(self.aligned_depth_dir, f"aligned_depth_{base_name}.png")
        
        cv2.imwrite(aligned_rgb_path, aligned_rgb)
        cv2.imwrite(aligned_depth_path, aligned_depth)
        
        print(f"  ✓ Saved aligned images")
        print(f"    RGB: {os.path.basename(aligned_rgb_path)}")
        print(f"    Depth: {os.path.basename(aligned_depth_path)}")
        
        return True
    
    def process_all_images(self):
        """모든 이미지 쌍 처리"""
        pairs = self.get_image_pairs()
        
        if not pairs:
            print("No image pairs found!")
            return
        
        print(f"\n=== Processing {len(pairs)} image pairs ===")
        
        success_count = 0
        for i, (rgb_path, depth_path) in enumerate(pairs):
            print(f"\n[{i+1}/{len(pairs)}]", end=" ")
            if self.process_image_pair(rgb_path, depth_path):
                success_count += 1
        
        print(f"\n=== Alignment Complete ===")
        print(f"Successfully processed: {success_count}/{len(pairs)} pairs")
        print(f"Output directory: {self.output_dir}")

def main():
    # Config 로드
    try:
        from config_loader import ConfigLoader
        config_loader = ConfigLoader()
        
        input_paths = config_loader.get_input_paths()
        output_paths = config_loader.get_output_paths()
        
        calibration_dir = output_paths['camera_calibration']
        rgb_dir = input_paths['rgb_directory']
        depth_dir = input_paths['depth_directory']
        output_dir = output_paths['aligned_images']
        
    except Exception as e:
        print(f"❌ Error loading config: {e}")
        print("Using fallback paths...")
        calibration_dir = "/home/sungwoo/camera_calibration_data"
        rgb_dir = "/home/sungwoo/ros_bridge_seunghun/RGBDresult0826_03/FR/rgb"
        depth_dir = "/home/sungwoo/ros_bridge_seunghun/RGBDresult0826_03/FR/depth"
        output_dir = "/home/sungwoo/aligned_images"
    
    print("=== RGB-Depth Image Aligner ===")
    print(f"RGB dir: {rgb_dir}")
    print(f"Depth dir: {depth_dir}")
    print(f"Calibration dir: {calibration_dir}")
    print(f"Output dir: {output_dir}")
    
    # 정렬 처리
    aligner = RGBDepthAligner(calibration_dir, rgb_dir, depth_dir, output_dir)
    aligner.process_all_images()

if __name__ == "__main__":
    main()
