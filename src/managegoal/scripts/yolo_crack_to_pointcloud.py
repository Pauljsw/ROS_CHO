#!/usr/bin/env python3
"""
YOLO 균열 탐지 + Point Cloud 생성 통합 스크립트
1. 정렬된 RGB 이미지에서 YOLO로 균열 탐지
2. 균열이 탐지된 이미지에 대해 Point Cloud 생성
3. 균열 영역만의 Point Cloud 저장
"""

import cv2
import numpy as np
import open3d as o3d
import json
import os
import glob
from pathlib import Path
from ultralytics import YOLO

class CrackDetectionToPointCloud:
    def __init__(self, config_loader=None):
        # Config 로드
        if config_loader is None:
            from config_loader import ConfigLoader
            self.config_loader = ConfigLoader()
        else:
            self.config_loader = config_loader
        
        # 설정값들 가져오기
        self.input_paths = self.config_loader.get_input_paths()
        self.output_paths = self.config_loader.get_output_paths()
        self.yolo_config = self.config_loader.get_yolo_config()
        self.camera_config = self.config_loader.get_camera_config()
        self.pointcloud_config = self.config_loader.get_pointcloud_config()
        self.crack_config = self.config_loader.get_crack_analysis_config()
        self.viz_config = self.config_loader.get_visualization_config()
        
        # 경로 설정
        self.aligned_rgb_dir = self.output_paths['aligned_rgb']
        self.aligned_depth_dir = self.output_paths['aligned_depth']
        
        # 출력 디렉토리 설정
        self.crack_results_dir = self.output_paths['crack_detections']
        self.pointcloud_dir = self.output_paths['crack_pointclouds'] 
        self.visualization_dir = self.output_paths['visualizations']
        
        # 출력 디렉토리 생성
        self.config_loader.create_output_directories()
        
        # YOLO 모델 로드
        self.load_yolo_model()
        
        # 카메라 파라미터 설정
        self.setup_camera_parameters()
        
    def load_yolo_model(self):
        """YOLO 모델 로드"""
        try:
            model_path = self.yolo_config['model_path']
            self.model = YOLO(model_path)
            print(f"✓ YOLO model loaded: {model_path}")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            raise
        
    def setup_camera_parameters(self):
        """카메라 파라미터 설정"""
        target_res = self.camera_config['target_resolution']
        default_intrinsics = self.camera_config['default_intrinsics']
        
        self.width = target_res['width']
        self.height = target_res['height']
        self.fx = default_intrinsics['fx']
        self.fy = default_intrinsics['fy']
        self.cx = default_intrinsics['cx']
        self.cy = default_intrinsics['cy']
        
        print(f"Camera parameters:")
        print(f"  Size: {self.width}x{self.height}")
        print(f"  Focal: fx={self.fx}, fy={self.fy}")
        print(f"  Center: cx={self.cx}, cy={self.cy}")
    
    def get_aligned_image_pairs(self):
        """정렬된 RGB-Depth 이미지 쌍 찾기"""
        import glob
        
        rgb_files = sorted(glob.glob(os.path.join(self.aligned_rgb_dir, "*.png")))
        depth_files = sorted(glob.glob(os.path.join(self.aligned_depth_dir, "*.png")))
        
        print(f"Found {len(rgb_files)} aligned RGB and {len(depth_files)} aligned depth images")
        
        pairs = []
        for rgb_file in rgb_files:
            rgb_name = os.path.basename(rgb_file)
            # aligned_rgb_timestamp.png -> aligned_depth_timestamp.png 매칭
            depth_name = rgb_name.replace("aligned_rgb_", "aligned_depth_")
            depth_path = os.path.join(self.aligned_depth_dir, depth_name)
            
            if os.path.exists(depth_path):
                pairs.append((rgb_file, depth_path))
        
        print(f"Found {len(pairs)} matching aligned pairs")
        return pairs
    
    def detect_cracks(self, rgb_image_path):
        """YOLO로 균열 탐지"""
        try:
            # YOLO 추론 (config 설정 사용)
            results = self.model(
                rgb_image_path, 
                conf=self.yolo_config['confidence_threshold'],
                verbose=self.yolo_config['verbose']
            )
            
            # 결과 확인
            if len(results) == 0 or len(results[0].boxes) == 0:
                return None, None
            
            result = results[0]
            
            # 이미지 로드
            image = cv2.imread(rgb_image_path)
            
            # Segmentation mask 생성
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
                
                for mask in masks:
                    # 마스크를 이미지 크기로 리사이즈
                    mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                    combined_mask = np.logical_or(combined_mask, mask_resized > 0.5)
                
                combined_mask = combined_mask.astype(np.uint8) * 255
                
                # 최소 균열 영역 크기 확인
                crack_pixels = np.sum(combined_mask > 0)
                if crack_pixels < self.crack_config['min_crack_area']:
                    print(f"  Crack too small: {crack_pixels} pixels < {self.crack_config['min_crack_area']}")
                    return None, None
                
                return combined_mask, result
            else:
                return None, None
                
        except Exception as e:
            print(f"Error in crack detection: {e}")
            return None, None
    
    def create_crack_pointcloud(self, rgb_path, depth_path, crack_mask):
        """균열 영역의 Point Cloud 생성"""
        print(f"  Creating point cloud for crack region...")
        
        # 이미지 로드
        rgb_image = cv2.imread(rgb_path)
        depth_image = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        
        if rgb_image is None or depth_image is None:
            print(f"  Error: Could not load images")
            return None
        
        # BGR to RGB 변환
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        
        # 균열 마스크 영역만 추출
        mask_indices = np.where(crack_mask > 0)
        
        if len(mask_indices[0]) == 0:
            print(f"  Warning: No crack pixels found in mask")
            return None
        
        # Point Cloud 데이터 준비
        points = []
        colors = []
        
        depth_scale = self.camera_config['depth_processing']['scale_factor']
        max_depth = self.camera_config['depth_processing']['max_depth']
        min_depth = self.camera_config['depth_processing']['min_depth']
        
        for i in range(len(mask_indices[0])):
            v = mask_indices[0][i]  # y coordinate
            u = mask_indices[1][i]  # x coordinate
            
            # Depth 값 확인
            depth_mm = depth_image[v, u]
            if depth_mm == 0:  # 유효하지 않은 depth
                continue
            
            depth_m = depth_mm / depth_scale  # mm to m
            
            # 유효 거리 범위 확인
            if depth_m < min_depth or depth_m > max_depth:
                continue
            
            # 3D 좌표 계산
            x = (u - self.cx) * depth_m / self.fx
            y = (v - self.cy) * depth_m / self.fy
            z = depth_m
            
            # 색상 추출
            if self.pointcloud_config['save_colors']:
                r = rgb_image[v, u, 0] / 255.0
                g = rgb_image[v, u, 1] / 255.0
                b = rgb_image[v, u, 2] / 255.0
                colors.append([r, g, b])
            
            points.append([x, y, z])
        
        if len(points) == 0:
            print(f"  Warning: No valid 3D points generated")
            return None
        
        # Open3D Point Cloud 생성
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(points))
        
        if self.pointcloud_config['save_colors'] and colors:
            pcd.colors = o3d.utility.Vector3dVector(np.array(colors))
        
        # 노이즈 제거 (config 설정 사용)
        outlier_config = self.pointcloud_config['statistical_outlier_removal']
        if outlier_config['enabled']:
            pcd, _ = pcd.remove_statistical_outlier(
                nb_neighbors=outlier_config['nb_neighbors'], 
                std_ratio=outlier_config['std_ratio']
            )
        
        print(f"  ✓ Generated point cloud with {len(pcd.points)} points")
        return pcd
    
    def save_results(self, rgb_path, depth_path, crack_mask, detection_result, pointcloud):
        """결과 저장 (config 설정 사용)"""
        base_name = os.path.basename(rgb_path).replace("aligned_rgb_", "").replace(".png", "")
        
        config = self.config_loader.get_config()
        filename_patterns = config['filename_patterns']
        
        # 1. 균열 마스크 저장
        mask_filename = f"{filename_patterns['crack_mask_prefix']}{base_name}.png"
        mask_path = os.path.join(self.crack_results_dir, mask_filename)
        cv2.imwrite(mask_path, crack_mask)
        
        # 2. 시각화 이미지 저장
        rgb_image = cv2.imread(rgb_path)
        
        # 마스크 오버레이 (config 설정 사용)
        viz_config = self.viz_config
        colormap = getattr(cv2, f'COLORMAP_{viz_config["colormap"]}')
        mask_colored = cv2.applyColorMap(crack_mask, colormap)
        overlay = cv2.addWeighted(rgb_image, 1.0 - viz_config['overlay_alpha'], 
                                mask_colored, viz_config['overlay_alpha'], 0)
        
        viz_filename = f"{filename_patterns['visualization_prefix']}{base_name}.png"
        viz_path = os.path.join(self.visualization_dir, viz_filename)
        cv2.imwrite(viz_path, overlay)
        
        # 3. Point Cloud 저장
        if pointcloud is not None:
            output_format = self.pointcloud_config['output_format']
            pcd_filename = f"{filename_patterns['pointcloud_prefix']}{base_name}.{output_format}"
            pcd_path = os.path.join(self.pointcloud_dir, pcd_filename)
            o3d.io.write_point_cloud(pcd_path, pointcloud)
            
        # 4. 메타데이터 저장
        metadata = {
            "rgb_file": os.path.basename(rgb_path),
            "depth_file": os.path.basename(depth_path),
            "crack_detected": True,
            "crack_pixels": int(np.sum(crack_mask > 0)),
            "pointcloud_points": len(pointcloud.points) if pointcloud else 0,
            "confidence_scores": detection_result.boxes.conf.cpu().numpy().tolist() if detection_result else [],
            "config_used": {
                "yolo_confidence": self.yolo_config['confidence_threshold'],
                "min_crack_area": self.crack_config['min_crack_area'],
                "pointcloud_format": self.pointcloud_config['output_format']
            }
        }
        
        metadata_filename = f"{filename_patterns['metadata_prefix']}{base_name}.json"
        metadata_path = os.path.join(self.crack_results_dir, metadata_filename)
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"  ✓ Results saved:")
        print(f"    Mask: {mask_filename}")
        print(f"    Visualization: {viz_filename}")
        if pointcloud:
            print(f"    Point Cloud: {pcd_filename}")
    
    def process_all_images(self):
        """모든 정렬된 이미지에 대해 균열 탐지 및 Point Cloud 생성"""
        pairs = self.get_aligned_image_pairs()
        
        if not pairs:
            print("No aligned image pairs found!")
            return
        
        print(f"\n=== Processing {len(pairs)} aligned image pairs ===")
        
        crack_detected_count = 0
        pointcloud_created_count = 0
        
        for i, (rgb_path, depth_path) in enumerate(pairs):
            print(f"\n[{i+1}/{len(pairs)}] Processing: {os.path.basename(rgb_path)}")
            
            # 균열 탐지
            crack_mask, detection_result = self.detect_cracks(rgb_path)
            
            if crack_mask is not None:
                crack_detected_count += 1
                print(f"  ✓ Crack detected! Pixels: {np.sum(crack_mask > 0)}")
                
                # Point Cloud 생성
                pointcloud = self.create_crack_pointcloud(rgb_path, depth_path, crack_mask)
                
                if pointcloud is not None:
                    pointcloud_created_count += 1
                
                # 결과 저장
                self.save_results(rgb_path, depth_path, crack_mask, detection_result, pointcloud)
                
            else:
                print(f"  - No cracks detected")
        
        print(f"\n=== Processing Complete ===")
        print(f"Total images processed: {len(pairs)}")
        print(f"Images with cracks detected: {crack_detected_count}")
        print(f"Point clouds created: {pointcloud_created_count}")
        
        # 실행 설정 저장
        self.config_loader.save_runtime_config()
        
        results_dir = self.output_paths['crack_analysis_results']
        print(f"Results saved to: {results_dir}")

def main():
    # Config 로드
    try:
        from config_loader import ConfigLoader
        config_loader = ConfigLoader()
        
        output_paths = config_loader.get_output_paths()
        yolo_config = config_loader.get_yolo_config()
        
        aligned_rgb_dir = output_paths['aligned_rgb']
        aligned_depth_dir = output_paths['aligned_depth']
        output_dir = output_paths['crack_analysis_results']
        model_path = yolo_config['model_path']
        
    except Exception as e:
        print(f"❌ Error loading config: {e}")
        print("Using fallback paths...")
        aligned_rgb_dir = "/home/sungwoo/aligned_images/aligned_rgb"
        aligned_depth_dir = "/home/sungwoo/aligned_images/aligned_depth"
        output_dir = "/home/sungwoo/crack_analysis_results"
        model_path = "best.pt"
        config_loader = None
    
    print("=== YOLO Crack Detection + Point Cloud Generation ===")
    print(f"Aligned RGB dir: {aligned_rgb_dir}")
    print(f"Aligned Depth dir: {aligned_depth_dir}")
    print(f"Output dir: {output_dir}")
    print(f"YOLO model: {model_path}")
    
    # 처리 시작
    processor = CrackDetectionToPointCloud(config_loader)
    processor.process_all_images()

if __name__ == "__main__":
    main()
