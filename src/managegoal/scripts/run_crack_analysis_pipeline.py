#!/usr/bin/env python3
"""
통합 균열 분석 파이프라인
1. Bag 파일에서 camera info 추출
2. RGB-Depth 이미지 정렬
3. YOLO 균열 탐지 + Point Cloud 생성
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path

class CrackAnalysisPipeline:
    def __init__(self):
        # 기본 경로 설정
        self.bag_path = "/home/sungwoo/ros_bridge_seunghun/2025-09-09-13-53-13.bag"
        self.rgb_dir = "/home/sungwoo/ros_bridge_seunghun/RGBDresult0826_03/FR/rgb"
        self.depth_dir = "/home/sungwoo/ros_bridge_seunghun/RGBDresult0826_03/FR/depth"
        
        # 출력 디렉토리
        self.calibration_dir = "/home/sungwoo/camera_calibration_data"
        self.aligned_dir = "/home/sungwoo/aligned_images"
        self.results_dir = "/home/sungwoo/crack_analysis_results"
        
        # YOLO 모델 경로
        self.model_path = "best.pt"
        
    def print_status(self, step, message):
        """상태 메시지 출력"""
        print(f"\n{'='*60}")
        print(f"STEP {step}: {message}")
        print(f"{'='*60}")
    
    def check_dependencies(self):
        """필요한 의존성 확인"""
        print("Checking dependencies...")
        
        required_packages = [
            'rospy', 'rosbag', 'cv2', 'numpy', 
            'open3d', 'ultralytics', 'json'
        ]
        
        missing_packages = []
        for package in required_packages:
            try:
                __import__(package)
                print(f"  ✓ {package}")
            except ImportError:
                missing_packages.append(package)
                print(f"  ❌ {package}")
        
        if missing_packages:
            print(f"\nMissing packages: {missing_packages}")
            print("Please install them first!")
            return False
        
        return True
    
    def check_input_files(self):
        """입력 파일 존재 확인"""
        print("\nChecking input files...")
        
        files_to_check = [
            (self.bag_path, "Bag file"),
            (self.rgb_dir, "RGB directory"),
            (self.depth_dir, "Depth directory"),
            (self.model_path, "YOLO model")
        ]
        
        all_exist = True
        for file_path, description in files_to_check:
            if os.path.exists(file_path):
                print(f"  ✓ {description}: {file_path}")
            else:
                print(f"  ❌ {description}: {file_path} (NOT FOUND)")
                all_exist = False
        
        return all_exist
    
    def step1_extract_camera_info(self):
        """Step 1: Camera info 추출"""
        self.print_status(1, "Extracting Camera Info from Bag File")
        
        try:
            # camera info 추출 스크립트 실행
            from extract_camera_info_from_bag import CameraInfoExtractor
            
            extractor = CameraInfoExtractor(self.bag_path, self.calibration_dir)
            
            if extractor.extract_camera_info():
                if extractor.save_camera_info():
                    print("✅ Camera info extraction completed!")
                    return True
                else:
                    print("❌ Failed to save camera info")
                    return False
            else:
                print("❌ Failed to extract camera info")
                return False
                
        except Exception as e:
            print(f"❌ Error in step 1: {e}")
            return False
    
    def step2_align_images(self):
        """Step 2: RGB-Depth 이미지 정렬"""
        self.print_status(2, "Aligning RGB-Depth Images")
        
        try:
            from align_rgb_depth_images import RGBDepthAligner
            
            aligner = RGBDepthAligner(
                self.calibration_dir, 
                self.rgb_dir, 
                self.depth_dir, 
                self.aligned_dir
            )
            aligner.process_all_images()
            
            print("✅ Image alignment completed!")
            return True
            
        except Exception as e:
            print(f"❌ Error in step 2: {e}")
            return False
    
    def step3_crack_detection(self):
        """Step 3: YOLO 균열 탐지 + Point Cloud 생성"""
        self.print_status(3, "YOLO Crack Detection + Point Cloud Generation")
        
        try:
            from yolo_crack_to_pointcloud import CrackDetectionToPointCloud
            
            aligned_rgb_dir = os.path.join(self.aligned_dir, "aligned_rgb")
            aligned_depth_dir = os.path.join(self.aligned_dir, "aligned_depth")
            
            processor = CrackDetectionToPointCloud(
                aligned_rgb_dir, 
                aligned_depth_dir, 
                self.results_dir, 
                self.model_path
            )
            processor.process_all_images()
            
            print("✅ Crack detection and point cloud generation completed!")
            return True
            
        except Exception as e:
            print(f"❌ Error in step 3: {e}")
            return False
    
    def run_full_pipeline(self):
        """전체 파이프라인 실행"""
        print("🚀 Starting Full Crack Analysis Pipeline")
        print(f"Input RGB dir: {self.rgb_dir}")
        print(f"Input Depth dir: {self.depth_dir}")
        print(f"Input Bag file: {self.bag_path}")
        print(f"Output dir: {self.results_dir}")
        
        # 의존성 및 입력 파일 확인
        if not self.check_dependencies():
            sys.exit(1)
        
        if not self.check_input_files():
            sys.exit(1)
        
        # Step 1: Camera info 추출
        if not self.step1_extract_camera_info():
            print("❌ Pipeline failed at step 1")
            sys.exit(1)
        
        # Step 2: 이미지 정렬
        if not self.step2_align_images():
            print("❌ Pipeline failed at step 2") 
            sys.exit(1)
        
        # Step 3: 균열 탐지 및 Point Cloud 생성
        if not self.step3_crack_detection():
            print("❌ Pipeline failed at step 3")
            sys.exit(1)
        
        print("\n🎉 Complete Pipeline Execution Successful!")
        print(f"Results saved to: {self.results_dir}")
        self.print_summary()
    
    def print_summary(self):
        """결과 요약 출력"""
        print(f"\n{'='*60}")
        print("PIPELINE SUMMARY")
        print(f"{'='*60}")
        
        # 결과 디렉토리 확인
        if os.path.exists(self.results_dir):
            crack_results = os.path.join(self.results_dir, "crack_detections")
            pointcloud_results = os.path.join(self.results_dir, "crack_pointclouds")
            
            if os.path.exists(crack_results):
                crack_count = len([f for f in os.listdir(crack_results) if f.endswith('.png')])
                print(f"Crack detections: {crack_count}")
            
            if os.path.exists(pointcloud_results):
                pointcloud_count = len([f for f in os.listdir(pointcloud_results) if f.endswith('.ply')])
                print(f"Point clouds created: {pointcloud_count}")
        
        print(f"\nOutput directories:")
        print(f"  - Camera calibration: {self.calibration_dir}")
        print(f"  - Aligned images: {self.aligned_dir}")
        print(f"  - Final results: {self.results_dir}")

def main():
    parser = argparse.ArgumentParser(description="Crack Analysis Pipeline")
    parser.add_argument('--step', type=int, choices=[1, 2, 3], 
                       help='Run specific step only (1: camera info, 2: alignment, 3: detection)')
    parser.add_argument('--full', action='store_true', 
                       help='Run full pipeline')
    
    args = parser.parse_args()
    
    pipeline = CrackAnalysisPipeline()
    
    if args.step == 1:
        pipeline.step1_extract_camera_info()
    elif args.step == 2:
        pipeline.step2_align_images()
    elif args.step == 3:
        pipeline.step3_crack_detection()
    elif args.full:
        pipeline.run_full_pipeline()
    else:
        # 기본값: 전체 파이프라인 실행
        pipeline.run_full_pipeline()

if __name__ == "__main__":
    main()
