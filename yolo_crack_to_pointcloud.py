#!/usr/bin/env python3
"""
YOLO crack-only width analysis (per-instance) + Point Cloud generation + robust saving
- Uses aligned RGB/Depth from Step 2
- Runs width analysis SEPARATELY for each detected crack instance in a frame
- Still runs YOLO on all 9 classes; logs non-crack detections for your verification
- Safer error handling: never crashes if point cloud or width analysis fails

Differences vs previous version:
1) detect_crack_instances(): returns a list of crack instances (mask, class, conf, area)
2) process_all_images(): loops over instances per frame
3) save_results_with_width_analysis(): supports instance_id suffix and instance_info
4) Optional debug log prints counts of other labels (non-crack) for visibility
"""

import cv2
import numpy as np
import open3d as o3d
import json
import os
import glob
from pathlib import Path
from ultralytics import YOLO
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist

# 파일 상단 import 아래 (전역)에 추가
def _json_safe(obj):
    import numpy as _np
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, _np.ndarray):
        return obj.tolist()
    if isinstance(obj, (_np.integer,)):
        return int(obj)
    if isinstance(obj, (_np.floating,)):
        return float(obj)
    # 나머지는 그대로 반환
    return obj


class MultiSectionCrackAnalyzer:
    """다중 단면 분석 기반 균열 폭 측정기"""
    
    def __init__(self, camera_params, config=None):
        self.fx = camera_params['fx']
        self.fy = camera_params['fy'] 
        self.cx = camera_params['cx']
        self.cy = camera_params['cy']
        
        # 설정값 로드 (config에서 가져오거나 기본값 사용)
        if config and 'crack_width_measurement' in config:
            width_config = config['crack_width_measurement']
            self.num_sections = width_config.get('num_sections', 10)
            self.min_crack_length = width_config.get('min_crack_length_pixels', 20)
            self.outlier_threshold = width_config.get('outlier_threshold', 3.0)
            self.max_search_distance = width_config.get('max_search_distance_pixels', 50)
        else:
            # 기본값
            self.num_sections = 10
            self.min_crack_length = 20
            self.outlier_threshold = 3.0
            self.max_search_distance = 50
        
    def analyze_crack_width_multi_section(self, crack_pointcloud, crack_mask, depth_image):
        """다중 단면 분석으로 균열 폭 측정"""
        print(f"    🔍 다중 단면 균열 폭 분석 시작...")
        
        # Step 1: PCA 주 방향 분석
        pca_result = self._analyze_principal_direction(crack_mask)
        if pca_result is None:
            return self._create_error_result("PCA 분석 실패")
        
        major_axis, minor_axis, center, length, width = pca_result
        
        # 균열이 너무 짧은 경우 제외
        if length < self.min_crack_length:
            return self._create_error_result(f"균열이 너무 짧음 ({length:.1f} < {self.min_crack_length}px)")
        
        # Step 2: 균열 구간 분할
        sections = self._divide_crack_into_sections(crack_mask, center, major_axis, length)
        if len(sections) < 3:
            return self._create_error_result("구간 분할 실패 - 유효한 구간이 너무 적음")
        
        # Step 3: 각 구간별 폭 측정
        section_widths = []
        section_depths = []
        valid_sections = 0
        
        for section_center in sections:
            width_mm, avg_depth = self._measure_section_width(
                crack_mask, section_center, minor_axis, depth_image
            )
            
            if width_mm > 0:
                section_widths.append(width_mm)
                section_depths.append(avg_depth)
                valid_sections += 1
        
        if len(section_widths) == 0:
            return self._create_error_result("모든 구간에서 폭 측정 실패")
        
        # Step 4: 이상치 제거 및 통계 분석
        filtered_widths = self._remove_outliers(section_widths)
        if len(filtered_widths) == 0:
            return self._create_error_result("이상치 제거 후 유효한 데이터 없음")
        
        statistics = self._calculate_statistics(filtered_widths, section_depths)
        
        # Step 5: 결과 종합
        result = {
            "success": True,
            "method": "multi_section_pca",
            "total_sections": len(sections),
            "valid_sections": valid_sections,
            "filtered_sections": len(filtered_widths),
            
            # 주요 측정값
            "average_width_mm": round(statistics['mean_width'], 3),
            "max_width_mm": round(statistics['max_width'], 3),
            "min_width_mm": round(statistics['min_width'], 3),
            "std_width_mm": round(statistics['std_width'], 3),
            "median_width_mm": round(statistics['median_width'], 3),
            
            # 균열 전체 특성
            "crack_length_mm": round(self._pixel_to_mm(length, np.mean(section_depths) if section_depths else 0), 1),
            "crack_area_pixels": int(np.sum(crack_mask > 0)),
            "average_depth_m": round(np.mean(section_depths) if section_depths else 0.0, 3),
            
            # PCA 결과
            "principal_direction": {
                "major_axis": [round(x, 4) for x in major_axis.tolist()],
                "minor_axis": [round(x, 4) for x in minor_axis.tolist()],
                "center": [round(x, 1) for x in center.tolist()],
                "length_pixels": round(length, 1),
                "width_pixels": round(width, 1)
            },
            
            # 품질 지표
            "measurement_confidence": round(self._calculate_confidence(filtered_widths, valid_sections, len(sections)), 3),
            "severity_level": self._assess_severity(statistics['mean_width'], statistics['max_width']),
            
            # 상세 데이터
            "section_widths_mm": [round(w, 3) for w in filtered_widths],
            "section_depths_m": [round(d, 3) for d in section_depths[:len(filtered_widths)]],
            "outliers_removed": len(section_widths) - len(filtered_widths)
        }
        
        print(f"      ✅ 균열 폭 분석 완료:")
        print(f"        평균 폭: {result['average_width_mm']:.2f}mm")
        print(f"        최대 폭: {result['max_width_mm']:.2f}mm")
        print(f"        심각도: {result['severity_level']}")
        print(f"        신뢰도: {result['measurement_confidence']:.2f}")
        
        return result
    
    def _analyze_principal_direction(self, crack_mask):
        """PCA를 사용한 주 방향 분석"""
        crack_pixels = np.where(crack_mask > 0)
        if len(crack_pixels[0]) < 10:
            return None
        
        points = np.column_stack((crack_pixels[1], crack_pixels[0]))  # (x, y)
        
        pca = PCA(n_components=2)
        pca.fit(points)
        
        major_axis = pca.components_[0]
        minor_axis = pca.components_[1]
        center = np.mean(points, axis=0)
        
        centered_points = points - center
        major_projections = np.dot(centered_points, major_axis)
        minor_projections = np.dot(centered_points, minor_axis)
        
        length = np.max(major_projections) - np.min(major_projections)
        width = np.max(minor_projections) - np.min(minor_projections)
        
        return major_axis, minor_axis, center, length, width
    
    def _divide_crack_into_sections(self, crack_mask, center, major_axis, length):
        """균열을 여러 구간으로 분할"""
        sections = []
        start_offset = -length / 2
        step = length / max(1, (self.num_sections - 1))
        
        for i in range(self.num_sections):
            offset = start_offset + i * step
            section_center = center + offset * major_axis
            
            x, y = int(section_center[0]), int(section_center[1])
            
            if (0 <= x < crack_mask.shape[1] and 0 <= y < crack_mask.shape[0]):
                neighborhood = crack_mask[max(0, y-5):min(crack_mask.shape[0], y+6),
                                        max(0, x-5):min(crack_mask.shape[1], x+6)]
                if np.any(neighborhood > 0):
                    sections.append(section_center)
        
        return sections
    
    def _measure_section_width(self, crack_mask, section_center, minor_axis, depth_image):
        """특정 구간에서의 폭 측정"""
        x_center, y_center = section_center
        distances = np.linspace(-self.max_search_distance, self.max_search_distance, self.max_search_distance * 2)
        line_points = []
        line_depths = []
        
        for dist in distances:
            x = int(x_center + dist * minor_axis[0])
            y = int(y_center + dist * minor_axis[1])
            
            if 0 <= x < crack_mask.shape[1] and 0 <= y < crack_mask.shape[0]:
                line_points.append((x, y, crack_mask[y, x] > 0))
                if depth_image is not None:
                    depth_mm = depth_image[y, x]
                    if depth_mm > 0:
                        line_depths.append(depth_mm / 1000.0)
        
        crack_points = [(x, y) for x, y, is_crack in line_points if is_crack]
        
        if len(crack_points) < 2:
            return 0, 0
        
        crack_points = np.array(crack_points)
        distances_matrix = cdist(crack_points, crack_points)
        max_distance_idx = np.unravel_index(np.argmax(distances_matrix), distances_matrix.shape)
        
        pixel_width = distances_matrix[max_distance_idx]
        avg_depth = np.mean(line_depths) if line_depths else 0
        
        if avg_depth > 0:
            width_mm = self._pixel_to_mm(pixel_width, avg_depth)
            return width_mm, avg_depth
        
        return 0, 0
    
    def _pixel_to_mm(self, pixel_distance, depth_m):
        """픽셀 거리를 실제 거리(mm)로 변환"""
        if depth_m <= 0:
            return 0
        real_distance_m = pixel_distance * depth_m / self.fx
        return real_distance_m * 1000.0
    
    def _remove_outliers(self, widths):
        """이상치 제거"""
        if len(widths) <= 2:
            return widths
        
        widths = np.array(widths)
        std = np.std(widths)
        if std == 0:
            return widths.tolist()
        
        mean = np.mean(widths)
        z_scores = np.abs((widths - mean) / std)
        filtered_widths = widths[z_scores <= self.outlier_threshold]
        return filtered_widths.tolist()
    
    def _calculate_statistics(self, widths, depths):
        """통계 계산"""
        widths = np.array(widths)
        return {
            'mean_width': np.mean(widths),
            'max_width': np.max(widths),
            'min_width': np.min(widths),
            'std_width': np.std(widths),
            'median_width': np.median(widths),
            'width_range': np.max(widths) - np.min(widths),
            'coefficient_variation': np.std(widths) / np.mean(widths) if np.mean(widths) > 0 else 0
        }
    
    def _calculate_confidence(self, filtered_widths, num_valid_sections, total_sections):
        """측정 신뢰도 계산"""
        if total_sections <= 0:
            return 0.0
        section_coverage = (num_valid_sections / total_sections) if total_sections > 0 else 0.0
        data_consistency = (len(filtered_widths) / num_valid_sections) if num_valid_sections > 0 else 0.0
        if len(filtered_widths) > 1 and np.mean(filtered_widths) > 0:
            mean_w = max(np.mean(filtered_widths), 1e-6)
            measurement_stability = 1.0 - min(1.0, np.std(filtered_widths) / mean_w)
        else:
            measurement_stability = 0.5
        confidence = (section_coverage * 0.4 + data_consistency * 0.3 + measurement_stability * 0.3)
        return float(np.clip(confidence, 0.0, 1.0))

    def _assess_severity(self, mean_width, max_width):
        """균열 심각도 평가"""
        if max_width < 0.5:
            return "미세"
        elif max_width < 1.0:
            return "경미"
        elif max_width < 3.0:
            return "중간"
        elif max_width < 5.0:
            return "심각"
        else:
            return "매우심각"
    
    def _create_error_result(self, error_message):
        """에러 결과 생성"""
        return {
            "success": False,
            "error": error_message,
            "average_width_mm": 0,
            "max_width_mm": 0,
            "min_width_mm": 0,
            "measurement_confidence": 0.0,
            "severity_level": "측정불가"
        }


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
        
        # Step 2의 결과 사용 (정렬된 이미지)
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
        
        # 균열 폭 분석기 초기화
        camera_params = {
            'fx': self.fx, 'fy': self.fy,
            'cx': self.cx, 'cy': self.cy
        }
        config = self.config_loader.get_config()
        self.width_analyzer = MultiSectionCrackAnalyzer(camera_params, config)
        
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
        """카메라 파라미터 설정 (정렬된 RGB 기준)"""
        target_res = self.camera_config['target_resolution']
        default_intrinsics = self.camera_config['default_intrinsics']
        
        self.width = target_res['width']
        self.height = target_res['height']
        self.fx = default_intrinsics['fx']
        self.fy = default_intrinsics['fy']
        self.cx = default_intrinsics['cx']
        self.cy = default_intrinsics['cy']
        
        print(f"Point Cloud 생성 파라미터 (정렬된 이미지 기준):")
        print(f"  Size: {self.width}x{self.height}")
        print(f"  Focal: fx={self.fx}, fy={self.fy}")
        print(f"  Center: cx={self.cx}, cy={self.cy}")
    
    def get_aligned_image_pairs(self):
        """Step 2에서 정렬된 RGB-Depth 이미지 쌍 찾기"""
        print(f"🔍 정렬된 이미지 쌍 검색 중...")
        print(f"  RGB dir: {self.aligned_rgb_dir}")
        print(f"  Depth dir: {self.aligned_depth_dir}")
        
        rgb_files = sorted(glob.glob(os.path.join(self.aligned_rgb_dir, "aligned_rgb_*.png")))
        pairs = []
        
        for rgb_file in rgb_files:
            rgb_name = os.path.basename(rgb_file)
            depth_name = rgb_name.replace("aligned_rgb_", "aligned_depth_")
            depth_path = os.path.join(self.aligned_depth_dir, depth_name)
            
            if os.path.exists(depth_path):
                pairs.append((rgb_file, depth_path))
            else:
                if len(pairs) < 5:
                    print(f"  ⚠️ 매칭 실패: {rgb_name} → {depth_name}")
        
        print(f"✓ 매칭된 정렬된 쌍: {len(pairs)}개")
        return pairs

    # ---- NEW: per-instance crack detection ----
    def detect_crack_instances(self, rgb_image_path):
        """YOLO로 균열 인스턴스(개별 mask) 리스트를 반환"""
        try:
            results = self.model(
                rgb_image_path, 
                conf=self.yolo_config['confidence_threshold'],
                verbose=self.yolo_config['verbose']
            )
            
            if len(results) == 0 or len(results[0].boxes) == 0:
                return [], None
            
            result = results[0]
            image = cv2.imread(rgb_image_path)
            if image is None:
                return [], result
            h, w = image.shape[:2]
            
            # Debug: summarize YOLO predictions per class (all 9 classes)
            try:
                names = self.model.names
                class_ids = result.boxes.cls.cpu().numpy().astype(int)
                unique, counts = np.unique(class_ids, return_counts=True)
                summary = {names[c].lower(): int(n) for c, n in zip(unique, counts)}
                print(f"    🔎 YOLO predictions by class: {summary}")
            except Exception:
                pass
            
            if result.masks is None:
                return [], result
            
            masks = result.masks.data.cpu().numpy()  # [N, H, W] (model's mask size)
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()
            names = self.model.names
            
            crack_instances = []
            for mask, cls_id, conf in zip(masks, classes, confs):
                label = names[cls_id].lower()
                # ONLY crack goes into width analysis; others are still logged above
                if label != "crack":
                    continue
                mask_resized = cv2.resize(mask, (w, h))
                binmask = (mask_resized > 0.5).astype(np.uint8) * 255
                area = int(np.sum(binmask > 0))
                if area < self.crack_config['min_crack_area']:
                    continue
                crack_instances.append({
                    'mask': binmask,
                    'cls_id': int(cls_id),
                    'label': label,
                    'conf': float(conf),
                    'area_pixels': area
                })
            
            return crack_instances, result
        except Exception as e:
            print(f"Error in crack detection: {e}")
            return [], None
    
    def create_crack_pointcloud_with_width_analysis(self, rgb_path, depth_path, crack_mask):
        """균열 영역의 Point Cloud 생성 + 폭 분석"""
        print(f"    🔧 Point Cloud 생성 + 폭 분석 중...")
        
        # 정렬된 이미지 로드
        rgb_image = cv2.imread(rgb_path)
        depth_image = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)
        
        if rgb_image is None or depth_image is None:
            print(f"    Error: Could not load aligned images")
            return None, None
        
        # 1. Point Cloud 생성
        pointcloud = self.create_pointcloud_from_aligned_data(rgb_image, depth_image, crack_mask)
        
        # 2. 폭 분석 (pointcloud 없으면 에러 결과 반환)
        if pointcloud is None:
            width_analysis = self.width_analyzer._create_error_result("pointcloud_empty")
            return None, width_analysis
        
        width_analysis = self.width_analyzer.analyze_crack_width_multi_section(
            pointcloud, crack_mask, depth_image
        )
        
        return pointcloud, width_analysis
    
    def create_pointcloud_from_aligned_data(self, rgb_image, depth_image, crack_mask):
        """정렬된 데이터로부터 Point Cloud 생성"""
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        mask_indices = np.where(crack_mask > 0)
        
        if len(mask_indices[0]) == 0:
            print(f"    Warning: No crack pixels found in mask")
            return None
        
        points = []
        colors = []
        
        depth_scale = self.camera_config['depth_processing']['scale_factor']
        max_depth = self.camera_config['depth_processing']['max_depth']
        min_depth = self.camera_config['depth_processing']['min_depth']
        
        for v, u in zip(mask_indices[0], mask_indices[1]):
            depth_mm = depth_image[v, u]
            if depth_mm == 0:
                continue
            depth_m = depth_mm / depth_scale
            if depth_m < min_depth or depth_m > max_depth:
                continue
            x = (u - self.cx) * depth_m / self.fx
            y = (v - self.cy) * depth_m / self.fy
            z = depth_m
            if self.pointcloud_config['save_colors']:
                r = rgb_image[v, u, 0] / 255.0
                g = rgb_image[v, u, 1] / 255.0
                b = rgb_image[v, u, 2] / 255.0
                colors.append([r, g, b])
            points.append([x, y, z])
        
        if len(points) == 0:
            print(f"    Warning: No valid 3D points generated")
            return None
        
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(np.array(points))
        
        if self.pointcloud_config['save_colors'] and colors:
            pcd.colors = o3d.utility.Vector3dVector(np.array(colors))
        
        outlier_config = self.pointcloud_config['statistical_outlier_removal']
        if outlier_config['enabled']:
            pcd, _ = pcd.remove_statistical_outlier(
                nb_neighbors=outlier_config['nb_neighbors'], 
                std_ratio=outlier_config['std_ratio']
            )
        
        print(f"    ✓ Point Cloud 생성 완료: {len(pcd.points)}개 포인트")
        return pcd
    
    # def save_results_with_width_analysis(self, rgb_path, depth_path, crack_mask, detection_result, pointcloud, width_analysis, instance_id=None, instance_info=None):
    #     """결과 저장 (폭 분석 정보 포함) — per-instance 지원"""
    #     base_name = os.path.basename(rgb_path).replace("aligned_rgb_", "").replace(".png", "")
    #     suffix = f"_inst{int(instance_id):02d}" if instance_id is not None else ""
        
    #     if width_analysis is None:
    #         width_analysis = self.width_analyzer._create_error_result("no_width_analysis")
            
    #     config = self.config_loader.get_config()
    #     filename_patterns = config['filename_patterns']
        
    #     # 1. 균열 마스크 저장
    #     mask_filename = f"{filename_patterns['crack_mask_prefix']}{base_name}{suffix}.png"
    #     mask_path = os.path.join(self.crack_results_dir, mask_filename)
    #     cv2.imwrite(mask_path, crack_mask)
        
    #     # 2. 시각화 이미지 저장 (crack mask overlay)
    #     rgb_image = cv2.imread(rgb_path)
    #     viz_config = self.viz_config
    #     colormap = getattr(cv2, f'COLORMAP_{viz_config["colormap"]}')
    #     mask_colored = cv2.applyColorMap(crack_mask, colormap)
    #     overlay = cv2.addWeighted(rgb_image, 1.0 - viz_config['overlay_alpha'], 
    #                             mask_colored, viz_config['overlay_alpha'], 0)
        
    #     if width_analysis['success']:
    #         info_text = [
    #             f"Avg Width: {width_analysis['average_width_mm']:.2f}mm",
    #             f"Max Width: {width_analysis['max_width_mm']:.2f}mm",
    #             f"Severity: {width_analysis['severity_level']}",
    #             f"Confidence: {width_analysis['measurement_confidence']:.2f}"
    #         ]
    #         y_offset = 30
    #         for i, text in enumerate(info_text):
    #             cv2.putText(overlay, text, (10, y_offset + i * 25), 
    #                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
    #     viz_filename = f"{filename_patterns['visualization_prefix']}{base_name}{suffix}.png"
    #     viz_path = os.path.join(self.visualization_dir, viz_filename)
    #     cv2.imwrite(viz_path, overlay)
        
    #     # 3. Point Cloud 저장
    #     pcd_filename = None
    #     if pointcloud is not None:
    #         output_format = self.pointcloud_config['output_format']
    #         pcd_filename = f"{filename_patterns['pointcloud_prefix']}{base_name}{suffix}.{output_format}"
    #         pcd_path = os.path.join(self.pointcloud_dir, pcd_filename)
    #         o3d.io.write_point_cloud(pcd_path, pointcloud)
            
    #     # 4. 메타데이터 저장 (per-instance)
    #     metadata = {
    #         "aligned_rgb_file": os.path.basename(rgb_path),
    #         "aligned_depth_file": os.path.basename(depth_path),
    #         "crack_detected": True,
    #         "crack_pixels": int(np.sum(crack_mask > 0)),
    #         "pointcloud_points": len(pointcloud.points) if pointcloud is not None else 0,
    #         "confidence_scores": detection_result.boxes.conf.cpu().numpy().tolist() if detection_result else [],
    #         "alignment_step": "step2_camera_calibration_based",
    #         "instance_id": int(instance_id) if instance_id is not None else None,
    #         "instance_info": instance_info or {},
    #         "crack_width_analysis": width_analysis,
    #         "config_used": {
    #             "yolo_confidence": self.yolo_config['confidence_threshold'],
    #             "min_crack_area": self.crack_config['min_crack_area'],
    #             "pointcloud_format": self.pointcloud_config['output_format'],
    #             "width_analysis_method": "multi_section_pca"
    #         }
    #     }
    #     metadata_filename = f"{filename_patterns['metadata_prefix']}{base_name}{suffix}.json"
    #     metadata_path = os.path.join(self.crack_results_dir, metadata_filename)
    #     with open(metadata_path, 'w') as f:
    #         json.dump(_json_safe(metadata), f, indent=2)
        
    #     print(f"    ✓ 결과 저장:")
    #     print(f"      - 마스크: {mask_filename}")
    #     print(f"      - 시각화: {viz_filename}")
    #     if pcd_filename:
    #         print(f"      - Point Cloud: {pcd_filename}")
    #     if width_analysis['success']:
    #         print(f"      - 폭 분석: 평균 {width_analysis['average_width_mm']:.2f}mm")
    #     else:
    #         print(f"      - 폭 분석 실패/스킵: {width_analysis.get('error', 'unknown')}")

    
    def save_results_with_width_analysis(self, rgb_path, depth_path, crack_mask, detection_result, pointcloud, width_analysis, instance_id=None, instance_info=None):
        """결과 저장 (폭 분석 정보 포함) — per-instance 지원"""
        base_name = os.path.basename(rgb_path).replace("aligned_rgb_", "").replace(".png", "")
        suffix = f"_inst{int(instance_id):02d}" if instance_id is not None else ""

        if width_analysis is None:
            width_analysis = self.width_analyzer._create_error_result("no_width_analysis")

        config = self.config_loader.get_config()
        filename_patterns = config['filename_patterns']

        # 1. 마스크 저장
        mask_filename = f"{filename_patterns['crack_mask_prefix']}{base_name}{suffix}.png"
        mask_path = os.path.join(self.crack_results_dir, mask_filename)
        cv2.imwrite(mask_path, crack_mask)

        # 2. 오버레이 저장
        rgb_image = cv2.imread(rgb_path)
        viz_config = self.viz_config
        colormap = getattr(cv2, f'COLORMAP_{viz_config["colormap"]}')
        mask_colored = cv2.applyColorMap(crack_mask, colormap)
        overlay = cv2.addWeighted(rgb_image, 1.0 - viz_config['overlay_alpha'],
                                mask_colored, viz_config['overlay_alpha'], 0)

        if width_analysis.get('success'):
            info_text = [
                f"Avg Width: {width_analysis['average_width_mm']:.2f}mm",
                f"Max Width: {width_analysis['max_width_mm']:.2f}mm",
                f"Severity: {width_analysis['severity_level']}",
                f"Confidence: {width_analysis['measurement_confidence']:.2f}"
            ]
            y_offset = 30
            for i, text in enumerate(info_text):
                cv2.putText(overlay, text, (10, y_offset + i * 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        viz_filename = f"{filename_patterns['visualization_prefix']}{base_name}{suffix}.png"
        viz_path = os.path.join(self.visualization_dir, viz_filename)
        cv2.imwrite(viz_path, overlay)

        # 3. Point Cloud 저장
        pcd_filename = None
        if pointcloud is not None:
            output_format = self.pointcloud_config['output_format']
            pcd_filename = f"{filename_patterns['pointcloud_prefix']}{base_name}{suffix}.{output_format}"
            pcd_path = os.path.join(self.pointcloud_dir, pcd_filename)
            o3d.io.write_point_cloud(pcd_path, pointcloud)

        # 4. 메타데이터 저장
        #   - crack_detected: instance 라벨 기준
        is_crack = False
        try:
            if instance_info and str(instance_info.get('label', '')).lower() == 'crack':
                is_crack = True
        except Exception:
            pass

        metadata = {
            "aligned_rgb_file": os.path.basename(rgb_path),
            "aligned_depth_file": os.path.basename(depth_path),
            "crack_detected": bool(is_crack),  # ← 라벨 기준
            "crack_pixels": int(np.sum(crack_mask > 0)),
            "pointcloud_points": len(pointcloud.points) if pointcloud is not None else 0,
            "confidence_scores": detection_result.boxes.conf.cpu().numpy().tolist() if detection_result else [],
            "alignment_step": "step2_camera_calibration_based",
            "instance_id": int(instance_id) if instance_id is not None else None,
            "instance_info": instance_info or {},
            "crack_width_analysis": width_analysis,
            "config_used": {
                "yolo_confidence": self.yolo_config['confidence_threshold'],
                "min_crack_area": self.crack_config['min_crack_area'],
                "pointcloud_format": self.pointcloud_config['output_format'],
                "width_analysis_method": "multi_section_pca"
            }
        }

        metadata_filename = f"{filename_patterns['metadata_prefix']}{base_name}{suffix}.json"
        metadata_path = os.path.join(self.crack_results_dir, metadata_filename)
        with open(metadata_path, 'w') as f:
            json.dump(_json_safe(metadata), f, indent=2)

        print(f"    ✓ 결과 저장:")
        print(f"      - 마스크: {mask_filename}")
        print(f"      - 시각화: {viz_filename}")
        if pcd_filename:
            print(f"      - Point Cloud: {pcd_filename}")
        if width_analysis.get('success'):
            print(f"      - 폭 분석: 평균 {width_analysis['average_width_mm']:.2f}mm")
        else:
            print(f"      - 폭 분석 실패/스킵: {width_analysis.get('error', 'unknown')}")



    
    # def process_all_images(self):
    #     """모든 정렬된 이미지에 대해 (crack per-instance) 폭 분석 수행"""
    #     pairs = self.get_aligned_image_pairs()
        
    #     if not pairs:
    #         print("❌ 정렬된 이미지 쌍을 찾을 수 없습니다!")
    #         print("Step 2 (align_rgb_depth_images.py)를 먼저 실행하세요.")
    #         return
        
    #     print(f"\n🚀 === {len(pairs)}개 정렬된 이미지 쌍 처리 시작 (폭 분석 포함) ===")
        
    #     frame_with_crack = 0
    #     total_instances = 0
    #     pointcloud_created_count = 0
    #     width_analysis_success_count = 0
    #     total_analyzed_widths = []
        
    #     for i, (rgb_path, depth_path) in enumerate(pairs):
    #         print(f"\n[{i+1}/{len(pairs)}] 🔧 처리 중: {os.path.basename(rgb_path)}")
            
    #         instances, detection_result = self.detect_crack_instances(rgb_path)
    #         if not instances:
    #             print("    - 균열( crack ) 미탐지")
    #             continue
            
    #         frame_with_crack += 1
    #         print(f"    ✓ crack 인스턴스: {len(instances)}개")
            
    #         for inst_idx, inst in enumerate(instances, 1):
    #             mask = inst['mask']
    #             print(f"    ↳ [inst {inst_idx}] area={inst['area_pixels']} px, conf={inst['conf']:.3f}")
                
    #             # Point Cloud + width analysis
    #             pointcloud, width_analysis = self.create_crack_pointcloud_with_width_analysis(
    #                 rgb_path, depth_path, mask
    #             )
                
    #             if pointcloud is not None:
    #                 pointcloud_created_count += 1
                
    #             if width_analysis and width_analysis.get('success'):
    #                 width_analysis_success_count += 1
    #                 total_analyzed_widths.append({
    #                     'file': os.path.basename(rgb_path),
    #                     'instance_id': inst_idx,
    #                     'avg_width': width_analysis['average_width_mm'],
    #                     'max_width': width_analysis['max_width_mm'],
    #                     'severity': width_analysis['severity_level']
    #                 })
                
    #             # Save per-instance results
    #             self.save_results_with_width_analysis(
    #                 rgb_path, depth_path, mask, detection_result, pointcloud, width_analysis,
    #                 instance_id=inst_idx, instance_info=inst
    #             )
                
    #             total_instances += 1
        
    #     # Summary
    #     self.print_final_summary(pairs, frame_with_crack, total_instances, pointcloud_created_count, 
    #                              width_analysis_success_count, total_analyzed_widths)
        
    #     # 실행 설정 저장
    #     self.config_loader.save_runtime_config()
    #     results_dir = self.output_paths['crack_analysis_results']
    #     print(f"결과 저장 위치: {results_dir}")

    def process_all_images(self):
        """모든 정렬된 이미지에 대해 인스턴스별 처리:
        - crack: PCD + 폭 분석
        - non-crack: PCD만, 폭 분석 스킵"""
        pairs = self.get_aligned_image_pairs()
        if not pairs:
            print("❌ 정렬된 이미지 쌍을 찾을 수 없습니다!")
            print("Step 2 (align_rgb_depth_images.py)를 먼저 실행하세요.")
            return

        print(f"\n🚀 === {len(pairs)}개 정렬된 이미지 쌍 처리 시작 (폭 분석 포함) ===")

        frame_with_crack = 0
        total_crack_instances = 0
        pointcloud_created_count = 0
        width_analysis_success_count = 0
        total_analyzed_widths = []

        for i, (rgb_path, depth_path) in enumerate(pairs):
            print(f"\n[{i+1}/{len(pairs)}] 🔧 처리 중: {os.path.basename(rgb_path)}")

            # YOLO 추론 (모든 라벨)
            try:
                results = self.model(
                    rgb_path,
                    conf=self.yolo_config['confidence_threshold'],
                    verbose=self.yolo_config['verbose']
                )
                if len(results) == 0 or len(results[0].boxes) == 0:
                    print("    - 객체 미탐지")
                    continue
                result = results[0]
            except Exception as e:
                print(f"    Error in YOLO inference: {e}")
                continue

            image = cv2.imread(rgb_path)
            if image is None:
                print("    - RGB 로드 실패")
                continue
            h, w = image.shape[:2]

            if result.masks is None:
                print("    - segmentation mask 없음")
                continue

            masks = result.masks.data.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            confs = result.boxes.conf.cpu().numpy()
            names = self.model.names

            # 요약 로그
            try:
                import numpy as _np
                _u, _c = _np.unique(classes, return_counts=True)
                summary = {str(names[c]).lower(): int(n) for c, n in zip(_u, _c)}
                print(f"    🔎 YOLO predictions by class: {summary}")
            except Exception:
                pass

            # 인스턴스 구성 (모든 라벨)
            instances_all = []
            min_area = self.crack_config['min_crack_area']
            for mask, cls_id, conf in zip(masks, classes, confs):
                label = str(names[cls_id]).lower()
                mask_resized = cv2.resize(mask, (w, h))
                binmask = (mask_resized > 0.5).astype(np.uint8) * 255
                area = int(np.sum(binmask > 0))
                if area < min_area:
                    continue
                instances_all.append({
                    'mask': binmask,
                    'cls_id': int(cls_id),
                    'label': label,
                    'conf': float(conf),
                    'area_pixels': area
                })

            if not instances_all:
                print("    - 유효 인스턴스 없음 (면적 필터 통과 실패)")
                continue

            crack_instances = [inst for inst in instances_all if inst['label'] == 'crack']
            non_crack_instances = [inst for inst in instances_all if inst['label'] != 'crack']

            if crack_instances:
                frame_with_crack += 1
                print(f"    ✓ crack 인스턴스: {len(crack_instances)}개")
            else:
                print("    - 균열( crack ) 미탐지")

            # 프레임 내 인스턴스 ID를 고유하게 유지
            inst_counter = 0

            # 1) crack 인스턴스: PCD + 폭 분석
            for inst in crack_instances:
                inst_counter += 1
                print(f"    ↳ [inst {inst_counter} | crack] area={inst['area_pixels']} px, conf={inst['conf']:.3f}")

                pointcloud, width_analysis = self.create_crack_pointcloud_with_width_analysis(
                    rgb_path, depth_path, inst['mask']
                )

                if pointcloud is not None:
                    pointcloud_created_count += 1

                if width_analysis and width_analysis.get('success'):
                    width_analysis_success_count += 1
                    total_analyzed_widths.append({
                        'file': os.path.basename(rgb_path),
                        'instance_id': inst_counter,
                        'avg_width': width_analysis['average_width_mm'],
                        'max_width': width_analysis['max_width_mm'],
                        'severity': width_analysis['severity_level']
                    })

                self.save_results_with_width_analysis(
                    rgb_path, depth_path, inst['mask'], result, pointcloud, width_analysis,
                    instance_id=inst_counter, instance_info=inst
                )

                total_crack_instances += 1

            # 2) non-crack 인스턴스: PCD만 생성, 폭 분석 스킵
            if non_crack_instances:
                print(f"    • non-crack 인스턴스: {len(non_crack_instances)}개 (PCD만 생성)")
            depth_img_cache = None  # depth 반복 로드 방지
            for inst in non_crack_instances:
                inst_counter += 1
                print(f"    ↳ [inst {inst_counter} | {inst['label']}] area={inst['area_pixels']} px, conf={inst['conf']:.3f}")

                if depth_img_cache is None:
                    depth_img_cache = cv2.imread(depth_path, cv2.IMREAD_ANYDEPTH)

                pointcloud = None
                if depth_img_cache is not None:
                    pointcloud = self.create_pointcloud_from_aligned_data(image, depth_img_cache, inst['mask'])
                    if pointcloud is not None:
                        pointcloud_created_count += 1
                else:
                    print("    - Depth 로드 실패 → non-crack PCD 스킵")

                width_analysis = self.width_analyzer._create_error_result("no_width_analysis_non_crack")

                self.save_results_with_width_analysis(
                    rgb_path, depth_path, inst['mask'], result, pointcloud, width_analysis,
                    instance_id=inst_counter, instance_info=inst
                )

        # 요약
        self.print_final_summary(
            pairs, frame_with_crack, total_crack_instances,
            pointcloud_created_count, width_analysis_success_count, total_analyzed_widths
        )

        # 실행 설정 저장
        self.config_loader.save_runtime_config()
        results_dir = self.output_paths['crack_analysis_results']
        print(f"결과 저장 위치: {results_dir}")

    
    def print_final_summary(self, pairs, frame_with_crack, total_instances, pointcloud_created, width_analyzed, width_data):
        print(f"\n🎉 === 처리 완료 ===")
        print(f"전체 정렬된 이미지 처리: {len(pairs)}개")
        print(f"균열이 포함된 프레임 수: {frame_with_crack}개")
        print(f"crack 인스턴스 수(총): {total_instances}개")
        print(f"Point Cloud 생성: {pointcloud_created}개")
        print(f"폭 분석 성공: {width_analyzed}개")
        
        if width_data:
            print(f"\n📊 === 균열 폭 분석 요약 ===")
            avg_widths = [w['avg_width'] for w in width_data]
            max_widths = [w['max_width'] for w in width_data]
            print(f"전체 평균 폭: {np.mean(avg_widths):.2f}mm")
            print(f"전체 최대 폭: {np.max(max_widths):.2f}mm")
            print(f"전체 최소 폭: {np.min(avg_widths):.2f}mm")
            # 심각도별 분류
            severity_counts = {}
            for w in width_data:
                severity = w['severity']
                severity_counts[severity] = severity_counts.get(severity, 0) + 1
            print(f"\n심각도별 분류:")
            for severity, count in severity_counts.items():
                print(f"  {severity}: {count}개")
            # 최대 폭 상위 5개
            sorted_cracks = sorted(width_data, key=lambda x: x['max_width'], reverse=True)
            print(f"\n최대 폭 상위 균열들:")
            for i, crack in enumerate(sorted_cracks[:5]):
                print(f"  {i+1}. {crack['file']} (inst {crack['instance_id']}): {crack['max_width']:.2f}mm ({crack['severity']})")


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
    
    print("🚀 === YOLO crack per-instance width analysis system ===")
    print(f"정렬된 RGB dir: {aligned_rgb_dir}")
    print(f"정렬된 Depth dir: {aligned_depth_dir}")
    print(f"Output dir: {output_dir}")
    print(f"YOLO model: {model_path}")
    print("📍 Step 2에서 올바르게 정렬된 이미지를 사용합니다.")
    print("📏 각 crack 인스턴스별로 다중 단면 분석을 수행합니다.")
    
    processor = CrackDetectionToPointCloud(config_loader)
    processor.process_all_images()

if __name__ == "__main__":
    main()