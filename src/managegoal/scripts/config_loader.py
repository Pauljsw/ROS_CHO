#!/usr/bin/env python3
"""
Config 로더 유틸리티
YAML 설정 파일을 읽고 경로를 처리하는 공통 모듈
"""

import yaml
import os
from pathlib import Path
import logging

class ConfigLoader:
    def __init__(self, config_path="crack_analysis_config.yaml"):
        """
        Config 로더 초기화
        
        Args:
            config_path (str): YAML 설정 파일 경로
        """
        self.config_path = self._find_config_file(config_path)
        self.config = self._load_config()
        self._process_paths()
        
    def _find_config_file(self, config_path):
        """설정 파일 찾기 (여러 위치에서 검색)"""
        search_paths = [
            config_path,  # 직접 지정된 경로
            os.path.join(os.getcwd(), config_path),  # 현재 디렉토리
            os.path.join(os.path.dirname(__file__), config_path),  # 스크립트와 같은 디렉토리
            os.path.join(os.path.dirname(__file__), "..", config_path),  # 한 단계 위
            os.path.join(os.path.dirname(__file__), "..", "..", config_path),  # 두 단계 위 (프로젝트 루트)
        ]
        
        for path in search_paths:
            if os.path.exists(path):
                print(f"✓ Config file found: {path}")
                return path
        
        raise FileNotFoundError(f"Config file '{config_path}' not found in any of these locations: {search_paths}")
    
    def _load_config(self):
        """YAML 설정 파일 로드"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            print(f"✓ Config loaded successfully from {self.config_path}")
            return config
        except Exception as e:
            raise RuntimeError(f"Error loading config file: {e}")
    
    def _process_paths(self):
        """경로들을 절대 경로로 변환하고 생성"""
        # 홈 디렉토리 확장
        self._expand_home_paths(self.config)
        
        # 출력 디렉토리들 절대 경로로 변환
        self._setup_output_paths()
        
    def _expand_home_paths(self, obj):
        """재귀적으로 ~ 경로를 홈 디렉토리로 확장"""
        if isinstance(obj, dict):
            for key, value in obj.items():
                obj[key] = self._expand_home_paths(value)
        elif isinstance(obj, list):
            return [self._expand_home_paths(item) for item in obj]
        elif isinstance(obj, str) and obj.startswith('~'):
            return os.path.expanduser(obj)
        return obj
    
    def _setup_output_paths(self):
        """출력 디렉토리 경로들을 절대 경로로 설정"""
        base_dir = self.config['output']['base_directory']
        
        # 메인 출력 디렉토리들
        output_dirs = {}
        for key, dirname in self.config['output'].items():
            if key != 'base_directory' and key != 'subdirectories':
                output_dirs[key] = os.path.join(base_dir, dirname)
        
        # 서브디렉토리들 (crack_analysis_results 하위)
        if 'subdirectories' in self.config['output']:
            results_dir = output_dirs.get('crack_analysis_results', 
                                        os.path.join(base_dir, 'crack_analysis_results'))
            
            for key, dirname in self.config['output']['subdirectories'].items():
                output_dirs[key] = os.path.join(results_dir, dirname)
        
        # config에 처리된 경로들 저장
        self.config['_processed_paths'] = output_dirs
    
    def get_config(self):
        """전체 설정 반환"""
        return self.config
    
    def get_input_paths(self):
        """입력 경로들 반환"""
        return {
            'bag_file': self.config['input']['bag_file'],
            'rgb_directory': self.config['input']['rgb_directory'],
            'depth_directory': self.config['input']['depth_directory'],
            'image_extension': self.config['input']['image_extension']
        }
    
    def get_output_paths(self):
        """출력 경로들 반환"""
        return self.config['_processed_paths']
    
    def get_yolo_config(self):
        """YOLO 설정 반환"""
        yolo_config = self.config['yolo'].copy()
        
        # 모델 경로를 절대 경로로 변환
        model_path = yolo_config['model_path']
        if not os.path.isabs(model_path):
            # 프로젝트 루트에서 찾기
            project_root = os.path.dirname(os.path.dirname(self.config_path))
            model_path = os.path.join(project_root, model_path)
        
        yolo_config['model_path'] = model_path
        return yolo_config
    
    def get_camera_config(self):
        """카메라 설정 반환"""
        return self.config['camera']
    
    def get_pointcloud_config(self):
        """Point Cloud 설정 반환"""
        return self.config['pointcloud']
    
    def get_crack_analysis_config(self):
        """균열 분석 설정 반환"""
        return self.config['crack_analysis']
    
    def get_visualization_config(self):
        """시각화 설정 반환"""
        return self.config['visualization']
    
    def create_output_directories(self):
        """출력 디렉토리들 생성"""
        output_paths = self.get_output_paths()
        created_dirs = []
        
        for name, path in output_paths.items():
            if not os.path.exists(path):
                os.makedirs(path, exist_ok=True)
                created_dirs.append(path)
                print(f"✓ Created directory: {path}")
            else:
                print(f"✓ Directory exists: {path}")
        
        return created_dirs
    
    def validate_input_files(self):
        """입력 파일들 존재 여부 확인"""
        input_paths = self.get_input_paths()
        validation_results = {}
        
        # Bag 파일 확인
        bag_file = input_paths['bag_file']
        validation_results['bag_file'] = {
            'path': bag_file,
            'exists': os.path.exists(bag_file),
            'type': 'file'
        }
        
        # RGB 디렉토리 확인
        rgb_dir = input_paths['rgb_directory']
        rgb_exists = os.path.exists(rgb_dir)
        rgb_count = 0
        if rgb_exists:
            import glob
            rgb_files = glob.glob(os.path.join(rgb_dir, input_paths['image_extension']))
            rgb_count = len(rgb_files)
        
        validation_results['rgb_directory'] = {
            'path': rgb_dir,
            'exists': rgb_exists,
            'type': 'directory',
            'file_count': rgb_count
        }
        
        # Depth 디렉토리 확인
        depth_dir = input_paths['depth_directory']
        depth_exists = os.path.exists(depth_dir)
        depth_count = 0
        if depth_exists:
            import glob
            depth_files = glob.glob(os.path.join(depth_dir, input_paths['image_extension']))
            depth_count = len(depth_files)
        
        validation_results['depth_directory'] = {
            'path': depth_dir,
            'exists': depth_exists,
            'type': 'directory',
            'file_count': depth_count
        }
        
        # YOLO 모델 확인
        yolo_config = self.get_yolo_config()
        model_path = yolo_config['model_path']
        validation_results['yolo_model'] = {
            'path': model_path,
            'exists': os.path.exists(model_path),
            'type': 'file'
        }
        
        return validation_results
    
    def print_validation_results(self, validation_results):
        """검증 결과 출력"""
        print("\n" + "="*60)
        print("INPUT FILE VALIDATION RESULTS")
        print("="*60)
        
        all_valid = True
        
        for name, result in validation_results.items():
            status = "✓" if result['exists'] else "❌"
            print(f"{status} {name.replace('_', ' ').title()}: {result['path']}")
            
            if result['type'] == 'directory' and result['exists']:
                print(f"    └─ Files found: {result['file_count']}")
            
            if not result['exists']:
                all_valid = False
        
        return all_valid
    
    def save_runtime_config(self, output_file=None):
        """실행시 사용된 설정을 파일로 저장"""
        if output_file is None:
            output_paths = self.get_output_paths()
            output_file = os.path.join(output_paths['crack_analysis_results'], 'runtime_config.yaml')
        
        # 실행 시간 정보 추가
        import datetime
        runtime_config = self.config.copy()
        runtime_config['_runtime_info'] = {
            'execution_time': datetime.datetime.now().isoformat(),
            'config_file_used': self.config_path,
            'script_version': '1.0.0'
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            yaml.dump(runtime_config, f, default_flow_style=False, indent=2)
        
        print(f"✓ Runtime config saved: {output_file}")
        return output_file

# 편의 함수들
def load_config(config_path="crack_analysis_config.yaml"):
    """Config 로더를 간단히 생성하는 함수"""
    return ConfigLoader(config_path)

def get_paths_from_config(config_path="crack_analysis_config.yaml"):
    """설정 파일에서 경로들만 빠르게 가져오는 함수"""
    loader = ConfigLoader(config_path)
    return {
        'input': loader.get_input_paths(),
        'output': loader.get_output_paths(),
        'yolo': loader.get_yolo_config(),
        'camera': loader.get_camera_config()
    }

if __name__ == "__main__":
    # 테스트 코드
    try:
        loader = ConfigLoader()
        
        print("Config loaded successfully!")
        print(f"Project: {loader.config['project']['name']}")
        
        # 경로 출력
        input_paths = loader.get_input_paths()
        output_paths = loader.get_output_paths()
        
        print(f"\nInput paths:")
        for key, path in input_paths.items():
            print(f"  {key}: {path}")
        
        print(f"\nOutput paths:")
        for key, path in output_paths.items():
            print(f"  {key}: {path}")
        
        # 입력 파일 검증
        validation = loader.validate_input_files()
        loader.print_validation_results(validation)
        
        # 출력 디렉토리 생성
        loader.create_output_directories()
        
    except Exception as e:
        print(f"Error: {e}")
