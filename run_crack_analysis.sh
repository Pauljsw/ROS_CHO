#!/bin/bash

# =============================================================================
# 균열 분석 파이프라인 실행 스크립트
# =============================================================================

set -e  # 에러 발생시 스크립트 종료

# 색깔 출력을 위한 변수들
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# 경로 설정
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="/home/sungwoo/ros_bridge_seunghun"

# Config 파일 경로
CONFIG_FILE="$SCRIPT_DIR/crack_analysis_config.yaml"

# 스크립트 경로
EXTRACT_SCRIPT="$SCRIPT_DIR/src/managegoal/scripts/extract_camera_info_from_bag.py"
ALIGN_SCRIPT="$SCRIPT_DIR/src/managegoal/scripts/align_rgb_depth_images.py"
DETECT_SCRIPT="$SCRIPT_DIR/src/managegoal/scripts/yolo_crack_to_pointcloud.py"
PIPELINE_SCRIPT="$SCRIPT_DIR/src/managegoal/scripts/run_crack_analysis_pipeline.py"
CONFIG_LOADER_SCRIPT="$SCRIPT_DIR/src/managegoal/scripts/config_loader.py"

# 함수들
print_header() {
    echo -e "${BLUE}============================================${NC}"
    echo -e "${BLUE}$1${NC}"
    echo -e "${BLUE}============================================${NC}"
}

print_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

print_error() {
    echo -e "${RED}❌ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠️ $1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ️ $1${NC}"
}

# 도움말 함수
show_help() {
    echo "사용법: $0 [옵션]"
    echo ""
    echo "옵션:"
    echo "  --step1    Step 1만 실행: Camera info 추출"
    echo "  --step2    Step 2만 실행: RGB-Depth 이미지 정렬"
    echo "  --step3    Step 3만 실행: YOLO 균열 탐지 + Point Cloud 생성"
    echo "  --full     전체 파이프라인 실행 (기본값)"
    echo "  --check    입력 파일들 존재 여부만 확인"
    echo "  --clean    출력 디렉토리들 정리"
    echo "  --config   Config 파일 확인 및 검증"
    echo "  --help     이 도움말 표시"
    echo ""
    echo "설정:"
    echo "  Config file: $CONFIG_FILE"
    echo ""
    echo "예시:"
    echo "  $0                # 전체 파이프라인 실행"
    echo "  $0 --step1        # Camera info만 추출"
    echo "  $0 --config       # Config 파일 검증"
    echo "  $0 --check        # 파일 존재 여부 확인"
}

# Config 파일 확인 함수
check_config_file() {
    print_header "Config 파일 확인"
    
    if [[ -f "$CONFIG_FILE" ]]; then
        print_success "Config file found: $CONFIG_FILE"
        
        # Config 파일 검증
        if [[ -f "$CONFIG_LOADER_SCRIPT" ]]; then
            print_info "Validating config file..."
            if python3 "$CONFIG_LOADER_SCRIPT" > /dev/null 2>&1; then
                print_success "Config file validation passed"
                return 0
            else
                print_error "Config file validation failed"
                print_info "Running config validation with details:"
                python3 "$CONFIG_LOADER_SCRIPT"
                return 1
            fi
        else
            print_warning "Config loader script not found, skipping validation"
            return 0
        fi
    else
        print_error "Config file not found: $CONFIG_FILE"
        print_info "Please create the config file first!"
        return 1
    fi
}

# 파일 존재 확인 함수 (Config 기반)
check_files() {
    print_header "입력 파일 확인 (Config 기반)"
    
    # Config 파일 먼저 확인
    if ! check_config_file; then
        return 1
    fi
    
    # Config loader를 통한 파일 검증
    if [[ -f "$CONFIG_LOADER_SCRIPT" ]]; then
        print_info "Checking input files using config..."
        python3 "$CONFIG_LOADER_SCRIPT"
        return $?
    else
        print_error "Config loader script not found: $CONFIG_LOADER_SCRIPT"
        return 1
    fi
}

# 디렉토리 정리 함수 (Config 기반)
clean_directories() {
    print_header "출력 디렉토리 정리"
    
    # Config에서 출력 디렉토리 정보 가져오기
    if [[ -f "$CONFIG_LOADER_SCRIPT" ]]; then
        print_info "Getting output directories from config..."
        
        # Python으로 출력 디렉토리 목록 가져오기
        output_dirs=$(python3 -c "
import sys
sys.path.append('$SCRIPT_DIR/src/managegoal/scripts')
from config_loader import ConfigLoader
try:
    loader = ConfigLoader('$CONFIG_FILE')
    output_paths = loader.get_output_paths()
    for name, path in output_paths.items():
        print(path)
except Exception as e:
    print(f'Error: {e}', file=sys.stderr)
    sys.exit(1)
")
        
        if [[ $? -eq 0 ]]; then
            for dir in $output_dirs; do
                if [[ -d "$dir" ]]; then
                    read -p "$(echo -e ${YELLOW}디렉토리를 삭제하시겠습니까? $dir [y/N]: ${NC})" -n 1 -r
                    echo
                    if [[ $REPLY =~ ^[Yy]$ ]]; then
                        rm -rf "$dir"
                        print_success "삭제됨: $dir"
                    else
                        print_info "유지됨: $dir"
                    fi
                else
                    print_info "존재하지 않음: $dir"
                fi
            done
        else
            print_error "Could not get output directories from config"
            return 1
        fi
    else
        print_error "Config loader script not found"
        return 1
    fi
}

# Python 환경 설정
setup_python_env() {
    print_header "Python 환경 설정"
    
    # ROS 환경 설정
    if [[ -f "/opt/ros/noetic/setup.bash" ]]; then
        source /opt/ros/noetic/setup.bash
        print_success "ROS Noetic 환경 로드됨"
    else
        print_warning "ROS Noetic이 설치되지 않았거나 경로가 다릅니다"
    fi
    
    # 필요한 Python 패키지 확인
    print_info "Python 패키지 의존성 확인 중..."
    
    required_packages=("cv2" "numpy" "open3d" "ultralytics" "yaml")
    missing_packages=()
    
    for package in "${required_packages[@]}"; do
        if python3 -c "import $package" 2>/dev/null; then
            print_success "✓ $package"
        else
            print_error "✗ $package"
            missing_packages+=("$package")
        fi
    done
    
    if [[ ${#missing_packages[@]} -gt 0 ]]; then
        print_warning "누락된 패키지들: ${missing_packages[*]}"
        print_info "다음 명령어로 설치하세요:"
        echo "pip3 install opencv-python numpy open3d ultralytics pyyaml"
        return 1
    fi
    
    return 0
}

# Step 1: Camera info 추출
run_step1() {
    print_header "STEP 1: Camera Info 추출"
    
    if [[ ! -f "$EXTRACT_SCRIPT" ]]; then
        print_error "추출 스크립트를 찾을 수 없습니다: $EXTRACT_SCRIPT"
        return 1
    fi
    
    cd "$SCRIPT_DIR"
    python3 "$EXTRACT_SCRIPT"
    return $?
}

# Step 2: 이미지 정렬
run_step2() {
    print_header "STEP 2: RGB-Depth 이미지 정렬"
    
    if [[ ! -f "$ALIGN_SCRIPT" ]]; then
        print_error "정렬 스크립트를 찾을 수 없습니다: $ALIGN_SCRIPT"
        return 1
    fi
    
    cd "$SCRIPT_DIR"
    python3 "$ALIGN_SCRIPT"
    return $?
}

# Step 3: 균열 탐지
run_step3() {
    print_header "STEP 3: YOLO 균열 탐지 + Point Cloud 생성"
    
    if [[ ! -f "$DETECT_SCRIPT" ]]; then
        print_error "탐지 스크립트를 찾을 수 없습니다: $DETECT_SCRIPT"
        return 1
    fi
    
    cd "$SCRIPT_DIR"
    python3 "$DETECT_SCRIPT"
    return $?
}

# Config 검증 및 출력
show_config() {
    print_header "Config 파일 검증 및 내용 확인"
    
    if [[ -f "$CONFIG_FILE" ]]; then
        print_success "Config file: $CONFIG_FILE"
        echo ""
        print_info "Config file contents:"
        echo "----------------------------------------"
        cat "$CONFIG_FILE"
        echo "----------------------------------------"
        echo ""
        
        if [[ -f "$CONFIG_LOADER_SCRIPT" ]]; then
            print_info "Running config validation:"
            python3 "$CONFIG_LOADER_SCRIPT"
        fi
    else
        print_error "Config file not found: $CONFIG_FILE"
        return 1
    fi
}

# 전체 파이프라인 실행
run_full_pipeline() {
    print_header "전체 균열 분석 파이프라인 실행 (Config 기반)"
    
    # Config 파일 확인
    if ! check_config_file; then
        exit 1
    fi
    
    # 파일 확인
    if ! check_files; then
        exit 1
    fi
    
    # Python 환경 설정
    if ! setup_python_env; then
        exit 1
    fi
    
    # 통합 파이프라인 스크립트 실행
    if [[ -f "$PIPELINE_SCRIPT" ]]; then
        print_info "Running integrated pipeline script..."
        cd "$SCRIPT_DIR"
        python3 "$PIPELINE_SCRIPT" --config "$CONFIG_FILE" --full
        
        if [[ $? -eq 0 ]]; then
            print_header "🎉 파이프라인 실행 완료!"
            
            # 결과 요약 (Config에서 출력 디렉토리 가져오기)
            if [[ -f "$CONFIG_LOADER_SCRIPT" ]]; then
                print_info "Generating summary from config..."
                python3 -c "
import sys
sys.path.append('$SCRIPT_DIR/src/managegoal/scripts')
from config_loader import ConfigLoader
import os
try:
    loader = ConfigLoader('$CONFIG_FILE')
    output_paths = loader.get_output_paths()
    
    results_dir = output_paths.get('crack_analysis_results', '')
    crack_dir = output_paths.get('crack_detections', '')
    pointcloud_dir = output_paths.get('crack_pointclouds', '')
    
    if os.path.exists(crack_dir):
        crack_count = len([f for f in os.listdir(crack_dir) if f.endswith('.png')])
        print(f'균열 탐지 결과: {crack_count} 개')
    
    if os.path.exists(pointcloud_dir):
        pcd_count = len([f for f in os.listdir(pointcloud_dir) if f.endswith('.ply')])
        print(f'Point Cloud 생성: {pcd_count} 개')
    
    print(f'결과 저장 위치: {results_dir}')
except Exception as e:
    print(f'Error getting summary: {e}')
"
            fi
        else
            print_error "파이프라인 실행 실패"
            exit 1
        fi
    else
        print_error "통합 파이프라인 스크립트를 찾을 수 없습니다: $PIPELINE_SCRIPT"
        exit 1
    fi
}

# 메인 로직
main() {
    case "${1:-}" in
        --step1)
            check_config_file && setup_python_env && run_step1
            ;;
        --step2)
            check_config_file && setup_python_env && run_step2
            ;;
        --step3)
            check_config_file && setup_python_env && run_step3
            ;;
        --check)
            check_files
            ;;
        --clean)
            clean_directories
            ;;
        --config)
            show_config
            ;;
        --help)
            show_help
            ;;
        --full|"")
            run_full_pipeline
            ;;
        *)
            print_error "알 수 없는 옵션: $1"
            show_help
            exit 1
            ;;
    esac
}

# 스크립트 실행
main "$@"
