#!/usr/bin/env python3
"""
YOLO Crack Detection ROS Node
Integrates with C++ point cloud processing node
"""

import rospy
import cv2
import numpy as np
from ultralytics import YOLO

from sensor_msgs.msg import Image
from std_msgs.msg import Header
from cv_bridge import CvBridge, CvBridgeError

import yaml
import os
from pathlib import Path

class YOLOCrackDetectorNode:
    def __init__(self):
        rospy.init_node('yolo_crack_detector_node', anonymous=True)
        
        # Initialize CV bridge
        self.bridge = CvBridge()
        
        # Load configuration
        self.load_config()
        
        # Load YOLO model
        self.load_yolo_model()
        
        # Initialize ROS interfaces
        self.setup_ros_interfaces()
        
        rospy.loginfo("YOLO Crack Detector Node initialized")
        rospy.loginfo(f"Model: {self.model_path}")
        rospy.loginfo(f"Confidence threshold: {self.confidence_threshold}")
        
    def load_config(self):
        """Load configuration from ROS parameters"""
        # Try to get config file path from parameter
        config_file = rospy.get_param('~config_file', 'crack_analysis_config.yaml')
        
        try:
            # Try to load from YAML file
            if os.path.exists(config_file):
                with open(config_file, 'r') as f:
                    config = yaml.safe_load(f)
                
                yolo_config = config.get('yolo', {})
                self.model_path = yolo_config.get('model_path', 'best.pt')
                self.confidence_threshold = yolo_config.get('confidence_threshold', 0.3)
                self.device = yolo_config.get('device', 'cuda')
                self.image_size = yolo_config.get('image_size', 640)
                
                rospy.loginfo(f"Config loaded from: {config_file}")
            else:
                raise FileNotFoundError(f"Config file not found: {config_file}")
                
        except Exception as e:
            rospy.logwarn(f"Failed to load config file: {e}")
            rospy.logwarn("Using ROS parameters as fallback")
            
            # Fallback to ROS parameters
            self.model_path = rospy.get_param('~model_path', 'best.pt')
            self.confidence_threshold = rospy.get_param('~confidence_threshold', 0.3)
            self.device = rospy.get_param('~device', 'cuda')
            self.image_size = rospy.get_param('~image_size', 640)
        
        # Other parameters
        self.min_crack_area = rospy.get_param('~min_crack_area', 100)
        self.publish_debug_images = rospy.get_param('~publish_debug_images', True)
        
    def load_yolo_model(self):
        """Load YOLO model"""
        try:
            self.model = YOLO(self.model_path)
            rospy.loginfo(f"✓ YOLO model loaded: {self.model_path}")
        except Exception as e:
            rospy.logerr(f"Failed to load YOLO model: {e}")
            rospy.signal_shutdown("Model loading failed")
            
    def setup_ros_interfaces(self):
        """Setup ROS subscribers and publishers"""
        # Subscriber for RGB images
        self.rgb_sub = rospy.Subscriber(
            '/camera_FR/color/image_raw', 
            Image, 
            self.rgb_callback, 
            queue_size=1
        )
        
        # Publishers
        self.crack_mask_pub = rospy.Publisher(
            '/yolo_crack_detector/crack_mask', 
            Image, 
            queue_size=1
        )
        
        if self.publish_debug_images:
            self.debug_image_pub = rospy.Publisher(
                '/yolo_crack_detector/debug_image', 
                Image, 
                queue_size=1
            )
            
            self.detection_image_pub = rospy.Publisher(
                '/yolo_crack_detector/detection_result', 
                Image, 
                queue_size=1
            )
    
    def rgb_callback(self, msg):
        """Callback for RGB image messages"""
        try:
            # Convert ROS Image to OpenCV
            cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            
            # Run YOLO inference
            crack_mask, debug_info = self.detect_cracks(cv_image)
            
            if crack_mask is not None:
                # Publish crack mask
                self.publish_crack_mask(crack_mask, msg.header)
                
                # Publish debug images if enabled
                if self.publish_debug_images:
                    self.publish_debug_images_func(cv_image, crack_mask, debug_info, msg.header)
                
                rospy.loginfo(f"Crack detected: {np.sum(crack_mask > 0)} pixels")
            else:
                rospy.logdebug("No cracks detected")
                
        except CvBridgeError as e:
            rospy.logerr(f"CV Bridge error: {e}")
        except Exception as e:
            rospy.logerr(f"Error in RGB callback: {e}")
    
    def detect_cracks(self, image):
        """
        Detect cracks using YOLO
        
        Args:
            image: OpenCV BGR image
            
        Returns:
            crack_mask: Binary mask of detected cracks (or None)
            debug_info: Dictionary with detection details
        """
        try:
            # Run YOLO inference
            results = self.model(
                image, 
                conf=self.confidence_threshold,
                device=self.device,
                imgsz=self.image_size,
                verbose=False
            )
            
            if len(results) == 0 or len(results[0].boxes) == 0:
                return None, {}
            
            result = results[0]
            
            # Create combined mask from all detections
            combined_mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
            
            detection_count = 0
            total_confidence = 0.0
            
            # Process segmentation masks if available
            if result.masks is not None:
                masks = result.masks.data.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                
                for mask, conf in zip(masks, confidences):
                    # Resize mask to image size
                    mask_resized = cv2.resize(mask, (image.shape[1], image.shape[0]))
                    
                    # Apply threshold and add to combined mask
                    binary_mask = (mask_resized > 0.5).astype(np.uint8) * 255
                    
                    # Check minimum area requirement
                    crack_pixels = np.sum(binary_mask > 0)
                    if crack_pixels >= self.min_crack_area:
                        combined_mask = np.logical_or(combined_mask, binary_mask > 0)
                        detection_count += 1
                        total_confidence += conf
                
                # Convert back to uint8
                combined_mask = combined_mask.astype(np.uint8) * 255
                
                # Check if final mask meets minimum area requirement
                total_crack_pixels = np.sum(combined_mask > 0)
                if total_crack_pixels < self.min_crack_area:
                    return None, {}
                
                debug_info = {
                    'detection_count': detection_count,
                    'average_confidence': total_confidence / max(detection_count, 1),
                    'total_pixels': total_crack_pixels,
                    'result': result
                }
                
                return combined_mask, debug_info
            
            # Handle bounding box only results (fallback)
            elif result.boxes is not None:
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()
                
                for box, conf in zip(boxes, confidences):
                    if conf >= self.confidence_threshold:
                        x1, y1, x2, y2 = box.astype(int)
                        # Create simple rectangular mask
                        combined_mask[y1:y2, x1:x2] = 255
                        detection_count += 1
                        total_confidence += conf
                
                if detection_count > 0:
                    debug_info = {
                        'detection_count': detection_count,
                        'average_confidence': total_confidence / detection_count,
                        'total_pixels': np.sum(combined_mask > 0),
                        'result': result
                    }
                    return combined_mask, debug_info
            
            return None, {}
            
        except Exception as e:
            rospy.logerr(f"Error in crack detection: {e}")
            return None, {}
    
    def publish_crack_mask(self, crack_mask, header):
        """Publish crack mask for C++ node"""
        try:
            # Convert mask to ROS Image message
            mask_msg = self.bridge.cv2_to_imgmsg(crack_mask, "mono8")
            mask_msg.header = header
            mask_msg.header.frame_id = "camera_optical_frame"
            
            self.crack_mask_pub.publish(mask_msg)
            
        except CvBridgeError as e:
            rospy.logerr(f"Failed to publish crack mask: {e}")
    
    def publish_debug_images_func(self, original_image, crack_mask, debug_info, header):
        """Publish debug visualization images"""
        try:
            # Create overlay visualization
            overlay = original_image.copy()
            
            # Apply colormap to mask
            mask_colored = cv2.applyColorMap(crack_mask, cv2.COLORMAP_JET)
            
            # Blend with original image
            overlay = cv2.addWeighted(overlay, 0.7, mask_colored, 0.3, 0)
            
            # Add text information
            if 'average_confidence' in debug_info:
                text = f"Conf: {debug_info['average_confidence']:.2f}"
                cv2.putText(overlay, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            if 'total_pixels' in debug_info:
                text = f"Pixels: {debug_info['total_pixels']}"
                cv2.putText(overlay, text, (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Publish overlay image
            overlay_msg = self.bridge.cv2_to_imgmsg(overlay, "bgr8")
            overlay_msg.header = header
            self.debug_image_pub.publish(overlay_msg)
            
            # Publish detection result with bounding boxes if available
            if 'result' in debug_info and debug_info['result'].boxes is not None:
                detection_image = original_image.copy()
                
                boxes = debug_info['result'].boxes.xyxy.cpu().numpy()
                confidences = debug_info['result'].boxes.conf.cpu().numpy()
                
                for box, conf in zip(boxes, confidences):
                    x1, y1, x2, y2 = box.astype(int)
                    
                    # Draw bounding box
                    cv2.rectangle(detection_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Draw confidence score
                    text = f"{conf:.2f}"
                    cv2.putText(detection_image, text, (x1, y1-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                
                detection_msg = self.bridge.cv2_to_imgmsg(detection_image, "bgr8")
                detection_msg.header = header
                self.detection_image_pub.publish(detection_msg)
                
        except Exception as e:
            rospy.logerr(f"Failed to publish debug images: {e}")
    
    def run(self):
        """Main execution loop"""
        rospy.loginfo("YOLO Crack Detector Node is running...")
        rospy.loginfo("Subscribed to: /camera_FR/color/image_raw")
        rospy.loginfo("Publishing crack masks to: /yolo_crack_detector/crack_mask")
        
        try:
            rospy.spin()
        except KeyboardInterrupt:
            rospy.loginfo("Shutting down YOLO Crack Detector Node")

if __name__ == '__main__':
    try:
        node = YOLOCrackDetectorNode()
        node.run()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"Fatal error in YOLO node: {e}")
