#!/usr/bin/env python3

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Image, CompressedImage, CameraInfo
from cv_bridge import CvBridge
from nav_msgs.msg import Odometry
from tf_transformations import euler_from_quaternion
import cv2
import cv2.aruco as aruco
import math
import numpy as np
from collections import deque

class DetectArucoNode(Node):
    def __init__(self):
        super().__init__('detect_aruco_node')
        
        self.cmd_vel_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.image_pub = self.create_publisher(Image, '/aruco_centered_image', 10)

        self.create_subscription(Odometry, '/odom', self.odom_callback, 10)
        self.create_subscription(CompressedImage, '/camera/image/compressed', self.image_callback, 10)
        self.create_subscription(CameraInfo, '/camera/camera_info', self.info_callback, 10)

        self.bridge = CvBridge()
        self.aruco_dict = aruco.Dictionary_get(aruco.DICT_ARUCO_ORIGINAL)
        self.aruco_params = aruco.DetectorParameters_create()

        # Odometry
        self.current_yaw = 0.0
        self.current_pos = (0.0, 0.0)
        self.yaw_received = False
        
        # Camera Intrinsics
        self.camera_matrix = None
        self.dist_coeffs = None

        # State machine: "rotating" -> "aligning" -> "approaching" -> "returning" -> "done"
        self.state = "rotating"
        
        # Navigation Parameters
        self.angular_speed = 0.2
        self.linear_speed = 0.2
        self.desired_distance = 1.0  # Meters from marker
        self.marker_size = 0.20      # Meters (adjust based on simulation)
        self.distance_tolerance = 0.05
        self.origin_pos = None       # To store start position (x, y)
        self.origin_tolerance = 0.1

        # Rotation State
        self.prev_yaw = 0.0
        self.total_rotated = 0.0
        
        # Markers logic
        self.detected_ids = set()
        self.marker_angles = {}
        self.target_list = []
        self.current_target = None
        
        # Buffers
        self.current_image = None
        self.center_history = deque(maxlen=5)
        self.REQUIRED_CONSECUTIVE = 3
        self.centered_counts = {}
        self.center_deadband = 10 

        self.get_logger().info("Waiting for odometry...")
        while not self.yaw_received:
            rclpy.spin_once(self, timeout_sec=0.1)

        self.get_logger().info("Starting 360 rotation")
        self.fsm_timer = self.create_timer(0.1, self.update_fsm)

    def odom_callback(self, msg: Odometry):
        orientation_q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion(
            [orientation_q.x, orientation_q.y, orientation_q.z, orientation_q.w])
        self.current_yaw = yaw
        self.current_pos = (msg.pose.pose.position.x, msg.pose.pose.position.y)
        self.yaw_received = True

    def info_callback(self, msg: CameraInfo):
        if self.camera_matrix is None:
            self.camera_matrix = np.array(msg.k).reshape((3, 3))
            self.dist_coeffs = np.array(msg.d)
            self.get_logger().info("Camera info received.")

    def image_callback(self, msg):
        try:
            self.current_image = self.bridge.compressed_imgmsg_to_cv2(msg, "bgr8")
        except Exception as e:
            self.get_logger().warn(f"cv_bridge conversion failed: {e}")

    def update_fsm(self):
        if self.state == "rotating":
            self.update_rotating_state()
        elif self.state == "aligning":
            self.update_aligning_state()
        elif self.state == "approaching":
            self.update_approaching_state()
        elif self.state == "returning":
            self.update_returning_state()
        elif self.state == "done":
            self.cmd_vel_pub.publish(Twist())

    def update_rotating_state(self):
        if self.current_image is not None:
            self.detect_markers_during_scan()
        
        twist = Twist()
        twist.angular.z = self.angular_speed
        self.cmd_vel_pub.publish(twist)
        
        delta_yaw = self.current_yaw - self.prev_yaw
        delta_yaw = (delta_yaw + math.pi) % (2 * math.pi) - math.pi
        self.total_rotated += abs(delta_yaw)
        self.prev_yaw = self.current_yaw

        # Stop after full rotation
        if self.total_rotated >= 2 * math.pi:
            self.stop_rotation()

    def update_aligning_state(self):
        if self.current_image is not None:
            self.align_to_marker()

    def update_approaching_state(self):
        if self.current_image is not None:
            self.drive_to_marker()

    def update_returning_state(self):
        self.return_to_origin()

    def stop_rotation(self):
        self.cmd_vel_pub.publish(Twist())
        self.target_list = sorted(list(self.detected_ids))
        
        # Save the origin position (center of the room)
        self.origin_pos = self.current_pos
        self.get_logger().info(f"Rotation done. Origin set at {self.origin_pos}")

        if self.target_list:
            self.state = "aligning"
            self.current_target = self.target_list.pop(0)
            self.get_logger().info(f"Aligning to target: {self.current_target}")
        else:
            self.get_logger().error("No markers found!")
            self.state = "done"

    def detect_markers_during_scan(self):
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        _, ids, _ = aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)
        if ids is not None:
            for m_id in ids.flatten():
                if m_id not in self.detected_ids:
                    self.detected_ids.add(m_id)
                    self.marker_angles[m_id] = self.current_yaw
                    self.get_logger().info(f"Found ID {m_id}")

    def align_to_marker(self):
        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)

        if ids is not None and self.current_target in ids.flatten():
            idx = list(ids.flatten()).index(self.current_target)
            pts = corners[idx][0]
            cx = float(pts[:, 0].mean())
            img_w = gray.shape[1]
            error_x = cx - (img_w / 2)

            if abs(error_x) < self.center_deadband:
                self.cmd_vel_pub.publish(Twist()) # Stop rotation
                self.get_logger().info("Aligned. Switching to Approaching.")
                self.state = "approaching"
            else:
                twist = Twist()
                twist.angular.z = -0.001 * error_x
                self.cmd_vel_pub.publish(twist)
        else:
            # If lost, rotate towards stored angle
            target_angle = self.marker_angles.get(self.current_target, 0)
            diff = target_angle - self.current_yaw
            diff = (diff + math.pi) % (2 * math.pi) - math.pi
            twist = Twist()
            twist.angular.z = 0.3 if diff > 0 else -0.3
            self.cmd_vel_pub.publish(twist)

    def drive_to_marker(self):
        if self.camera_matrix is None:
            self.get_logger().warn("No camera info! Cannot approach.")
            return

        gray = cv2.cvtColor(self.current_image, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = aruco.detectMarkers(gray, self.aruco_dict, parameters=self.aruco_params)

        if ids is not None and self.current_target in ids.flatten():
            idx = list(ids.flatten()).index(self.current_target)
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners[idx], self.marker_size, self.camera_matrix, self.dist_coeffs)
            
            # Z axis is distance in camera frame
            dist = tvecs[0][0][2]
            error_dist = dist - self.desired_distance

            if abs(error_dist) < self.distance_tolerance:
                self.cmd_vel_pub.publish(Twist()) # Stop
                self.get_logger().info(f"Reached distance {dist:.2f}m. Returning...")
                self.publish_annotated_image(corners[idx])
                self.state = "returning"
            else:
                twist = Twist()
                twist.linear.x = 0.5 * error_dist # P-controller for distance
                # Maintain alignment
                pts = corners[idx][0]
                cx = float(pts[:, 0].mean())
                err_x = cx - (gray.shape[1]/2)
                twist.angular.z = -0.001 * err_x 
                self.cmd_vel_pub.publish(twist)
        else:
            self.cmd_vel_pub.publish(Twist()) # Lost marker, wait

    def return_to_origin(self):
        # Calculate distance to origin
        dx = self.origin_pos[0] - self.current_pos[0]
        dy = self.origin_pos[1] - self.current_pos[1]
        dist_to_start = math.sqrt(dx*dx + dy*dy)

        if dist_to_start < self.origin_tolerance:
            self.cmd_vel_pub.publish(Twist())
            self.get_logger().info("Returned to origin.")
            
            if self.target_list:
                self.current_target = self.target_list.pop(0)
                self.state = "aligning"
                self.get_logger().info(f"Next target: {self.current_target}")
            else:
                self.state = "done"
                self.get_logger().info("All tasks complete.")
        else:
            # Simple reverse: Since we are facing the marker, origin is behind
            twist = Twist()
            twist.linear.x = -0.3
            self.cmd_vel_pub.publish(twist)

    def publish_annotated_image(self, corners):
        out = self.current_image.copy()
        aruco.drawDetectedMarkers(out, [corners], np.array([self.current_target]))
        msg = self.bridge.cv2_to_imgmsg(out, encoding="bgr8")
        self.image_pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = DetectArucoNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()