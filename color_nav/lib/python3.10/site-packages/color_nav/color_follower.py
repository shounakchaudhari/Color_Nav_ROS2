import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist

from cv_bridge import CvBridge

import cv2
import numpy as np


class ColorFollower(Node):

    def __init__(self):

        super().__init__('color_follower')

        # Camera subscriber
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        # Velocity publisher
        self.publisher = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        self.bridge = CvBridge()

        self.get_logger().info('Color follower started')

    def image_callback(self, msg):

        # Convert ROS image to OpenCV
        frame = self.bridge.imgmsg_to_cv2(
            msg,
            desired_encoding='bgr8'
        )

        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Green range
        lower_green = np.array([40, 50, 50])
        upper_green = np.array([80, 255, 255])

        # Create mask
        mask = cv2.inRange(
            hsv,
            lower_green,
            upper_green
        )

        # Find contours
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_TREE,
            cv2.CHAIN_APPROX_SIMPLE
        )

        twist = Twist()

        if len(contours) > 0:

            # Biggest contour
            c = max(contours, key=cv2.contourArea)

            area = cv2.contourArea(c)

            # Bounding box
            x, y, w, h = cv2.boundingRect(c)

            # Object center
            cx = x + w // 2

            # Image center
            image_center = frame.shape[1] // 2

            # Error
            error = image_center - cx

            # P controller
            kp = 0.002

            twist.angular.z = kp * error

            # Move forward if centered
            if abs(error) < 30:
                twist.linear.x = 0.1

            # Stop if close
            if area > 50000:
                twist.linear.x = 0.0
                twist.angular.z = 0.0

            self.publisher.publish(twist)

            # Draw rectangle
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        else:

            # Recovery behavior
            twist.angular.z = 0.2

            self.publisher.publish(twist)

        # Show windows
        cv2.imshow('Camera View', frame)
        cv2.imshow('Mask', mask)

        cv2.waitKey(1)


def main(args=None):

    rclpy.init(args=args)

    node = ColorFollower()

    rclpy.spin(node)

    node.destroy_node()

    rclpy.shutdown()


if __name__ == '__main__':
    main()
