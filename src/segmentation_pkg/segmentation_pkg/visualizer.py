import argparse
import threading
import rclpy
import numpy as np
import cv2

from cv_bridge import CvBridge

import rclpy
from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
import message_filters

from typing import Optional

from my_custom_msgs.msg import ImageList

SUB_SEG_TOPIC = '/segmentation_node/segmentation_masks'
SUB_CAM_TOPIC = '/zed/zed_node/rgb/color/rect/image'

COLORTABLE = [
    (255, 0, 0),    # Red
    (0, 255, 0),    # Green
    (0, 0, 255),    # Blue
    (255, 255, 0),  # Cyan
    (255, 0, 255),  # Magenta
    (0, 255, 255),  # Yellow
    (128, 0, 0),    # Maroon
    (0, 128, 0),    # Dark Green
    (0, 0, 128),    # Navy
    (128, 128, 0)   # Olive
]

class VisualizationNode(Node):
    def __init__(
            self,
            frequency: float = 30.0,
            cam_topic: Optional[str] = None,
            segmentation_topic: Optional[str] = None,
            stream_cv: bool = True,
            stream_rviz: bool = False
        ) -> None:
        super().__init__("visualize_segmentation_node")

        if cam_topic is None:
            cam_topic = SUB_CAM_TOPIC
        if segmentation_topic is None:
            segmentation_topic = SUB_SEG_TOPIC
        self.get_logger().info(f"Subscribing to camera topic: {cam_topic}")
        self.get_logger().info(f"Subscribing to segmentation topic: {segmentation_topic}")

        self.stream_cv = stream_cv
        self.stream_rviz = stream_rviz
        self.get_logger().info(f"Stream segmentation masks using OpenCV visualization: {self.stream_cv}")
        self.get_logger().info(f"Stream segmentation masks for rviz visualization: {self.stream_rviz}")

        # Initalize CV bridge 
        self.br = CvBridge()

        # Initialize variables for visualization
        self.current_vis_frame = None
        if self.stream_cv:
            self.ui_thread = threading.Thread(target=self._run_ui, daemon=True)
            self.ui_thread.start()

        # Create a callback group for the timer
        self.exclusive_callback_group = MutuallyExclusiveCallbackGroup()
        self.frequency = frequency
        self.delta_t = 1 / frequency
        self.timer = self.create_timer(
            self.delta_t, 
            self.stream_data_callback,
            callback_group=self.exclusive_callback_group
        )

        # Create publisher for visualized segmentation masks
        self.seg_mask_publisher = self.create_publisher(
            Image, 
            '/segmentation_node/visualized_segmentation_masks', 
            qos_profile=QoSProfile(
                reliability=ReliabilityPolicy.RELIABLE,
                durability=DurabilityPolicy.VOLATILE,
                history=HistoryPolicy.KEEP_LAST,
                depth=1
            )
        )

        # Create subscription to camera and segmentation topics with time synchronization
        self.parallel_callback_group = ReentrantCallbackGroup()
        input_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5
        )
        self.im_sub = message_filters.Subscriber(
            self,
            Image,
            cam_topic,
            qos_profile=input_qos,
            # callback_group=self.parallel_callback_group
        )
        self.seg_sub = message_filters.Subscriber(
            self,
            ImageList,
            segmentation_topic,
            qos_profile=input_qos,
            # callback_group=self.parallel_callback_group
        )
        self.ts_sub = message_filters.ApproximateTimeSynchronizer(
            [self.im_sub, self.seg_sub],
            queue_size=10,
            slop=0.1
        )
        self.ts_sub.registerCallback(self.time_synchronized_callback)

        # Initialize variables
        self.data_header = None
        self.color_image = None
        self.segmented_image_array = None

    def _run_ui(self):
        cv2.namedWindow("Segmented Image", cv2.WINDOW_NORMAL)
        while rclpy.ok():
            if self.current_vis_frame is not None:
                cv2.imshow("Segmented Image", self.current_vis_frame)
            cv2.waitKey(1)

    def stream_data_callback(self):
        if self.data_header is None:
            self.get_logger().info("No data received yet. Waiting for camera and segmentation data...")
            return
        
        image_cp = self.color_image.copy()
        for i, mask in enumerate(self.segmented_image_array):
            color_mask = (mask * 255).astype('uint8')
            contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            color = COLORTABLE[i % len(COLORTABLE)]
            cv2.drawContours(image_cp, contours, -1, color, 2)

        self.current_vis_frame = image_cp

        if self.stream_rviz:
            try:
                segmented_image_msg = CvBridge().cv2_to_imgmsg(image_cp, encoding='bgr8')
                segmented_image_msg.header = self.data_header
                self.seg_mask_publisher.publish(segmented_image_msg)
            except Exception as e:
                self.get_logger().error(f"Error converting OpenCV image to ROS Image message: {e}")

    def time_synchronized_callback(self, img_rgb_msg: Image, segmented_mask_list_msg: ImageList):
        try:
            color_image = self.br.imgmsg_to_cv2(img_rgb_msg, desired_encoding='bgr8').copy()
        except Exception as e:
            self.get_logger().error(f"Error converting ROS Image to OpenCV format: {e}")
            return
        
        color_image = np.ascontiguousarray(cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB))  # TODO: Remove if not working
        self.color_image = color_image
        self.data_header = img_rgb_msg.header

        segmented_masks = []
        for mask_msg in segmented_mask_list_msg.images:
            try:
                mask = self.br.imgmsg_to_cv2(mask_msg, desired_encoding='mono8').copy()
                segmented_masks.append(mask)
            except Exception as e:
                self.get_logger().error(f"Error converting ROS Image to OpenCV format: {e}")
                continue
        self.segmented_image_array = np.asarray(segmented_masks)
        

def main(args=None):
    rclpy.init()
    
    parser = argparse.ArgumentParser(description='Segmentation Node')
    parser.add_argument('--frequency', type=float, default=30.0, help='Frequency of segmentation updates in Hz')
    parser.add_argument('--cam_topic', type=str, default=None, help='ROS topic for Camera')
    parser.add_argument('--segmentation_topic', type=str, default=None, help='ROS topic for segmentation masks')
    parser.add_argument('--cv', action='store_true', default=True, help='Stream segmented masks using OpenCV visualization')
    parser.add_argument('--rviz', action='store_true', default=True, help='Stream segmented masks as IMAGE messages for rviz visualization')
    args, _ = parser.parse_known_args()

    segmentator = VisualizationNode(
        frequency=args.frequency,
        cam_topic=args.cam_topic,
        segmentation_topic=args.segmentation_topic,
        stream_cv=args.cv,
        stream_rviz=args.rviz
    )

    try:
        rclpy.spin(segmentator)
    except KeyboardInterrupt:
        pass

    segmentator.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
