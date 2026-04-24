import argparse
import rclpy
import numpy as np
import threading

from cv_bridge import CvBridge

from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from my_custom_msgs.msg import ImageList

from typing import Optional

from segmentation_pkg.segmenter import ETAMSegmenter
from segmentation_pkg.utils import (
    bounding_box_selection, 
    visualize_bounding_boxes,
    visualize_segmented_mask
)

INPUT_PROMPT = {
    "point_coords": np.array([
        [[282, 287]], [[378, 288]], [[470, 288]], [[561, 293]], [[650, 294]]
    ])
}
PUBLISH_TOPIC = '/segmentation_node/segmentation_masks'
CAMERA_TOPIC = "/zed/zed_node/rgb/color/rect/image"

class SegmentationNode(Node):
    def __init__(
            self,
            frequency: float = 30.0,
            cpu: bool = False,
            camera_topic: Optional[str] = None,
            static_prompt: bool = False,
            verbose: bool = False
            ):
        super().__init__(f'my_segmentation_node')
    
        # Initialize the segmentation model
        device = "cpu" if cpu else "cuda"
        self.get_logger().info(f"Using device: {device}")
        self.segmentation_model = ETAMSegmenter(device=device, dtype="uint8")

        # Initalize CV bridge 
        self.br = CvBridge()

        # Check if static prompt is provided, if not use interactive bounding box selection
        self.initial_prompt = None
        if static_prompt:
            self.initial_prompt = INPUT_PROMPT["point_coords"]

        if camera_topic is None:
            camera_topic = CAMERA_TOPIC
        self.camera_topic = camera_topic
        self.get_logger().info(f"Subscribing to camera topic: {self.camera_topic}")

        # Create a callback group for synchronized callbacks
        self.parallel_callback_group = ReentrantCallbackGroup()
        self.exclusive_callback_group = MutuallyExclusiveCallbackGroup()

        # Initialize timer for periodic updates
        self.frequency = frequency
        self.delta_t = 1 / frequency
        self.timer = self.create_timer(
            self.delta_t, 
            self.segmentation_callback,
            callback_group=self.exclusive_callback_group
        )

        # Publisher & Subscriber
        input_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.seg_mask_publisher = self.create_publisher(
            ImageList, 
            PUBLISH_TOPIC, 
            qos_profile=input_qos
            )
        
        input_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )
        self.image_sub = self.create_subscription(
            Image, 
            self.camera_topic, 
            self.image_callback, 
            qos_profile=input_qos,
            callback_group=self.parallel_callback_group
        )
        
        self.data_lock = threading.Lock()
        self.data_header = None
        self.color_image = None
        self.prompt = None
        self.verbose = verbose
        self.get_logger().info("Segmentation initialization done")


    def image_callback(self, img_rgb_msg: Image) -> None:
        try:
           color_image = self.br.imgmsg_to_cv2(img_rgb_msg, desired_encoding='bgr8').copy()
        except Exception as e:
            self.get_logger().error(f"Error converting ROS Image to OpenCV format: {e}")
            return
        
        with self.data_lock:
            self.color_image = color_image
            self.data_header = img_rgb_msg.header
        
    def segmentation_callback(self) -> None:
        with self.data_lock:
            data_header = self.data_header
            if self.data_header is None:
                self.get_logger().warn("No rgb data received yet for inference")
                return None
            color_image = self.color_image.copy()

        # Segment the image
        if self.segmentation_model.initialized == False:
            bounding_boxes = bounding_box_selection(color_image)
            visualize_bounding_boxes(color_image, bounding_boxes)
            self.get_logger().info(f"User selected {len(bounding_boxes)} objects for segmentation")
            
            self.prompt = {"bounding_boxes": bounding_boxes}

            self.segmentation_model.initialize_segmentation(
                image=color_image, 
                prompt=self.prompt,
            )
        segmented_mask_array = self.segmentation_model.segment_objects(
            image=color_image, 
            prompt=self.prompt
        )
        self.get_logger().info(f"Segmentation completed for image at time {segmented_mask_array.shape} with {segmented_mask_array.dtype} dtype")

        # Convert OpenCV image back to ROS message and publish
        segmented_mask_list_msg = self.array_to_image_list_msg(
            data_header,
            segmented_mask_array
        )
        self.seg_mask_publisher.publish(segmented_mask_list_msg)

        if self.verbose:
            visualize_segmented_mask(color_image, segmented_mask_array.astype(bool))

        self.get_logger().info(f"Published mask list of size {len(segmented_mask_list_msg.images)} for image at time {data_header.stamp.sec}")

    def array_to_image_list_msg(self, image_header: Header, image_array: np.ndarray) -> ImageList:
        image_list_msg = ImageList()
        for array in image_array:
            img_msg = self.br.cv2_to_imgmsg(array, encoding='mono8')
            img_msg.header = image_header # Keep the original timestamp
            image_list_msg.images.append(img_msg)
        
        image_list_msg.header = image_header # Keep the original timestamp
        return image_list_msg


def main(args=None):
    rclpy.init()
    
    parser = argparse.ArgumentParser(description='Segmentation Node')
    parser.add_argument('--frequency', type=float, default=30.0, help='Frequency of segmentation updates in Hz')
    parser.add_argument('--cpu', action='store_true', help='Force the use of CPU instead of GPU')
    parser.add_argument('--camera_topic', type=str, default=None, help='ROS topic for camera images')
    parser.add_argument('--static_prompt', action='store_true', help='Use static prompt for segmentation instead of interactive bounding box selection')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    args, _ = parser.parse_known_args()

    segmentator = SegmentationNode(
        frequency=args.frequency,
        cpu=args.cpu,
        camera_topic=args.camera_topic,
        static_prompt=args.static_prompt,
        verbose=args.verbose
    )

    # Create the MultiThreadedExecutor
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(segmentator)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass

    segmentator.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
