import argparse
from email.mime import image
import rclpy
import numpy as np
import threading
import torch as tr
import time
import cv2

from cv_bridge import CvBridge

from rclpy.node import Node
from rclpy.callback_groups import ReentrantCallbackGroup, MutuallyExclusiveCallbackGroup
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Header
from my_custom_msgs.msg import ImageList

from typing import Optional

from segmentation_pkg.segmenter import SAM3Segmenter
from segmentation_pkg.utils import (
    visualize_segmented_mask,
    MaskTracker
)

INPUT_PROMPT = {
    "point_coords": np.array([
        [[282, 287]], [[378, 288]], [[470, 288]], [[561, 293]], [[650, 294]]
    ])
}
CAMERA_TOPIC = "/zed/zed_node/rgb/color/rect/image"
PUBLISH_TOPIC = '/segmentation_node/segmentation_masks'

class SegmentationNode(Node):
    def __init__(
            self,
            frequency: float = 30.0,
            cpu: bool = False,
            camera_topic: Optional[str] = None,
            verbose: bool = False
            ):
        super().__init__(f'my_segmentation_node')
    
        # Initialize the segmentation model
        device = "cpu" if cpu else "cuda"
        self.get_logger().info(f"Using device: {device}")
        self.segmentation_model = SAM3Segmenter(device=device, dtype="uint8")

        # TODO New: ----->
        max_occlusion_frames = 60
        # self.mask_tracker = MaskTracker(max_age=max_occlusion_frames)  
        self.mask_tracker = MaskTracker() 
        # TODO <------

        # Initalize CV bridge 
        self.br = CvBridge()

        if camera_topic is None:
            camera_topic = CAMERA_TOPIC
        self.camera_topic = camera_topic
        self.get_logger().info(f"Subscribing to camera topic: {self.camera_topic}")

        # Create a callback group for synchronized callbacks
        self.parallel_callback_group = ReentrantCallbackGroup()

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
        self.prompt = "cube"
        self.verbose = verbose
        self.get_logger().info("Segmentation initialization done")

    def image_callback(self, img_rgb_msg: Image) -> None:
        try:
           color_image = self.br.imgmsg_to_cv2(img_rgb_msg, desired_encoding='bgr8').copy()
        except Exception as e:
            self.get_logger().error(f"Error converting ROS Image to OpenCV format: {e}")
            return
        
        color_image = np.ascontiguousarray(cv2.cvtColor(color_image, cv2.COLOR_BGR2RGB))  # TODO: Remove if not working
        
        if self.data_lock.acquire(blocking=False):
            try:
                self.run_inference_and_publish(color_image, img_rgb_msg.header)
            finally:
                self.data_lock.release()
        
    def run_inference_and_publish(self, color_image: np.ndarray, data_header: Header) -> None:
        # Segment the image
        if self.segmentation_model.initialized == False:            
            self.prompt = "cube"

            self.segmentation_model.initialize_segmentation(
                image=color_image, 
                prompt=self.prompt,
            )
        tic = time.time()
        segmented_mask_array = self.segmentation_model.segment_objects(
            image=color_image, 
            prompt=self.prompt
        )
        toc = time.time()
        if self.verbose:
            self.get_logger().info(f"Segmentation completed for image at time {segmented_mask_array.shape} with {segmented_mask_array.dtype} dtype in {toc - tic:.3f} seconds")

        # TODO: Do a mask processing  ---->
        tic = time.time()
        masks_this_frame = [segmented_mask_array[i].astype(bool) for i in range(segmented_mask_array.shape[0])]
        ordered_masks = self.mask_tracker.update(color_image, masks_this_frame)  # List[np.ndarray]
        toc = time.time()
        n_visible = sum(1 for m in ordered_masks if m.any())
        segmented_mask_array = np.array(ordered_masks, dtype=np.uint8)  # Update the segmented_mask_array with ordered masks
        if self.verbose:
            self.get_logger().info(f"{n_visible}/{len(ordered_masks)} object(s) visible in {toc - tic:.3f} seconds")
        # TODO <----


        # Convert OpenCV image back to ROS message and publish
        tic = time.time()
        segmented_mask_list_msg = self.array_to_image_list_msg(
            data_header,
            segmented_mask_array
        )
        self.seg_mask_publisher.publish(segmented_mask_list_msg)
        toc = time.time()
        self.get_logger().info(f"Published mask in {toc - tic:.3f} seconds")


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
    
    def close(self):
        self.get_logger().info("Shutting down segmentation node...")
        self.segmentation_model.close()


def main(args=None):
    rclpy.init()
    
    parser = argparse.ArgumentParser(description='Segmentation Node')
    parser.add_argument('--frequency', type=float, default=30.0, help='Frequency of segmentation updates in Hz')
    parser.add_argument('--cpu', action='store_true', help='Force the use of CPU instead of GPU')
    parser.add_argument('--camera_topic', type=str, default=None, help='ROS topic for camera images')
    parser.add_argument('--verbose', action='store_true', help='Enable verbose logging')
    args, _ = parser.parse_known_args()

    segmentator = SegmentationNode(
        frequency=args.frequency,
        cpu=args.cpu,
        camera_topic=args.camera_topic,
        verbose=args.verbose
    )

    # Create the MultiThreadedExecutor
    executor = rclpy.executors.MultiThreadedExecutor()
    executor.add_node(segmentator)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        segmentator.close()

    segmentator.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
