from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition, UnlessCondition
from launch_ros.actions import Node


def generate_launch_description():
    etam_arg = LaunchConfiguration('etam')
    visualizer_arg = LaunchConfiguration('visualizer')

    sam1_node = Node(
        package='segmentation_pkg',
        executable='sam1_segmentator',
        name='sam1_node',
        output='screen',
        condition=UnlessCondition(etam_arg),
    )

    etam_node = Node(
        package='segmentation_pkg',
        executable='etam_segmentator',
        name='etam_node',
        output='screen',
        condition=IfCondition(etam_arg),
    )
    
    visualizer_node = Node(
        package='segmentation_pkg',
        executable='visualizer',
        name='visualizer_node',
        condition=IfCondition(visualizer_arg)
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            'etam',
            default_value='True',
            description='Specify whether to use the ETAM (dynamic) segmentation node instead of the SAM1 (static) segmentation node.',
        ),
        DeclareLaunchArgument(
            'visualizer',
            default_value='False',
            description='Specify whether to use the visualizer node',
        ),
        sam1_node,
        etam_node,
        visualizer_node
    ])
