from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch.conditions import IfCondition, UnlessCondition
from launch_ros.actions import Node


def generate_launch_description():
    segmentor_arg = LaunchConfiguration('segmentor')
    visualizer_arg = LaunchConfiguration('visualizer')

    sam1_node = Node(
        package='segmentation_pkg',
        executable='sam1_segmentator',
        name='sam1_node',
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", segmentor_arg, "' == 'sam1'"])
        ),
    )
    etam_node = Node(
        package='segmentation_pkg',
        executable='etam_segmentator',
        name='etam_node',
        output='screen',
        condition=IfCondition(
            PythonExpression(["'", segmentor_arg, "' == 'etam'"])
        ),
    )

    visualizer_node = Node(
        package='segmentation_pkg',
        executable='visualizer',
        name='visualizer_node',
        condition=IfCondition(visualizer_arg)
    )
    return LaunchDescription([
        DeclareLaunchArgument(
            'segmentor',
            default_value='etam',
            choices=['sam1', 'etam'],
            description=(
                'Which segmentation node to launch: '
                "'sam1' (static), 'etam' (dynamic)."
            ),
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
