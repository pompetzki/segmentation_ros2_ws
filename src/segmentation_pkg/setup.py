import os 
from glob import glob
from setuptools import find_packages, setup

package_name = 'segmentation_pkg'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
                (os.path.join('share', package_name, 'launch'), glob(os.path.join('launch', '*launch.[pxy][yma]*')))
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='kay',
    maintainer_email='maiL@kay-pompetzki.net',
    description='Segmentation package for ROS 2',
    license='MIT',
    entry_points={
            'console_scripts': [
                    'sam1_segmentator = segmentation_pkg.segmentation_sam1:main',
                    'etam_segmentator = segmentation_pkg.segmentation_etam:main',
                    'sam3_segmentator = segmentation_pkg.segmentation_sam3:main',
                    'visualizer = segmentation_pkg.visualizer:main',
            ],
    },
)
