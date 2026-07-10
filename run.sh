#!/bin/bash

# 1. Setup Variables
BUILD_MODE="FALSE"
VISUALIZER="FALSE"
METHODS=("sam1" "etam" "sam3")
SELECTED_METHOD="sam3"

SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &> /dev/null && pwd)
WORKING_DIR="$SCRIPT_DIR"

# CONDA_ROBROS_ENV="segment_ros2_env"
CONDA_ROBROS_ENV="sam3_ros2_env"
CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/anaconda3")
CONDA_INIT_PATH="$CONDA_BASE/etc/profile.d/conda.sh"

export ROS_DOMAIN_ID=94

# 2. Parse command-line arguments
while [[ $# -gt 0 ]]; do
  case $1 in
    -b|--build)
      BUILD_MODE="true"
      shift 
      ;;
    -v|--visualize)
      VISUALIZER="TRUE"
      shift
      ;;
    -m|--method)
      SELECTED_METHOD="$2"      # Capture the value following the flag
      shift # Remove --method
      shift # Remove the value (e.g., sam)
      ;;
    *)
      echo "Unknown option: $1"
      exit 1
      ;;
  esac
done

# 3. Validate the selection
VALID=false
for m in "${METHODS[@]}"; do
    if [[ "$m" == "$SELECTED_METHOD" ]]; then
        VALID=true
        break
    fi
done
if [ "$VALID" = false ]; then
    echo "Invalid method: $SELECTED_METHOD. Valid options are: ${METHODS[*]}"
    exit 1
fi

# 4. Initialize Conda for this script and activate environment
if [ -f "$CONDA_INIT_PATH" ]; then
    source "$CONDA_INIT_PATH"
    if conda info --envs | grep -q "$CONDA_ROBROS_ENV"; then
        conda activate "$CONDA_ROBROS_ENV"
    else
        echo "Error: $CONDA_ROBROS_ENV not found."
        conda env list
        exit 1
    fi
else
    echo "Error: Could not find conda.sh at $CONDA_INIT_PATH"
    exit 1
fi

# 5. Move to the workspace directory
if [ -d "$WORKING_DIR" ]; then
    cd "$WORKING_DIR"
else
    echo "Directory $WORKING_DIR does not exist."
    exit 1
fi

# 6. Build and Source the ROS 2 setup script
if [ "$BUILD_MODE" = "true" ]; then
    echo "Building the workspace..."
    rm -rf build/ install/ log/ debug/
    colcon build --cmake-args -DPython3_EXECUTABLE=$(which python)
    source install/setup.bash
elif [ -f "install/setup.bash" ]; then
    echo "Sourcing the workspace..."
    source install/setup.bash
else
    echo "Workspace not built. Run with: ./run_sh --build"
    exit 1
fi

# 7. Run Launch files
echo "Launching Segmentation ROS 2 node with method: $SELECTED_METHOD ..."
if [ "$SELECTED_METHOD" = "sam1" ]; then
    ros2 launch segmentation_pkg launch.py segmentor:=sam1 visualizer:=$VISUALIZER
elif [ "$SELECTED_METHOD" = "etam" ]; then
    ros2 launch segmentation_pkg launch.py segmentor:=etam visualizer:=$VISUALIZER
elif [ "$SELECTED_METHOD" = "sam3" ]; then
    ros2 launch segmentation_pkg launch.py segmentor:=sam3 visualizer:=$VISUALIZER
fi



