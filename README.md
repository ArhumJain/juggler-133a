# Juggler 133a

## Repo layout
```
src/
  robots/           # viewurdf.launch.py + RViz config
  g1_description/   # Unitree G1 URDFs + meshes (from the course robots.zip)
env/                # macOS conda fixes (see step 3)
```

## Setup (macOS, Apple Silicon)

Requires [Miniconda](https://docs.anaconda.com/miniconda/). ROS 2 Jazzy comes
from [RoboStack](https://robostack.github.io/).

### 1. Create the environment

```zsh
conda create -n ros2 -c robostack-jazzy -c conda-forge --override-channels \
  python=3.11 ros-jazzy-desktop ros-dev-tools compilers cmake pkg-config make ninja

conda install -n ros2 -c robostack-jazzy -c conda-forge --override-channels \
  ros-jazzy-xacro ros-jazzy-joint-state-publisher-gui
```

### 2. Use CycloneDDS

The default middleware (FastDDS) deadlocks RViz on startup. This is usually not a problem on Ubuntu.

```zsh
conda env config vars set -n ros2 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

### 3. Fix conda breaking after `conda deactivate`

Symptom: `Error while loading conda entry point ... Symbol not found`.
RoboStack exports `PYTHONPATH` and `DYLD_LIBRARY_PATH` into the ros2 env and
never unsets them, so conda (which runs on base's Python) loads ros2's
libraries.

```zsh
# Append the conda wrapper to ~/.zshrc (alternatively copy it to after conda-init block)
cat env/zshrc-conda-fix.zsh >> ~/.zshrc

# and the deactivate cleanup script
conda activate ros2
cp env/zz-ros-env-leak-cleanup.sh $CONDA_PREFIX/etc/conda/deactivate.d/
```

Open a new terminal afterwards.

## Build

```zsh
conda activate ros2
cd juggler-133a
colcon build --symlink-install
source install/setup.zsh
```

## Run

View the robot in RViz and move its joints with the slider GUI:

```zsh
ros2 launch robots viewurdf.launch.py urdf:=src/g1_description/urdf/g1_29dof.urdf
```

## Run for Ubuntu
```bash
cd ~/juggler-133a/
source install/setup.bash
colcon build --symlink-install
```
```bash
cd ~/juggler-133a/
source install/setup.bash
ros2 run robot_state_publisher robot_state_publisher src/g1_description/urdf/g1_29dof.urdf
```
```bash
cd ~/juggler-133a/
source install/setup.bash
rviz2 -d src/robots/rviz/viewurdf.rviz
```
```bash
cd ~/juggler-133a/
source ~/juggler-133a/install/setup.bash
ros2 run robots main
```
## Robot choice

Unitree G1 29-DOF

