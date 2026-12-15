# Physical navigation quickstart

- [Open a saved map](#standard-startup--saved-map-navigation) to check localization and planning.
- [Map a new environment](#map-a-new-environment) to build and save a map.
- [Run a supervised walk](#run-a-supervised-walk) after checking localization on the selected map.

## Standard startup — saved-map navigation

Run **one launch on PC2 and one on the laptop**. Start PC2 first.

| Machine | Unified launch file | What it starts |
| --- | --- | --- |
| PC2 | `pc2_navigation_hardware.launch.py` | Hardware State, depth-only D435i, MID-360, and the Sport arbiter |
| Laptop development container | `physical_navigation.launch.py` | Odometry, saved-map localization, Nav2, and Patchwork++ LiDAR marking |

Both launches default to **Wi-Fi**. For **Ethernet**, append
`transport:=wired` to both launch commands below. The launches select their
own DDS profiles. Source the ROS overlays before launching. Set DDS
explicitly in separate RViz and diagnostic terminals.

For Ethernet, confirm the laptop uses `eno1` at `192.168.123.99` and PC2
uses `eth0` at `192.168.123.164`. Route the cable clear of the robot's feet
and intended corridor. PC2 publishes the LiDAR cloud directly to
`/g1/sensors/lidar/points` in wired mode. Wi-Fi mode uses the laptop relay.

Keep the G1 EDU U7 (`mode_machine` 5) stationary during startup. Stop
existing instances of the same sensor or navigation nodes before
switching modes. Physical forwarding is a separate supervised trial.

### 1. Start PC2 — sensors and Sport arbiter

On PC2, stop the interaction stack or standalone sensor processes before
starting the navigation-only launch. This launch owns Hardware State, the
depth-only D435i, MID-360, and the Sport arbiter.

#### Check for an older PC2 launch

Run this on PC2 before starting a replacement if the previous launch was
started in another terminal. Keep the robot stopped and finish any active
trial before shutting down the old launch.

**What:** List PC2 navigation launch and hardware processes with their uptime and parent PID.<br>
**Why:** Identify an older launch and its children before starting another instance.<br>
**Expected:** Before startup, no processes from the previous navigation launch remain.

```bash
ps -eo pid,ppid,etime,comm,args --sort=pid |
  awk 'NR == 1 || ($4 != "awk" && $0 ~ /[p]c2_navigation_hardware[.]launch[.]py|[l]ow_state|[p]hysical_robot_state|[l]ivox_ros_driver2|[g]1_physical_locomotion_arbiter|[g]1_locomotion_control[.]sport_helper/)'
```

If the old launch is still running, press **Ctrl+C** in its original terminal
and wait for shutdown. Rerun the inventory before starting the replacement.
If the original terminal is unavailable, use the block below on PC2. It
finds the packaged launch automatically and uses SIGINT, the same signal as
Ctrl+C, so ROS launch can shut down its children.

**What:** Verify the old launch PID and send it SIGINT.<br>
**Why:** Shut down the old PC2 launch cleanly when its terminal is gone.<br>
**Expected:** The launch command is displayed, then the launch and its hardware children disappear from the inventory.

```bash
(
  mapfile -t launches < <(
    ps -eo pid=,args= | awk '
      function is_launch(i) {
        return $i ~ /(^|\/)ros2$/ && $(i+1) == "launch" &&
          $(i+2) == "g1_bringup" &&
          $(i+3) == "pc2_navigation_hardware.launch.py"
      }
      is_launch(2) || ($2 ~ /(^|\/)python3([.][0-9]+)?$/ && is_launch(3)) {
        print $1
      }'
  )
  if (( ${#launches[@]} != 1 )); then
    printf 'Found %s matching launches. No signal sent.\n' "${#launches[@]}"
    exit 1
  fi
  ps -p "${launches[0]}" -o pid=,args= &&
    kill -INT "${launches[0]}"
)
```

Wait for shutdown and rerun the inventory. If any children remain, verify
their parent PIDs before starting another launch.

#### Start the navigation launch

**What:** Start the unified PC2 navigation stack.<br>
**Why:** Bring up the four PC2 processes with the tested Wi-Fi configuration.<br>
**Expected:** The four processes start and the arbiter publishes idle state.

```bash
cd /home/unitree/IEA_G1 &&
source /opt/ros/foxy/setup.bash &&
source livox_ws/install/setup.bash &&
source ros2_ws/install/setup.bash &&
ros2 launch g1_bringup pc2_navigation_hardware.launch.py
```

The PC2 launch waits up to 60 seconds for clock synchronization before
starting its child processes. The launch uses the installed
`physical_pc2_deployment.yaml` by default.
Set G1_PC2_DEPLOYMENT_PROFILE to the verified local profile path on a PC2
installation that has yet to install the packaged profile.

#### Open a separate PC2 diagnostic terminal

Run this in each new PC2 terminal used to inspect or record navigation
topics. Match `transport` to the running PC2 launch. Sourcing the overlays
makes the ROS packages available. The DDS exports let a separate shell
discover the navigation nodes on domain 42.

| Transport | Set `transport` to | PC2 LiDAR topic |
| --- | --- | --- |
| Wi-Fi | `wifi` | `/g1/transport/lidar/points_wifi` |
| Ethernet | `wired` | `/g1/sensors/lidar/points` |

**What:** Source the PC2 overlays and select the matching DDS profile.<br>
**Why:** Let this terminal discover the running navigation nodes.<br>
**Expected:** The terminal uses ROS Foxy, domain 42, and the selected PC2 DDS XML.

```bash
cd /home/unitree/IEA_G1 &&
source /opt/ros/foxy/setup.bash &&
source livox_ws/install/setup.bash &&
source ros2_ws/install/setup.bash &&
transport=wifi &&  # Use wired for the Ethernet launch.
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp &&
export CYCLONEDDS_URI="file://$PWD/livox_ws/config/cyclonedds_pc2_${transport}.xml"
```

**What:** Check the LiDAR publishing rate in the configured terminal.<br>
**Why:** Confirm the terminal receives the driver's cloud stream before recording it.<br>
**Expected:** The selected topic publishes at roughly 10 Hz. The check exits after eight seconds.

```bash
case "$transport" in
  wifi) lidar_topic=/g1/transport/lidar/points_wifi ;;
  wired) lidar_topic=/g1/sensors/lidar/points ;;
  *) printf 'Use transport=wifi or transport=wired.\n' >&2; false ;;
esac &&
timeout --signal=INT --kill-after=2s 8s ros2 topic hz "$lidar_topic"
```

### 2. Launch physical navigation on the laptop

Use this launch for either an existing map or one you just saved. Stop
the previous laptop mapping or navigation launch with **Ctrl+C** first.
Keep PC2 running.

After updating the candidate worker or supervisor, refresh the installed
bringup package once before starting the laptop launch. Run this in the
development container with the laptop navigation launch stopped.

**What:** Check the pinned Patchwork++ dependency and refresh the installed navigation bringup package.<br>
**Why:** The packaged launch uses the installed overlay. An older container may still need the Patchwork++ wheel.<br>
**Expected:** Python imports Patchwork++ 1.4.1 and `g1_navigation_bringup` builds successfully.

```bash
cd /workspace/IEA_G1/ros2_ws &&
source /opt/ros/humble/setup.bash &&
(
  python3 -c 'from importlib.metadata import version; import pypatchworkpp; assert version("pypatchworkpp") == "1.4.1"' ||
    python3 -m pip install --user --only-binary=:all: --no-deps pypatchworkpp==1.4.1
) &&
colcon build --symlink-install --packages-select g1_navigation_bringup
```

| Setting | What to choose |
| --- | --- |
| `map_yaml` | Full path to the saved **YAML**. The example uses `IEA.yaml`. Keep its referenced map image beside it. |
| `transport` | `wifi` or `wired`, matching PC2 and RViz. |
| `motion` | `normal` enables map-wide MPPI walking without the short-trial goal or path distance limits. Set `false` for stationary candidate planning. |
| `global_patchwork_marking` | Keep `true` for Patchwork++ marking in both costmaps with raw `/scan` clearing. The candidate supports this in stationary and normal modes. Walking with global marking enabled still needs live validation. |
| `obstacle_wait_seconds` | The normal walking example enables bounded recovery with a provisional 5 s stopped wait and one moving retry. Set it empty to disable obstacle recovery. Standby omits this option. |
| `goal_supervisor` | Keep `true` for RViz goals. Physical motion requires it, including in normal mode. |
| `gantry_start` | Keep `false` for a new map and seed the actual pose in RViz. The saved gantry seed is for the verified map and gantry pose. |

**What:** Load the selected map and start physical navigation in the laptop development container.<br>
**Why:** Use the same startup for checking a route in RViz and for a walking demo.<br>
**Expected:** The navigation servers activate and RViz shows the selected map. With normal mode, the stack waits for an RViz goal before walking.

```bash
cd /workspace/IEA_G1/ros2_ws &&
source /opt/ros/humble/setup.bash &&
source install/setup.bash && (
  map_yaml=/workspace/IEA_G1/ros2_ws/src/navigation/g1_navigation_localization/maps/physical/IEA.yaml
  transport=wifi
  motion=normal
  global_patchwork_marking=true
  obstacle_wait_seconds=5
  recovery_args=()
  if [[ "$motion" == normal && -n "$obstacle_wait_seconds" ]]; then
    recovery_args+=("obstacle_wait_seconds:=$obstacle_wait_seconds")
  fi
  if [[ ! -r "$map_yaml" ]]; then
    printf 'Map YAML not found: %s\n' "$map_yaml" >&2
    exit 1
  fi
  ros2 launch g1_navigation_bringup physical_navigation.launch.py \
    "map:=$map_yaml" "transport:=$transport" controller:=mppi \
    goal_supervisor:=true "physical_motion:=$motion" obstacle_source:=lidar \
    "global_patchwork_marking:=$global_patchwork_marking" \
    gantry_start:=false reverse_reposition:=false "${recovery_args[@]}"
)
```

### 3. Open RViz and check localization

Use a separate laptop-container terminal for RViz. Set `transport` to
match both launches. Use this same setup in every separate diagnostic or
recording terminal.

**What:** Source the laptop workspace and select the matching DDS profile.<br>
**Why:** Let RViz and diagnostic commands discover the running ROS graph.<br>
**Expected:** The terminal uses application domain 42 and the selected laptop DDS XML.

```bash
cd /workspace/IEA_G1/ros2_ws &&
source /opt/ros/humble/setup.bash &&
source install/setup.bash &&
transport=wifi &&
export ROS_DOMAIN_ID=42 ROS_LOCALHOST_ONLY=0 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp &&
export CYCLONEDDS_URI="file://$PWD/src/navigation/g1_navigation_bringup/config/physical/cyclonedds_laptop_${transport}.xml"
```

For Ethernet, replace `transport=wifi` with `transport=wired` in that block.

**What:** Open RViz with the checked-in physical navigation profile.<br>
**Why:** Load the map, scan, robot model, local costmap, and path displays for this session.<br>
**Expected:** RViz opens with `map` as the fixed frame. The frame becomes available after AMCL initializes.

```bash
rviz2 -d /workspace/IEA_G1/ros2_ws/src/navigation/g1_navigation_bringup/config/physical/physical_navigation.rviz
```

The profile provides these views:

| Display | Topic and settings | What to check |
| --- | --- | --- |
| **Map** | `/map`, Reliable, Transient Local | The intended saved map is loaded. |
| **LaserScan** | `/scan`, Best Effort | Live returns align with fixed mapped walls and corners. |
| **RobotModel** | Description Source **Topic**, `/robot_description` | The model appears at the robot's estimated location. |
| **Map**, named **Navigation local costmap** | `/local_costmap/costmap` | Inspect nearby collision costs if the controller rejects a path. |
| **Path**, optional | `/plan` | Review the route after a plan has been requested. |

Switch **Views → Type** to **TopDownOrtho** to judge alignment. With the
robot stationary, use **2D Pose Estimate** to seed its actual map position
and heading. When the robot is at the saved gantry position and heading,
you can instead append `gantry_start:=true` to the laptop launch command
and check the resulting alignment without clicking a pose.

For stationary depth troubleshooting, add **PointCloud2** on
`/g1/diagnostics/depth/obstacles` with **Best Effort** reliability.
Use `/g1/diagnostics/depth/points` to compare the raw cloud. Disable these
displays before moving. If map localization is unavailable, use the
`pelvis` fixed frame for this depth-only view and restore `map` afterward.

Use **File → Save Config As** if you want to reuse the layout.

### 4. Verify readiness before requesting a path

In another laptop-container terminal, repeat the sourcing and transport
setup from step 3. Keep the robot stationary.

**What:** Check navigation lifecycle, depth status, and the raw velocity topic.<br>
**Why:** Confirm that navigation is ready and physical forwarding is idle.<br>
**Expected:** All three nodes are active, depth reports DIAGNOSTIC_CANDIDATE, and raw velocity has zero publishers.

```bash
for node in /planner_server /controller_server /bt_navigator; do
  printf '%s ' "$node"
  timeout 8s ros2 lifecycle get "$node"
done
timeout 8s ros2 topic echo /g1/diagnostics/depth/status --once
ros2 topic info /g1/navigation/cmd_vel_raw
```

The operating limits are **0.25 m/s forward** and **0.35 rad/s absolute
yaw**. Physical forwarding is a separate supervised trial. This startup
is complete once the stationary checks pass.

### 5. Shut down

With the robot stopped and any active trial finished, press **Ctrl+C** in
the laptop launch terminal, then in the PC2 navigation launch terminal.
Close RViz when you no longer need the display.

## Run a supervised walk

Use the [physical navigation launch](#2-launch-physical-navigation-on-the-laptop)
with `motion=normal`. Keep the walking lane and space beyond the goal
clear. For the first rehearsal, send one straight goal in the clear lane.
Set **2D Pose Estimate** after starting navigation, then confirm the live
scan lines up with the map. In a separate terminal, use the [RViz terminal
setup](#3-open-rviz-and-check-localization) before running these checks.

**What:** Check the live scan, local costmap, and idle locomotion state.<br>
**Why:** Verify the required streams before sending the walking goal.<br>
**Expected:** Both headers arrive, locomotion reports ready and stopped with owner 0 and emergency stop false, and raw velocity has zero publishers.

```bash
timeout 8s ros2 topic echo /scan --once --field header --qos-reliability best_effort &&
timeout 8s ros2 topic echo /local_costmap/costmap --once --field header &&
timeout 8s ros2 topic echo /g1/locomotion/state --once &&
ros2 topic info /g1/navigation/cmd_vel_raw
```

**What:** Record the supervised walk from before the goal through the final stop.<br>
**Why:** Keep evidence of the planned path, commands, and locomotion ownership.<br>
**Expected:** The recorder opens a new bag and starts subscribing.

```bash
ros2 bag record -o "log/rviz_motion/navigation-walk-$(date +%Y%m%d_%H%M%S)" \
  /scan /local_costmap/costmap /plan /tf /tf_static /rosout \
  /g1/navigation/cmd_vel_raw /g1/locomotion/state /navigate_to_pose/_action/status
```

Once recording is ready, send one goal. Keep recording until the robot
visibly stops and locomotion reports `stopped: true` and `active_owner: 0`.
Then press **Ctrl+C** in the recorder terminal.

## Map a new environment

Keep the unified PC2 navigation launch running. On the laptop, stop the
candidate navigation launch before starting mapping. SLAM Toolbox owns
`map → odom` while mapping. AMCL owns that transform during saved-map
navigation.

### 1. Start mapping

**What:** Start the Wi-Fi mapping launch in the laptop development container.<br>
**Why:** Build an occupancy map from the live LiDAR scan.<br>
**Expected:** After stationary warmup, RViz displays a growing map.

```bash
cd /workspace/IEA_G1/ros2_ws &&
source /opt/ros/humble/setup.bash &&
source install/setup.bash &&
ros2 launch g1_navigation_bringup physical_wifi_mapping.launch.py
```

For **wired mapping**, start PC2 with `transport:=wired` first. In the
laptop terminal, run the terminal setup in the RViz step from standard
startup with `transport=wired`, then use the wired mapping launch:

**What:** Start the wired laptop mapping launch.<br>
**Why:** Build the map from the direct LiDAR topic published by PC2.<br>
**Expected:** RViz shows the map as SLAM Toolbox receives scans.

```bash
ros2 launch g1_navigation_bringup physical_mapping.launch.py
```

Open RViz in a separate laptop terminal using the [RViz terminal and
display setup](#3-open-rviz-and-check-localization). If RViz is already
open with the correct transport, reuse it. Set **Fixed Frame** to `map`. Use **Map** on
`/map` and **LaserScan** on `/scan`, with **Best Effort** reliability for
the scan. Keep PointCloud2 displays disabled while moving. Once the map
and scan appear, use your normal supervised manual procedure to map the
area. Stop the robot before saving.

### 2. Save the map for navigation

Leave SLAM Toolbox running and keep the robot stationary. The mapping
profile sets `use_map_saver: false`, so RViz's **Save Map** button cannot
call the SLAM Toolbox save service. Use [Save a map from the
terminal](#save-a-map-from-the-terminal) while `/map` is available. The
command writes `IEA.yaml` and `IEA.pgm`. Keep the pair together.

### 3. Switch to navigation with the new map

Stop the laptop mapping launch with **Ctrl+C** and leave PC2 running.
Use the [physical navigation launch](#2-launch-physical-navigation-on-the-laptop),
with `map_yaml` set to the absolute path of the YAML you saved. Reuse the
same transport in RViz. Use **2D Pose Estimate** at the actual position
and heading, then check scan alignment against fixed walls. For a walking
demo, follow [Run a supervised walk](#run-a-supervised-walk).

### Optional: Save or reopen an editable SLAM session

| RViz option | What it does | When to use it |
| --- | --- | --- |
| **Save Map** | Exports the occupancy image and YAML for Map Server and AMCL. | Navigate in the finished map. |
| **Serialize Map** | Saves the SLAM pose graph and associated scan data. | Preserve the session so you can extend or refine the map later. |
| **Deserialize Map** | Loads a previously serialized pose graph into SLAM Toolbox. | Resume a mapping session you saved earlier. |

To continue mapping another day, use **Serialize Map** before stopping
SLAM Toolbox. Give the session its own absolute path and keep the generated
pose-graph and data files together. Later, start the mapping launch, stay
stationary, and use **Deserialize Map** with the saved session basename.
If the panel offers a starting pose or matching mode, choose one that
corresponds to where the robot actually is. Check that the loaded map and
live scan align before moving or adding more scans.

For later editing and navigation, save **both** the serialized session and
the occupancy map. After extending a session, export the updated occupancy
map from the terminal under a new name. Pass that new YAML to AMCL.

## Save a map from the terminal

Run this while SLAM Toolbox is still running. Use the standard RViz step's terminal
setup with the transport you are running. Keep the robot stationary.

**What:** Save the current occupancy map to a unique name.<br>
**Why:** Produce a YAML and PGM pair for saved-map navigation.<br>
**Expected:** Both files are listed in the localization package's physical-map directory.

```bash
map_dir=/workspace/IEA_G1/ros2_ws/src/navigation/g1_navigation_localization/maps/physical
map_path="$map_dir/IEA"
if [[ -e "$map_path.yaml" || -e "$map_path.pgm" ]]; then
  printf 'Map files already exist. Choose a new basename.\n' >&2
else
  ros2 run nav2_map_server map_saver_cli -f "$map_path" --ros-args -p save_map_timeout:=10.0 -p free_thresh_default:=0.25 -p occupied_thresh_default:=0.65 &&
  ls -lh "$map_path.yaml" "$map_path.pgm"
fi
```

## Check LiDAR if the map or scan stays blank

Use a diagnostic terminal with the same transport setup as RViz.

**What:** Measure the canonical LiDAR stream and inspect one cloud's width.<br>
**Why:** Check that full scans are reaching the laptop.<br>
**Expected:** About 10 Hz and roughly 20,000 points per cloud.

```bash
timeout --signal=INT --kill-after=2s 8s ros2 topic hz /g1/sensors/lidar/points
timeout 8s ros2 topic echo /g1/sensors/lidar/points sensor_msgs/msg/PointCloud2 --qos-reliability best_effort --field width --once
```

Clouds of about 96 points at packet rate indicate invalid scan aggregation.
Verify PC2 clock synchronization before restarting the hardware launch.
