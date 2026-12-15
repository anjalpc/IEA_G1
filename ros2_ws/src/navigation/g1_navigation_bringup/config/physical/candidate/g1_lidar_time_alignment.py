"""Publish a scan-projection cloud using GLIM's MID-360 measurement time."""

import math

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2


RAW_CLOUD = "/g1/sensors/lidar/points"
ALIGNED_CLOUD = "/g1/navigation/lidar/points_aligned"


def main():
    rclpy.init()
    node = rclpy.create_node("g1_shared_lidar_stamp")
    publisher = node.create_publisher(PointCloud2, ALIGNED_CLOUD, qos_profile_sensor_data)
    last_stamp = None

    def receive(cloud):
        nonlocal last_stamp
        if not any(field.name == "timestamp" and field.datatype == PointField.FLOAT64
                   and field.count == 1 for field in cloud.fields):
            node.get_logger().error("MID-360 cloud has no scalar FLOAT64 timestamp field")
            return

        points = point_cloud2.read_points(cloud, field_names=("timestamp",), skip_nans=False)
        timestamps = np.asarray(points["timestamp"])
        if not timestamps.size or not np.isfinite(timestamps).all():
            node.get_logger().warning("Dropped cloud with missing or nonfinite point times")
            return

        # Match GLIM's absolute nanosecond first-point timing for this profile.
        seconds = float(timestamps.min()) * 1e-9
        if not 0 < seconds < 2**31:
            node.get_logger().warning("Dropped cloud with point time outside ROS time range")
            return
        whole = math.floor(seconds)
        nanosec = int((seconds - whole) * 1e9)
        stamp = whole * 1_000_000_000 + nanosec
        if last_stamp is not None and stamp <= last_stamp:
            node.get_logger().warning("Dropped cloud with nonadvancing measurement time")
            return

        cloud.header.stamp.sec = whole
        cloud.header.stamp.nanosec = nanosec
        publisher.publish(cloud)
        last_stamp = stamp

    subscription = node.create_subscription(
        PointCloud2, RAW_CLOUD, receive, qos_profile_sensor_data
    )
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
