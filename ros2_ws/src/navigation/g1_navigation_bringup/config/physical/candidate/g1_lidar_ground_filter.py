"""Publish Patchwork++ nonground returns for LiDAR obstacle marking."""

from collections import deque
import time

import numpy as np
import pypatchworkpp
import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from tf2_ros import Buffer, TransformException, TransformListener


class PatchworkCloud(Node):
    def __init__(self):
        super().__init__('g1_patchwork_marking_cloud')
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        parameters = pypatchworkpp.Parameters()
        parameters.enable_RNR = False
        parameters.th_dist = .04
        parameters.sensor_height = 1.208
        parameters.min_range = .25
        parameters.max_range = 40.
        self.segmenter = pypatchworkpp.patchworkpp(parameters)
        self.publisher = self.create_publisher(
            PointCloud2, '/g1/diagnostics/navigation/patchwork_nonground',
            qos_profile_sensor_data)
        self.subscription = self.create_subscription(
            PointCloud2, '/g1/sensors/lidar/points', self.receive,
            qos_profile_sensor_data)
        self.timer = self.create_timer(.02, self.process)
        self.pending = deque()
        self.queue_limit = 4
        self.max_cloud_age = Duration(seconds=0.35)
        self.last_input_stamp = None
        self.last_warning = 0.
        self.processed = 0
        self.total_processing_time = 0.

    def warn_drop(self, reason):
        now = time.monotonic()
        if now - self.last_warning > 2.0:
            self.last_warning = now
            self.get_logger().warning(reason)

    def receive(self, message):
        stamp = Time.from_msg(message.header.stamp)
        if self.last_input_stamp is not None and stamp <= self.last_input_stamp:
            self.warn_drop('Dropped duplicate or out-of-order LiDAR cloud.')
            return
        self.last_input_stamp = stamp
        if len(self.pending) >= self.queue_limit:
            self.pending.popleft()
            self.warn_drop('Patchwork++ queue full; dropped oldest LiDAR cloud.')
        self.pending.append((message, stamp))

    def process(self):
        while self.pending:
            message, stamp = self.pending[0]
            if self.get_clock().now() - stamp <= self.max_cloud_age:
                break
            self.pending.popleft()
            self.warn_drop('Dropped LiDAR cloud that expired waiting for processing or TF.')
        else:
            return

        try:
            transform = self.buffer.lookup_transform(
                'base_footprint', message.header.frame_id, stamp, timeout=Duration())
        except TransformException:
            return

        self.pending.popleft()
        started = time.monotonic()
        fields = {field.name: field for field in message.fields}
        if not all(name in fields and fields[name].datatype == PointField.FLOAT32
                   for name in ('x', 'y', 'z')):
            self.get_logger().error('Expected float32 XYZ LiDAR fields.')
            return

        dtype = '>f4' if message.is_bigendian else '<f4'
        points = np.column_stack([
            np.ndarray((message.height, message.width), dtype=dtype,
                       buffer=message.data, offset=fields[name].offset,
                       strides=(message.row_step, message.point_step)).reshape(-1)
            for name in ('x', 'y', 'z')
        ])
        points = points[np.isfinite(points).all(axis=1)]
        if len(points) == 0:
            return

        q = transform.transform.rotation
        cross = np.array([[0, -q.z, q.y], [q.z, 0, -q.x], [-q.y, q.x, 0]])
        rotation = np.eye(3) + 2*q.w*cross + 2*cross@cross
        translation = transform.transform.translation
        sensor_origin = np.array([translation.x, translation.y, translation.z])
        aligned = np.ascontiguousarray(points @ rotation.T, dtype=np.float64)
        self.segmenter.estimateGround(aligned)
        indices = np.asarray(self.segmenter.getNongroundIndices()).ravel()
        output = np.asarray(aligned[indices] + sensor_origin, dtype='<f4')

        cloud = PointCloud2()
        cloud.header.stamp = message.header.stamp
        cloud.header.frame_id = 'base_footprint'
        cloud.height = 1
        cloud.width = len(output)
        cloud.fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                        for i, name in enumerate(('x', 'y', 'z'))]
        cloud.is_dense = True
        cloud.point_step = 12
        cloud.row_step = 12 * cloud.width
        cloud.data = output.tobytes()
        if self.get_clock().now() - stamp > self.max_cloud_age:
            self.warn_drop('Dropped Patchwork++ output that expired during processing.')
            return
        self.publisher.publish(cloud)
        self.processed += 1
        self.total_processing_time += time.monotonic() - started
        if self.processed % 100 == 0:
            average = 1e3 * self.total_processing_time / self.processed
            self.get_logger().info(f'Published {self.processed} clouds. Mean processing {average:.1f} ms.')


def main():
    rclpy.init()
    node = PatchworkCloud()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
