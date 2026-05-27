# Topic Conventions

`the_calibrator` defaults to the current test rig topics:

```text
/left/image_raw
/right/image_raw
/ouster/points
```

Long-term camera topics should group each camera's image transports and
`camera_info` under the same namespace:

```text
/perception/camera/left/image_raw
/perception/camera/left/image_raw/compressed
/perception/camera/left/camera_info
/perception/camera/right/image_raw
/perception/camera/right/image_raw/compressed
/perception/camera/right/camera_info
```

The LiDAR cloud frame is taken from `PointCloud2.header.frame_id`. Current
Ouster samples are expected to use `os_lidar`.
