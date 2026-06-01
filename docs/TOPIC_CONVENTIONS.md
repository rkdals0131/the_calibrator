# Topic Conventions

`the_calibrator` defaults to the current test rig topics:

```text
/perception/camera/left/source/image_raw
/perception/camera/right/source/image_raw
/ouster/points
```

Long-term camera topics should group each camera's image transports and
`camera_info` under the same namespace:

```text
/perception/camera/left/source/image_raw
/perception/camera/left/source/image_raw/compressed
/perception/camera/left/source/camera_info
/perception/camera/right/source/image_raw
/perception/camera/right/source/image_raw/compressed
/perception/camera/right/source/camera_info
```

The LiDAR cloud frame is taken from `PointCloud2.header.frame_id`. Current
Ouster samples are expected to use `os_lidar`.
