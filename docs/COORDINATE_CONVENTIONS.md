# Coordinate Conventions

The primary extrinsic output is:

```text
T_camera_optical_from_lidar
```

It maps points from the cloud frame into the selected camera optical frame:

```text
p_cam = R * p_lidar + t
```

Projection uses the OpenCV camera optical convention where `x` points right in
the image, `y` points down in the image, and `z` points forward from the camera.

The tool does not invent `os_sensor` transforms. If a final pipeline needs
`os_sensor` instead of the cloud's actual `header.frame_id`, the transform must
come from TF or an explicit config entry before composition.
