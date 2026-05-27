# Formulas

## Field Of View

```text
HFOV = 2 * atan(image_width  / (2 * fx))
VFOV = 2 * atan(image_height / (2 * fy))
DFOV = 2 * atan(diagonal_px / (2 * f_avg))
```

## Projection

```text
p_cam = R * p_lidar + t
u = fx * x / z + cx
v = fy * y / z + cy
```

Only points with `z > min_depth_m` and image coordinates inside the target
image are drawn on projection overlays.

## Traffic Light Pixel Estimate

```text
fx = image_width / (2 * tan(HFOV / 2))
object_size_px ~= fx * object_size_m / distance_m
```
