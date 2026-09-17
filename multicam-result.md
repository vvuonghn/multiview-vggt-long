# Multi-camera trajectory results

Các giá trị dưới đây là trung bình cộng theo từng camera trên toàn bộ 7 sample
của mỗi dataset. Ví dụ, cột `FRONT` của Waymo được tính bằng trung bình kết quả
`FRONT` của cả 7 sequence; các camera khác được tính tương tự.

- Nguồn: trường `trajectory_by_camera` trong các file
  `tools/campose/Pose/<dataset>/<sample>/<method>/eval.json`.
- Waymo sử dụng các kết quả backbone VGGT.
- NuScenes sử dụng các kết quả backbone VGGT-Omega, là bộ baseline multi-camera
  đầy đủ hiện có trong `tools/campose/Pose`.
- Method mapping: `sl4` = VGGT-SLAM, `sim3` = VGGT-Long, `tps` = TALO và
  `Ours-*` = Ours.
- Tất cả metric đều là error: thấp hơn tốt hơn. Giá trị tốt nhất trong mỗi cột
  được **in đậm**.

## Waymo

Samples: `16345319168590318167`, `183829460855609442`,
`3156155872654629090`, `3461811179177118163`, `4058410353286511411`,
`5200186706748209867`, `6104545334635651714`.

### ATE_RMSE

| Method | FRONT | FRONT_LEFT | FRONT_RIGHT | SIDE_LEFT | SIDE_RIGHT |
|---|---:|---:|---:|---:|---:|
| VGGT-SLAM | 22.03849 | 22.01026 | 22.02217 | 21.91156 | 21.93101 |
| VGGT-Long | 1.41557 | 1.42462 | 1.41254 | 1.40239 | 1.32694 |
| TALO | 1.09023 | 1.09593 | 1.08766 | 1.01187 | 1.13877 |
| Ours | **0.56965** | **0.58236** | **0.56445** | **0.56629** | **0.57178** |

### RTE_RMSE

| Method | FRONT | FRONT_LEFT | FRONT_RIGHT | SIDE_LEFT | SIDE_RIGHT |
|---|---:|---:|---:|---:|---:|
| VGGT-SLAM | 4.29518 | 4.05942 | 4.31209 | 4.56404 | 4.97787 |
| VGGT-Long | 0.32379 | 0.43692 | 0.47104 | 0.46318 | 0.38516 |
| TALO | 0.28124 | 0.40256 | 0.41358 | 0.41589 | 0.34205 |
| Ours | **0.25649** | **0.33624** | **0.34868** | **0.38100** | **0.28968** |

### RRE_RMSE

| Method | FRONT | FRONT_LEFT | FRONT_RIGHT | SIDE_LEFT | SIDE_RIGHT |
|---|---:|---:|---:|---:|---:|
| VGGT-SLAM | 14.03983 | 13.80258 | 13.44508 | 14.49397 | 14.56365 |
| VGGT-Long | 0.71481 | 0.71643 | 0.71546 | 0.76495 | 0.75211 |
| TALO | 0.13709 | 0.14069 | 0.13733 | 0.25717 | 0.24024 |
| Ours | **0.08549** | **0.09271** | **0.08830** | **0.18838** | **0.18297** |

## NuScenes

Samples: `scene-0003`, `scene-0012`, `scene-0013`, `scene-0036`, `scene-0039`,
`scene-0092`, `scene-0094`.

### ATE_RMSE

| Method | CAM_FRONT | CAM_FRONT_LEFT | CAM_BACK_LEFT | CAM_BACK | CAM_BACK_RIGHT | CAM_FRONT_RIGHT |
|---|---:|---:|---:|---:|---:|---:|
| VGGT-SLAM | 18.31814 | 18.28065 | 18.28994 | 18.29398 | 18.31796 | 18.34040 |
| VGGT-Long | 1.05164 | 1.05026 | 1.06266 | 1.06488 | 1.05705 | 1.05509 |
| TALO | **0.65186** | **0.65049** | **0.65871** | **0.65209** | **0.65175** | **0.65416** |
| Ours | 1.02664 | 1.02287 | 1.04695 | 1.03689 | 1.03281 | 1.03122 |

### RTE_RMSE

| Method | CAM_FRONT | CAM_FRONT_LEFT | CAM_BACK_LEFT | CAM_BACK | CAM_BACK_RIGHT | CAM_FRONT_RIGHT |
|---|---:|---:|---:|---:|---:|---:|
| VGGT-SLAM | 3.81654 | 3.54802 | 2.98148 | 3.84990 | 3.53334 | 3.23622 |
| VGGT-Long | 0.23721 | 0.23594 | 0.23197 | 0.29116 | 0.23266 | 0.21839 |
| TALO | **0.21953** | **0.22010** | **0.21642** | **0.28465** | **0.21080** | **0.19854** |
| Ours | 0.24243 | 0.24975 | 0.24590 | 0.29942 | 0.23596 | 0.22433 |

### RRE_RMSE

| Method | CAM_FRONT | CAM_FRONT_LEFT | CAM_BACK_LEFT | CAM_BACK | CAM_BACK_RIGHT | CAM_FRONT_RIGHT |
|---|---:|---:|---:|---:|---:|---:|
| VGGT-SLAM | 9.25976 | 9.70268 | 8.43032 | 9.14907 | 9.73060 | 8.65990 |
| VGGT-Long | 0.52188 | 0.52376 | 0.52375 | 0.52302 | 0.52133 | 0.52121 |
| TALO | 0.20119 | 0.20625 | 0.20829 | 0.20575 | 0.19964 | 0.19907 |
| Ours | **0.14576** | **0.15419** | **0.14291** | **0.13896** | **0.13808** | **0.14028** |
