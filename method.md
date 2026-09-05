#feat: add RRE-first rig-aware trajectory optimization

# RRE-first rig-aware trajectory optimization

## 1. Mục tiêu của method

Method hiện tại tối ưu camera trajectory của một hệ thống nhiều camera gắn cứng
trên cùng một xe. Mục tiêu ưu tiên là giảm Relative Rotation Error (RRE), đồng
thời cố gắng không làm hỏng Relative Translation Error (RTE), Absolute
Trajectory Error (ATE), và chất lượng point cloud.

Đây là một bước tối ưu hình học tại test time. Method không cập nhật trọng số
của VGGT, không cần ground-truth pose trong quá trình chạy, và không truyền
nghiệm tối ưu từ scene trước sang scene sau. Mỗi scene được khởi tạo và tối ưu
độc lập.

Các biến chính được tối ưu gồm:

- Sim(3) đưa mỗi chunk về hệ tọa độ toàn cục.
- Body rotation và body center của xe tại từng timestep.
- Extrinsic rotation và translation của từng camera trong rig.
- Intrinsic của camera nếu được bật trong config.

Phiên bản RRE-first bổ sung hoặc thay đổi các thành phần sau:

- Robust multi-camera initialization cho body center.
- Tùy chọn dùng rotation của reference camera để khởi tạo body rotation.
- Confidence-weighted multi-scale SE(3) pose graph.
- Weight riêng cho pose-graph rotation và translation.
- Một rotation-only objective dùng riêng trong rotation phase.
- Tăng thời lượng rotation phase và tăng trọng số các rig rotation constraint.

## 2. Vị trí code

Các file chính:

- `vggt-long-multiview-parallel.py`: chia chunk, chạy VGGT, align chunk và gọi
  rig-aware optimizer.
- `rig_aware/data.py`: dựng observation, initialization, correspondence và
  pose-graph edge.
- `rig_aware/model.py`: khai báo biến tối ưu và toàn bộ loss.
- `rig_aware/optimizer.py`: chia phase, chạy Adam, chọn checkpoint và ghi output.
- `rig_aware/config.py`: giá trị mặc định.
- `configs/multiview-waymo.yaml`: cấu hình thực nghiệm RRE-first cho Waymo và
  cũng là base config mặc định của `run_nuscenes.sh`.
- `tests/test_rig_aware_data.py`: test initialization và pose-graph data.
- `tests/test_rig_aware_model.py`: test loss, convention SE(3) và objective.

## 3. Ký hiệu và convention

### 3.1. Camera pose

Code sử dụng camera-to-world pose. Với camera `c` tại timestep `t`:

```text
R_camera(t,c): rotation từ camera frame sang world frame
C_camera(t,c): tâm camera trong world frame
```

Một điểm trong camera frame được đưa sang world frame theo:

```text
X_world = R_camera X_camera + C_camera
```

Biến translation trong ma trận camera-to-world ở code chính là camera center
theo convention trên.

### 3.2. Body pose và rig extrinsic

Mỗi timestep có một body pose:

```text
R_body(t)
C_body(t)
```

Mỗi camera có một extrinsic cố định tương đối với body:

```text
R_ext(c)
t_ext(c)
```

Camera pose được dựng từ body pose và extrinsic:

```text
R_camera(t,c) = R_body(t) R_ext(c)

C_camera(t,c) = C_body(t) + R_body(t) t_ext(c)
```

Reference camera, mặc định là `FRONT`, định nghĩa body frame:

```text
R_ext(FRONT) = I
t_ext(FRONT) = 0
```

Việc cố định reference camera loại bỏ gauge freedom giữa body pose và camera
extrinsic. Nếu không cố định, có thể xoay body và xoay ngược extrinsic mà vẫn
tạo ra cùng camera pose.

### 3.3. Chunk Sim(3)

VGGT dự đoán mỗi chunk trong một hệ tọa độ cục bộ riêng. Chunk `k` có:

```text
s_k: scale
R_k: rotation
t_k: translation
```

Điểm hoặc camera center trong chunk được đưa về global frame bằng:

```text
X_global = s_k R_k X_chunk + t_k
```

Camera rotation được đưa về global frame bằng:

```text
R_global = R_k R_chunk
```

Chunk đầu tiên được cố định:

```text
s_0 = 1
R_0 = I
t_0 = 0
```

## 4. Pipeline tổng thể

```text
Multi-camera images
     |
     v
VGGT prediction cho từng chunk
     |
     |-- camera poses
     |-- intrinsics
     |-- depth
     |-- world point maps
     `-- point confidence
     |
     v
Sequential Sim(3) chunk alignment
     |
     v
Dựng camera observations trong global initialization
     |
     |-- estimate rig extrinsics
     |-- robust body-center initialization
     `-- reference-camera body-rotation initialization
     |
     v
Tạo multi-scale confidence-weighted SE(3) pose graph
     |
     v
Rotation-only phase
     |
     v
Translation phase
     |
     v
Joint refinement phase
     |
     v
Khôi phục best checkpoint theo total self-supervised loss
     |
     v
Materialize camera poses từ optimized body pose + rig extrinsic
```

## 5. Bước 1: chia sequence thành chunk

Waymo hiện dùng cấu hình:

```yaml
chunk_timesteps: 12
overlap_timesteps: 6
chunk_alignment_timesteps: 6
overlap_mode: continuous
chunk_batch_size: 1
```

Với 12 timestep mỗi chunk và 6 timestep overlap:

```text
chunk 0: [0, 1, ..., 11]
chunk 1: [6, 7, ..., 17]
chunk 2: [12, 13, ..., 23]
```

Tất cả camera tại một timestep được giữ thành một nhóm đồng bộ. `chunk_size`,
`overlap`, và `chunk_alignment` ở runner được quy đổi từ timestep sang số ảnh
bằng cách nhân với số camera.

Code lưu cả hai representation:

- `chunk_indices`: bounding range, chủ yếu để tương thích code cũ.
- `chunk_frame_indices`: danh sách chính xác global image index có trong chunk.

Việc dùng exact frame indices rất quan trọng khi bật non-continuous overlap.

## 6. Bước 2: VGGT prediction

Mỗi chunk được đưa qua VGGT. Prediction được lưu trong:

```text
result_unaligned_dir/chunk_<index>.npy
```

Các trường rig-aware sử dụng gồm:

- `extrinsic`: camera-to-world pose cục bộ của từng ảnh.
- `intrinsic`: camera intrinsic.
- `world_points`: point map trong hệ tọa độ chunk.
- `world_points_conf`: confidence cho point map.
- `mask`: optional confidence/sky mask.
- `depth` và `depth_conf`: dùng cho alignment constraint nếu có.

VGGT chỉ chạy forward. Optimizer phía sau không backprop vào VGGT.

## 7. Bước 3: sequential Sim(3) initialization

Các chunk liên tiếp được align từ overlap. Danh sách relative Sim(3) được tích
lũy để thu được absolute Sim(3) của từng chunk so với chunk đầu.

Với mỗi camera observation trong chunk `k`:

```text
R_obs_global_init = R_k R_obs_chunk

C_obs_global_init = s_k R_k C_obs_chunk + t_k
```

Đây mới là initialization. Các biến chunk Sim(3) vẫn có thể được optimizer sửa,
ngoại trừ scale đang bị freeze trong config Waymo hiện tại.

## 8. Bước 4: estimate rig extrinsic ban đầu

Code ghép observation của reference camera và camera `c` khi chúng thuộc:

- Cùng chunk.
- Cùng timestep.

Relative rotation candidate:

```text
R_ext_candidate(c) = R_ref_global^T R_c_global
```

Relative translation candidate:

```text
t_ext_candidate(c)
    = R_ref_global^T (C_c_global - C_ref_global)
```

Initialization cuối:

- Rotation: average ma trận rotation rồi project trở lại SO(3) bằng SVD.
- Translation: median theo từng tọa độ.
- Reference camera: identity rotation và zero translation.

Projection về SO(3):

```text
M = mean(R_1, ..., R_n)
M = U Sigma V^T
R = U V^T
```

Nếu determinant âm, code đảo dấu vector singular cuối trước khi dựng rotation.

## 9. Bước 5: tạo body-pose candidate

Từ camera observation và rig extrinsic, code suy ra body-pose candidate:

```text
R_body_candidate = R_camera_global R_ext^T

C_body_candidate
    = C_camera_global - R_body_candidate t_ext
```

Một timestep có thể có nhiều candidate vì:

- Có nhiều camera.
- Frame nằm trong overlap nên xuất hiện ở nhiều chunk.
- Prediction của mỗi chunk có context khác nhau.

Các candidate này không hoàn toàn trùng nhau do prediction noise và chunk
alignment error.

## 10. Bước 6: observation confidence

Mỗi camera observation được gán một confidence scalar từ
`world_points_conf`:

```text
confidence_observation = median(valid positive point confidences)
```

Median được dùng thay vì mean vì một vùng nhỏ có confidence cực lớn không nên
đại diện cho chất lượng toàn frame.

Nếu frame không có confidence:

```text
confidence = 1.0
```

Nếu có tensor confidence nhưng không có giá trị dương hữu hạn:

```text
confidence = 1e-3
```

Confidence này chỉ là tín hiệu chất lượng prediction, không phải xác suất camera
pose đúng. Đây là một giới hạn quan trọng của method hiện tại.

## 11. Bước 7: robust multi-camera body initialization

### 11.1. Weighted rotation average

Với rotation candidate `R_i` và base weight `w_i`:

```text
M = sum_i w_i R_i / sum_i w_i
```

Sau đó project `M` về SO(3) bằng SVD.

### 11.2. Weighted center average

```text
C = sum_i w_i C_i / sum_i w_i
```

### 11.3. IRLS robust weighting

Sau initialization, code tính angular residual:

```text
r_rotation_i = angle(R_current^T R_i)
```

Và translation residual:

```text
r_translation_i = ||C_i - C_current||_2
```

Normalized residual:

```text
q_i = (r_rotation_i / sigma_rotation)^2
    + (r_translation_i / sigma_translation)^2
```

Weight IRLS:

```text
w_i_new = w_i_base / (1 + q_i)
```

Candidate lệch xa consensus sẽ nhanh chóng nhận weight nhỏ. Sau đó rotation và
center được average lại. Mặc định lặp 5 lần.

### 11.4. Chính sách RRE-first hiện tại

Kết quả thực nghiệm cho thấy robust multi-camera rotation initialization làm
RRE xấu hơn dù ATE tốt hơn. Vì vậy config Waymo hiện đặt:

```yaml
body_rotation_initialization: reference_camera
```

Theo chính sách này:

- Body center vẫn dùng robust multi-camera IRLS.
- Body rotation dùng observation mới nhất của reference camera tại timestep đó.
- Nếu không có reference-camera observation, rotation robust multi-camera được
  dùng làm fallback.

Lý do chọn observation thuộc chunk mới nhất là để khớp với policy materialize
trajectory của baseline: frame overlap được pose từ chunk mới ghi đè.

Đây là lựa chọn dựa trên metric hiện có, không phải một giả định rằng reference
camera luôn tốt hơn tất cả camera khác.

## 12. Bước 8: tạo confidence-weighted SE(3) pose graph

### 12.1. Node

Mỗi global timestep là một node:

```text
node_t = (R_body(t), C_body(t))
```

### 12.2. Track độc lập

Observation được nhóm theo:

```text
(chunk index, camera index)
```

Mỗi nhóm là một camera track được VGGT dự đoán trong cùng một context chunk.
Không trộn camera hoặc chunk trước khi tạo relative measurement.

### 12.3. Temporal edge

Config RRE-first hiện dùng:

```yaml
pose_graph_deltas: [1, 3, 5, 10, 20]
```

Nếu cùng track có observation ở `t_a` và `t_b = t_a + delta`, code tạo một
candidate edge.

Relative rotation measurement:

```text
R_ab_measurement = R_a^T R_b
```

Relative translation được biểu diễn trong local body frame tại `a`:

```text
t_ab_measurement = R_a^T (C_b - C_a)
```

Đây là convention SE(3) đúng với cách RRE/RPE thường so sánh relative pose.

### 12.4. Edge confidence ban đầu

```text
w_ab_base = sqrt(confidence_a confidence_b)
```

### 12.5. Gom measurement trùng nhau

Cùng một cặp `(t_a, t_b)` có thể có measurement từ nhiều camera và nhiều chunk.
Code gom tất cả measurement rồi robust-average bằng IRLS.

Consensus sigma tăng theo căn bậc hai temporal distance:

```text
sigma(delta) = sigma_base sqrt(delta)
```

Điều này phản ánh uncertainty tích lũy lớn hơn ở edge dài.

### 12.6. Agreement và support

Sau IRLS:

```text
agreement = sum(robust_weights) / sum(base_weights)
```

Support tăng theo số measurement độc lập và đạt cực đại tại
`pose_graph_full_support`:

```text
support = min(1, measurement_count / full_support)
```

Raw edge weight:

```text
edge_weight = mean(base_weights) agreement support
```

Cuối cùng toàn bộ edge weight được normalize để mean bằng 1.

### 12.7. Giới hạn đã quan sát

Trong run đầu tiên, pose-graph rotation RMSE tại initialization đã khoảng
`0.00837 rad` và gần như không giảm sau optimization. Điều này cho thấy graph
được dựng từ chính VGGT pose có thể chỉ tái khẳng định initialization, chứ chưa
cung cấp rotation correction độc lập.

Vì mục tiêu hiện tại là RRE, config đã tắt graph rotation:

```yaml
lambda_pose_graph_rotation: 0.0
```

Graph translation vẫn bật nhẹ:

```yaml
lambda_pose_graph_translation: 0.10
```

Pose graph vẫn được dựng và diagnostic vẫn được ghi để phục vụ ablation.

## 13. Các biến learnable trong model

### 13.1. Chunk variables

```text
chunk_log_scale[k]
chunk_rotvec[k]
chunk_translation[k]
```

Rotation được parameterize bằng axis-angle vector và chuyển sang SO(3) qua
exponential map.

Trong Waymo config:

```yaml
optimize_chunk_scale: false
```

Scale giữ nguyên từ sequential Sim(3) initialization vì các experiment trước
cho thấy tự do scale có thể giảm consistency loss nhưng làm global ATE xấu hơn.

### 13.2. Body variables

```text
body_rotvec[t]
body_center[t]
```

Đây là trajectory latent có ý nghĩa hình học trực tiếp. Không có neural decoder
hoặc abstract scene latent.

### 13.3. Rig variables

```text
extrinsic_rotvec[c]
extrinsic_translation[c]
```

Reference camera luôn bị ép về identity/zero khi materialize rig transform.

### 13.4. Intrinsic variables

```text
log_fx[c], log_fy[c], cx[c], cy[c]
```

Waymo hiện đặt:

```yaml
optimize_intrinsic: false
```

## 14. Robust loss

Phần lớn residual hình học sử dụng Cauchy loss mặc định:

```text
rho(r^2) = log(1 + r^2 / sigma^2)
```

Nếu chọn Huber trong config:

```text
rho(q) = 0.5 q                    nếu sqrt(q) <= 1
       = sqrt(q) - 0.5            nếu sqrt(q) > 1
```

Với confidence weight:

```text
L = sum_i w_i rho(r_i^2) / sum_i w_i
```

Robust loss hạn chế một số point, camera hoặc edge xấu thống trị toàn bộ
optimization.

## 15. Rig observation loss

VGGT/chunk side dự đoán camera pose toàn cục:

```text
R_pred = R_chunk R_obs

C_pred = exp(log_scale_chunk) R_chunk C_obs + t_chunk
```

Rig/body side dựng camera pose:

```text
R_rig = R_body R_ext

C_rig = C_body + R_body t_ext
```

Position residual:

```text
r_position = C_pred - C_rig
```

Rotation residual:

```text
r_rotation = Log(R_rig^T R_pred)
```

Các loss:

```text
L_rig_position = robust(||r_position||^2)
L_rig_rotation = robust(||r_rotation||^2)
```

RRE-first config:

```yaml
lambda_rig_position: 0.5
lambda_rig_rotation: 0.75
```

## 16. Reference-camera anchor loss

Chỉ chọn observation của reference camera. Vì extrinsic của reference camera là
identity, body pose phải gần trực tiếp với global pose dự đoán từ chunk.

```text
L_front_position
L_front_rotation
```

RRE-first config tăng rotation anchor:

```yaml
lambda_front_position: 2.0
lambda_front_rotation: 3.0
```

Đây là constraint rotation mạnh nhất trong cấu hình hiện tại.

## 17. Relative rig loss

Loss này không dùng body trajectory. Nó kiểm tra trực tiếp quan hệ giữa
reference camera và camera khác trong cùng chunk/timestep.

Observed relative rotation:

```text
R_relative_observed = R_ref^T R_camera
```

Target là optimized camera extrinsic rotation:

```text
R_relative_target = R_ext(camera)
```

Rotation residual:

```text
Log(R_relative_target^T R_relative_observed)
```

RRE-first config:

```yaml
lambda_relative_position: 1.0
lambda_relative_rotation: 1.5
```

Loss này giúp camera extrinsic không hấp thụ sai rotation của body trajectory.

## 18. Point consistency loss

Các point tương ứng trong overlap chunk được transform về global frame:

```text
X_a_global = Sim3_a(X_a)
X_b_global = Sim3_b(X_b)
```

Residual:

```text
r_point = X_a_global - X_b_global
```

Weight lấy từ geometric mean confidence của hai point.

```yaml
lambda_point: 1.0
```

Quan trọng đối với RRE-first: point loss không được sử dụng trong rotation-only
phase mới. Nó vẫn tham gia translation và joint phase thông qua total loss.

## 19. Reprojection loss

Point được transform từ chunk sang global, rồi từ global về camera frame của
optimized body/rig pose. Sau đó project bằng optimized intrinsic.

Waymo hiện đặt:

```yaml
lambda_reproj: 0.0
```

Vì vậy code tồn tại nhưng loss không ảnh hưởng optimization hiện tại.

## 20. Loop loss

Nếu runner có verified loop Sim(3), code so sánh relative transform dự đoán giữa
hai chunk với loop measurement:

```text
L_loop_translation
L_loop_rotation
L_loop_scale
```

```yaml
lambda_loop: 2.0
```

Trong non-continuous HSA mode hiện tại, loop closure cũ bị tắt vì nó vẫn giả
định local data là continuous range. Do đó không nên mặc định rằng loop loss
luôn có edge.

## 21. Trajectory smoothness

### 21.1. Translation constant velocity

Velocity:

```text
v_t = C_body(t+1) - C_body(t)
```

Acceleration residual:

```text
a_t = v_t+1 - v_t
```

Loss:

```text
L_velocity = robust(||a_t||^2)
```

### 21.2. Rotation smoothness

Relative rotation giữa hai timestep liên tiếp:

```text
DeltaR_t = R_body(t)^T R_body(t+1)
```

Angular acceleration residual:

```text
r_t = Log(DeltaR_t^T DeltaR_t+1)
```

Loss:

```text
L_rotation_smoothness = robust(||r_t||^2)
```

RRE-first config giảm weight từ `0.05` xuống:

```yaml
lambda_rotation_smoothness: 0.03
```

Lý do là smoothness quá mạnh có thể làm giảm jitter nhưng oversmooth khúc cua
thật, từ đó làm RRE xấu.

## 22. Scale smoothness

```text
r_scale(k) = log_scale(k+1) - log_scale(k)
```

Waymo hiện tắt loss này và cũng freeze chunk scale:

```yaml
lambda_scale_smoothness: 0.0
optimize_chunk_scale: false
```

## 23. Relative-pose prior

Loss này giữ optimized trajectory gần shape của initialization ở nhiều temporal
scale.

Với temporal delta `d`:

```text
DeltaC_optimized = C(t+d) - C(t)
DeltaC_prior     = C_prior(t+d) - C_prior(t)
```

Translation residual:

```text
r_translation = DeltaC_optimized - DeltaC_prior
```

Relative rotation:

```text
DeltaR_optimized = R(t)^T R(t+d)
DeltaR_prior     = R_prior(t)^T R_prior(t+d)
```

Rotation residual:

```text
r_rotation = Log(DeltaR_prior^T DeltaR_optimized)
```

Sigma tăng theo:

```text
sqrt(delta)
```

Delta 1 được đưa vào local loss. Delta lớn hơn 1 được đưa vào multiscale loss.

```yaml
relative_pose_deltas: [1, 5, 10, 20]
lambda_relative_pose_local: 0.10
lambda_relative_pose_multiscale: 0.05
```

Đây là prior quanh initialization, không phải measurement hoàn toàn độc lập.
Nó giúp tránh trajectory bị optimizer làm biến dạng nhưng cũng có thể giữ lại
drift vốn có trong initialization.

## 24. Pose-graph loss

Với edge `(a,b)`, optimized relative rotation:

```text
R_ab_pred = R_body(a)^T R_body(b)
```

Optimized relative translation trong frame `a`:

```text
t_ab_pred = R_body(a)^T (C_body(b) - C_body(a))
```

Residual:

```text
r_R = Log(R_ab_measurement^T R_ab_pred)
r_t = t_ab_pred - t_ab_measurement
```

Loss có confidence weight:

```text
L_graph_rotation
    = sum w_ab robust(||r_R||^2) / sum w_ab

L_graph_translation
    = sum w_ab robust(||r_t||^2) / sum w_ab
```

Rotation và translation có weight tách riêng:

```yaml
lambda_pose_graph_translation: 0.10
lambda_pose_graph_rotation: 0.0
```

Trường `lambda_pose_graph` cũ vẫn tồn tại làm fallback để config cũ tương thích.

## 25. Parameter priors

### 25.1. Chunk prior

Giữ chunk scale, rotation và translation gần sequential Sim(3)
initialization.

### 25.2. Body prior

Giữ body rotation và center gần per-scene initialization.

```yaml
lambda_body_prior: 0.10
```

### 25.3. Extrinsic prior

Giữ camera calibration gần initialization:

```yaml
lambda_extrinsic_prior: 0.1
lambda_extrinsic_rotation_prior: 0.1
```

### 25.4. Intrinsic prior

Giữ focal length và principal point gần median initialization. Intrinsic hiện
đang freeze nên prior này không có ảnh hưởng thực tế đến update.

## 26. Total objective

Joint/translation phase dùng tổng loss:

```text
L_total =
    lambda_rig_position             L_rig_position
  + lambda_rig_rotation             L_rig_rotation
  + lambda_front_position           L_front_position
  + lambda_front_rotation           L_front_rotation
  + lambda_relative_position        L_relative_rig_position
  + lambda_relative_rotation        L_relative_rig_rotation
  + lambda_point                    L_point
  + lambda_reproj                   L_reprojection
  + lambda_loop                     L_loop
  + lambda_chunk_prior              L_chunk_prior
  + lambda_body_prior               L_body_prior
  + lambda_velocity                 L_velocity
  + lambda_rotation_smoothness      L_rotation_smoothness
  + lambda_scale_smoothness         L_scale_smoothness
  + lambda_pose_graph_translation   L_graph_translation
  + lambda_pose_graph_rotation      L_graph_rotation
  + lambda_relative_pose_local      L_relative_pose_local
  + lambda_relative_pose_multiscale L_relative_pose_multiscale
  + lambda_extrinsic_prior          L_extrinsic_prior
  + lambda_extrinsic_rotation_prior L_extrinsic_rotation_prior
  + lambda_intrinsic_prior          L_intrinsic_prior
```

## 27. Rotation-only objective

Trước phiên bản RRE-first, phase có tên `rotation` chỉ freeze translation
parameters nhưng vẫn backprop `L_total`. Điều này chưa đủ để tách rotation khỏi
translation vì nhiều position residual vẫn phụ thuộc vào rotation.

Ví dụ:

```text
C_camera = C_body + R_body t_ext
```

Ngay cả khi `C_body` bị freeze, optimizer vẫn có thể xoay `R_body` để giảm
position residual. Điều đó có thể làm total loss tốt hơn nhưng RRE xấu hơn.

Phiên bản hiện tại định nghĩa riêng:

```text
L_rotation =
    lambda_rig_rotation          L_rig_rotation
  + lambda_front_rotation        L_front_rotation
  + lambda_relative_rotation     L_relative_rig_rotation
  + lambda_loop                  L_loop_rotation
  + lambda_rotation_smoothness   L_rotation_smoothness
  + lambda_graph_rotation        L_graph_rotation
  + lambda_relative_pose_local   L_relative_pose_local_rotation
  + lambda_relative_pose_multi   L_relative_pose_multiscale_rotation
```

Không có point loss, translation loss, velocity loss hay position anchor trong
objective này.

## 28. Ba phase optimization

Waymo chạy tối đa 360 iteration.

### 28.1. Phase 1: rotation

```yaml
rotation_iteration_ratio: 0.40
learning_rate: 0.02
```

Số iteration xấp xỉ:

```text
360 * 0.40 = 144
```

Trainable parameters:

```text
chunk_rotvec
body_rotvec
```

Objective:

```text
L_rotation
```

Camera extrinsic rotation chưa được mở trong phase này. Nó chỉ được mở ở joint
phase nếu `optimize_extrinsic: true`.

### 28.2. Phase 2: translation

```yaml
translation_iteration_ratio: 0.30
translation_learning_rate_scale: 0.7
```

Số iteration xấp xỉ:

```text
360 * 0.30 = 108
```

Learning rate:

```text
0.02 * 0.7 = 0.014
```

Trainable parameters:

```text
chunk_translation
body_center
```

Rotation bị freeze. Phase này dùng `L_total`, nhưng chỉ translation parameters
nhận gradient.

### 28.3. Phase 3: joint refinement

Iteration còn lại:

```text
360 - 144 - 108 = 108
```

Learning rate dùng fine scale:

```text
learning_rate * fine_learning_rate_scale
= 0.02 * 0.35
= 0.007
```

Trainable parameters:

```text
chunk_rotvec
body_rotvec
chunk_translation
body_center
extrinsic_rotvec            nếu optimize_extrinsic
extrinsic_translation       nếu optimize_extrinsic
chunk_log_scale             nếu optimize_chunk_scale
intrinsics                  nếu optimize_intrinsic
```

Joint phase dùng `L_total`. Vì vậy rotation vẫn có thể thay đổi ở cuối pipeline,
dù với learning rate thấp hơn.

## 29. Optimizer, scheduler và checkpoint

Mỗi phase tạo một Adam optimizer mới.

Gradient norm được clip:

```text
max_norm = 10
```

Scheduler:

```text
ReduceLROnPlateau
factor = 0.5
patience = 30
min_lr = 0.1 * phase_initial_lr
```

Trong rotation phase, scheduler theo dõi rotation-only objective. Trong các
phase còn lại, scheduler theo dõi total loss.

Best checkpoint hiện vẫn được chọn theo `L_total`, không theo RRE vì ground
truth không được sử dụng trong optimization. Đây là một khác biệt quan trọng:
RRE-first nghĩa là objective và parameter schedule ưu tiên rotation, không có
nghĩa optimizer trực tiếp nhìn thấy RRE evaluation.

Early stopping chỉ áp dụng trong joint phase khi total loss không cải thiện đủ
lâu.

## 30. Materialize camera trajectory

Sau optimization, code không chỉ lấy optimized chunk Sim(3). Nó dùng trực tiếp:

```text
optimized body rotation
optimized body center
optimized camera extrinsic
```

Với mỗi ảnh:

```text
R_camera = R_body R_ext
C_camera = C_body + R_body t_ext
```

Sau đó tạo ma trận camera-to-world 4x4 và ghi vào output trajectory.

Điểm này rất quan trọng. Nếu chỉ xuất chunk Sim(3), mọi correction trong
`body_rotvec` và `body_center` sẽ bị bỏ qua dù optimizer đã cập nhật chúng.

## 31. RRE được đánh giá như thế nào

Evaluator trước tiên thực hiện global alignment giữa predicted trajectory và
ground truth. Sau đó, với `rpe_delta = 1` mặc định:

```text
T_gt_relative(i)   = inverse(T_gt(i)) T_gt(i+1)
T_pred_relative(i) = inverse(T_pred(i)) T_pred(i+1)
```

Relative pose error:

```text
T_error = inverse(T_gt_relative) T_pred_relative
```

Rotation error của frame pair là góc rotation của `T_error` theo degree.

RRE RMSE:

```text
RRE = sqrt(mean(rotation_error_degree^2))
```

Do RRE dùng relative rotation giữa frame liên tiếp:

- Một global rotation offset không làm RRE xấu sau alignment.
- Local angular jitter làm RRE xấu.
- Rotation jump tại chunk boundary làm RRE xấu mạnh.
- Oversmooth khúc cua thật cũng làm RRE xấu.
- Một vài frame rotation outlier có thể ảnh hưởng RMSE đáng kể.

## 32. Kết quả đã quan sát

Trên bảy Waymo scene trong repo:

```text
baseline RRE:                    0.2008
TSO trước pose graph:            0.1567
robust multicamera + pose graph: 0.2038
TALO reference trong report.py: ~0.137
```

Run pose graph đầu cải thiện ATE nhưng làm RRE xấu. Vì vậy code hiện tại đã
chuyển sang RRE-first policy, nhưng phiên bản policy mới cần được chạy lại
end-to-end trước khi kết luận.

Trong run TSO tốt nhất trước đó, RRE theo scene:

```text
16345319168590318167: 0.1788
183829460855609442:   0.0795
3156155872654629090:  0.1203
3461811179177118163:  0.2482
4058410353286511411:  0.1390
5200186706748209867:  0.2410
6104545334635651714:  0.0900
```

So với TALO reference, khoảng cách lớn nhất nằm ở scene
`3461811179177118163`. Đây là scene nên được dùng để debug rotation boundary và
outlier trước khi chạy toàn bộ benchmark.

## 33. Diagnostics được ghi

`rig_aware/diagnostics.json` chứa:

- Initial, best và final value của mọi loss/RMSE nội bộ.
- Số camera pose observations.
- Số relative rig constraints.
- Số point edges.
- Số reprojection observations.
- Số loop constraints.
- Số pose-graph constraints.
- Body initialization policy.
- Pose-graph weight và temporal deltas.
- Mean/max body rotation correction theo degree.
- Mean/max body translation correction.
- Max chunk rotation, translation và scale correction.

`rig_aware/loss_history.json` lưu metric nội bộ theo từng iteration và phase.

Khi debug RRE nên quan sát ít nhất:

```text
rig_rotation_rmse
front_rotation_rmse
rig_relative_rotation_rmse
rotation_smoothness_rmse
relative_pose_local_rotation_rmse
relative_pose_multiscale_rotation_rmse
pose_graph_rotation_rmse
mean_body_rotation_delta_deg
max_body_rotation_delta_deg
```

## 34. Cách chạy

Waymo:

```bash
CUDA_VISIBLE_DEVICES=0 bash run.bash
```

Waymo và nuScenes:

```bash
CUDA_VISIBLE_DEVICES=0 bash run_overlap.sh
```

`run_nuscenes.sh` mặc định lấy `configs/multiview-waymo.yaml` làm base rồi tạo
một config tạm cho sáu camera nuScenes. Vì vậy các rig-aware weight RRE-first
cũng được truyền sang nuScenes trừ khi `NUSCENES_BASE_CONFIG` được override.

## 35. Unit tests

Các test quan trọng đã có:

- Consistent rig phải có front/relative rig loss gần zero.
- Extrinsic prior phải bằng zero tại initialization.
- Loop transform convention phải đúng.
- Constant body motion phải có smoothness gần zero.
- Motion jump phải bị phạt.
- Chunk scale jump phải bị phạt.
- Relative-pose prior phải phát hiện perturbation.
- Pose-graph loss phải bằng zero với relative SE(3) đúng.
- Pose-graph loss phải phạt trajectory drift.
- Rotation-only objective phải bỏ qua translation-only graph error.
- Robust multi-camera average phải hạ weight pose outlier.
- Pose-graph builder phải gom đúng multi-camera relative motion.

Lần kiểm tra gần nhất:

```text
14 passed
```

Python compile, YAML parse và `git diff --check` đều thành công.

## 36. Những gì method hiện tại làm tốt

- Có mô hình body pose chung cho toàn camera rig.
- Dùng exact global frame identity thay vì giả định mọi chunk liên tục.
- Không bỏ mất optimized body trajectory khi xuất kết quả.
- Có robust loss cho outlier.
- Tách rotation phase khỏi translation residual.
- Có constraint local và multi-scale.
- Có backward-compatible config cho pose graph.
- Có diagnostics đủ để phân tích optimizer mà không cần nhìn mỗi final metric.
- Không dùng ground truth trong optimizer.
- Không cần train lại VGGT.

## 37. Giới hạn hiện tại

### 37.1. Pose-graph measurement chưa độc lập

Edge được tạo từ camera pose do cùng VGGT/chunk pipeline dự đoán. Vì vậy graph
có thể self-consistent nhưng vẫn sai so với chuyển động thật.

### 37.2. Confidence chưa phải rotation confidence

Median point confidence phản ánh độ tin cậy geometry, không đảm bảo relative
rotation chính xác.

### 37.3. Không có global SO(3) solver chuyên biệt

Rotation hiện được tối ưu bằng Adam cùng model tổng quát. Chưa có robust rotation
averaging solver hoặc sparse nonlinear least squares riêng.

### 37.4. Joint phase có thể làm mất rotation optimum

Rotation-only phase đã đúng mục tiêu hơn, nhưng joint phase vẫn có thể thay đổi
rotation để giảm total loss.

### 37.5. Relative-pose prior có thể giữ drift cũ

Prior bảo vệ trajectory shape nhưng cũng giữ lại lỗi của initialization.

### 37.6. Extrinsic được mở trong joint phase

Camera extrinsic correction và body rotation có thể bù trừ nhau. Reference
camera được fix, nhưng camera khác vẫn có thể làm thay đổi consensus loss.

### 37.7. Chưa có switchable constraint

Edge weight được tính một lần khi dựng data. Optimizer chưa thể tự tắt edge mâu
thuẫn trong quá trình solve.

### 37.8. Chưa có long-term propagated rotation control points

Pose graph có multi-scale edge nhưng chưa truyền một tập control point toàn cục
theo cơ chế gần TALO.

### 37.9. Chưa có boundary-specific rotation loss

RRE tại chunk boundary chưa được tách riêng và tối ưu riêng.

## 38. Diễn giải đúng tên commit

Tên:

```text
feat: add RRE-first rig-aware trajectory optimization
```

phản ánh bốn ý:

1. `RRE-first`: rotation accuracy là mục tiêu ưu tiên.
2. `rig-aware`: mọi camera dùng chung body trajectory và rig calibration.
3. `trajectory optimization`: tối ưu biến hình học theo scene, không fine-tune
   network.
4. `feat`: bổ sung hành vi và method mới, không chỉ sửa config hoặc refactor.

## 39. Hướng method tiếp theo

Commit hiện tại nên được xem là baseline RRE-first trước khi triển khai idea
mới. Hướng tiếp theo phù hợp nhất là global SO(3) rotation averaging với:

- Rotation-only graph.
- Rotation confidence từ cross-camera/chunk angular agreement.
- Switchable edges.
- Long-term propagated rotation anchors.
- Lie-algebra spline correction theo thời gian.
- Boundary-specific diagnostics và loss.

Method tiếp theo nên nằm trong commit riêng để có thể ablation trực tiếp với
commit này.
