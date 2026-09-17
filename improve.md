# Các ý tưởng cải thiện

## Mục tiêu cuối cùng

Mục tiêu của tài liệu này là:
- thử tất cả các ý tưởng cải thiện bên dưới
- đo kết quả của từng ý tưởng một cách độc lập
- sau đó thử tiếp các tổ hợp ý tưởng
- chọn ra cấu hình cuối cùng cho kết quả tốt nhất trên:
  - Pose / Trajectory Error Report
  - Reconstruction Error Report

Nguyên tắc chung:
- không giả định chỉ một ý tưởng là đủ
- mỗi ý tưởng phải có một lần chạy riêng để đo tác động thật
- nếu một ý tưởng cải thiện trajectory nhưng làm reconstruction xấu đi, vẫn phải ghi nhận rõ
- mục tiêu cuối cùng là tìm ra tổ hợp cho kết quả tổng thể cao nhất

## Quy định cho Codex

- Chỉ được sửa code và tài liệu trong repo, không cập nhật `README.md`
- Tất cả hướng cải thiện chỉ được mô tả và điều phối trong file `improve.md`
- Mỗi idea phải được triển khai và chạy end-to-end độc lập
- Chỉ chạy trên đúng 1 sequence để tiết kiệm thời gian:
  - `3461811179177118163`
- Mỗi idea dùng đúng 1 tên method theo format:
  - `improve/<name>`
- Không làm các idea quá nặng ở vòng đầu nếu chưa cần
- Sau khi chạy xong tất cả method trong vòng đầu, phải chọn ra đúng 1 method tốt nhất

## Danh sách method phải chạy ở vòng đầu

Codex phải triển khai và benchmark đầy đủ các method sau:

1. `improve/robust-rig`
2. `improve/dynamic-mask`
3. `improve/se3-alignment`
4. `improve/overlap-alignment`
5. `improve/loop-opt`
6. `improve/refuse-geometry`

## Danh sách method chưa bắt buộc chạy ở vòng đầu

Chỉ làm nếu các method ở vòng đầu không cho cải thiện đủ tốt:

1. `improve/multicam-ba`
2. `improve/stronger-correspondence`
3. `improve/rig-aware-pipeline`

## Baseline chuẩn để so sánh

Baseline là pipeline hiện tại, chạy trên:
- sequence: `3461811179177118163`
- config hiện tại của repo
- không thêm bất kỳ cải tiến mới nào

Tất cả method đều phải được so sánh trực tiếp với baseline này.

## Output path chuẩn

Mỗi method phải ghi output vào:

`exps/waymo-multiview/improve/<name>/3461811179177118163`

Ví dụ:
- `exps/waymo-multiview/improve/robust-rig/3461811179177118163`
- `exps/waymo-multiview/improve/dynamic-mask/3461811179177118163`

Baseline nên ghi vào:

`exps/waymo-multiview/improve/baseline/3461811179177118163`

## File metric chuẩn để so sánh

Nguồn metric chuẩn là file:

`eval_metrics.json`

Nếu method nào không sinh ra được file này thì tính là fail.

## Tiêu chí pass cho một method

Một method được tính là chạy thành công nếu:

1. Chạy xong end-to-end
2. Sinh ra được `eval_metrics.json`
3. Có đủ các metric:
   - `trajectory.ATE_RMSE`
   - `trajectory.RTE_RMSE`
   - `trajectory.RRE_RMSE`
   - `pcd_after_icp.acc`
   - `pcd_after_icp.comp`
   - `pcd_after_icp.chamfer`

Nếu thiếu bất kỳ metric nào ở trên thì method đó bị tính là không hợp lệ.

## Tiêu chí chọn method tốt nhất

Method tốt nhất phải được chọn theo thứ tự ưu tiên sau:

1. Ưu tiên số 1: giảm `ATE_RMSE`
2. Nếu hai method gần nhau về `ATE_RMSE`, ưu tiên method có `chamfer` thấp hơn
3. Method thắng không được làm `RTE_RMSE` hoặc `RRE_RMSE` xấu lên quá nhiều
4. Nếu một method chỉ cải thiện rất ít `ATE` nhưng làm reconstruction xấu đáng kể thì không chọn

### Rule cụ thể để Codex tự chọn

Codex phải dùng rule sau:

1. Loại tất cả method fail
2. Trong các method còn lại, sắp xếp theo `ATE_RMSE` tăng dần
3. Nếu chênh lệch `ATE_RMSE` giữa 2 method đứng đầu nhỏ hơn hoặc bằng `0.03`, chọn method có `chamfer` nhỏ hơn
4. Nếu method có `ATE_RMSE` tốt nhất nhưng `chamfer` tăng quá `10%` so với baseline, không chọn ngay; chuyển sang so method tiếp theo
5. Nếu method có `ATE_RMSE` tốt nhất nhưng `RTE_RMSE` hoặc `RRE_RMSE` tăng quá `10%` so với baseline, phải ghi cảnh báo
6. Nếu không có method nào vừa hợp lệ vừa tốt hơn baseline, kết luận là baseline vẫn tốt nhất

## Thứ tự làm việc bắt buộc cho Codex

Codex phải làm đúng thứ tự này:

1. Chạy baseline
2. Lưu metric baseline
3. Triển khai `improve/robust-rig`
4. Chạy end-to-end `improve/robust-rig`
5. Lưu metric
6. Triển khai `improve/dynamic-mask`
7. Chạy end-to-end `improve/dynamic-mask`
8. Lưu metric
9. Triển khai `improve/se3-alignment`
10. Chạy end-to-end `improve/se3-alignment`
11. Lưu metric
12. Triển khai `improve/overlap-alignment`
13. Chạy end-to-end `improve/overlap-alignment`
14. Lưu metric
15. Triển khai `improve/loop-opt`
16. Chạy end-to-end `improve/loop-opt`
17. Lưu metric
18. Triển khai `improve/refuse-geometry`
19. Chạy end-to-end `improve/refuse-geometry`
20. Lưu metric
21. So sánh tất cả method với baseline
22. Chọn ra đúng 1 method tốt nhất
23. Report kết quả cuối cùng

## Nếu một method fail thì xử lý thế nào

Nếu một method fail:
- không được dừng toàn bộ quy trình
- phải ghi rõ lý do fail
- đánh dấu method đó là `FAILED`
- tiếp tục chạy method tiếp theo

Các trường hợp tính là fail:
- code crash
- không sinh ra output cuối
- không có `eval_metrics.json`
- metric bị NaN hoặc thiếu trường

## Agent có cần checkout branch thật hay không

Không bắt buộc Codex phải tạo branch git thật.

Tên `improve/<name>` ở đây trước hết là:
- tên method
- tên ý tưởng
- tên thư mục output

Nếu Codex muốn tạo branch git thật để quản lý code thì được, nhưng không bắt buộc.

## Các file cuối cùng bắt buộc phải có sau khi chạy

Sau khi hoàn tất vòng đầu, phải có:

1. baseline output
2. output của từng method
3. `eval_metrics.json` cho từng method hợp lệ
4. một bảng tổng hợp so sánh baseline và tất cả method
5. kết luận cuối cùng:
   - method nào tốt nhất
   - tốt hơn baseline ở điểm nào
   - yếu hơn baseline ở điểm nào

## Bảng tổng hợp cuối cùng mà Codex phải điền

| Method | Status | ATE | RTE | RRE | Acc | Comp | Chamfer | So với baseline | Ghi chú |
|---|---|---:|---:|---:|---:|---:|---:|---|---|
| baseline | OK |  |  |  |  |  |  | ref |  |
| improve/robust-rig |  |  |  |  |  |  |  |  |  |
| improve/dynamic-mask |  |  |  |  |  |  |  |  |  |
| improve/se3-alignment |  |  |  |  |  |  |  |  |  |
| improve/overlap-alignment |  |  |  |  |  |  |  |  |  |
| improve/loop-opt |  |  |  |  |  |  |  |  |  |
| improve/refuse-geometry |  |  |  |  |  |  |  |  |  |

## Trạng thái triển khai

### Có thể triển khai end-to-end ngay trong codebase hiện tại
- Idea 1: robust rig estimation
  - branch: `improve/robust-rig`
- Idea 2: dynamic object masking
  - branch: `improve/dynamic-mask`
- Idea 3: SE3 thay vì Sim3
  - branch: `improve/se3-alignment`
- Idea 4: overlap alignment tốt hơn
  - branch: `improve/overlap-alignment`
- Idea 5: loop/global optimization tốt hơn
  - branch: `improve/loop-opt`
- Idea 7: re-fuse geometry sau pose refinement
  - branch: `improve/refuse-geometry`

### Có thể làm, nhưng còn cần backend mới hoặc effort lớn hơn trước khi chạy end-to-end trọn vẹn
- Idea 6: multi-camera bundle adjustment / factor graph
  - branch: `improve/multicam-ba`
- Idea 8: correspondence mạnh hơn
  - branch: `improve/stronger-correspondence`
- Idea 9: pipeline rig-aware / hướng SOTA mới
  - branch: `improve/rig-aware-pipeline`

### Phạm vi thử nghiệm vòng đầu
- chỉ chạy trên sequence `3461811179177118163`
- mỗi ý tưởng dùng một nhánh riêng theo format:
  - `improve/<name>`
- mỗi nhánh chỉ chứa đúng một ý tưởng chính
- output nên lưu theo format:
  - `exps/waymo-multiview/improve/<name>/3461811179177118163`

### Mục tiêu của vòng đầu
- triển khai tất cả các idea có thể chạy ngay
- chạy end-to-end từng idea trên cùng một sequence
- chọn ra 1 idea có kết quả cao nhất
- sau đó mới quyết định có cần làm tiếp các idea nặng hơn hay không

---

## Idea 1: Robust rig estimation thay cho averaging đơn giản

### Tên branch
`improve/robust-rig`

### Vấn đề hiện tại
Code hiện tại đang ước lượng rig bằng cách lấy trung bình relative pose của mỗi camera theo thời gian. Cách này dễ bị kéo lệch bởi:
- timestep xấu
- dynamic objects
- frame có confidence thấp
- outlier trong pose prediction

### Mục tiêu
- làm rig calibration ổn định hơn
- giảm số sequence bị lỗi nặng
- cải thiện trajectory trước khi đụng đến các backend nặng hơn

### Cách thử
- thêm confidence weighting khi average rig
- loại các timestep có chất lượng kém
- dùng robust averaging trên SE(3) thay vì mean trực tiếp
- thử median hoặc trimmed mean cho translation
- reject timestep nếu relative rig của nó lệch quá xa so với phân bố chung

### Kỳ vọng
- ATE, RTE, RRE giảm ở các sequence xấu
- độ ổn định giữa các sequence tốt hơn

### Rủi ro
- mức cải thiện có thể chỉ ở mức vừa phải
- không giải quyết được drift toàn cục

### Cần đo
- ATE_RMSE
- RTE_RMSE
- RRE_RMSE
- acc
- comp
- chamfer

---

## Idea 2: Dynamic object masking

### Tên branch
`improve/dynamic-mask`

### Vấn đề hiện tại
Code hiện tại mới chỉ mask:
- padding
- sky

Nhưng dữ liệu Waymo có rất nhiều đối tượng động:
- car
- truck
- bus
- person
- cyclist

Nếu các đối tượng này đi vào alignment và fusion, pose và geometry rất dễ bị sai.

### Mục tiêu
- loại bỏ ảnh hưởng của dynamic objects
- giữ lại static scene để alignment sạch hơn
- giúp reconstruction ổn định hơn

### Cách thử
- thêm semantic hoặc panoptic mask cho các class động
- loại dynamic pixels trước các bước:
  - chunk alignment
  - loop alignment
  - point cloud fusion
- cho phép bật tắt bằng config để dễ A/B test

### Kỳ vọng
- trajectory tốt hơn ở các sequence động
- point cloud sạch hơn
- chamfer, accuracy, completeness có thể cải thiện

### Rủi ro
- mask quá mạnh có thể làm mất nhiều thông tin hữu ích
- runtime tăng

### Cần đo
- ATE_RMSE
- RTE_RMSE
- RRE_RMSE
- acc
- comp
- chamfer
- số lượng pixel hoặc point bị mask

---

## Idea 3: Thử SE3 thay vì Sim3 cho chunk alignment

### Tên branch
`improve/se3-alignment`

### Vấn đề hiện tại
Hiện tại config đang cho phép `using_sim3: True`. Per-chunk Sim3 có thể giúp alignment dễ hơn, nhưng cũng có thể:
- làm scale drift cục bộ
- làm geometry bị co giãn không thật
- làm trajectory nhìn ổn ở một metric nhưng reconstruction xấu hơn

### Mục tiêu
- kiểm tra xem Sim3 có đang là nguồn gây reconstruction error hay không
- tìm ra loại transform hợp lý hơn cho Waymo multiview

### Cách thử
- chạy A/B:
  - mode Sim3
  - mode SE3
- giữ nguyên tất cả các setting khác
- so sánh theo từng sequence

### Kỳ vọng
- nếu Sim3 đang quá tự do, SE3 có thể giúp geometry tốt hơn

### Rủi ro
- nếu scale prediction ban đầu chưa ổn, trajectory có thể xấu hơn

### Cần đo
- ATE_RMSE
- RTE_RMSE
- RRE_RMSE
- acc
- comp
- chamfer

---

## Idea 4: Cải thiện chunk overlap alignment

### Tên branch
`improve/overlap-alignment`

### Vấn đề hiện tại
Chunk alignment đang dựa trên overlap window cố định và weighted alignment trên pointmaps. Nếu overlap đó:
- có nhiều dynamic objects
- confidence thấp
- viewpoint khó
- thiếu texture

thì phép sim3 hoặc se3 estimate sẽ không ổn định.

### Mục tiêu
- tăng độ robust của alignment giữa các chunk
- giảm drift sớm
- giảm phụ thuộc vào loop closure

### Cách thử
- thử overlap window ngắn hơn hoặc dài hơn
- chỉ lấy một phần timestep tốt nhất trong overlap
- weight theo confidence tốt hơn
- trim outlier mạnh hơn
- reject frame xấu trong overlap
- thử strategy estimate rotation trước, translation sau

### Kỳ vọng
- trajectory ổn định hơn
- reconstruction tốt hơn vì các chunk nối nhau sạch hơn

### Rủi ro
- có nhiều hyperparameter cần tune
- tốn thời gian

### Cần đo
- ATE_RMSE
- RTE_RMSE
- RRE_RMSE
- acc
- comp
- chamfer
- alignment residual giữa các chunk

---

## Idea 5: Nâng cấp loop closure và global pose optimization

### Tên branch
`improve/loop-opt`

### Vấn đề hiện tại
Loop closure đã có, nhưng global optimization hiện tại vẫn chủ yếu ở mức chunk-level Sim3. Nếu loop đúng nhưng optimize chưa đủ mạnh thì:
- drift vẫn còn
- sequence dài vẫn có thể lỗi nặng

### Mục tiêu
- giảm drift toàn cục
- sửa lại các sequence dài hoặc khó
- giảm ATE ở các sequence xấu nhất

### Cách thử
- nâng chất lượng loop verification
- reject false loop chặt hơn
- robust weighting cho loop edges
- tăng mức tối ưu hóa toàn cục
- thử pose graph ở mức chi tiết hơn nếu khả thi

### Kỳ vọng
- ATE giảm rõ ở các sequence dài
- trajectory shape khớp hơn

### Rủi ro
- false loop có thể phá kết quả rất mạnh
- optimize mạnh quá có thể làm geometry local xấu đi

### Cần đo
- ATE_RMSE
- RTE_RMSE
- RRE_RMSE
- acc
- comp
- chamfer
- số loop được chấp nhận hoặc bị reject

---

## Idea 6: Multi-camera bundle adjustment hoặc factor graph refinement

### Tên branch
`improve/multicam-ba`

### Vấn đề hiện tại
Đây là điểm yếu lớn nhất của pipeline hiện tại:
- chưa có global BA thật sự
- chưa có tối ưu đồng thời pose, structure và rig constraints

### Mục tiêu
- tối ưu đồng thời:
  - rig pose theo timestep
  - camera extrinsics tương đối
  - 3D structure
  - overlap và loop constraints
- đẩy trajectory và reconstruction cùng đi lên

### Cách thử
- xây backend BA hoặc factor graph
- dùng các residual từ:
  - relative pose
  - tracks
  - reprojection
  - pointmap consistency
- dùng robust loss
- có thể tối ưu local trước, global sau

### Kỳ vọng
- đây là idea có tiềm năng cao nhất để cải thiện tổng thể

### Rủi ro
- effort lớn
- cần initialization tốt
- rất dễ tốn nhiều thời gian debug

### Cần đo
- ATE_RMSE
- RTE_RMSE
- RRE_RMSE
- acc
- comp
- chamfer
- BA residual trước và sau

---

## Idea 7: Re-fuse geometry sau pose refinement

### Tên branch
`improve/refuse-geometry`

### Vấn đề hiện tại
Sau rig refinement, code hiện tại chủ yếu warp point cloud theo pose delta. Cách này không phải geometry rebuild thật sự.

### Mục tiêu
- sau khi pose tốt hơn, geometry cũng phải được build lại
- tránh trường hợp trajectory đã improve nhưng reconstruction report vẫn kém

### Cách thử
- build lại point cloud sau pose refinement
- fuse lại từ per-frame depth hoặc pointmap
- thêm filtering:
  - confidence
  - consistency
  - voxel downsample
  - outlier removal

### Kỳ vọng
- reconstruction report tăng rõ hơn
- chamfer, acc, comp ổn định hơn

### Rủi ro
- không giúp trajectory
- runtime và memory tăng

### Cần đo
- acc
- comp
- chamfer
- số điểm point cloud sau fusion

---

## Idea 8: Nâng cấp correspondence bằng tracking hoặc matching mạnh hơn

### Tên branch
`improve/stronger-correspondence`

### Vấn đề hiện tại
Nếu correspondence giữa frames, chunks hoặc cameras chưa tốt thì alignment và optimization về sau cũng bị giới hạn.

### Mục tiêu
- tăng chất lượng correspondence đầu vào
- giảm mismatch
- làm backend ổn định hơn

### Cách thử
- tận dụng track modules sẵn có
- bổ sung track consistency giữa nhiều view
- thử matching mạnh hơn cho overlap và loop
- dùng correspondence tốt hơn để verify loop

### Kỳ vọng
- alignment residual giảm
- pose và geometry đều có cơ hội cải thiện

### Rủi ro
- tích hợp phức tạp
- compute tăng

### Cần đo
- ATE_RMSE
- RTE_RMSE
- RRE_RMSE
- acc
- comp
- chamfer
- số correspondence hợp lệ
- tỉ lệ outlier

---

## Idea 9: Thử pipeline rig-aware hoặc hướng SOTA mới

### Tên branch
`improve/rig-aware-pipeline`

### Vấn đề hiện tại
Nếu patching backend hiện tại không đủ, có thể cần nhìn theo hướng pipeline mới thay vì sửa từng chỗ.

### Mục tiêu
- thử các hướng rig-aware hoặc global 3D pipeline mới
- tìm trần accuracy cao hơn nếu backend hiện tại đã gần tới giới hạn

### Cách thử
- tham khảo các hướng:
  - VGGSfM-style optimization
  - DUSt3R hoặc MASt3R-style matching và alignment
  - các phương pháp rig-aware reconstruction
- có thể chỉ tích hợp một phần:
  - matching
  - tracking
  - pose init

### Kỳ vọng
- nếu tích hợp đúng, có thể nâng trần performance

### Rủi ro
- effort rất lớn
- khó đánh giá nhanh

### Cần đo
- tất cả metric chính
- thời gian chạy
- độ ổn định trên nhiều sequence

---

## Cách chạy tất cả các idea

Mục tiêu sau cùng không phải tìm ra một idea tốt nhất theo kiểu riêng lẻ.
Mục tiêu là:
- chạy từng idea riêng
- xem idea nào giúp trajectory nhiều nhất
- xem idea nào giúp reconstruction nhiều nhất
- sau đó ghép các idea tương thích lại với nhau

Thứ tự đề nghị:

1. Chạy baseline hiện tại
2. Chạy từng idea riêng:
   - idea 1
   - idea 2
   - idea 3
   - idea 4
   - idea 5
   - idea 6
   - idea 7
   - idea 8
   - idea 9
3. Chọn ra:
   - top ideas cho trajectory
   - top ideas cho reconstruction
4. Thử các combo:
   - idea 1 + idea 2
   - idea 1 + idea 3
   - idea 2 + idea 4
   - idea 1 + idea 2 + idea 4
   - idea 1 + idea 2 + idea 5
   - idea 1 + idea 2 + idea 4 + idea 7
5. Chọn config cuối cùng có kết quả tổng thể tốt nhất

---

## Idea 10: Per-scene test-time optimization không cần training dataset

### Tên method đề xuất
`improve/per-scene-optimization`

### Trạng thái triển khai

Đã tích hợp phiên bản đầu tiên vào `rig_aware`:

- constant-velocity loss cho body translation
- relative-rotation smoothness cho body rotation
- log-scale smoothness giữa các chunk kế tiếp
- body pose correction prior quanh initialization của từng scene
- logging RMSE của từng regularizer trong quá trình optimize
- diagnostics cho correction cực đại/trung bình sau optimization
- trajectory đầu ra được dựng trực tiếp từ optimized body pose và rig extrinsic;
  không còn bỏ qua `body_center/body_rotation` rồi chỉ xuất pose đã warp bằng
  chunk Sim(3)

Các weight được bật trong config tương ứng của từng dataset; các entrypoint
hiện tại là `run_single.sh`, `run_waymo.sh`, `run_nuscenes.sh` và `run_all.sh`.
VGGT không được update weight; optimizer chỉ xử lý các biến hình học của scene.

Phiên bản tiếp theo đã bổ sung Multi-Scale Relative Pose Consistency (MRPC):

- relative translation và rotation prior ở khoảng 1 frame
- multi-scale relative pose prior ở khoảng 5, 10 và 20 frame
- uncertainty scale tăng theo căn bậc hai của temporal distance
- staged optimization theo thứ tự rotation, translation, joint refinement
- freeze chunk scale trong cấu hình Waymo/nuScenes khi không có global loop edge

Mục tiêu của MRPC là giữ improvement của RTE/RRE từ motion refinement nhưng
không làm biến dạng global trajectory shape và ATE.

### Mục tiêu

Tối ưu riêng cho từng scene tại test time mà không fine-tune weight của VGGT và
không cần một tập training lớn. Khi chuyển sang scene mới, các biến tối ưu được
khởi tạo lại từ đầu và nghiệm của scene trước không được tái sử dụng.

Đây nên được gọi chính xác là **structured per-scene test-time optimization**.
Các biến tối ưu có ý nghĩa hình học rõ ràng, thay vì dùng một latent vector trừu
tượng không có decoder đã được train.

### Các tham số tối ưu theo scene

Theo từng chunk:

- hiệu chỉnh log-scale `delta_log_scale`
- hiệu chỉnh rotation `delta_rotation` có 3 bậc tự do
- hiệu chỉnh translation `delta_translation` có 3 bậc tự do
- tùy chọn depth log-scale và depth bias

Theo từng timestep:

- body rotation
- body center hoặc translation
- tùy chọn pose residual nhỏ quanh pose khởi tạo

Theo camera rig:

- camera extrinsic, chỉ mở khi calibration ban đầu chưa đủ chính xác
- giữ reference camera cố định để loại gauge freedom

VGGT được freeze hoàn toàn. Chỉ các biến của scene ở trên được cập nhật bằng
gradient descent hoặc một optimizer hình học phù hợp.

### Loss tự giám sát đề xuất

Tổng loss:

```text
L = lambda_overlap  * L_overlap_point
  + lambda_pose     * L_shared_pose
  + lambda_rig      * L_rig
  + lambda_velocity * L_velocity
  + lambda_rotation * L_rotation_smoothness
  + lambda_scale    * L_scale_smoothness
  + lambda_prior    * L_correction_prior
```

Trong đó:

- `L_overlap_point`: point prediction của cùng một frame trong hai chunk phải
  trùng nhau sau khi đưa về cùng hệ tọa độ.
- `L_shared_pose`: pose của shared frame phải nhất quán giữa các chunk.
- `L_rig`: giữ quan hệ tương đối giữa các camera của rig.
- `L_velocity`: hạn chế thay đổi vận tốc translation đột ngột giữa ba timestep
  liên tiếp.
- `L_rotation_smoothness`: hạn chế angular velocity thay đổi bất thường.
- `L_scale_smoothness`: hạn chế log-scale nhảy mạnh giữa hai chunk kế tiếp.
- `L_correction_prior`: giữ correction gần zero để tránh optimizer tạo ra nghiệm
  hình học giả chỉ nhằm giảm consistency loss.

Motion prior dạng constant velocity có thể viết:

```text
L_velocity = sum_t robust(
    (C[t+1] - C[t]) - (C[t] - C[t-1])
)
```

Scale smoothness:

```text
L_scale = sum_k (log_scale[k+1] - log_scale[k])^2
```

Các loss motion cần robust loss và weight vừa phải vì xe có thể đổi hướng,
phanh hoặc tăng tốc thật. Không được ép trajectory thành chuyển động đều tuyệt
đối.

### Quan hệ với code hiện tại

`rig_aware` hiện đã tối ưu nhiều biến tương tự:

- Sim(3) của chunk
- body pose theo timestep
- camera extrinsic
- point consistency và rig consistency

Vì vậy bước triển khai đầu tiên không cần tạo một neural network mới. Nên mở
rộng optimizer hiện tại bằng:

1. translation velocity/acceleration loss
2. rotation smoothness loss
3. chunk scale smoothness loss
4. correction prior cho Sim(3), body pose và extrinsic
5. logging riêng từng thành phần loss trước và sau optimization

### Ưu điểm

- không cần ground truth
- không cần training dataset lớn
- không làm VGGT quên kiến thức pretrained
- tận dụng trực tiếp shared frame giữa continuous hoặc sparse-overlap chunk
- dễ ablation từng loss
- có thể chạy độc lập cho Waymo và nuScenes

### Rủi ro

- tăng runtime trên mỗi scene
- dễ overfit consistency loss nếu correction prior quá yếu
- motion prior quá mạnh có thể làm sai các đoạn rẽ hoặc tăng tốc
- dynamic object có thể kéo point consistency về nghiệm sai
- vẫn cần initialization Sim(3) đủ tốt

### Ablation bắt buộc

Chạy lần lượt trên cùng một scene và cùng initialization:

1. rig-aware hiện tại
2. rig-aware + scale smoothness
3. rig-aware + motion smoothness
4. rig-aware + correction prior
5. toàn bộ per-scene optimization

Ngoài metric chuẩn, cần ghi:

- thời gian optimization
- loss từng thành phần trước và sau optimize
- scale của từng chunk
- translation và rotation correction trung bình/lớn nhất
- RPE riêng tại boundary giữa các chunk
- số point correspondence hợp lệ

### Tiêu chí an toàn

Nếu correction quá lớn nhưng metric consistency giảm, nghiệm có thể đã overfit.
Cần đặt ngưỡng cảnh báo cho:

- `abs(delta_log_scale)`
- độ lớn translation correction
- góc rotation correction
- thay đổi camera extrinsic so với calibration ban đầu

---

## Idea 11: Per-scene latent adaptation có pre-training

### Tên method đề xuất
`improve/pretrained-scene-latent`

### Mục tiêu

Train offline một correction network hoặc decoder nhỏ trên nhiều scene. Tại test
time, freeze VGGT và correction network, sau đó chỉ tối ưu `scene latent` hoặc
`chunk latent` của scene hiện tại.

Ví dụ kiến trúc:

```text
VGGT feature + scene latent + chunk latent
                    |
             correction network
                    |
     pose/depth/scale correction có cấu trúc
```

### Training signal

Có thể dùng consistency không cần ground truth:

- cùng một global frame xuất hiện trong nhiều chunk context
- continuous chunk và sparse-overlap chunk
- random temporal context
- các prediction sau khi transform về cùng hệ tọa độ phải nhất quán

Nếu có ground truth pose/depth, có thể bổ sung supervised loss nhưng phải giữ
test scene hoàn toàn tách khỏi training scene.

### Test time

Với mỗi scene mới:

1. chạy VGGT và correction network
2. khởi tạo latent bằng zero hoặc latent trung bình
3. freeze toàn bộ network
4. chỉ optimize latent bằng consistency, rig và motion loss
5. discard latent sau khi xử lý xong scene

### Khi nào mới nên triển khai

Chỉ làm sau khi `improve/per-scene-optimization` chứng minh được các loss mới cải
thiện ổn định. Có thể dùng nghiệm của structured per-scene optimization làm
pseudo-ground-truth để train correction network.

Không nên làm hướng này trước vì:

- cần train/validation/test split rõ ràng
- cần thiết kế decoder hoặc correction head
- khó phân biệt improvement đến từ loss hay training distribution
- có nguy cơ overfit Waymo và giảm khả năng generalize sang nuScenes
- chi phí triển khai và benchmark cao hơn

### Roadmap quyết định

```text
Phase 1: Structured per-scene test-time optimization
         -> kiểm chứng constraint và loss

Phase 2: Lấy nghiệm tốt của Phase 1 làm pseudo-label
         -> train correction network trên nhiều scene

Phase 3: Test time chỉ chạy correction network hoặc optimize latent nhỏ
         -> giảm runtime và tăng khả năng khởi tạo
```

### Kết luận lựa chọn

Ưu tiên triển khai `improve/per-scene-optimization` trước. Phiên bản này phù hợp
với code hiện tại, không cần dataset lớn và cho phép xác định trực tiếp motion,
scale và correction prior có thật sự cải thiện reconstruction hay không.

Chỉ chuyển sang `improve/pretrained-scene-latent` khi Phase 1 đã cải thiện ổn
định trên nhiều scene nhưng bị giới hạn bởi parameterization hoặc runtime.

---

## Bảng theo dõi experiment

| Experiment | Ideas | Main change | ATE | RTE | RRE | Acc | Comp | Chamfer | Notes |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| baseline | none | current pipeline |  |  |  |  |  |  |  |
| exp_01 | idea 1 | robust rig estimation |  |  |  |  |  |  |  |
| exp_02 | idea 2 | dynamic masking |  |  |  |  |  |  |  |
| exp_03 | idea 3 | SE3 vs Sim3 |  |  |  |  |  |  |  |
| exp_04 | idea 4 | overlap alignment improve |  |  |  |  |  |  |  |
| exp_05 | idea 5 | loop/global optimization |  |  |  |  |  |  |  |
| exp_06 | idea 6 | BA / factor graph |  |  |  |  |  |  |  |
| exp_07 | idea 7 | geometry re-fuse |  |  |  |  |  |  |  |
| exp_08 | idea 8 | stronger correspondence |  |  |  |  |  |  |  |
| exp_09 | idea 9 | rig-aware / SOTA direction |  |  |  |  |  |  |  |
| exp_10 | idea 1 + 2 | combo |  |  |  |  |  |  |  |
| exp_11 | idea 1 + 3 | combo |  |  |  |  |  |  |  |
| exp_12 | idea 1 + 2 + 4 | combo |  |  |  |  |  |  |  |
| exp_13 | best combo | final candidate |  |  |  |  |  |  |  |
| exp_14 | idea 10 | per-scene test-time optimization |  |  |  |  |  |  |  |
| exp_15 | idea 11 | pretrained scene latent |  |  |  |  |  |  | chỉ chạy sau khi idea 10 có kết quả tốt |

---

## Kết luận

Hướng làm việc đúng là:
- viết rõ từng idea
- implement từng idea một
- chạy hết
- so sánh bằng metric
- sau đó mới ghép combo

Mục tiêu cuối cùng:
- lấy được kết quả cao nhất, không phải bảo vệ một hướng cố định nào
