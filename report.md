# Báo cáo chi tiết: Tái dựng 3D và tối ưu quỹ đạo từ một bộ ảnh đa camera

## 1. Mục đích và phạm vi

Tài liệu này giải thích toàn bộ quá trình đi từ một tập ảnh được chụp đồng bộ bởi nhiều camera gắn cứng trên cùng một phương tiện đến:

- quỹ đạo 6-DoF của thân xe theo thời gian;
- pose của từng camera tại từng timestamp;
- point cloud 3D hợp nhất của cả cảnh;
- kết quả tối ưu quỹ đạo và hình học;
- các chỉ số đánh giá ATE, RTE, RRE, Accuracy, Completeness và Chamfer.

Báo cáo bám sát implementation hiện có trong repository này, đặc biệt là:

- `vggt-long-multiview-parallel.py`: đọc ảnh đa camera, chia chunk, chạy mô hình nền, align chunk, gọi optimizer và xuất kết quả;
- `rig_aware/data.py`: dựng observation, khởi tạo rig/body pose, pose graph và các correspondence;
- `rig_aware/visual_rotation.py`: trích xuất visual rotation factor từ ảnh bằng SIFT, Essential Matrix và MAGSAC;
- `rig_aware/model.py`: định nghĩa biến tối ưu và các thành phần loss;
- `rig_aware/optimizer.py`: tối ưu theo nhiều phase và chọn checkpoint;
- `scripts/refuse_pointcloud_with_refined_poses.py`: tái hợp nhất point map theo pose mới;
- `scripts/eval_pcd_traj.py` và `eval/eval_waymo.py`: đánh giá quỹ đạo và point cloud.

Điểm cần phân biệt ngay từ đầu là hệ thống có ba tầng khác nhau:

1. **Reconstruction cục bộ:** foundation model dự đoán pose, intrinsic, depth và point map trong từng chunk.
2. **Alignment toàn cục:** các chunk được đưa về một hệ tọa độ chung bằng Sim(3), có thể kèm loop closure.
3. **Rig-aware optimization:** tận dụng tính cứng của hệ nhiều camera và các ràng buộc ảnh để tối ưu body pose, camera pose và một số biến hình học.

Ground truth, `cam2world` của dataset và lidar **không được phép** tham gia khởi tạo, tuning hoặc tối ưu prediction. Chúng chỉ được đọc ở bước evaluation sau khi estimator đã hoàn tất.

---

## 2. Bài toán đầu vào và đầu ra

### 2.1. Đầu vào

Giả sử tại mỗi thời điểm \(t\), một rig có \(M\) camera chụp đồng thời:

\[
\mathcal{I}_t = \{I_{t,0}, I_{t,1}, \ldots, I_{t,M-1}\}.
\]

Toàn bộ sequence gồm \(T\) timestamp:

\[
\mathcal{I} = \{\mathcal{I}_0, \mathcal{I}_1, \ldots, \mathcal{I}_{T-1}\}.
\]

Với cấu hình Waymo hiện tại, năm camera được dùng theo đúng thứ tự:

```text
FRONT, FRONT_LEFT, FRONT_RIGHT, SIDE_LEFT, SIDE_RIGHT
```

Cấu trúc thư mục ảnh kỳ vọng:

```text
<scene>/
├── image/
│   ├── FRONT/
│   │   ├── 000000.jpg
│   │   ├── 000001.jpg
│   │   └── ...
│   ├── FRONT_LEFT/
│   ├── FRONT_RIGHT/
│   ├── SIDE_LEFT/
│   └── SIDE_RIGHT/
└── intrinsic/
    ├── FRONT.txt
    ├── FRONT_LEFT.txt
    ├── FRONT_RIGHT.txt
    ├── SIDE_LEFT.txt
    └── SIDE_RIGHT.txt
```

Tên file không nhất thiết phải là số, nhưng **stem của file phải trùng nhau giữa tất cả camera** để được xem là cùng timestamp. Ví dụ `FRONT/000123.jpg` phải có các ảnh `000123.*` tương ứng trong bốn thư mục camera còn lại.

Loader lấy giao của tập stem ở tất cả camera. Timestamp thiếu một view sẽ bị bỏ qua, nhờ đó không tạo ra một nhóm camera đồng bộ giả. Sau đó ảnh được flatten theo thứ tự:

```text
t0/FRONT, t0/FRONT_LEFT, ..., t0/SIDE_RIGHT,
t1/FRONT, t1/FRONT_LEFT, ..., t1/SIDE_RIGHT,
...
```

Thứ tự này là một invariant quan trọng. Nếu camera order lúc chạy, lúc re-fusion và lúc evaluation khác nhau, pose sẽ bị gán nhầm camera dù số lượng ma trận vẫn có vẻ hợp lệ.

### 2.2. Đầu ra chính

Một reconstruction hoàn chỉnh thường có:

```text
<output>/
├── camera_poses.txt
├── camera_poses_all_views.txt
├── camera_intrinsics.txt
├── multiview_frame_manifest.csv
├── chunk_manifest.txt
├── loop_closures.txt
├── pcd/
│   ├── 0_pcd.ply
│   ├── 1_pcd.ply
│   └── combined_pcd.ply
├── rig_aware/
│   ├── optimized_alignment.npz
│   ├── chunk_sim3.txt
│   ├── loss_history.json
│   └── diagnostics.json
└── eval_metrics.json
```

Ý nghĩa:

- `camera_poses.txt`: pose của camera dùng làm trajectory camera, thường là `FRONT`;
- `camera_poses_all_views.txt`: pose của mọi camera, flatten theo timestamp rồi theo camera order;
- `camera_intrinsics.txt`: intrinsic đã chọn/xuất;
- `combined_pcd.ply`: point cloud của các chunk đã hợp nhất;
- `optimized_alignment.npz`: toàn bộ biến rig-aware sau tối ưu;
- `loss_history.json`: lịch sử loss theo iteration và phase;
- `diagnostics.json`: số constraint, checkpoint tốt nhất và độ thay đổi của transform;
- `eval_metrics.json`: chỉ được sinh ở evaluation, chứa metric quỹ đạo và hình học.

---

## 3. Bức tranh tổng thể

```mermaid
flowchart TD
    A[Ảnh đồng bộ từ nhiều camera] --> B[Kiểm tra timestamp và camera order]
    B --> C[Flatten theo timestamp-camera]
    C --> D[Chia sequence thành các chunk chồng lấn]
    D --> E[VGGT forward trên từng chunk]
    E --> E1[Camera pose cục bộ]
    E --> E2[Intrinsic và depth]
    E --> E3[World point map cục bộ và confidence]
    E1 --> F[Ước lượng Sim3 giữa các chunk kề nhau]
    E3 --> F
    F --> G[Tích lũy thành Sim3 tuyệt đối]
    G --> H[Loop closure ở mức chunk nếu có]
    H --> I[Khởi tạo rig extrinsic và body trajectory]
    I --> J[Visual factors đa camera, đa tỉ lệ thời gian]
    J --> K[Tối ưu rotation phase]
    K --> L[Tối ưu translation phase]
    L --> M[Joint constrained phase]
    M --> N[Materialize pose mọi camera]
    N --> O[Re-fuse point maps theo pose mới nếu còn raw data]
    O --> P[Point cloud và trajectory cuối]
    P --> Q[Evaluation bằng GT, chỉ sau cùng]
```

Ở mức trực giác:

- mô hình nền cung cấp hình học và chuyển động tương đối tốt trong cửa sổ ngắn;
- overlap nối các cửa sổ ngắn thành sequence dài;
- rig cứng buộc nhiều camera tại cùng timestamp phải kể cùng một câu chuyện về pose thân xe;
- visual factor đo rotation trực tiếp từ ảnh và giảm drift xoay;
- prior và robust loss ngăn optimizer phá hỏng nghiệm tốt ban đầu;
- re-fusion làm point cloud phù hợp với camera pose mới.

---

## 4. Hệ tọa độ và ký hiệu

### 4.1. Camera-to-world pose

Repository dùng convention camera-to-world, viết tắt là C2W. Pose camera \(c\) tại thời điểm \(t\) là:

\[
T^w_{t,c} =
\begin{bmatrix}
R^w_{t,c} & C^w_{t,c}\\
0 & 1
\end{bmatrix}.
\]

Trong đó:

- \(R^w_{t,c}\in SO(3)\) quay vector từ camera frame sang world frame;
- \(C^w_{t,c}\in\mathbb{R}^3\) là tâm camera trong world frame.

Một điểm \(X^c\) trong camera frame được biến đổi thành:

\[
X^w = R^w_{t,c}X^c + C^w_{t,c}.
\]

Vì đây là C2W nên cột translation chính là camera center. Đây không phải vector \(t\) của ma trận world-to-camera thường thấy trong công thức projection.

### 4.2. Body pose và rig extrinsic

Mỗi timestamp chỉ có một body pose:

\[
T^w_{b,t}=(R^w_{b,t}, C^w_{b,t}).
\]

Mỗi camera có một extrinsic cố định theo thời gian:

\[
T^b_c=(R^b_c,t^b_c).
\]

Pose camera được dựng bởi:

\[
R^w_{t,c}=R^w_{b,t}R^b_c,
\]

\[
C^w_{t,c}=C^w_{b,t}+R^w_{b,t}t^b_c.
\]

`FRONT` được dùng làm reference camera, do đó:

\[
R^b_{\text{FRONT}}=I,\qquad t^b_{\text{FRONT}}=0.
\]

Việc cố định reference camera loại bỏ gauge freedom giữa body và extrinsic. Nếu không có gauge fixing, ta có thể quay body một lượng bất kỳ rồi quay extrinsic ngược lại mà camera pose tổng hợp không đổi.

### 4.3. Sim(3) của chunk

Mỗi chunk được foundation model tái dựng trong một frame cục bộ riêng. Sim(3) tuyệt đối của chunk \(k\) gồm scale \(s_k\), rotation \(R_k\), translation \(t_k\):

\[
X^g=s_kR_kX^k+t_k.
\]

Với camera center và camera rotation:

\[
C^g=s_kR_kC^k+t_k,
\qquad
R^g=R_kR^k_{\text{camera}}.
\]

Rotation không được nhân scale. Khi dùng ma trận đồng nhất để left-multiply pose, code chuẩn hóa block \(3\times3\) lại bằng cách chia cho \(s_k\).

Chunk 0 là gauge anchor:

\[
s_0=1,\quad R_0=I,\quad t_0=0.
\]

---

## 5. Tiền xử lý và đồng bộ ảnh

### 5.1. Xác định timestamp hợp lệ

Với mỗi thư mục camera, loader lập ánh xạ:

```text
stem -> đường dẫn ảnh
```

Sau đó lấy giao của tất cả tập stem. Chỉ những stem có đủ mọi camera được sử dụng. Các stem được sort để tạo thứ tự thời gian. Cách làm này đúng khi tên file có thứ tự từ điển trùng thứ tự thời gian, ví dụ dùng zero padding `000001`, `000002`, ...

Một lỗi phổ biến là tên `1.jpg`, `2.jpg`, `10.jpg`; sort từ điển sẽ cho `1, 10, 2`. Nên đổi tên có zero padding trước khi reconstruct.

### 5.2. Đồng nhất kích thước tensor

Ảnh từ các camera có thể có aspect ratio hoặc kích thước hơi khác nhau. Cấu hình `pad_to_largest_canvas: true` đưa ảnh lên một canvas chung trước khi batch. Padding phải được theo dõi bằng valid mask để pixel đệm không trở thành hình học giả.

### 5.3. Sky mask

Sky gần như không có depth hữu hạn đáng tin cậy và thường gây các điểm rất xa. Pipeline mặc định không tắt sky mask. Mask được dùng khi align overlap và khi lọc point cloud. Nếu bỏ sky mask, vùng trời có thể chi phối alignment do số pixel lớn dù bản thân hình học rất kém quan sát.

### 5.4. Intrinsic

Visual factor đọc intrinsic của từng camera từ:

```text
<scene>/intrinsic/<CAMERA>.txt
```

Mỗi file chứa ma trận \(3\times3\):

\[
K_c=\begin{bmatrix}
f_x&0&c_x\\
0&f_y&c_y\\
0&0&1
\end{bmatrix}.
\]

Trong rig-aware optimizer, intrinsic ban đầu là median của các intrinsic observation do model dự đoán cho từng camera. Cấu hình Waymo hiện tại đặt `optimize_intrinsic: false`, vì vậy intrinsic không được optimizer tự do thay đổi.

---

## 6. Chia sequence thành chunk

### 6.1. Tại sao phải chia chunk

Foundation model xử lý đồng thời nhiều ảnh có chi phí bộ nhớ tăng mạnh theo số token/frame. Không thể đưa một sequence dài hàng trăm hoặc hàng nghìn frame vào GPU một lần. Chunking biến bài toán dài thành nhiều bài toán cục bộ đủ nhỏ.

Cấu hình đa camera hiện tại:

```yaml
chunk_timesteps: 12
overlap_timesteps: 6
chunk_alignment_timesteps: 6
chunk_batch_size: 1
overlap_mode: continuous
```

Với năm camera:

- một chunk có \(12\times5=60\) ảnh;
- overlap có \(6\times5=30\) ảnh;
- alignment dùng đủ 30 ảnh overlap;
- stride theo thời gian là \(12-6=6\) timestamp.

Ví dụ:

```text
chunk 0: timestamp  0 ... 11
chunk 1: timestamp  6 ... 17
chunk 2: timestamp 12 ... 23
chunk 3: timestamp 18 ... 29
```

Mọi camera của một timestamp luôn được giữ cùng nhau. Không nên cấu hình `chunk_size`, `overlap` hoặc `chunk_alignment` làm cắt đôi một timestamp.

### 6.2. Vai trò của overlap

Cùng một ảnh xuất hiện trong hai chunk liền nhau, nhưng hai lần forward tạo ra hai point map và hai pose trong hai hệ tọa độ cục bộ khác nhau. Vì nội dung ảnh tương ứng trực tiếp, overlap cung cấp correspondence để ước lượng transform giữa hai hệ tọa độ.

Overlap quá ngắn làm alignment yếu. Overlap quá dài tăng compute và làm giảm bước tiến thực của mỗi chunk. Ở cấu hình 12/6, một nửa chunk được dùng làm cầu nối.

### 6.3. Manifest

Pipeline ghi:

- `chunk_manifest.txt`: danh sách global image index trong mỗi chunk và overlap;
- `multiview_frame_manifest.csv`: mapping giữa chunk, timestamp và danh sách ảnh theo camera order.

Manifest đặc biệt quan trọng đối với re-fusion: nó cho biết point map local thứ bao nhiêu tương ứng với camera nào và global timestamp nào.

---

## 7. Reconstruction cục bộ bằng foundation model

### 7.1. Forward pass

Mỗi chunk được đưa qua VGGT hoặc backbone tương thích. Đây là inference thuần túy; optimizer phía sau không backpropagate vào trọng số foundation model.

Các prediction được lưu tại:

```text
_tmp_results_unaligned/chunk_<k>.npy
```

Những trường chính gồm:

| Trường | Ý nghĩa | Vai trò phía sau |
|---|---|---|
| `extrinsic` | C2W pose cục bộ của từng ảnh | trajectory observation và rig constraint |
| `intrinsic` | camera intrinsic | projection và visual geometry |
| `depth` | depth map | optional alignment constraint |
| `depth_conf` | confidence của depth | weighting/filtering |
| `world_points` | một điểm 3D cho mỗi pixel, trong frame chunk | align chunk và tạo point cloud |
| `world_points_conf` | confidence từng điểm | robust sampling và lọc point cloud |
| `images` | ảnh tensor đã preprocess | tô màu point cloud |
| `mask` | valid/sky mask | bỏ padding, trời hoặc vùng không hợp lệ |

Tên `world_points` ở đây cần hiểu là “world frame nội bộ của chunk”, chưa phải global world frame của toàn sequence.

### 7.2. Chuyển pose encoding thành C2W

Backbone trả pose encoding. Adapter chuyển encoding thành extrinsic/intrinsic, thêm hàng đồng nhất `[0,0,0,1]`, rồi lấy inverse để lưu dưới convention camera-to-world dùng xuyên suốt pipeline.

### 7.3. Confidence

Confidence không chỉ dùng để cắt point cloud. Nó còn giúp:

- chọn các point correspondence đáng tin trong overlap;
- đặt trọng số cho observation;
- robust-average body pose từ nhiều camera;
- đặt trọng số cạnh pose graph;
- giảm ảnh hưởng của vùng texture yếu, phản xạ, trời hoặc vật chuyển động.

Confidence là độ tin cậy nội tại của prediction, không phải ground-truth error.

---

## 8. Alignment giữa các chunk bằng Sim(3)

### 8.1. Vì sao dùng Sim(3)

Một monocular reconstruction không có metric scale tuyệt đối. Hai chunk có thể cùng mô tả một cảnh nhưng khác scale, rotation và translation. Do đó cần bảy bậc tự do:

\[
\mathrm{Sim}(3)=\{s,R,t\}.
\]

SE(3) chỉ có sáu bậc tự do và phù hợp hơn khi backbone đã dự đoán metric scale ổn định. Với VGGT monocular, Sim(3) an toàn hơn cho bước ghép chunk.

### 8.2. Objective alignment overlap

Với các cặp điểm tương ứng \(x_i\) từ chunk A và \(y_i\) từ chunk B, bài toán cơ bản là:

\[
\min_{s,R,t}\sum_i w_i\|sRx_i+t-y_i\|^2.
\]

Implementation bổ sung confidence filtering, mask và có thể thêm camera-pose anchors/depth constraints. Cấu hình Waymo đặt trọng số point cloud và camera pose đều là `0.5`; camera `FRONT` được dùng làm pose anchor, trong đó translation anchor mạnh hơn rotation anchor.

### 8.3. Ngưỡng confidence hai mức

Pipeline trước tiên align với ngưỡng “loose”. Nếu mean alignment error vượt ngưỡng trigger, nó thử lại với confidence threshold nghiêm hơn. Candidate strict chỉ được chấp nhận nếu error thực sự thấp hơn. Cơ chế này tránh để một lượng lớn điểm kém chất lượng kéo lệch transform.

### 8.4. Tích lũy transform

Alignment cặp chỉ cho transform tương đối giữa chunk kề nhau. Các transform được compose để mọi chunk cùng quy chiếu về chunk 0. Sai số nhỏ ở mỗi phép compose sẽ tích lũy theo chiều dài sequence, tạo drift.

---

## 9. Loop closure ở mức chunk

Loop closure phát hiện hai vùng thời gian xa nhau nhưng quan sát lại cùng một nơi. Pipeline dùng một camera đại diện, mặc định là `FRONT`, để retrieval. Khi có loop candidate, ảnh từ hai phía được forward/aligned để tạo relative Sim(3) giữa hai chunk.

Pose graph Sim(3) khi đó có:

- cạnh tuần tự giữa chunk \(k\) và \(k+1\);
- cạnh loop giữa chunk \(i\) và \(j\), với \(|i-j|\) lớn.

Tối ưu loop phân phối sai số vòng kín trên nhiều chunk thay vì dồn toàn bộ mismatch ở điểm gặp lại. Tuy nhiên loop sai có thể phá toàn bộ reconstruction, vì vậy retrieval và geometric verification phải đủ chặt.

Đối với `overlap_mode: non_continuous`, implementation hiện tại chủ động tắt loop closure vì code loop cũ truy cập dữ liệu theo range liên tục. Đây là guardrail tránh silently align nhầm observation.

---

## 10. Khởi tạo rig-aware optimization

### 10.1. Observation camera sau Sim(3)

Mỗi observation \(o=(k,t,c)\) ban đầu nằm trong chunk frame. Sau khi có absolute Sim(3):

\[
\hat R^g_o=R_kR^k_o,
\]

\[
\hat C^g_o=s_kR_kC^k_o+t_k.
\]

Dấu mũ biểu thị đây là measurement/initialization từ VGGT và chunk alignment, chưa phải biến body pose cuối.

### 10.2. Ước lượng extrinsic ban đầu

Tại cùng chunk và cùng timestamp, lấy reference camera `r` và camera `c`. Mỗi cặp tạo một candidate:

\[
R^b_c=(\hat R^g_r)^T\hat R^g_c,
\]

\[
t^b_c=(\hat R^g_r)^T(\hat C^g_c-\hat C^g_r).
\]

Rotation candidates được average trên SO(3); translation dùng median. Median chống outlier tốt hơn mean khi một chunk/camera có pose lỗi.

### 10.3. Suy ra body pose candidate từ mỗi camera

Nếu biết extrinsic camera, mỗi observation camera suy ra một body candidate:

\[
R^w_{b,t}=R^w_{t,c}(R^b_c)^T,
\]

\[
C^w_{b,t}=C^w_{t,c}-R^w_{b,t}t^b_c.
\]

Các candidate từ nhiều camera và nhiều chunk overlap được robust-average theo confidence. Với cấu hình RRE-first hiện tại, body center dùng robust multi-camera initialization, còn body rotation có thể lấy reference-camera observation mới nhất để không làm mờ một rotation tốt bởi average của các view kém hơn.

### 10.4. Tại sao nhiều camera giúp

Các camera nhìn các hướng khác nhau nên failure mode cũng khác nhau:

- camera trước thường có vanishing point và chuyển động tiến tốt nhưng parallax ngang yếu;
- camera bên có optical flow lớn khi xe chạy, nhưng dễ bị vật thể sát xe và motion blur;
- texture hoặc ánh sáng xấu thường không xảy ra đồng thời ở mọi hướng;
- một camera bị che không nhất thiết làm mất toàn bộ pose timestamp.

Rigid rig biến sự đa dạng này thành redundancy hình học.

---

## 11. Visual rotation factor từ ảnh đa camera

Đây là thành phần quan trọng nhất của winner hiện tại.

### 11.1. Trích xuất feature độc lập cho từng camera

Mỗi ảnh được chuyển grayscale. SIFT được chạy với tối đa 5000 feature và `contrastThreshold=0.02`. Với một cặp thời gian \((t,t+\Delta)\), descriptor của cùng một camera được ghép bằng brute-force L2 và KNN với \(k=2\).

Lowe ratio test giữ match nếu:

\[
d_1 < 0.72d_2.
\]

Nếu không có tối thiểu 12 good matches, camera đó không đóng góp measurement cho cạnh này.

### 11.2. Essential Matrix và MAGSAC

Từ pixel match và intrinsic \(K_c\), code ước lượng Essential Matrix bằng `USAC_MAGSAC` với:

```text
probability = 0.999
pixel threshold = 1.0
```

`recoverPose` tách relative rotation và translation direction. Pipeline tích hợp hiện tại **chỉ dùng rotation**. Translation từ Essential Matrix chỉ có hướng, không có scale, và thường nhạy với cảnh xa hoặc chuyển động gần thuần quay; bỏ nó giúp visual factor tập trung vào đại lượng quan sát ổn định hơn.

Candidate bị loại nếu số inlier thấp hơn `min_inliers`. Waymo winner dùng 10; cấu hình NuScenes-specific dùng 20.

### 11.3. Đưa relative camera rotation về body frame

Mỗi camera đo một relative rotation \(\Delta R_c\). Với rig rotation \(R^b_c\), measurement body tương ứng được conjugate:

\[
\Delta R_b^{(c)}=R^b_c\Delta R_c(R^b_c)^T.
\]

Sau phép biến đổi này, mọi camera đều cung cấp measurement trong cùng body frame và có thể được fusion.

### 11.4. Robust rotation mean trên SO(3)

Không thể average rotation bằng cách average Euler angle độc lập. Code dùng quy trình:

1. chiếu weighted matrix mean lên SO(3) bằng SVD;
2. tính residual tangent:
   \[
   r_c=\log(\bar R^T\Delta R_b^{(c)});
   \]
3. đặt Cauchy-like weight:
   \[
   w_c=\frac{w_c^{\text{inlier}}}{1+(\|r_c\|/\sigma)^2};
   \]
4. average residual trong tangent space;
5. cập nhật \(\bar R\leftarrow\bar R\exp(\bar r)\);
6. lặp tám lần.

Camera có nhiều inlier có base weight lớn hơn. Camera lệch xa consensus bị giảm trọng số mềm thay vì cắt cứng ngay lập tức.

### 11.5. Confidence của cạnh visual

Chất lượng cạnh kết hợp ba yếu tố:

- mức agreement sau robust fusion;
- số camera thực sự hỗ trợ cạnh;
- tổng số inlier.

Sau đó weight còn được chia cho \(\sqrt{\Delta}\), vì measurement xa hơn theo thời gian thường kém chắc chắn hơn.

### 11.6. Multi-scale temporal edges

Winner dùng:

```yaml
deltas: [1, 2, 4, 8]
```

Ý nghĩa:

- \(\Delta=1\): bắt chuyển động cục bộ, dày nhưng dễ tích lũy drift;
- \(\Delta=2,4\): tạo baseline ảnh lớn hơn và giảm phụ thuộc một frame lỗi;
- \(\Delta=8\): ràng buộc hình dạng quỹ đạo ở cửa sổ dài hơn.

Các cạnh dài không thay thế cạnh ngắn; chúng tạo một pose graph đa tỉ lệ. Nếu chỉ dùng \(\Delta=1\), một bias rất nhỏ có thể vẫn cộng dồn qua hàng trăm frame.

---

## 12. Các biến được tối ưu

Model rig-aware chứa các biến:

| Nhóm | Biến | Kích thước khái niệm |
|---|---|---|
| Chunk | `chunk_log_scale` | một scalar/chunk |
| Chunk | `chunk_rotvec` | một vector Lie algebra 3D/chunk |
| Chunk | `chunk_translation` | một vector 3D/chunk |
| Body | `body_rotvec` | một vector 3D/timestamp |
| Body | `body_center` | một vector 3D/timestamp |
| Rig | `extrinsic_rotvec` | một vector 3D/camera |
| Rig | `extrinsic_translation` | một vector 3D/camera |
| Camera | `log_fx`, `log_fy`, `cx`, `cy` | bốn scalar/camera |

Rotation được parameterize bằng rotation vector và ánh xạ qua exponential map:

\[
R=\exp([\omega]_\times).
\]

Rotation residual dùng logarithm map:

\[
r_R=\log(R_{\text{target}}^TR_{\text{pred}}).
\]

Norm của \(r_R\) là góc sai khác theo radian, không phụ thuộc singularity Euler-angle như yaw/pitch/roll riêng lẻ.

Chunk đầu và reference camera luôn bị fix về identity/zero khi materialize biến, kể cả tensor tham số bên dưới có bị optimizer cập nhật. Đây là gauge fixing rõ ràng.

Cấu hình winner hiện tại còn:

- `optimize_chunk_scale: false`;
- `optimize_intrinsic: false`;
- `freeze_extrinsics_in_joint: true`.

Do đó optimizer tập trung chủ yếu vào rotation/translation của chunk và body pose, không để quá nhiều bậc tự do cùng hấp thụ một residual.

---

## 13. Các thành phần loss

### 13.1. Robust kernel

Mặc định dùng Cauchy:

\[
\rho(e^2;\sigma)=\log\left(1+\frac{e^2}{\sigma^2}\right).
\]

Nếu cấu hình Huber, residual nhỏ là quadratic còn residual lớn trở thành gần tuyến tính. Robust kernel cần thiết vì feature match, depth, pose prediction và dynamic object đều có thể tạo outlier.

### 13.2. Rig observation loss

Một observation camera có hai cách dự đoán global pose:

Từ chunk:

\[
R_o^{\text{chunk}}=R_kR_o,
\]

\[
C_o^{\text{chunk}}=s_kR_kC_o+t_k.
\]

Từ body và rig:

\[
R_o^{\text{rig}}=R_{b,t}R^b_c,
\]

\[
C_o^{\text{rig}}=C_{b,t}+R_{b,t}t^b_c.
\]

Loss buộc hai biểu diễn đồng ý:

\[
L_{\text{rig-pos}}=\rho(\|C_o^{\text{chunk}}-C_o^{\text{rig}}\|^2),
\]

\[
L_{\text{rig-rot}}=\rho(\|\log((R_o^{\text{rig}})^TR_o^{\text{chunk}})\|^2).
\]

### 13.3. Reference-camera anchor

Vì reference camera định nghĩa body frame, pose `FRONT` sau chunk transform được neo trực tiếp với body pose. Cấu hình tăng trọng số rotation của anchor này để ưu tiên RRE.

### 13.4. Relative rig loss

Ở cùng timestamp, relative pose giữa reference camera và camera khác phải bằng extrinsic cố định. Ràng buộc này không phụ thuộc body global pose nên rất hữu ích để estimate độ cứng nội tại của rig.

### 13.5. Point overlap loss

Các điểm tương ứng của hai chunk chồng lấn được transform bằng Sim(3) tương ứng:

\[
x_a^g=s_aR_ax_a+t_a,\qquad x_b^g=s_bR_bx_b+t_b.
\]

Loss:

\[
L_{\text{point}}=\rho(\|x_a^g-x_b^g\|^2),
\]

có trọng số confidence. Số point edge tối đa mặc định là 20.000 cho mỗi cặp chunk, giúp kiểm soát memory và thời gian.

### 13.6. Reprojection loss

Một point chunk được đưa ra global, rồi về camera frame bằng pose body + rig, sau đó project qua intrinsic. Residual là khoảng cách pixel với vị trí gốc. Tuy nhiên cấu hình Waymo hiện đặt `lambda_reproj: 0.0`, nên thành phần này có code hỗ trợ nhưng không tác động winner hiện tại.

### 13.7. Loop Sim(3) loss

Với loop edge giữa chunk A và B, model so khớp relative log-scale, relative rotation và relative translation dự đoán từ absolute chunk variables với measurement loop. Đây là constraint dài hạn ở mức chunk.

### 13.8. Constant-velocity prior

Với body center:

\[
v_t=C_{t+1}-C_t,
\qquad
a_t=v_{t+1}-v_t.
\]

Loss phạt \(\|a_t\|^2\), tương đương ưu tiên vận tốc thay đổi trơn. Với rotation:

\[
\Delta R_t=R_t^TR_{t+1},
\]

\[
\alpha_t=\log(\Delta R_t^T\Delta R_{t+1}),
\]

và phạt \(\|\alpha_t\|^2\). Đây là prior bậc hai, không buộc xe phải đứng yên hay đi thẳng; nó chỉ giảm giật không có bằng chứng.

### 13.9. Relative-pose prior đa tỉ lệ

Optimizer giữ hình dạng quỹ đạo gần initialization ở các delta `[1,5,10,20]`. Với delta lớn, robust scale tăng theo \(\sqrt{\Delta}\) để tránh over-constrain chuyển động dài hạn vốn có độ bất định cao hơn.

### 13.10. Pose graph từ VGGT multi-camera tracks

Mỗi camera track trong cùng chunk tạo relative body measurement ở nhiều delta. Các measurement cùng cặp thời gian được robust-fuse. Cấu hình RRE-first hiện cho translation graph weight `0.10` nhưng rotation graph weight `0.0`, vì rotation measurement này được suy ra từ chính VGGT pose và gần như đã được thỏa ở initialization; visual rotation trực tiếp từ feature ảnh mới là nguồn correction rotation chính.

### 13.11. Visual rotation loss

Với cạnh ảnh \((a,b)\), relative body rotation dự đoán là:

\[
\Delta R_{ab}^{\text{pred}}=R_{b,a}^TR_{b,b}.
\]

Residual:

\[
r_{ab}=\log((\Delta R_{ab}^{\text{visual}})^T\Delta R_{ab}^{\text{pred}}).
\]

Loss robust có confidence weight:

\[
L_{\text{visual-rot}}=
\frac{\sum_{ab}w_{ab}\rho(\|r_{ab}\|^2;\sigma_v)}{\sum_{ab}w_{ab}}.
\]

Waymo winner dùng:

```text
lambda_visual_rotation = 3.0
sigma_visual_rotation  = 0.025 rad ≈ 1.43 độ
```

### 13.12. Priors lên biến

Các prior hạn chế chunk transform, body pose, extrinsic và intrinsic đi quá xa initialization. Đây là trust region mềm: estimator được sửa lỗi có bằng chứng nhưng khó “bẻ” toàn bộ nghiệm để giảm một nhóm residual cục bộ.

### 13.13. Total objective

Tổng loss là tổng có trọng số của tất cả thành phần:

\[
L=\sum_j\lambda_jL_j.
\]

Giá trị loss không phải ATE/RRE và không dùng ground truth. Một total loss thấp hơn không đảm bảo metric evaluation thấp hơn; nó chỉ cho biết nghiệm phù hợp hơn với các measurement và prior tự giám sát đã định nghĩa.

---

## 14. Tối ưu theo nhiều phase

Winner `joint-visual-multiscale` chạy 420 iteration với Adam:

```yaml
max_iterations: 420
learning_rate: 0.008
rotation_iteration_ratio: 0.45
translation_iteration_ratio: 0.25
fine_learning_rate_scale: 0.35
translation_learning_rate_scale: 0.7
```

Số iteration xấp xỉ:

- rotation phase: \(420\times0.45=189\);
- translation phase: \(420\times0.25=105\);
- joint phase: \(420-189-105=126\).

### 14.1. Rotation phase

Chỉ `body_rotvec` được train khi visual rotation bật. Objective riêng chỉ chứa các loss liên quan rotation. Việc tách phase ngăn translation/scale che khuất tín hiệu rotation trong giai đoạn đầu.

Checkpoint tốt nhất của phase được chọn theo chính rotation objective, không phải total loss. Với `restore_phase_best: true`, optimizer quay lại nghiệm rotation tốt nhất trước khi chuyển phase.

### 14.2. Translation phase

Trainable variables là chunk translation và body center. Learning rate bằng `0.008 × 0.7 = 0.0056`. Rotation đã tìm được giữ cố định trong phase này, cho phép translation thích nghi theo orientation mới.

### 14.3. Joint phase

Rotation và translation cùng được tinh chỉnh với fine learning rate `0.008 × 0.35 = 0.0028`. Chunk scale vẫn freeze. Extrinsic cũng freeze trong joint stage của winner để tránh camera calibration hấp thụ lỗi trajectory.

### 14.4. Scheduler, clipping và early stop

- `ReduceLROnPlateau` giảm learning rate khi objective không cải thiện;
- gradient norm được clip ở 10;
- joint phase có early stopping nếu total loss không có checkpoint tốt hơn trong một khoảng patience;
- lịch sử mọi iteration được ghi vào `loss_history.json`.

### 14.5. Vì sao thứ tự phase quan trọng

Rotation sai làm hướng translation sai. Nếu tối ưu tất cả ngay từ đầu, optimizer có thể dùng translation để bù residual do rotation và rơi vào local minimum. Tìm orientation trước, rồi center, rồi mới joint thường ổn định hơn cho mục tiêu RRE-first.

---

## 15. Materialize pose camera sau tối ưu

Một lỗi thiết kế dễ mắc là optimizer có body pose tốt hơn nhưng export cuối chỉ dùng chunk Sim(3); khi đó body pose đã tối ưu bị bỏ đi.

Implementation hiện tại tránh lỗi này. Với mỗi global frame, nó tra:

- timestamp index;
- camera index theo normalized camera name;
- body rotation/center đã tối ưu;
- extrinsic rotation/translation tương ứng.

Sau đó dựng:

\[
T^w_{t,c}=
\begin{bmatrix}
R^w_{b,t}R^b_c & C^w_{b,t}+R^w_{b,t}t^b_c\\
0&1
\end{bmatrix}.
\]

Toàn bộ pose được ghi vào `camera_poses_all_views.txt`; riêng pose camera trajectory được ghi vào `camera_poses.txt`.

Như vậy, nếu có \(T\) timestamp và \(M\) camera:

- `camera_poses_all_views.txt` có \(T\times M\) dòng;
- mỗi dòng có 16 số của ma trận \(4\times4\) flatten;
- `camera_poses.txt` có \(T\) dòng.

---

## 16. Tại sao cần pose-consistent geometry re-fusion

### 16.1. Vấn đề

Point map ban đầu được foundation model tạo ra theo pose cục bộ cũ. Nếu optimizer sửa camera pose nhưng point cloud chỉ được transform bằng chunk Sim(3), ta có:

- trajectory file dùng pose mới;
- geometry bên trong point cloud vẫn phản ánh pose cũ ở mức frame;
- camera và point cloud không hoàn toàn đồng nhất.

“Pose-only” vẫn có thể cải thiện trajectory metric, nhưng chưa tận dụng hết correction cho geometry.

### 16.2. Correction cho từng frame

Gọi pose cũ của frame là \(T_{\text{old}}\), pose refined là \(T_{\text{new}}\). Correction:

\[
T_{\text{corr}}=T_{\text{new}}T_{\text{old}}^{-1}.
\]

Mỗi điểm world-map cũ được cập nhật:

\[
X_{\text{new}}=T_{\text{corr}}X_{\text{old}}.
\]

Code thực hiện chính xác phép biến đổi này cho từng camera, từng timestamp, từng chunk, sau đó áp dụng lại confidence threshold và sampling giống reconstruction gốc.

### 16.3. Dữ liệu bắt buộc

Re-fusion cần raw:

```text
_tmp_results_unaligned/chunk_<k>.npy
```

Vì mặc định `delete_temp_files: true`, muốn re-fuse phải chạy reconstruction với:

```yaml
Model:
  delete_temp_files: false
```

Đây là đánh đổi disk/memory. Raw point maps có thể rất lớn nhưng không thể tái tạo re-fusion chính xác chỉ từ `combined_pcd.ply`, vì file PLY đã mất mapping point-to-frame.

### 16.4. Duplicate trong overlap

Một timestamp overlap xuất hiện trong hai chunk, nên re-fusion có thể chứa hai prediction hình học của cùng ảnh. Đây không hẳn là duplicate byte-for-byte: hai lần forward có context khác nhau và có thể cho point map khác nhau. Có thể giữ cả hai để tăng mật độ, hoặc cần một overlap-fusion riêng để robust-select/average nếu muốn giảm ghosting.

---

## 17. Xuất point cloud

Đối với mỗi chunk:

1. lấy `world_points`;
2. loại NaN/Inf và điểm không hợp lệ;
3. áp sky/valid mask nếu có;
4. tính confidence percentile threshold;
5. lấy màu RGB từ ảnh tensor;
6. subsample theo `sample_ratio`;
7. ghi `<chunk>_pcd.ply`;
8. merge các PLY thành `combined_pcd.ply`.

Confidence threshold theo percentile giúp thích nghi với distribution confidence của từng chunk. Một ngưỡng tuyệt đối cố định dễ quá chặt ở scene khó và quá lỏng ở scene dễ.

Point cloud merge đơn thuần không phải surface fusion như TSDF. Nó là hợp tập các điểm đã lọc. Vì vậy các sai lệch pose nhỏ có thể biểu hiện thành mặt đường đôi, cạnh nhà dày hoặc ghosting.

---

## 18. Evaluation

### 18.1. Quy tắc không rò rỉ ground truth

Estimator kết thúc và ghi prediction trước. Chỉ script evaluation mới đọc:

```text
<GT>/cam2world/<CAMERA>/*.txt
```

và lidar/GT point cloud. Alignment prediction-to-GT chỉ phục vụ tính metric, không được ghi ngược vào optimizer.

### 18.2. Global alignment trước khi đo

Monocular prediction có gauge Sim(3), nên evaluation dùng Umeyama alignment trên camera centers để tìm global scale, rotation và translation. Sau đó có bước hiệu chỉnh global heading từ rotations. Cùng transform evaluation được áp cho point cloud prediction trước khi so với GT point cloud.

Không nên diễn giải bước này là estimator “biết” scale GT. Đây là protocol đánh giá để loại bỏ gauge toàn cục; drift tương đối theo thời gian vẫn còn và được đo bởi RTE/RRE.

### 18.3. ATE

Absolute Trajectory Error đo RMSE vị trí sau global alignment:

\[
\mathrm{ATE}_{\mathrm{RMSE}}=
\sqrt{\frac1T\sum_t\|C_t^{\text{pred-aligned}}-C_t^{\text{gt}}\|^2}.
\]

ATE phản ánh sai lệch vị trí toàn quỹ đạo. Nó có thể thấp dù rotation increment còn nhiễu, đặc biệt trên đoạn gần thẳng.

### 18.4. RTE

Relative Translation Error đo sai số chuyển động tịnh tiến giữa các frame/cửa sổ liên tiếp. Nó nhạy với local motion hơn ATE và ít bị một global rigid transform chi phối.

### 18.5. RRE

Relative Rotation Error đo góc giữa relative rotation dự đoán và GT:

\[
E^R_t=(\Delta R_t^{\text{gt}})^T\Delta R_t^{\text{pred}},
\]

\[
e^R_t=\|\log(E^R_t)\|.
\]

RRE RMSE:

\[
\mathrm{RRE}_{\mathrm{RMSE}}=
\sqrt{\frac1N\sum_t(e^R_t)^2}.
\]

Trong bảng kết quả của dự án, RRE được báo theo độ.

### 18.6. Accuracy, Completeness và Chamfer

Với prediction point set \(P\) và GT point set \(G\):

\[
d_{P\to G}(p)=\min_{g\in G}\|p-g\|,
\]

\[
d_{G\to P}(g)=\min_{p\in P}\|g-p\|.
\]

- Accuracy là mean khoảng cách prediction → GT;
- Completeness là mean khoảng cách GT → prediction;
- Chamfer trong code là trung bình hai chiều:
  \[
  \mathrm{Chamfer}=\frac12\operatorname{mean}(d_{P\to G})+
  \frac12\operatorname{mean}(d_{G\to P}).
  \]

Khoảng cách được clip bởi `max_error`, mặc định 10 m, để một số outlier cực xa không thống trị toàn bộ metric.

Lưu ý tên hàm có chữ `RMSE`, nhưng implementation Chamfer hiện tại lấy **mean distance**, không lấy căn của mean squared distance. Khi so sánh kết quả phải giữ đúng cùng script/protocol.

### 18.7. File metric hợp lệ

Mỗi method hợp lệ phải có `eval_metrics.json` chứa:

```json
{
  "trajectory": {
    "ATE_RMSE": 0.0,
    "RTE_RMSE": 0.0,
    "RRE_RMSE": 0.0
  },
  "pcd_after_icp": {
    "acc": 0.0,
    "comp": 0.0,
    "chamfer": 0.0
  }
}
```

---

## 19. Cấu hình winner hiện tại

Cấu hình dùng chung kế thừa `configs/multiview-waymo.yaml` và được override bởi `configs/joint-visual-multiscale.yaml`:

```yaml
Model:
  rig_aware:
    max_iterations: 420
    learning_rate: 0.008
    rotation_iteration_ratio: 0.45
    translation_iteration_ratio: 0.25
    optimization_policy: visual_constrained_joint
    restore_phase_best: true
    freeze_extrinsics_in_joint: true
    lambda_visual_rotation: 3.0
    sigma_visual_rotation: 0.025
    visual_rotation:
      enable: true
      deltas: [1, 2, 4, 8]
      min_inliers: 10
```

Waymo dataset-wide winner giữ nguyên các giá trị trên. Một candidate mạnh hơn trên development sequence (`lambda=8`, `sigma=0.010`) đã overfit khi chạy đủ bảy sequence nên bị loại.

NuScenes-specific config chỉ đổi:

```yaml
visual_rotation:
  min_inliers: 20
```

Theo tie-break, nó thắng rất nhẹ về Chamfer trong nhóm RRE gần như hòa, nhưng không nên mô tả là cải thiện vật chất so với cấu hình shared `min_inliers=10`.

---

## 20. Kết quả thực nghiệm đã xác nhận

### 20.1. Waymo development sequence

Sequence cố định: `3461811179177118163`.

| Method | ATE | RTE | RRE | Accuracy | Completeness | Chamfer |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1.82149 | 0.79154 | 0.24163 | 0.86662 | 1.19155 | 1.02909 |
| Joint visual, rotation only | 1.82149 | 0.79451 | 0.14278 | 0.89045 | 1.23137 | 1.06091 |
| Joint visual, fixed rotation | 1.72520 | 0.69354 | 0.14275 | 0.88891 | 1.24067 | 1.06479 |
| Joint visual, constrained | 1.60850 | 0.68721 | 0.09803 | 0.84516 | 1.19117 | 1.01817 |
| Joint visual, multiscale | **1.56980** | **0.68707** | **0.08103** | 0.84558 | **1.18846** | **1.01702** |

Kết luận chính: rotation-only giảm RRE mạnh nhưng geometry giảm nhẹ; constrained joint optimization cho translation thích nghi theo rotation mới và lấy lại/cải thiện ATE, RTE và Chamfer.

### 20.2. Bảy Waymo sequence

Với `joint-visual-multiscale`:

- mean ATE: `0.62267 → 0.56965`, giảm 8.52%;
- mean RTE: `0.27390 → 0.25649`, giảm 6.36%;
- mean RRE: `0.15099 → 0.08549`, giảm 43.38%;
- mean Chamfer: `0.54820 → 0.54624`, giảm 0.36%;
- RRE cải thiện trên 7/7 sequence;
- mọi sequence vượt qua luật không regression quá 10%.

### 20.3. NuScenes gate

Cấu hình Waymo winner được mang sang NuScenes mà không retune trước gate:

- mean ATE: `0.85568 → 0.83412`, giảm 2.52%;
- mean RTE: `0.32422 → 0.31364`, giảm 3.26%;
- mean RRE: `0.20948 → 0.14736`, giảm 29.66%;
- mean Chamfer: `0.89665 → 0.87872`, giảm 2.00%;
- RRE cải thiện trên 7/7 scene.

Do mean NuScenes RRE không regression mà còn cải thiện rõ, method đủ điều kiện làm shared default.

### 20.4. Hiệu quả của geometry re-fusion

Trên Waymo development sequence:

| Variant | ATE | RTE | RRE | Accuracy | Completeness | Chamfer |
|---|---:|---:|---:|---:|---:|---:|
| Fresh baseline | 1.82149 | 0.79154 | 0.24163 | 0.86662 | 1.19155 | 1.02909 |
| Visual pose only | 1.82149 | 0.80996 | 0.19599 | 0.79516 | 1.17002 | 0.98259 |
| Visual pose + re-fusion | 1.82149 | 0.80996 | 0.19599 | 0.72250 | 1.03629 | 0.87940 |

Re-fusion không đổi trajectory metric vì pose không đổi. Nó giảm Chamfer thêm 10.50% so với pose-only, chứng minh geometry phải được biến đổi nhất quán theo pose correction.

### 20.5. Các thế hệ phương pháp và sự khác nhau

Các tên method trong lịch sử thí nghiệm không chỉ là các bộ hyperparameter khác nhau; chúng đại diện cho những mức tích hợp khác nhau:

| Thế hệ | Cách hoạt động | Hạn chế/chủ đích |
|---|---|---|
| `baseline` | Sequential/loop Sim(3) và rig-aware export hiện có | Mốc so sánh bắt buộc |
| `body-pose-export` | Xuất body pose đã tối ưu thay vì bỏ chúng khi ghi camera pose | Sửa đúng luồng dữ liệu nhưng tự nó không tạo evidence rotation mới |
| `multicam-rotation-consensus` | Fusion các relative rotation từ pose prediction của nhiều camera | Gain nhỏ vì measurement vẫn có nguồn gốc từ chính VGGT pose |
| `adaptive-rotation-prior` | Prior bậc hai mạnh hơn ở vùng consensus yếu | Là regularizer, không thay thế measurement ảnh độc lập |
| `visual-consensus-0.50` | Hậu xử lý pose bằng SIFT/MAGSAC consensus rồi integrate rotation | Giảm RRE rõ, nhưng correction chưa nằm trong joint objective |
| `joint-visual-multiscale` | Đưa visual measurement trực tiếp thành factor ở delta 1, 2, 4, 8; tối ưu rotation, translation rồi joint | Winner hiện tại; pose và các ràng buộc cùng được giải trong một optimizer |

`visual-consensus-0.50` dùng strength cố định để trộn correction với VGGT FRONT rotation increments. Nó rất hữu ích để chứng minh visual evidence có giá trị, nhưng post-hoc rotation replacement có thể làm translation và geometry mất nhất quán. Phiên bản integrated giải quyết vấn đề này bằng cách để translation phase và joint phase phản ứng với rotation mới.

Hai thí nghiệm chưa thể đánh giá đầy đủ từ frozen output cũ cũng cần được ghi nhận:

- overlap SO(3) fusion cần raw duplicate chunk poses, nhưng run cũ đã xóa temporary data do `delete_temp_files: true`;
- best-rotation-checkpoint cũ không thể tái lập chỉ từ loss scalar vì optimizer state/checkpoint trung gian không được giữ.

Đây là các failure/limitation được ghi lại, không phải kết quả âm bị bỏ khỏi báo cáo.

---

## 21. Quy tắc chọn method và chống overfit

Protocol của repository:

1. chạy baseline;
2. thử từng thay đổi độc lập theo thứ tự đã quy định;
3. chỉ ghép các thay đổi đã thành công riêng lẻ;
4. chọn theo RRE thấp nhất;
5. loại candidate nếu ATE, RTE hoặc Chamfer tệ hơn baseline quá 10%;
6. nếu RRE chênh không quá 0.01 độ, chọn Chamfer thấp hơn, rồi ATE thấp hơn;
7. chỉ sau khi chốt đúng một Waymo winner mới chạy NuScenes gate.

Quy tắc này giải quyết một vấn đề quan trọng: hyperparameter có thể thắng một development sequence nhưng thua mean toàn dataset. Candidate `lambda=8, sigma=0.010` là ví dụ thực tế: thắng development nhưng bị loại sau bảy Waymo sequence.

---

## 22. Cách chạy thực tế

### 22.1. Reconstruction + integrated optimization trên một Waymo scene

```bash
/home/dal812658/work/env/vggt-long/bin/python \
  vggt-long-multiview-parallel.py \
  --image_dir data/waymo/3461811179177118163/image \
  --config configs/joint-visual-multiscale-waymo-tuned.yaml \
  --camera_order FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT \
  --loop_camera FRONT \
  --traj_camera FRONT \
  --save_dir exps/waymo-multiview/my-run/3461811179177118163
```

### 22.2. Evaluation

```bash
/home/dal812658/work/env/vggt-long/bin/python \
  eval/eval_waymo.py \
  --GT data/waymo/3461811179177118163 \
  --pred exps/waymo-multiview/my-run/3461811179177118163 \
  --report_dir exps/waymo-multiview/my-run/3461811179177118163 \
  --config configs/joint-visual-multiscale-waymo-tuned.yaml \
  --camera_order FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT \
  --traj_camera FRONT \
  --eval_pcd \
  --eval_traj
```

### 22.3. Batch benchmark

```bash
bash scripts/run_joint_visual_benchmark.sh \
  waymo \
  configs/joint-visual-multiscale-waymo-tuned.yaml \
  exps/waymo-multiview/joint-visual-multiscale \
  3461811179177118163
```

Script tự bỏ qua scene đã có `eval_metrics.json`, giúp resume batch an toàn.

### 22.4. Chuẩn bị cho re-fusion

Tạo một config kế thừa winner và giữ raw prediction:

```yaml
inherit_from: "configs/joint-visual-multiscale-waymo-tuned.yaml"

Model:
  delete_temp_files: false
```

Sau reconstruction, chạy:

```bash
/home/dal812658/work/env/vggt-long/bin/python \
  scripts/refuse_pointcloud_with_refined_poses.py \
  --source <reconstruction-co-raw-chunks> \
  --refined <thu-muc-chua-camera_poses_all_views.txt> \
  --output <thu-muc-output-refusion> \
  --config <config-da-dung> \
  --camera-order FRONT,FRONT_LEFT,FRONT_RIGHT,SIDE_LEFT,SIDE_RIGHT
```

Sau đó copy hoặc đảm bảo pose refined nằm trong output re-fusion trước khi evaluation, vì script re-fusion chủ yếu sinh lại `pcd/combined_pcd.ply` và `refusion.json`.

---

## 23. Kiểm tra tính đúng đắn theo từng tầng

### 23.1. Input

- tất cả camera folder tồn tại;
- cùng số timestamp sau phép giao stem;
- filename sort đúng thời gian;
- camera order giống config;
- intrinsic đúng resolution ảnh dùng cho feature matching;
- không trộn camera đã undistort với intrinsic chưa hiệu chỉnh.

### 23.2. Chunking

- `chunk_size`, `overlap`, `chunk_alignment` chia hết cho số camera;
- `chunk_alignment <= overlap`;
- manifest cho thấy overlap đúng timestamp;
- chunk cuối không bị mapping local/global lệch.

### 23.3. Local prediction

- không có NaN/Inf bất thường trong pose;
- rotation block gần trực chuẩn và determinant dương;
- depth dương ở vùng hợp lệ;
- confidence distribution không sụp về một hằng số;
- sky/padding mask cùng shape với point map.

### 23.4. Sim(3) alignment

- scale dương;
- rotation determinant gần +1;
- overlap error sau align thấp hơn trước align;
- không có scale jump cực lớn giữa chunk;
- strict retry chỉ được nhận khi thực sự giảm error.

### 23.5. Rig-aware optimization

- số observation xấp xỉ tổng số ảnh qua các chunk, kể cả duplicate overlap;
- reference extrinsic chính xác là identity/zero;
- visual diagnostics có support cho từng delta;
- loss không NaN;
- body rotation delta không nhảy phi vật lý;
- checkpoint rotation phase được restore;
- số dòng all-view pose bằng `T × M`.

### 23.6. Re-fusion

- raw chunk `.npy` còn tồn tại;
- manifest khớp số local point maps;
- refined pose count khớp `T × M`;
- dùng đúng camera order;
- confidence/sampling giống baseline để so sánh công bằng.

### 23.7. Evaluation

- evaluation dùng đúng trajectory camera;
- GT và prediction có cùng số frame;
- cùng `max_error`, camera set và point-cloud protocol giữa methods;
- `eval_metrics.json` có đủ sáu metric;
- estimator logs không hề đọc thư mục `cam2world` hoặc lidar trước evaluation.

---

## 24. Failure modes và cách chẩn đoán

### 24.1. Không có common timestamp

Nguyên nhân thường là quy tắc đặt tên khác nhau giữa camera. Hãy chuẩn hóa stem thay vì chỉ kiểm tra số file.

### 24.2. RRE tốt nhưng Chamfer xấu

Các khả năng:

- mới đổi pose nhưng chưa re-fuse point map;
- rotation correction quá mạnh làm translation chưa thích nghi;
- feature match bám vật thể chuyển động;
- point cloud vẫn chứa duplicate/ghosting trong overlap;
- confidence filtering khác baseline.

### 24.3. ATE không đổi dù RRE giảm mạnh

ATE đo camera center sau global alignment, còn RRE đo local orientation increment. Có thể cải thiện rotation mà không đổi center. Đây không phải mâu thuẫn.

### 24.4. Translation xấu sau visual rotation

Khi orientation đổi, cùng một vector dịch chuyển trong local/body frame cho hướng global khác. Cần translation phase hoặc constrained joint phase; không nên chỉ overwrite rotation rồi kỳ vọng center tự nhất quán.

### 24.5. Visual factor ít hoặc bằng 0

Kiểm tra:

- đường dẫn ảnh và intrinsic;
- texture ảnh;
- motion blur;
- exposure giữa frame;
- `min_inliers` quá cao;
- camera có distortion mạnh nhưng chưa undistort;
- delta quá dài khiến overlap thị giác biến mất.

### 24.6. Một camera kéo sai consensus

Robust SO(3) averaging giảm ảnh hưởng angular outlier. Tuy nhiên nếu đa số camera đều sai theo cùng một vật thể chuyển động, consensus vẫn có thể sai. Cần xem agreement, số camera support, tổng inlier và residual từng camera.

### 24.7. Point cloud có bề mặt đôi

Thường do pose lệch ở overlap, raw point map từ hai context khác nhau hoặc chưa fusion duplicate. Re-fusion sửa pose consistency nhưng không tự average hai prediction hình học khác nhau.

### 24.8. Disk đầy

`delete_temp_files: false` giữ raw point maps và có thể tiêu tốn dung lượng lớn. Chỉ bật cho run cần re-fusion/ablation; sau khi xác minh và lưu artifact cần thiết mới xóa có chủ đích.

### 24.9. Loss giảm nhưng metric tăng

Loss là self-supervised surrogate. Có thể trọng số một constraint quá cao, measurement có systematic bias hoặc prior không phù hợp scene. Vì vậy selection bắt buộc dựa trên evaluation protocol cố định, không chọn bằng training loss.

---

## 25. Diễn giải bản chất tối ưu

Toàn pipeline có thể được hiểu như một factor graph:

- **node chunk:** \(s_k,R_k,t_k\);
- **node body:** \(R_{b,t},C_{b,t}\);
- **node calibration:** \(R^b_c,t^b_c,K_c\);
- **factor overlap:** point map của hai chunk phải trùng nhau;
- **factor rig:** camera observation phải bằng body pose compose extrinsic;
- **factor reference:** camera chuẩn neo body frame;
- **factor loop:** hai chunk xa nhau phải thỏa relative Sim(3);
- **factor motion:** vận tốc và angular velocity biến đổi trơn;
- **factor visual:** relative body rotation phải khớp Essential Matrix consensus;
- **factor prior:** nghiệm không rời initialization quá xa nếu thiếu bằng chứng.

Tối ưu không “tạo lại 3D từ đầu”. Nó điều chỉnh các biến pose/transform để nhiều nguồn evidence vốn hơi mâu thuẫn trở nên nhất quán nhất có thể. Hình học dày vẫn đến từ point map của foundation model; optimizer chủ yếu sửa cách đặt các point map đó vào không gian chung.

---

## 26. Những điều method không làm

- Không fine-tune trọng số VGGT.
- Không dùng GT pose hoặc lidar để khởi tạo/tối ưu.
- Không giả định mỗi camera có trajectory độc lập; các camera gắn vào một body chung.
- Không lấy trung bình Euler angle.
- Không dùng translation scale-free từ Essential Matrix làm metric translation.
- Không bảo đảm `combined_pcd.ply` là mesh hoặc surface kín.
- Không tự giữ raw point maps nếu `delete_temp_files: true`.
- Không bảo đảm winner trên một development scene sẽ thắng toàn dataset; vì vậy có dataset-wide gate.

---

## 27. Tóm tắt luồng dữ liệu bằng một ví dụ

Giả sử có 100 timestamp và 5 camera:

1. Loader tìm được 100 stem chung, tạo 500 image entries.
2. Với chunk 12, overlap 6, các chunk tiến 6 timestamp một lần.
3. Mỗi chunk gồm tối đa 60 ảnh và sinh 60 pose cục bộ cùng 60 point maps.
4. Mỗi cặp chunk kề dùng 30 ảnh overlap để estimate Sim(3).
5. Các Sim(3) tương đối được compose về frame chunk 0.
6. Với mỗi timestamp, các camera/chunk observation suy ra nhiều body pose candidate.
7. Extrinsic rig được estimate từ relative pose đồng thời.
8. SIFT/MAGSAC tạo relative rotation ở delta 1, 2, 4 và 8; các camera được fusion trong body frame.
9. Rotation phase sửa 100 body rotations.
10. Translation phase sửa 100 body centers và chunk translations.
11. Joint phase tinh chỉnh có ràng buộc.
12. 100 body pose × 5 extrinsic tạo lại 500 camera poses.
13. Nếu re-fusion, từng pixel-point của từng local frame được chuyển từ pose cũ sang pose mới.
14. Các điểm đủ confidence được merge thành point cloud cuối.
15. Evaluation lấy 100 pose `FRONT`, align global với GT rồi tính ATE/RTE/RRE; point cloud dùng cùng evaluation transform để tính Accuracy/Completeness/Chamfer.

---

## 28. Kết luận

Tái dựng đa camera dài không chỉ là đưa tất cả ảnh vào một mô hình 3D. Một hệ thống đáng tin cần giải quyết đồng thời bốn mức nhất quán:

1. **Trong một ảnh:** depth/point map phải hợp lý và có confidence.
2. **Trong một chunk:** pose và hình học nhiều frame phải chung một local frame.
3. **Giữa các chunk:** overlap và loop closure phải đưa chúng về cùng global frame, kể cả scale.
4. **Giữa các camera và thời gian:** mọi camera phải tuân theo một rigid body trajectory, còn relative rotation phải phù hợp với evidence trực tiếp từ ảnh.

Implementation hiện tại đạt kết quả tốt nhất khi kết hợp Sim(3) chunk alignment với rig-aware staged optimization và visual rotation factors đa camera, đa tỉ lệ `[1,2,4,8]`. Thành phần này giảm mean RRE 43.38% trên bảy Waymo sequence và 29.66% trên bảy NuScenes scene, đồng thời không làm các metric còn lại vi phạm ngưỡng regression. Khi raw point maps còn được lưu, pose-consistent re-fusion là bước hoàn thiện cần thiết để correction quỹ đạo thực sự đi vào geometry cuối.
