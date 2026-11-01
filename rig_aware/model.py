import torch

from rig_aware.lie import so3_exp, so3_log, transform_points


class RigAwareJointModel(torch.nn.Module):
    def __init__(self, data, cfg, device):
        super().__init__()
        self.data = data
        self.cfg = cfg
        self.device = device
        self.ref_camera_idx = data.camera_order.index(data.reference_camera)

        dtype = torch.float64 if cfg.get("dtype") == "float64" else torch.float32
        self.dtype = dtype

        self.chunk_log_scale = torch.nn.Parameter(
            torch.as_tensor(data.log_scale_init, dtype=dtype, device=device).clone()
        )
        self.chunk_rotvec = torch.nn.Parameter(
            torch.as_tensor(data.chunk_rotvec_init, dtype=dtype, device=device).clone()
        )
        self.chunk_translation = torch.nn.Parameter(
            torch.as_tensor(data.chunk_translation_init, dtype=dtype, device=device).clone()
        )
        self.body_rotvec = torch.nn.Parameter(
            torch.as_tensor(data.body_rotvec_init, dtype=dtype, device=device).clone()
        )
        self.body_center = torch.nn.Parameter(
            torch.as_tensor(data.body_center_init, dtype=dtype, device=device).clone()
        )
        self.extrinsic_rotvec = torch.nn.Parameter(
            torch.as_tensor(data.extrinsic_rotvec_init, dtype=dtype, device=device).clone()
        )
        self.extrinsic_translation = torch.nn.Parameter(
            torch.as_tensor(data.extrinsic_translation_init, dtype=dtype, device=device).clone()
        )

        intrinsic = torch.as_tensor(data.intrinsic_init, dtype=dtype, device=device)
        fx = intrinsic[:, 0, 0].clamp_min(1e-6)
        fy = intrinsic[:, 1, 1].clamp_min(1e-6)
        self.log_fx = torch.nn.Parameter(torch.log(fx))
        self.log_fy = torch.nn.Parameter(torch.log(fy))
        self.cx = torch.nn.Parameter(intrinsic[:, 0, 2].clone())
        self.cy = torch.nn.Parameter(intrinsic[:, 1, 2].clone())
        self.register_buffer("intrinsic_prior", torch.stack((torch.log(fx), torch.log(fy), intrinsic[:, 0, 2], intrinsic[:, 1, 2]), dim=-1))
        self.register_buffer(
            "chunk_log_scale_prior", torch.as_tensor(data.log_scale_init, dtype=dtype, device=device).clone()
        )
        self.register_buffer(
            "chunk_rotvec_prior", torch.as_tensor(data.chunk_rotvec_init, dtype=dtype, device=device).clone()
        )
        self.register_buffer(
            "chunk_translation_prior",
            torch.as_tensor(data.chunk_translation_init, dtype=dtype, device=device).clone(),
        )
        self.register_buffer(
            "body_rotvec_prior",
            torch.as_tensor(data.body_rotvec_init, dtype=dtype, device=device).clone(),
        )
        self.register_buffer(
            "body_center_prior",
            torch.as_tensor(data.body_center_init, dtype=dtype, device=device).clone(),
        )
        self.register_buffer(
            "extrinsic_rotvec_prior",
            torch.as_tensor(data.extrinsic_rotvec_init, dtype=dtype, device=device).clone(),
        )
        self.register_buffer(
            "extrinsic_translation_prior",
            torch.as_tensor(data.extrinsic_translation_init, dtype=dtype, device=device).clone(),
        )

        self._register_data_tensors(data, dtype, device)
        self._register_overlap_motion_edges(data, device)
        self._register_overlap_pose_ties(data, device)

    def _register_overlap_pose_ties(self, data, device):
        """Match duplicate timestamp/camera observations in adjacent chunks."""
        by_key = {}
        for index, (chunk, time, camera) in enumerate(
            zip(data.obs_chunk, data.obs_time, data.obs_camera)
        ):
            by_key[(int(chunk), int(time), int(camera))] = int(index)
        obs_a, obs_b = [], []
        for (chunk, time, camera), index_a in by_key.items():
            index_b = by_key.get((chunk + 1, time, camera))
            if index_b is not None:
                obs_a.append(index_a)
                obs_b.append(index_b)
        self.register_buffer(
            "overlap_tie_obs_a",
            torch.as_tensor(obs_a, dtype=torch.long, device=device),
        )
        self.register_buffer(
            "overlap_tie_obs_b",
            torch.as_tensor(obs_b, dtype=torch.long, device=device),
        )

    def _register_overlap_motion_edges(self, data, device):
        """Index reference-camera motion measurements inside each raw chunk."""
        deltas = sorted(
            {
                int(delta)
                for delta in self.cfg.get("relative_pose_deltas", [1, 5, 10, 20])
                if int(delta) > 0
            }
        )
        by_chunk = {}
        for index, (chunk, time, camera) in enumerate(
            zip(data.obs_chunk, data.obs_time, data.obs_camera)
        ):
            if int(camera) == self.ref_camera_idx:
                by_chunk.setdefault(int(chunk), {})[int(time)] = int(index)
        edge_chunk, edge_a, edge_b, edge_delta = [], [], [], []
        for chunk, observations in by_chunk.items():
            for time, index_a in observations.items():
                for delta in deltas:
                    index_b = observations.get(time + delta)
                    if index_b is None:
                        continue
                    edge_chunk.append(chunk)
                    edge_a.append(index_a)
                    edge_b.append(index_b)
                    edge_delta.append(delta)
        for name, values in (
            ("overlap_motion_chunk", edge_chunk),
            ("overlap_motion_obs_a", edge_a),
            ("overlap_motion_obs_b", edge_b),
            ("overlap_motion_delta", edge_delta),
        ):
            self.register_buffer(
                name, torch.as_tensor(values, dtype=torch.long, device=device)
            )

    def _register_data_tensors(self, data, dtype, device):
        for name in (
            "obs_chunk",
            "obs_time",
            "obs_camera",
            "rig_rel_chunk",
            "rig_rel_camera",
            "point_chunk_a",
            "point_chunk_b",
            "scale_anchor_chunk_a",
            "scale_anchor_chunk_b",
            "pairwise_chunk_a",
            "pairwise_chunk_b",
            "reproj_chunk",
            "reproj_time",
            "reproj_camera",
            "loop_chunk_a",
            "loop_chunk_b",
            "pose_graph_time_a",
            "pose_graph_time_b",
            "visual_rotation_time_a",
            "visual_rotation_time_b",
            "visual_translation_time_a",
            "visual_translation_time_b",
        ):
            value = getattr(data, name, [])
            self.register_buffer(name, torch.as_tensor(value, dtype=torch.long, device=device))
        for name in (
            "obs_rotation",
            "obs_center",
            "rig_rel_ref_rotation",
            "rig_rel_ref_center",
            "rig_rel_cam_rotation",
            "rig_rel_cam_center",
            "point_a",
            "point_b",
            "point_weight",
            "scale_anchor_log_ratio",
            "scale_anchor_weight",
            "pairwise_log_scale",
            "pairwise_rotation",
            "pairwise_translation",
            "reproj_point",
            "reproj_pixel",
            "loop_log_scale",
            "loop_rotvec",
            "loop_translation",
            "pose_graph_rotation",
            "pose_graph_translation",
            "pose_graph_weight",
            "visual_rotation",
            "visual_rotation_weight",
            "visual_translation_direction",
            "visual_translation_weight",
        ):
            value = getattr(data, name, [])
            self.register_buffer(name, torch.as_tensor(value, dtype=dtype, device=device))
        self.register_buffer(
            "visual_translation_reliability",
            torch.as_tensor(
                getattr(data, "visual_translation_reliability", 1.0),
                dtype=dtype,
                device=device,
            ),
        )

    def sim3(self):
        chunk_count = self.chunk_log_scale.shape[0]
        fixed_log_scale = self.chunk_log_scale.clone()
        fixed_rotvec = self.chunk_rotvec.clone()
        fixed_translation = self.chunk_translation.clone()
        fixed_log_scale[0] = 0.0
        fixed_rotvec[0] = 0.0
        fixed_translation[0] = 0.0
        return fixed_log_scale, so3_exp(fixed_rotvec), fixed_translation

    def rig(self):
        body_rotation = so3_exp(self.body_rotvec)
        extrinsic_rotvec = self.extrinsic_rotvec.clone()
        extrinsic_translation = self.extrinsic_translation.clone()
        extrinsic_rotvec[self.ref_camera_idx] = 0.0
        extrinsic_translation[self.ref_camera_idx] = 0.0
        return body_rotation, self.body_center, so3_exp(extrinsic_rotvec), extrinsic_translation

    def intrinsics(self):
        return torch.stack((self.log_fx, self.log_fy, self.cx, self.cy), dim=-1)

    @torch.no_grad()
    def project_body_centers_from_front(self, chunk_a=None, chunk_b=None):
        """Solve the reference-camera body-center block by robust consensus."""
        log_scale, chunk_rotation, chunk_translation = self.sim3()
        mask = self.obs_camera == self.ref_camera_idx
        if chunk_a is not None:
            mask &= (self.obs_chunk == int(chunk_a)) | (self.obs_chunk == int(chunk_b))
        indices = torch.nonzero(mask, as_tuple=False).flatten()
        if indices.numel() == 0:
            return
        chunks = self.obs_chunk[indices]
        centers = (
            torch.exp(log_scale[chunks])[:, None]
            * torch.einsum(
                "nij,nj->ni", chunk_rotation[chunks], self.obs_center[indices]
            )
            + chunk_translation[chunks]
        )
        times = self.obs_time[indices]
        for time in torch.unique(times):
            values = centers[times == time]
            # The component-wise median is robust to a bad overlap-side
            # observation and is exact when only one chunk owns the timestamp.
            self.body_center[int(time)].copy_(values.median(dim=0).values)

    def robust_mean(self, squared_norm, sigma, weight=None):
        normalized = squared_norm / (sigma * sigma)
        if self.cfg.get("robust_loss", "cauchy") == "huber":
            delta = 1.0
            r = torch.sqrt(normalized + 1e-12)
            loss = torch.where(r <= delta, 0.5 * normalized, delta * (r - 0.5 * delta))
        else:
            loss = torch.log1p(normalized)
        if weight is not None:
            loss = loss * weight
            return loss.sum() / weight.sum().clamp_min(1e-12)
        return loss.mean() if loss.numel() else torch.zeros((), dtype=self.dtype, device=self.device)

    def rig_loss(self):
        log_scale, chunk_rotation, chunk_translation = self.sim3()
        body_rotation, body_center, extrinsic_rotation, extrinsic_translation = self.rig()

        cr = chunk_rotation[self.obs_chunk]
        ls = log_scale[self.obs_chunk]
        ct = chunk_translation[self.obs_chunk]
        pred_rotation = cr @ self.obs_rotation
        pred_center = torch.exp(ls)[:, None] * torch.einsum("nij,nj->ni", cr, self.obs_center) + ct

        br = body_rotation[self.obs_time]
        bc = body_center[self.obs_time]
        er = extrinsic_rotation[self.obs_camera]
        et = extrinsic_translation[self.obs_camera]
        rig_rotation = br @ er
        rig_center = bc + torch.einsum("nij,nj->ni", br, et)

        pos_sq = torch.sum((pred_center - rig_center) ** 2, dim=-1)
        rot_res = so3_log(rig_rotation.transpose(-1, -2) @ pred_rotation)
        rot_sq = torch.sum(rot_res ** 2, dim=-1)
        return {
            "rig_position": self.robust_mean(pos_sq, float(self.cfg["sigma_position"])),
            "rig_rotation": self.robust_mean(rot_sq, float(self.cfg["sigma_rotation"])),
            "rig_position_rmse": torch.sqrt(pos_sq.mean().clamp_min(0.0)),
            "rig_rotation_rmse": torch.sqrt(rot_sq.mean().clamp_min(0.0)),
        }

    def front_anchor_loss(self):
        mask = self.obs_camera == self.ref_camera_idx
        if not torch.any(mask):
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return {
                "front_position": zero,
                "front_rotation": zero,
                "front_position_rmse": zero,
                "front_rotation_rmse": zero,
            }

        log_scale, chunk_rotation, chunk_translation = self.sim3()
        body_rotation, body_center, _, _ = self.rig()
        chunk = self.obs_chunk[mask]
        time = self.obs_time[mask]
        cr = chunk_rotation[chunk]
        pred_rotation = cr @ self.obs_rotation[mask]
        pred_center = (
            torch.exp(log_scale[chunk])[:, None]
            * torch.einsum("nij,nj->ni", cr, self.obs_center[mask])
            + chunk_translation[chunk]
        )

        pos_sq = torch.sum((pred_center - body_center[time]) ** 2, dim=-1)
        rot_res = so3_log(body_rotation[time].transpose(-1, -2) @ pred_rotation)
        rot_sq = torch.sum(rot_res ** 2, dim=-1)
        return {
            "front_position": self.robust_mean(pos_sq, float(self.cfg["sigma_front_position"])),
            "front_rotation": self.robust_mean(rot_sq, float(self.cfg["sigma_front_rotation"])),
            "front_position_rmse": torch.sqrt(pos_sq.mean().clamp_min(0.0)),
            "front_rotation_rmse": torch.sqrt(rot_sq.mean().clamp_min(0.0)),
        }

    def relative_rig_loss(self):
        if self.rig_rel_chunk.numel() == 0:
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return {
                "rig_relative_position": zero,
                "rig_relative_rotation": zero,
                "rig_relative_position_rmse": zero,
                "rig_relative_rotation_rmse": zero,
            }

        log_scale, _, _ = self.sim3()
        _, _, extrinsic_rotation, extrinsic_translation = self.rig()
        observed_rotation = self.rig_rel_ref_rotation.transpose(-1, -2) @ self.rig_rel_cam_rotation
        local_delta = self.rig_rel_cam_center - self.rig_rel_ref_center
        observed_translation = (
            torch.exp(log_scale[self.rig_rel_chunk])[:, None]
            * torch.einsum("nij,nj->ni", self.rig_rel_ref_rotation.transpose(-1, -2), local_delta)
        )
        target_rotation = extrinsic_rotation[self.rig_rel_camera]
        target_translation = extrinsic_translation[self.rig_rel_camera]

        pos_sq = torch.sum((observed_translation - target_translation) ** 2, dim=-1)
        rot_res = so3_log(target_rotation.transpose(-1, -2) @ observed_rotation)
        rot_sq = torch.sum(rot_res ** 2, dim=-1)
        return {
            "rig_relative_position": self.robust_mean(
                pos_sq, float(self.cfg["sigma_relative_position"])
            ),
            "rig_relative_rotation": self.robust_mean(
                rot_sq, float(self.cfg["sigma_relative_rotation"])
            ),
            "rig_relative_position_rmse": torch.sqrt(pos_sq.mean().clamp_min(0.0)),
            "rig_relative_rotation_rmse": torch.sqrt(rot_sq.mean().clamp_min(0.0)),
        }

    def point_loss(self):
        if self.point_a.numel() == 0:
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return {"point": zero, "point_rmse": zero}
        log_scale, chunk_rotation, chunk_translation = self.sim3()
        xa = transform_points(
            self.point_a,
            log_scale[self.point_chunk_a],
            chunk_rotation[self.point_chunk_a],
            chunk_translation[self.point_chunk_a],
        )
        xb = transform_points(
            self.point_b,
            log_scale[self.point_chunk_b],
            chunk_rotation[self.point_chunk_b],
            chunk_translation[self.point_chunk_b],
        )
        sq = torch.sum((xa - xb) ** 2, dim=-1)
        weight = self.point_weight / self.point_weight.mean().clamp_min(1e-12)
        return {
            "point": self.robust_mean(sq, float(self.cfg["sigma_point"]), weight=weight),
            "point_rmse": torch.sqrt((sq * weight).sum() / weight.sum().clamp_min(1e-12)),
        }

    def reprojection_loss(self):
        if self.reproj_point.numel() == 0 or float(self.cfg["lambda_reproj"]) <= 0.0:
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return {"reprojection": zero, "reprojection_rmse": zero}

        log_scale, chunk_rotation, chunk_translation = self.sim3()
        body_rotation, body_center, extrinsic_rotation, extrinsic_translation = self.rig()
        xg = transform_points(
            self.reproj_point,
            log_scale[self.reproj_chunk],
            chunk_rotation[self.reproj_chunk],
            chunk_translation[self.reproj_chunk],
        )
        br = body_rotation[self.reproj_time]
        bc = body_center[self.reproj_time]
        er = extrinsic_rotation[self.reproj_camera]
        et = extrinsic_translation[self.reproj_camera]
        rc = br @ er
        cc = bc + torch.einsum("nij,nj->ni", br, et)
        xc = torch.einsum("nij,nj->ni", rc.transpose(-1, -2), xg - cc)
        z = xc[:, 2]
        valid = z > float(self.cfg["min_depth"])
        if not torch.any(valid):
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return {"reprojection": zero, "reprojection_rmse": zero}
        cam = self.reproj_camera[valid]
        fx = torch.exp(self.log_fx[cam])
        fy = torch.exp(self.log_fy[cam])
        u = fx * (xc[valid, 0] / z[valid]) + self.cx[cam]
        v = fy * (xc[valid, 1] / z[valid]) + self.cy[cam]
        residual = torch.stack((u, v), dim=-1) - self.reproj_pixel[valid]
        sq = torch.sum(residual ** 2, dim=-1)
        return {
            "reprojection": self.robust_mean(sq, float(self.cfg["sigma_pixel"])),
            "reprojection_rmse": torch.sqrt(sq.mean().clamp_min(0.0)),
        }

    def loop_loss(self):
        if self.loop_chunk_a.numel() == 0 or float(self.cfg["lambda_loop"]) <= 0.0:
            zero = torch.zeros((), dtype=self.dtype, device=self.device)
            return {
                "loop_translation": zero,
                "loop_rotation": zero,
                "loop_scale": zero,
                "loop_translation_rmse": zero,
                "loop_rotation_rmse": zero,
                "loop_scale_rmse": zero,
            }

        log_scale, chunk_rotation, chunk_translation = self.sim3()
        log_s_a = log_scale[self.loop_chunk_a]
        log_s_b = log_scale[self.loop_chunk_b]
        r_a = chunk_rotation[self.loop_chunk_a]
        r_b = chunk_rotation[self.loop_chunk_b]
        t_a = chunk_translation[self.loop_chunk_a]
        t_b = chunk_translation[self.loop_chunk_b]

        # Loop measurements map chunk A coordinates into chunk B coordinates.
        pred_log_scale = log_s_a - log_s_b
        pred_rotation = r_b.transpose(-1, -2) @ r_a
        pred_translation = torch.exp(-log_s_b)[:, None] * torch.einsum(
            "nij,nj->ni", r_b.transpose(-1, -2), t_a - t_b
        )

        scale_sq = (pred_log_scale - self.loop_log_scale) ** 2
        target_rotation = so3_exp(self.loop_rotvec)
        rot_res = so3_log(target_rotation.transpose(-1, -2) @ pred_rotation)
        rot_sq = torch.sum(rot_res ** 2, dim=-1)
        trans_sq = torch.sum((pred_translation - self.loop_translation) ** 2, dim=-1)
        return {
            "loop_translation": self.robust_mean(trans_sq, float(self.cfg["sigma_loop_translation"])),
            "loop_rotation": self.robust_mean(rot_sq, float(self.cfg["sigma_loop_rotation"])),
            "loop_scale": self.robust_mean(scale_sq, float(self.cfg["sigma_chunk_scale"])),
            "loop_translation_rmse": torch.sqrt(trans_sq.mean().clamp_min(0.0)),
            "loop_rotation_rmse": torch.sqrt(rot_sq.mean().clamp_min(0.0)),
            "loop_scale_rmse": torch.sqrt(scale_sq.mean().clamp_min(0.0)),
        }

    def trajectory_smoothness_loss(self):
        """Robust constant-velocity priors for per-scene body poses."""
        body_rotation, body_center, _, _ = self.rig()
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        if body_center.shape[0] < 3:
            return {
                "velocity": zero,
                "rotation_smoothness": zero,
                "velocity_rmse": zero,
                "rotation_smoothness_rmse": zero,
            }

        velocity = body_center[1:] - body_center[:-1]
        acceleration = velocity[1:] - velocity[:-1]
        translation_sq = torch.sum(acceleration ** 2, dim=-1)

        relative_rotation = body_rotation[:-1].transpose(-1, -2) @ body_rotation[1:]
        angular_acceleration = so3_log(
            relative_rotation[:-1].transpose(-1, -2) @ relative_rotation[1:]
        )
        rotation_sq = torch.sum(angular_acceleration ** 2, dim=-1)
        return {
            "velocity": self.robust_mean(
                translation_sq, float(self.cfg["sigma_velocity"])
            ),
            "rotation_smoothness": self.robust_mean(
                rotation_sq, float(self.cfg["sigma_rotation_velocity"])
            ),
            "velocity_rmse": torch.sqrt(translation_sq.mean().clamp_min(0.0)),
            "rotation_smoothness_rmse": torch.sqrt(rotation_sq.mean().clamp_min(0.0)),
        }

    def scale_smoothness_loss(self):
        """Discourage abrupt changes of absolute scale between adjacent chunks."""
        log_scale, _, _ = self.sim3()
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        if log_scale.shape[0] < 2:
            return {"scale_smoothness": zero, "scale_smoothness_rmse": zero}
        delta = log_scale[1:] - log_scale[:-1]
        squared = delta ** 2
        return {
            "scale_smoothness": self.robust_mean(
                squared, float(self.cfg["sigma_scale_smoothness"])
            ),
            "scale_smoothness_rmse": torch.sqrt(squared.mean().clamp_min(0.0)),
        }

    def pose_graph_loss(self):
        """Confidence-weighted global SE(3) constraints on the body trajectory."""
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        if self.pose_graph_time_a.numel() == 0:
            return {
                "pose_graph_translation": zero,
                "pose_graph_rotation": zero,
                "pose_graph_translation_rmse": zero,
                "pose_graph_rotation_rmse": zero,
            }

        body_rotation, body_center, _, _ = self.rig()
        rotation_a = body_rotation[self.pose_graph_time_a]
        rotation_b = body_rotation[self.pose_graph_time_b]
        center_a = body_center[self.pose_graph_time_a]
        center_b = body_center[self.pose_graph_time_b]
        predicted_rotation = rotation_a.transpose(-1, -2) @ rotation_b
        predicted_translation = torch.einsum(
            "nij,nj->ni", rotation_a.transpose(-1, -2), center_b - center_a
        )
        rotation_residual = so3_log(
            self.pose_graph_rotation.transpose(-1, -2) @ predicted_rotation
        )
        rotation_sq = torch.sum(rotation_residual ** 2, dim=-1)
        translation_sq = torch.sum(
            (predicted_translation - self.pose_graph_translation) ** 2, dim=-1
        )
        weight = self.pose_graph_weight / self.pose_graph_weight.mean().clamp_min(1e-12)
        weight_sum = weight.sum().clamp_min(1e-12)
        return {
            "pose_graph_translation": self.robust_mean(
                translation_sq, float(self.cfg["sigma_pose_graph_translation"]), weight
            ),
            "pose_graph_rotation": self.robust_mean(
                rotation_sq, float(self.cfg["sigma_pose_graph_rotation"]), weight
            ),
            "pose_graph_translation_rmse": torch.sqrt(
                (translation_sq * weight).sum() / weight_sum
            ),
            "pose_graph_rotation_rmse": torch.sqrt(
                (rotation_sq * weight).sum() / weight_sum
            ),
        }

    def relative_pose_prior_loss(self):
        """Preserve local and long-range trajectory shape around initialization."""
        body_rotation, body_center, _, _ = self.rig()
        prior_rotation = so3_exp(self.body_rotvec_prior)
        time_count = body_center.shape[0]
        configured = self.cfg.get("relative_pose_deltas", [1, 5, 10, 20])
        deltas = sorted({int(delta) for delta in configured if int(delta) > 0})
        zero = torch.zeros((), dtype=self.dtype, device=self.device)

        local_translation_losses = []
        local_rotation_losses = []
        multiscale_translation_losses = []
        multiscale_rotation_losses = []
        local_translation_sq = []
        local_rotation_sq = []
        multiscale_translation_sq = []
        multiscale_rotation_sq = []

        for delta in deltas:
            if delta >= time_count:
                continue
            optimized_displacement = body_center[delta:] - body_center[:-delta]
            prior_displacement = self.body_center_prior[delta:] - self.body_center_prior[:-delta]
            translation_sq = torch.sum(
                (optimized_displacement - prior_displacement) ** 2, dim=-1
            )

            optimized_relative = (
                body_rotation[:-delta].transpose(-1, -2) @ body_rotation[delta:]
            )
            prior_relative = (
                prior_rotation[:-delta].transpose(-1, -2) @ prior_rotation[delta:]
            )
            rotation_residual = so3_log(
                prior_relative.transpose(-1, -2) @ optimized_relative
            )
            rotation_sq = torch.sum(rotation_residual ** 2, dim=-1)

            # Longer windows accumulate more uncertainty, so their robust scale
            # grows with sqrt(delta) instead of over-constraining global shape.
            window_scale = float(delta) ** 0.5
            translation_loss = self.robust_mean(
                translation_sq,
                float(self.cfg["sigma_relative_pose_translation"]) * window_scale,
            )
            rotation_loss = self.robust_mean(
                rotation_sq,
                float(self.cfg["sigma_relative_pose_rotation"]) * window_scale,
            )
            if delta == 1:
                local_translation_losses.append(translation_loss)
                local_rotation_losses.append(rotation_loss)
                local_translation_sq.append(translation_sq)
                local_rotation_sq.append(rotation_sq)
            else:
                multiscale_translation_losses.append(translation_loss)
                multiscale_rotation_losses.append(rotation_loss)
                multiscale_translation_sq.append(translation_sq)
                multiscale_rotation_sq.append(rotation_sq)

        def mean_or_zero(values):
            return torch.stack(values).mean() if values else zero

        def rmse_or_zero(values):
            if not values:
                return zero
            return torch.sqrt(torch.cat(values).mean().clamp_min(0.0))

        return {
            "relative_pose_local_translation": mean_or_zero(local_translation_losses),
            "relative_pose_local_rotation": mean_or_zero(local_rotation_losses),
            "relative_pose_multiscale_translation": mean_or_zero(multiscale_translation_losses),
            "relative_pose_multiscale_rotation": mean_or_zero(multiscale_rotation_losses),
            "relative_pose_local_translation_rmse": rmse_or_zero(local_translation_sq),
            "relative_pose_local_rotation_rmse": rmse_or_zero(local_rotation_sq),
            "relative_pose_multiscale_translation_rmse": rmse_or_zero(multiscale_translation_sq),
            "relative_pose_multiscale_rotation_rmse": rmse_or_zero(multiscale_rotation_sq),
        }

    def visual_rotation_loss(self):
        """Robust image-derived SO(3) constraints on body-pose increments."""
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        if self.visual_rotation_time_a.numel() == 0:
            return {"visual_rotation": zero, "visual_rotation_rmse": zero}
        body_rotation, _, _, _ = self.rig()
        rotation_a = body_rotation[self.visual_rotation_time_a]
        rotation_b = body_rotation[self.visual_rotation_time_b]
        predicted = rotation_a.transpose(-1, -2) @ rotation_b
        residual = so3_log(self.visual_rotation.transpose(-1, -2) @ predicted)
        squared = torch.sum(residual ** 2, dim=-1)
        weight = self.visual_rotation_weight / self.visual_rotation_weight.mean().clamp_min(1e-12)
        return {
            "visual_rotation": self.robust_mean(
                squared, float(self.cfg["sigma_visual_rotation"]), weight
            ),
            "visual_rotation_rmse": torch.sqrt(
                (squared * weight).sum() / weight.sum().clamp_min(1e-12)
            ),
        }

    def visual_translation_loss(self):
        """Scale-free visual translation-direction factors on body centers."""
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        if self.visual_translation_time_a.numel() == 0:
            return {"visual_translation": zero, "visual_translation_rmse": zero}
        body_rotation, body_center, _, _ = self.rig()
        ra = body_rotation[self.visual_translation_time_a]
        if not self.cfg.get("visual_translation_updates_rotation", False):
            ra = ra.detach()
        delta = body_center[self.visual_translation_time_b] - body_center[self.visual_translation_time_a]
        predicted = torch.nn.functional.normalize(torch.einsum("nij,nj->ni", ra.transpose(-1, -2), delta), dim=-1)
        direction = torch.nn.functional.normalize(self.visual_translation_direction, dim=-1)
        # Cross-product residual is invariant to unknown monocular scale.
        direction_residual = torch.linalg.cross(predicted, direction, dim=-1)
        # Essential geometry does not observe metric distance. Preserve the
        # VGGT step length while allowing its direction to be corrected; this
        # prevents the visual factor from stretching/shrinking the trajectory
        # and causing ATE drift.
        prior_delta = self.body_center_prior[self.visual_translation_time_b] - self.body_center_prior[self.visual_translation_time_a]
        prior_length = torch.linalg.norm(prior_delta, dim=-1)
        current_length = torch.linalg.norm(delta, dim=-1)
        step_scale = torch.median(prior_length[prior_length > 1e-5]).clamp_min(1e-3) if torch.any(prior_length > 1e-5) else torch.as_tensor(1.0, dtype=self.dtype, device=self.device)
        length_residual = (current_length - prior_length) / step_scale
        squared = torch.sum(direction_residual ** 2, dim=-1) + 0.25 * length_residual ** 2
        weight = self.visual_translation_weight / self.visual_translation_weight.mean().clamp_min(1e-12)
        reliability = self.visual_translation_reliability.clamp(0.0, 1.0)
        return {
            "visual_translation": reliability * self.robust_mean(
                squared, float(self.cfg["sigma_pose_graph_translation"]), weight
            ),
            "visual_translation_rmse": torch.sqrt((squared * weight).sum() / weight.sum().clamp_min(1e-12)),
        }

    def overlap_window_loss(self, chunk_a, chunk_b, carry=None):
        """Coupled Sim(3), body-pose and rig loss for one overlap window.

        ``carry`` is a detached separator state produced by the preceding
        window.  It is deliberately geometric state, rather than an optimizer
        moment: the previous chunk transform, the global rig calibration, and
        body poses shared at the boundary.
        """
        zero = torch.zeros((), dtype=self.dtype, device=self.device)
        log_scale, chunk_rotation, chunk_translation = self.sim3()
        body_rotation, body_center, extrinsic_rotation, extrinsic_translation = self.rig()

        obs_mask = (self.obs_chunk == int(chunk_a)) | (self.obs_chunk == int(chunk_b))
        obs_chunk = self.obs_chunk[obs_mask]
        obs_time = self.obs_time[obs_mask]
        obs_camera = self.obs_camera[obs_mask]
        cr = chunk_rotation[obs_chunk]
        predicted_rotation = cr @ self.obs_rotation[obs_mask]
        predicted_center = (
            torch.exp(log_scale[obs_chunk])[:, None]
            * torch.einsum("nij,nj->ni", cr, self.obs_center[obs_mask])
            + chunk_translation[obs_chunk]
        )
        rig_rotation = body_rotation[obs_time] @ extrinsic_rotation[obs_camera]
        rig_center = body_center[obs_time] + torch.einsum(
            "nij,nj->ni", body_rotation[obs_time], extrinsic_translation[obs_camera]
        )
        position_sq = torch.sum((predicted_center - rig_center) ** 2, dim=-1)
        rotation_sq = torch.sum(
            so3_log(rig_rotation.transpose(-1, -2) @ predicted_rotation) ** 2,
            dim=-1,
        )
        rig_position = self.robust_mean(position_sq, float(self.cfg["sigma_position"]))
        rig_rotation_loss = self.robust_mean(rotation_sq, float(self.cfg["sigma_rotation"]))

        front_mask = obs_camera == self.ref_camera_idx
        front_position = (
            self.robust_mean(position_sq[front_mask], float(self.cfg["sigma_front_position"]))
            if torch.any(front_mask) else zero
        )
        front_rotation = (
            self.robust_mean(rotation_sq[front_mask], float(self.cfg["sigma_front_rotation"]))
            if torch.any(front_mask) else zero
        )

        # The extrinsics are one shared variable for the entire sequence.  A
        # direct relative-rig factor is important in the streaming solver:
        # without it the first window can choose a biased rig and later
        # windows only inherit that value through the separator penalty.
        relative_mask = (
            (self.rig_rel_chunk == int(chunk_a))
            | (self.rig_rel_chunk == int(chunk_b))
        )
        if torch.any(relative_mask):
            relative_chunk = self.rig_rel_chunk[relative_mask]
            relative_camera = self.rig_rel_camera[relative_mask]
            observed_relative_rotation = (
                self.rig_rel_ref_rotation[relative_mask].transpose(-1, -2)
                @ self.rig_rel_cam_rotation[relative_mask]
            )
            local_delta = (
                self.rig_rel_cam_center[relative_mask]
                - self.rig_rel_ref_center[relative_mask]
            )
            observed_relative_translation = (
                torch.exp(log_scale[relative_chunk])[:, None]
                * torch.einsum(
                    "nij,nj->ni",
                    self.rig_rel_ref_rotation[relative_mask].transpose(-1, -2),
                    local_delta,
                )
            )
            relative_position_sq = torch.sum(
                (
                    observed_relative_translation
                    - extrinsic_translation[relative_camera]
                ) ** 2,
                dim=-1,
            )
            relative_rotation_sq = torch.sum(
                so3_log(
                    extrinsic_rotation[relative_camera].transpose(-1, -2)
                    @ observed_relative_rotation
                ) ** 2,
                dim=-1,
            )
            relative_position = self.robust_mean(
                relative_position_sq, float(self.cfg["sigma_relative_position"])
            )
            relative_rotation = self.robust_mean(
                relative_rotation_sq, float(self.cfg["sigma_relative_rotation"])
            )
            relative_position_rmse = torch.sqrt(
                relative_position_sq.mean().clamp_min(0.0)
            )
            relative_rotation_rmse = torch.sqrt(
                relative_rotation_sq.mean().clamp_min(0.0)
            )
        else:
            relative_position = zero
            relative_rotation = zero
            relative_position_rmse = zero
            relative_rotation_rmse = zero

        point_mask = (
            ((self.point_chunk_a == int(chunk_a)) & (self.point_chunk_b == int(chunk_b)))
            | ((self.point_chunk_a == int(chunk_b)) & (self.point_chunk_b == int(chunk_a)))
        )
        if torch.any(point_mask):
            pa_chunk = self.point_chunk_a[point_mask]
            pb_chunk = self.point_chunk_b[point_mask]
            xa = transform_points(
                self.point_a[point_mask],
                log_scale[pa_chunk],
                chunk_rotation[pa_chunk],
                chunk_translation[pa_chunk],
            )
            xb = transform_points(
                self.point_b[point_mask],
                log_scale[pb_chunk],
                chunk_rotation[pb_chunk],
                chunk_translation[pb_chunk],
            )
            point_sq = torch.sum((xa - xb) ** 2, dim=-1)
            point_weight = self.point_weight[point_mask]
            point_weight = point_weight / point_weight.mean().clamp_min(1e-12)
            point = self.robust_mean(
                point_sq, float(self.cfg["sigma_point"]), weight=point_weight
            )
            point_rmse = torch.sqrt(
                (point_sq * point_weight).sum() / point_weight.sum().clamp_min(1e-12)
            )
        else:
            point = zero
            point_rmse = zero

        # UniSim view-to-submap tie: the same camera view predicted in both
        # chunks must map to one global pose.  Unlike dense point matching this
        # directly constrains the pose blocks that are also connected to body
        # pose and the shared rig by the bridge factors above.
        tie_mask = (
            (self.obs_chunk[self.overlap_tie_obs_a] == int(chunk_a))
            & (self.obs_chunk[self.overlap_tie_obs_b] == int(chunk_b))
        )
        if torch.any(tie_mask):
            tie_a = self.overlap_tie_obs_a[tie_mask]
            tie_b = self.overlap_tie_obs_b[tie_mask]
            tie_chunk_a = self.obs_chunk[tie_a]
            tie_chunk_b = self.obs_chunk[tie_b]
            tie_rotation_a = chunk_rotation[tie_chunk_a] @ self.obs_rotation[tie_a]
            tie_rotation_b = chunk_rotation[tie_chunk_b] @ self.obs_rotation[tie_b]
            tie_center_a = (
                torch.exp(log_scale[tie_chunk_a])[:, None]
                * torch.einsum(
                    "nij,nj->ni", chunk_rotation[tie_chunk_a], self.obs_center[tie_a]
                )
                + chunk_translation[tie_chunk_a]
            )
            tie_center_b = (
                torch.exp(log_scale[tie_chunk_b])[:, None]
                * torch.einsum(
                    "nij,nj->ni", chunk_rotation[tie_chunk_b], self.obs_center[tie_b]
                )
                + chunk_translation[tie_chunk_b]
            )
            tie_translation_sq = torch.sum((tie_center_a - tie_center_b) ** 2, dim=-1)
            tie_rotation_sq = torch.sum(
                so3_log(tie_rotation_a.transpose(-1, -2) @ tie_rotation_b) ** 2,
                dim=-1,
            )
            overlap_tie_translation = self.robust_mean(
                tie_translation_sq,
                float(self.cfg["sigma_overlap_tie_translation"]),
            )
            overlap_tie_rotation = self.robust_mean(
                tie_rotation_sq,
                float(self.cfg["sigma_overlap_tie_rotation"]),
            )
            overlap_tie_translation_rmse = torch.sqrt(
                tie_translation_sq.mean().clamp_min(0.0)
            )
            overlap_tie_rotation_rmse = torch.sqrt(
                tie_rotation_sq.mean().clamp_min(0.0)
            )
        else:
            overlap_tie_translation = zero
            overlap_tie_rotation = zero
            overlap_tie_translation_rmse = zero
            overlap_tie_rotation_rmse = zero

        # UniSim scale anchor from matching-pixel depth ratios.  Pose bridges
        # alone leave relative chunk scale weakly observable, so scale receives
        # its own one-dimensional robust residual.
        scale_anchor_mask = (
            (self.scale_anchor_chunk_a == int(chunk_a))
            & (self.scale_anchor_chunk_b == int(chunk_b))
        )
        if torch.any(scale_anchor_mask):
            scale_a = self.scale_anchor_chunk_a[scale_anchor_mask]
            scale_b = self.scale_anchor_chunk_b[scale_anchor_mask]
            scale_residual = (
                log_scale[scale_b]
                - log_scale[scale_a]
                - self.scale_anchor_log_ratio[scale_anchor_mask]
            )
            scale_sq = scale_residual ** 2
            scale_weight = self.scale_anchor_weight[scale_anchor_mask]
            scale_weight = scale_weight / scale_weight.mean().clamp_min(1e-12)
            overlap_scale_anchor = self.robust_mean(
                scale_sq,
                float(self.cfg["sigma_overlap_scale_anchor"]),
                scale_weight,
            )
            overlap_scale_anchor_rmse = torch.sqrt(
                (scale_sq * scale_weight).sum() / scale_weight.sum().clamp_min(1e-12)
            )
        else:
            overlap_scale_anchor = zero
            overlap_scale_anchor_rmse = zero

        # Robust adjacent Sim(3) measurement factor.  The measurement maps
        # chunk B into chunk A.  Both absolute chunk transforms remain live
        # variables in this same objective, together with body pose and rig.
        pairwise_mask = (
            (self.pairwise_chunk_a == int(chunk_a))
            & (self.pairwise_chunk_b == int(chunk_b))
        )
        if torch.any(pairwise_mask):
            pair_a = self.pairwise_chunk_a[pairwise_mask]
            pair_b = self.pairwise_chunk_b[pairwise_mask]
            scale_residual = (
                log_scale[pair_b]
                - log_scale[pair_a]
                - self.pairwise_log_scale[pairwise_mask]
            )
            predicted_rotation = (
                chunk_rotation[pair_a].transpose(-1, -2)
                @ chunk_rotation[pair_b]
            )
            rotation_residual = so3_log(
                self.pairwise_rotation[pairwise_mask].transpose(-1, -2)
                @ predicted_rotation
            )
            predicted_translation = torch.exp(-log_scale[pair_a])[:, None] * torch.einsum(
                "nij,nj->ni",
                chunk_rotation[pair_a].transpose(-1, -2),
                chunk_translation[pair_b] - chunk_translation[pair_a],
            )
            translation_residual = (
                predicted_translation - self.pairwise_translation[pairwise_mask]
            )
            pairwise_scale_sq = scale_residual ** 2
            pairwise_rotation_sq = torch.sum(rotation_residual ** 2, dim=-1)
            pairwise_translation_sq = torch.sum(translation_residual ** 2, dim=-1)
            pairwise_scale = self.robust_mean(
                pairwise_scale_sq, float(self.cfg["sigma_pairwise_scale"])
            )
            pairwise_rotation_loss = self.robust_mean(
                pairwise_rotation_sq, float(self.cfg["sigma_pairwise_rotation"])
            )
            pairwise_translation_loss = self.robust_mean(
                pairwise_translation_sq, float(self.cfg["sigma_pairwise_translation"])
            )
            pairwise_scale_rmse = torch.sqrt(pairwise_scale_sq.mean().clamp_min(0.0))
            pairwise_rotation_rmse = torch.sqrt(pairwise_rotation_sq.mean().clamp_min(0.0))
            pairwise_translation_rmse = torch.sqrt(pairwise_translation_sq.mean().clamp_min(0.0))
        else:
            pairwise_scale = zero
            pairwise_rotation_loss = zero
            pairwise_translation_loss = zero
            pairwise_scale_rmse = zero
            pairwise_rotation_rmse = zero
            pairwise_translation_rmse = zero

        active_time = torch.zeros(
            body_center.shape[0], dtype=torch.bool, device=self.device
        )
        active_time[torch.unique(obs_time)] = True

        # Constant-velocity priors must be part of the streaming objective,
        # not only the optional global optimizer.  Restrict triples to the
        # active pair-window so no future state leaks into the current solve.
        if body_center.shape[0] >= 3:
            smooth_mask = active_time[:-2] & active_time[1:-1] & active_time[2:]
        else:
            smooth_mask = torch.zeros(0, dtype=torch.bool, device=self.device)
        if torch.any(smooth_mask):
            velocity = body_center[1:] - body_center[:-1]
            acceleration = velocity[1:] - velocity[:-1]
            velocity_sq = torch.sum(acceleration[smooth_mask] ** 2, dim=-1)
            window_velocity = self.robust_mean(
                velocity_sq, float(self.cfg["sigma_velocity"])
            )
            window_velocity_rmse = torch.sqrt(velocity_sq.mean().clamp_min(0.0))

            body_relative_rotation = (
                body_rotation[:-1].transpose(-1, -2) @ body_rotation[1:]
            )
            angular_acceleration = so3_log(
                body_relative_rotation[:-1].transpose(-1, -2)
                @ body_relative_rotation[1:]
            )
            rotation_smooth_sq = torch.sum(
                angular_acceleration[smooth_mask] ** 2, dim=-1
            )
            window_rotation_smoothness = self.robust_mean(
                rotation_smooth_sq, float(self.cfg["sigma_rotation_velocity"])
            )
            window_rotation_smoothness_rmse = torch.sqrt(
                rotation_smooth_sq.mean().clamp_min(0.0)
            )
        else:
            window_velocity = zero
            window_velocity_rmse = zero
            window_rotation_smoothness = zero
            window_rotation_smoothness_rmse = zero

        visual_mask = (
            active_time[self.visual_rotation_time_a]
            & active_time[self.visual_rotation_time_b]
        )
        if torch.any(visual_mask):
            ra = body_rotation[self.visual_rotation_time_a[visual_mask]]
            rb = body_rotation[self.visual_rotation_time_b[visual_mask]]
            visual_residual = so3_log(
                self.visual_rotation[visual_mask].transpose(-1, -2)
                @ (ra.transpose(-1, -2) @ rb)
            )
            visual_sq = torch.sum(visual_residual ** 2, dim=-1)
            visual_weight = self.visual_rotation_weight[visual_mask]
            visual_weight = visual_weight / visual_weight.mean().clamp_min(1e-12)
            visual_rotation_loss = self.robust_mean(
                visual_sq,
                float(self.cfg["sigma_visual_rotation"]),
                visual_weight,
            )
            visual_rmse = torch.sqrt(
                (visual_sq * visual_weight).sum()
                / visual_weight.sum().clamp_min(1e-12)
            )
        else:
            visual_rotation_loss = zero
            visual_rmse = zero

        # Scale-free image translation factors belong to the same active
        # window as the raw overlap and rig bridge factors.  Keeping them in
        # this objective (instead of applying a later trajectory-only pass)
        # lets image motion correct body centers while Sim(3) scale and the
        # shared rig are still live variables.
        visual_translation_mask = (
            active_time[self.visual_translation_time_a]
            & active_time[self.visual_translation_time_b]
        )
        if torch.any(visual_translation_mask):
            visual_time_a = self.visual_translation_time_a[visual_translation_mask]
            visual_time_b = self.visual_translation_time_b[visual_translation_mask]
            visual_ra = body_rotation[visual_time_a]
            if not self.cfg.get("visual_translation_updates_rotation", False):
                visual_ra = visual_ra.detach()
            visual_delta = body_center[visual_time_b] - body_center[visual_time_a]
            visual_predicted = torch.nn.functional.normalize(
                torch.einsum(
                    "nij,nj->ni", visual_ra.transpose(-1, -2), visual_delta
                ),
                dim=-1,
            )
            visual_direction = torch.nn.functional.normalize(
                self.visual_translation_direction[visual_translation_mask], dim=-1
            )
            visual_direction_residual = torch.linalg.cross(
                visual_predicted, visual_direction, dim=-1
            )
            visual_prior_delta = (
                self.body_center_prior[visual_time_b]
                - self.body_center_prior[visual_time_a]
            )
            visual_prior_length = torch.linalg.norm(visual_prior_delta, dim=-1)
            visual_current_length = torch.linalg.norm(visual_delta, dim=-1)
            valid_visual_length = visual_prior_length > 1e-5
            visual_step_scale = (
                torch.median(visual_prior_length[valid_visual_length]).clamp_min(1e-3)
                if torch.any(valid_visual_length)
                else torch.as_tensor(1.0, dtype=self.dtype, device=self.device)
            )
            visual_length_residual = (
                visual_current_length - visual_prior_length
            ) / visual_step_scale
            visual_translation_sq = (
                torch.sum(visual_direction_residual ** 2, dim=-1)
                + 0.25 * visual_length_residual ** 2
            )
            visual_translation_weight = self.visual_translation_weight[
                visual_translation_mask
            ]
            visual_translation_weight = visual_translation_weight / (
                visual_translation_weight.mean().clamp_min(1e-12)
            )
            visual_translation_reliability = (
                self.visual_translation_reliability.clamp(0.0, 1.0)
            )
            visual_translation_loss = (
                visual_translation_reliability
                * self.robust_mean(
                    visual_translation_sq,
                    float(self.cfg["sigma_pose_graph_translation"]),
                    visual_translation_weight,
                )
            )
            visual_translation_rmse = torch.sqrt(
                (visual_translation_sq * visual_translation_weight).sum()
                / visual_translation_weight.sum().clamp_min(1e-12)
            )
        else:
            visual_translation_loss = zero
            visual_translation_rmse = zero

        # Preserve raw within-chunk motion without requiring any global Sim(3)
        # initialization.  Rotation and translation are expressed in the
        # reference-camera frame, so the unknown chunk rotation/translation
        # cancel; metric translation remains coupled to the optimized scale.
        motion_mask = (
            (self.overlap_motion_chunk == int(chunk_a))
            | (self.overlap_motion_chunk == int(chunk_b))
        )
        motion_local_translation = zero
        motion_local_rotation = zero
        motion_multiscale_translation = zero
        motion_multiscale_rotation = zero
        motion_translation_rmse = zero
        motion_rotation_rmse = zero
        if torch.any(motion_mask):
            motion_chunk = self.overlap_motion_chunk[motion_mask]
            motion_a = self.overlap_motion_obs_a[motion_mask]
            motion_b = self.overlap_motion_obs_b[motion_mask]
            motion_delta = self.overlap_motion_delta[motion_mask]
            time_a = self.obs_time[motion_a]
            time_b = self.obs_time[motion_b]

            observed_rotation_a = self.obs_rotation[motion_a]
            observed_relative_rotation = (
                observed_rotation_a.transpose(-1, -2)
                @ self.obs_rotation[motion_b]
            )
            predicted_relative_rotation = (
                body_rotation[time_a].transpose(-1, -2)
                @ body_rotation[time_b]
            )
            motion_rotation_residual = so3_log(
                observed_relative_rotation.transpose(-1, -2)
                @ predicted_relative_rotation
            )
            motion_rotation_sq = torch.sum(motion_rotation_residual ** 2, dim=-1)

            observed_delta = self.obs_center[motion_b] - self.obs_center[motion_a]
            observed_relative_translation = (
                torch.exp(log_scale[motion_chunk])[:, None]
                * torch.einsum(
                    "nij,nj->ni",
                    observed_rotation_a.transpose(-1, -2),
                    observed_delta,
                )
            )
            predicted_delta = body_center[time_b] - body_center[time_a]
            predicted_relative_translation = torch.einsum(
                "nij,nj->ni",
                body_rotation[time_a].transpose(-1, -2),
                predicted_delta,
            )
            motion_translation_sq = torch.sum(
                (predicted_relative_translation - observed_relative_translation) ** 2,
                dim=-1,
            )

            for local, prefix in ((True, "local"), (False, "multiscale")):
                scale_mask = motion_delta == 1 if local else motion_delta > 1
                if not torch.any(scale_mask):
                    continue
                window_scale = torch.sqrt(motion_delta[scale_mask].to(self.dtype))
                translation_normalized = motion_translation_sq[scale_mask] / (
                    window_scale ** 2
                )
                rotation_normalized = motion_rotation_sq[scale_mask] / (
                    window_scale ** 2
                )
                translation_loss = self.robust_mean(
                    translation_normalized,
                    float(self.cfg["sigma_relative_pose_translation"]),
                )
                rotation_loss = self.robust_mean(
                    rotation_normalized,
                    float(self.cfg["sigma_relative_pose_rotation"]),
                )
                if prefix == "local":
                    motion_local_translation = translation_loss
                    motion_local_rotation = rotation_loss
                else:
                    motion_multiscale_translation = translation_loss
                    motion_multiscale_rotation = rotation_loss
            motion_translation_rmse = torch.sqrt(
                motion_translation_sq.mean().clamp_min(0.0)
            )
            motion_rotation_rmse = torch.sqrt(
                motion_rotation_sq.mean().clamp_min(0.0)
            )

        chunk_state = zero
        rig_state = zero
        body_state = zero
        if carry is not None:
            current_chunk_rotation = chunk_rotation[int(chunk_a)]
            chunk_rotation_residual = so3_log(
                carry["chunk_rotation"].transpose(-1, -2) @ current_chunk_rotation
            )
            chunk_state = (
                (log_scale[int(chunk_a)] - carry["chunk_log_scale"]) ** 2
                + torch.sum(chunk_rotation_residual ** 2)
                + torch.sum(
                    (chunk_translation[int(chunk_a)] - carry["chunk_translation"]) ** 2
                )
            )
            rig_rotation_residual = so3_log(
                carry["extrinsic_rotation"].transpose(-1, -2) @ extrinsic_rotation
            )
            rig_state = (
                torch.sum(rig_rotation_residual ** 2, dim=-1).mean()
                + torch.sum(
                    (extrinsic_translation - carry["extrinsic_translation"]) ** 2,
                    dim=-1,
                ).mean()
            )
            boundary_time = carry["body_time"]
            if boundary_time.numel() > 0:
                body_rotation_residual = so3_log(
                    carry["body_rotation"].transpose(-1, -2)
                    @ body_rotation[boundary_time]
                )
                body_state = (
                    torch.sum(body_rotation_residual ** 2, dim=-1).mean()
                    + torch.sum(
                        (body_center[boundary_time] - carry["body_center"]) ** 2,
                        dim=-1,
                    ).mean()
                )

        total = (
            float(self.cfg["lambda_rig_position"]) * rig_position
            + float(self.cfg["lambda_rig_rotation"]) * rig_rotation_loss
            + float(self.cfg["lambda_front_position"]) * front_position
            + float(self.cfg["lambda_front_rotation"]) * front_rotation
            + float(self.cfg["lambda_relative_position"]) * relative_position
            + float(self.cfg["lambda_relative_rotation"]) * relative_rotation
            + float(self.cfg["lambda_point"]) * point
            + float(self.cfg.get("lambda_overlap_pose_tie", 0.0))
            * (overlap_tie_translation + overlap_tie_rotation)
            + float(self.cfg.get("lambda_overlap_scale_anchor", 0.0))
            * overlap_scale_anchor
            + float(self.cfg.get("lambda_pairwise_sim3", 0.0))
            * (pairwise_scale + pairwise_rotation_loss + pairwise_translation_loss)
            + float(self.cfg["lambda_visual_rotation"]) * visual_rotation_loss
            + float(self.cfg.get("lambda_visual_translation", 0.0))
            * visual_translation_loss
            + float(self.cfg.get("lambda_relative_pose_local", 0.0))
            * (motion_local_translation + motion_local_rotation)
            + float(self.cfg.get("lambda_relative_pose_multiscale", 0.0))
            * (motion_multiscale_translation + motion_multiscale_rotation)
            + float(self.cfg.get("lambda_velocity", 0.0)) * window_velocity
            + float(self.cfg.get("lambda_rotation_smoothness", 0.0))
            * window_rotation_smoothness
            + float(self.cfg.get("lambda_overlap_chunk_state", 10.0)) * chunk_state
            + float(self.cfg.get("lambda_overlap_rig_state", 5.0)) * rig_state
            + float(self.cfg.get("lambda_overlap_body_state", 2.0)) * body_state
        )
        return {
            "total": total,
            "rig_position": rig_position,
            "rig_rotation": rig_rotation_loss,
            "front_position": front_position,
            "front_rotation": front_rotation,
            "rig_relative_position": relative_position,
            "rig_relative_rotation": relative_rotation,
            "point": point,
            "overlap_tie_translation": overlap_tie_translation,
            "overlap_tie_rotation": overlap_tie_rotation,
            "overlap_scale_anchor": overlap_scale_anchor,
            "pairwise_scale": pairwise_scale,
            "pairwise_rotation": pairwise_rotation_loss,
            "pairwise_translation": pairwise_translation_loss,
            "visual_rotation": visual_rotation_loss,
            "visual_translation": visual_translation_loss,
            "overlap_motion_local_translation": motion_local_translation,
            "overlap_motion_local_rotation": motion_local_rotation,
            "overlap_motion_multiscale_translation": motion_multiscale_translation,
            "overlap_motion_multiscale_rotation": motion_multiscale_rotation,
            "velocity": window_velocity,
            "rotation_smoothness": window_rotation_smoothness,
            "chunk_state": chunk_state,
            "rig_state": rig_state,
            "body_state": body_state,
            "rig_position_rmse": torch.sqrt(position_sq.mean().clamp_min(0.0)),
            "rig_rotation_rmse": torch.sqrt(rotation_sq.mean().clamp_min(0.0)),
            "rig_relative_position_rmse": relative_position_rmse,
            "rig_relative_rotation_rmse": relative_rotation_rmse,
            "point_rmse": point_rmse,
            "overlap_tie_translation_rmse": overlap_tie_translation_rmse,
            "overlap_tie_rotation_rmse": overlap_tie_rotation_rmse,
            "overlap_scale_anchor_rmse": overlap_scale_anchor_rmse,
            "pairwise_scale_rmse": pairwise_scale_rmse,
            "pairwise_rotation_rmse": pairwise_rotation_rmse,
            "pairwise_translation_rmse": pairwise_translation_rmse,
            "visual_rotation_rmse": visual_rmse,
            "visual_translation_rmse": visual_translation_rmse,
            "overlap_motion_translation_rmse": motion_translation_rmse,
            "overlap_motion_rotation_rmse": motion_rotation_rmse,
            "velocity_rmse": window_velocity_rmse,
            "rotation_smoothness_rmse": window_rotation_smoothness_rmse,
        }

    def prior_loss(self):
        kappa = self.intrinsics()
        k_prior_sq = torch.sum((kappa - self.intrinsic_prior) ** 2, dim=-1)
        log_scale, _, chunk_translation = self.sim3()
        _, _, extrinsic_rotation, et = self.rig()
        chunk_scale_sq = (log_scale - self.chunk_log_scale_prior) ** 2
        chunk_rot_sq = torch.sum((self.chunk_rotvec - self.chunk_rotvec_prior) ** 2, dim=-1)
        chunk_trans_sq = torch.sum((chunk_translation - self.chunk_translation_prior) ** 2, dim=-1)
        body_rotation, body_center, _, _ = self.rig()
        body_rotation_prior = so3_exp(self.body_rotvec_prior)
        body_rot_res = so3_log(body_rotation_prior.transpose(-1, -2) @ body_rotation)
        body_rot_sq = torch.sum(body_rot_res ** 2, dim=-1)
        body_trans_sq = torch.sum((body_center - self.body_center_prior) ** 2, dim=-1)
        extrinsic_rotation_prior = so3_exp(self.extrinsic_rotvec_prior)
        extr_rot_res = so3_log(extrinsic_rotation_prior.transpose(-1, -2) @ extrinsic_rotation)
        extr_rot_sq = torch.sum(extr_rot_res ** 2, dim=-1) / (
            float(self.cfg["sigma_extrinsic_rotation"]) ** 2
        )
        ext_sq = torch.sum((et - self.extrinsic_translation_prior) ** 2, dim=-1) / (
            float(self.cfg["sigma_extrinsic_translation"]) ** 2
        )
        return {
            "intrinsic_prior": k_prior_sq.mean(),
            "extrinsic_prior": ext_sq.mean(),
            "extrinsic_rotation_prior": extr_rot_sq.mean(),
            "chunk_prior": (
                chunk_scale_sq / (float(self.cfg["sigma_chunk_scale"]) ** 2)
                + chunk_rot_sq / (float(self.cfg["sigma_chunk_rotation"]) ** 2)
                + chunk_trans_sq / (float(self.cfg["sigma_chunk_translation"]) ** 2)
            ).mean(),
            "body_prior": (
                body_rot_sq / (float(self.cfg["sigma_body_rotation"]) ** 2)
                + body_trans_sq / (float(self.cfg["sigma_body_translation"]) ** 2)
            ).mean(),
        }

    def forward(self):
        losses = {}
        losses.update(self.rig_loss())
        losses.update(self.front_anchor_loss())
        losses.update(self.relative_rig_loss())
        losses.update(self.point_loss())
        losses.update(self.reprojection_loss())
        losses.update(self.loop_loss())
        losses.update(self.trajectory_smoothness_loss())
        losses.update(self.scale_smoothness_loss())
        losses.update(self.pose_graph_loss())
        losses.update(self.relative_pose_prior_loss())
        losses.update(self.visual_rotation_loss())
        losses.update(self.visual_translation_loss())
        losses.update(self.prior_loss())
        total = (
            float(self.cfg["lambda_rig_position"]) * losses["rig_position"]
            + float(self.cfg["lambda_rig_rotation"]) * losses["rig_rotation"]
            + float(self.cfg["lambda_front_position"]) * losses["front_position"]
            + float(self.cfg["lambda_front_rotation"]) * losses["front_rotation"]
            + float(self.cfg["lambda_relative_position"]) * losses["rig_relative_position"]
            + float(self.cfg["lambda_relative_rotation"]) * losses["rig_relative_rotation"]
            + float(self.cfg["lambda_point"]) * losses["point"]
            + float(self.cfg["lambda_reproj"]) * losses["reprojection"]
            + float(self.cfg["lambda_loop"]) * (
                losses["loop_translation"] + losses["loop_rotation"] + losses["loop_scale"]
            )
            + float(self.cfg["lambda_chunk_prior"]) * losses["chunk_prior"]
            + float(self.cfg["lambda_body_prior"]) * losses["body_prior"]
            + float(self.cfg["lambda_velocity"]) * losses["velocity"]
            + float(self.cfg["lambda_rotation_smoothness"]) * losses["rotation_smoothness"]
            + float(self.cfg["lambda_scale_smoothness"]) * losses["scale_smoothness"]
            + float(
                self.cfg.get("lambda_pose_graph_translation", self.cfg["lambda_pose_graph"])
            ) * losses["pose_graph_translation"]
            + float(
                self.cfg.get("lambda_pose_graph_rotation", self.cfg["lambda_pose_graph"])
            ) * losses["pose_graph_rotation"]
            + float(self.cfg["lambda_relative_pose_local"]) * (
                losses["relative_pose_local_translation"]
                + losses["relative_pose_local_rotation"]
            )
            + float(self.cfg["lambda_relative_pose_multiscale"]) * (
                losses["relative_pose_multiscale_translation"]
                + losses["relative_pose_multiscale_rotation"]
            )
            + float(self.cfg["lambda_extrinsic_rotation_prior"]) * losses["extrinsic_rotation_prior"]
            + float(self.cfg["lambda_intrinsic_prior"]) * losses["intrinsic_prior"]
            + float(self.cfg["lambda_extrinsic_prior"]) * losses["extrinsic_prior"]
            + float(self.cfg["lambda_visual_rotation"]) * losses["visual_rotation"]
            + float(self.cfg.get("lambda_visual_translation", 0.0))
            * losses["visual_translation"]
        )
        losses["total"] = total
        return losses

    def rotation_objective(self, losses):
        """Rotation-only objective for the RRE-first optimization phase."""
        return (
            float(self.cfg["lambda_rig_rotation"]) * losses["rig_rotation"]
            + float(self.cfg["lambda_front_rotation"]) * losses["front_rotation"]
            + float(self.cfg["lambda_relative_rotation"])
            * losses["rig_relative_rotation"]
            + float(self.cfg["lambda_loop"]) * losses["loop_rotation"]
            + float(self.cfg["lambda_rotation_smoothness"])
            * losses["rotation_smoothness"]
            + float(
                self.cfg.get("lambda_pose_graph_rotation", self.cfg["lambda_pose_graph"])
            )
            * losses["pose_graph_rotation"]
            + float(self.cfg["lambda_relative_pose_local"])
            * losses["relative_pose_local_rotation"]
            + float(self.cfg["lambda_relative_pose_multiscale"])
            * losses["relative_pose_multiscale_rotation"]
            + float(self.cfg["lambda_visual_rotation"]) * losses["visual_rotation"]
        )

    @torch.no_grad()
    def export_numpy(self):
        log_scale, chunk_rotation, chunk_translation = self.sim3()
        body_rotation, body_center, extrinsic_rotation, extrinsic_translation = self.rig()
        intr = self.intrinsics()
        return {
            "chunk_scale": torch.exp(log_scale).detach().cpu().numpy(),
            "chunk_rotation": chunk_rotation.detach().cpu().numpy(),
            "chunk_translation": chunk_translation.detach().cpu().numpy(),
            "body_rotation": body_rotation.detach().cpu().numpy(),
            "body_center": body_center.detach().cpu().numpy(),
            "extrinsic_rotation": extrinsic_rotation.detach().cpu().numpy(),
            "extrinsic_translation": extrinsic_translation.detach().cpu().numpy(),
            "intrinsics": intr.detach().cpu().numpy(),
        }
