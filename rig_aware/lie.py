import torch


def skew(v):
    """Return skew-symmetric matrices for vectors with shape (..., 3)."""
    zero = torch.zeros_like(v[..., 0])
    return torch.stack(
        (
            torch.stack((zero, -v[..., 2], v[..., 1]), dim=-1),
            torch.stack((v[..., 2], zero, -v[..., 0]), dim=-1),
            torch.stack((-v[..., 1], v[..., 0], zero), dim=-1),
        ),
        dim=-2,
    )


def so3_exp(rotvec, eps=1e-8):
    """SO(3) exponential map. rotvec has shape (..., 3)."""
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True)
    k = skew(rotvec)
    k2 = k @ k
    theta2 = theta * theta
    small = theta < 1e-4
    a = torch.where(
        small,
        1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0,
        torch.sin(theta) / torch.clamp(theta, min=eps),
    )
    b = torch.where(
        small,
        0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
        (1.0 - torch.cos(theta)) / torch.clamp(theta2, min=eps),
    )
    eye = torch.eye(3, dtype=rotvec.dtype, device=rotvec.device)
    eye = eye.expand(rotvec.shape[:-1] + (3, 3))
    return eye + a[..., None] * k + b[..., None] * k2


def so3_log(rotation, eps=1e-7):
    """SO(3) logarithm map. rotation has shape (..., 3, 3)."""
    trace = rotation[..., 0, 0] + rotation[..., 1, 1] + rotation[..., 2, 2]
    cos_theta = torch.clamp((trace - 1.0) * 0.5, -1.0 + eps, 1.0 - eps)
    theta = torch.acos(cos_theta)
    vee = torch.stack(
        (
            rotation[..., 2, 1] - rotation[..., 1, 2],
            rotation[..., 0, 2] - rotation[..., 2, 0],
            rotation[..., 1, 0] - rotation[..., 0, 1],
        ),
        dim=-1,
    )
    scale = theta / (2.0 * torch.sin(theta).clamp_min(eps))
    small = theta < 1e-4
    scale = torch.where(small, 0.5 + theta * theta / 12.0, scale)
    return scale[..., None] * vee


def transform_points(points, log_scale, rotation, translation):
    scale = torch.exp(log_scale)
    if rotation.dim() == 2:
        rotated = points @ rotation.transpose(-1, -2)
    else:
        rotated = torch.einsum("...ij,...j->...i", rotation, points)
    return scale[..., None] * rotated + translation
