"""损失函数：JEPA 潜空间预测 + 需求正则（SIGReg）+ 供给正则（SADL）。

SADL（arXiv:2611.21596）核心公式（与本文件一一对应）：
    e_U  = max(||U||_F^2 / (N d_U), eps)                      (式2)
    F_exc(U) = log det(I + gamma * Sigma_U / e_U) / (m_U * log(1 + gamma*d_U/m_U))
    F_tr(H,Z) = mean_i log(1 + gamma*s_i^2) / log(1 + gamma)   （s_i 为白化互协方差的奇异值）
    F_reg(Z)  = clip(1 - D(Z)/D(0), 0, 1)
    q = sqrt(q_reg * q_exc),  k = min(k_exc, k_tr)
    S = [log(q+eps) - log(k+eps)]_+^2                          （供需缺口，仅在供给不足时生效）
    L = L_task + lambda_D * D(Z) + lambda_S * S
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def latent_predict_loss(pred, target, padding_mask=None, beta: float = 1.0):
    """预测潜变量与目标潜变量之间的平滑 L1（对异常值比 MSE 稳），可选 beta 缩放。"""
    loss = F.smooth_l1_loss(pred, target, beta=beta, reduction="none").mean(-1)
    if padding_mask is not None:
        valid = (~padding_mask).float()
        return (loss * valid).sum() / valid.sum().clamp_min(1.0)
    return loss.mean()


def sigreg(z: torch.Tensor, num_slices: int = 128, t_scale: float = 1.0,
           generator: torch.Generator | None = None):
    """SIGReg / 各向同性高斯正则（LeJEPA）。

    做法：随机单位方向投影 → 经验特征函数与 N(0,1) 特征函数在多个频率点上比对。
    这正是 SADL 论文中的四种 Demand Regularizer 之一（D_SIG），也是默认使用的那个。
    """
    if z.shape[0] < 4:
        return z.sum() * 0.0
    n, d = z.shape
    a = torch.randn(num_slices, d, device=z.device, dtype=z.dtype, generator=generator)
    a = F.normalize(a, dim=-1)
    proj = z @ a.t()                                   # (N, S)
    t = (torch.rand(num_slices, device=z.device, dtype=z.dtype, generator=generator)
         * 2.0 + 0.05) * t_scale                       # 频率采样
    ang = proj * t.unsqueeze(0)
    ecf_re = torch.cos(ang).mean(0)
    ecf_im = torch.sin(ang).mean(0)
    target_re = torch.exp(-0.5 * t * t)
    return ((ecf_re - target_re) ** 2 + ecf_im ** 2).mean()


def _prep(u: torch.Tensor, max_samples: int | None = None):
    if u.dim() == 3:
        u = u.reshape(-1, u.shape[-1])
    if max_samples is not None and u.shape[0] > max_samples:
        idx = torch.randperm(u.shape[0], device=u.device)[:max_samples]
        u = u[idx]
    return u.float()


def excitation(u: torch.Tensor, gamma: float = 1.0, eps: float = 1e-8,
               max_samples: int | None = None):
    """F_exc(U) ∈ [0,1]：同时惩罚"批次共享分量过大"和"谱过度集中"。可微。

    数值实现：先把 U 归一化到单位 RMS（F_exc 在能量地板不激活时对整体缩放不变），
    再用特征值形式 log det(I+γΣ/e)=Σlog(1+γλ_i/e) 代替矩阵行列式，避免病态矩阵求逆。
    """
    u = _prep(u, max_samples)
    n, d = u.shape
    m = min(d, n - 1)
    if m < 1:
        return u.sum() * 0.0
    u = u - u.mean(0, keepdim=True)
    rms = torch.sqrt(torch.clamp((u * u).mean(), min=eps))
    uh = u / rms                      # 单位 RMS，等价于除以 sqrt(e_U)
    sigma = uh.t() @ uh / n
    sigma = torch.nan_to_num(sigma, nan=0.0, posinf=0.0, neginf=0.0)
    w = torch.linalg.eigvalsh(0.5 * (sigma + sigma.t()))
    w = torch.clamp(w, min=0.0)
    logdet = torch.log1p(gamma * w).sum()
    denom = m * math.log(1.0 + gamma * d / m)
    if not torch.isfinite(logdet):
        return u.sum() * 0.0
    return torch.clamp(logdet / denom, 0.0, 1.0)


def _inv_sqrt(mat: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mat = torch.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    w, v = torch.linalg.eigh(mat)
    scale = torch.clamp(w.max().abs(), min=1.0)
    w = torch.clamp(w, min=eps * scale)
    out = v @ torch.diag(w.rsqrt()) @ v.t()
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def transmission(h: torch.Tensor, z: torch.Tensor, rho: float = 1e-3,
                 gamma: float = 1.0, eps: float = 1e-6, max_samples: int | None = None):
    """F_tr(H, sg(Z)) ∈ [0,1]：H 的样本间差异有多少真正传到下游 Z（正则化典型相关）。"""
    h, z = _prep(h, max_samples), _prep(z, max_samples)
    n, dh = h.shape
    dz = z.shape[1]
    m = min(dh, dz, n - 1)
    if m < 1 or n < 4:
        return h.sum() * 0.0 + z.sum() * 0.0
    hc = h - h.mean(0, keepdim=True)
    zc = z - z.mean(0, keepdim=True)
    hc = hc / torch.sqrt(torch.clamp((hc * hc).mean(), min=eps))
    zc = zc / torch.sqrt(torch.clamp((zc * zc).mean(), min=eps))
    sig_h = hc.t() @ hc / n
    sig_z = zc.t() @ zc / n
    sig_hz = hc.t() @ zc / n
    tau_h = torch.clamp(torch.diagonal(sig_h).mean(), min=eps)
    tau_z = torch.clamp(torch.diagonal(sig_z).mean(), min=eps)
    eye_h = torch.eye(dh, device=h.device, dtype=h.dtype)
    eye_z = torch.eye(dz, device=z.device, dtype=z.dtype)
    a_h = _inv_sqrt(sig_h + rho * tau_h * eye_h)
    a_z = _inv_sqrt(sig_z + rho * tau_z * eye_z)
    k = a_h @ sig_hz @ a_z
    k = torch.nan_to_num(k, nan=0.0, posinf=0.0, neginf=0.0)
    s = torch.linalg.svdvals(k)
    if not torch.isfinite(s).all():
        return h.sum() * 0.0 + z.sum() * 0.0
    if s.numel() < m:
        s = torch.cat([s, torch.zeros(m - s.numel(), device=s.device, dtype=s.dtype)])
    s = s[:m]
    score = torch.log1p(gamma * s * s) / math.log(1.0 + gamma)
    return torch.clamp(score.mean(), 0.0, 1.0)


def demand_value(z_flat: torch.Tensor) -> torch.Tensor:
    """D(0)：形状对齐的全零输入下的正则值（SADL 式6 的归一化基准）。"""
    zeros = torch.zeros_like(z_flat)
    return sigreg(zeros).detach()


def sadl_supply_loss(h_enc: torch.Tensor, z_flat: torch.Tensor, d_z: torch.Tensor,
                     reg_max_samples: int = 256, eps: float = 1e-4):
    """返回 (S, 诊断字典)。S 为供需缺口平方，仅在 k < q 时产生梯度。"""
    zeros_d = demand_value(z_flat).clamp_min(eps)
    q_reg = torch.clamp(1.0 - d_z.detach() / zeros_d, 0.0, 1.0)
    q_exc = excitation(z_flat.detach(), max_samples=reg_max_samples)
    q = torch.sqrt(torch.clamp(q_reg * q_exc, min=0.0)).detach()
    # 供给统计需要 H 与 Z 逐行对齐（同一批样本）
    n = min(h_enc.shape[0], z_flat.shape[0])
    n = min(n, reg_max_samples)
    if n < 4:
        return h_enc.sum() * 0.0, {"q": float(q), "k": 0.0, "k_exc": 0.0, "k_tr": 0.0,
                                   "q_reg": float(q_reg), "q_exc": float(q_exc), "sadl": 0.0}
    idx = torch.randperm(min(h_enc.shape[0], z_flat.shape[0]), device=h_enc.device)[:n]
    h_s, z_s = h_enc[idx], z_flat[idx].detach()
    k_exc = excitation(h_s, max_samples=None)
    k_tr = transmission(h_s, z_s, max_samples=None)
    k = torch.minimum(k_exc, k_tr)
    gap = torch.clamp(torch.log(q + eps) - torch.log(k + eps), min=0.0)
    s = gap * gap
    diag = {"q": float(q), "q_reg": float(q_reg), "q_exc": float(q_exc),
            "k": float(k.detach()), "k_exc": float(k_exc.detach()),
            "k_tr": float(k_tr.detach()), "sadl": float(s.detach())}
    return s, diag
