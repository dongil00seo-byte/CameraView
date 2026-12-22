"""SVD/PCA basis decomposition for 2D asymmetric PSFs and fast FFT spatially-varying convolution.

Implements PRD v3.0 FR-1.4, FR-3.2, and §4:
    PSF(x, y) ≈ sum_{k=1}^K w_k(x, y) * B_k
where B_k are orthogonal 2D basis kernels and w_k(x, y) are smoothly interpolated spatial weight maps.
Automatically selects K (within [min_k, max_k]) to retain >= 99.5% cumulative PSF energy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator


@dataclass
class SvdPsfDecomposition:
    """Compressed representation of a 2D field-varying asymmetric PSF array."""

    basis: np.ndarray  # (K, Kpsf, Kpsf) float32
    weights_grid: np.ndarray  # (K, ny, nx) float32
    singular_values: np.ndarray  # (M,) float32
    energy_ratio: float  # cumulative energy retained by K components
    num_components: int


def decompose_psf_grid_svd(
    psf_grid: np.ndarray,
    valid_mask: np.ndarray | None = None,
    min_k: int = 8,
    max_k: int = 24,
    energy_threshold: float = 0.995,
) -> SvdPsfDecomposition:
    """Decompose a 2D asymmetric PSF grid (ny, nx, Kpsf, Kpsf) via SVD.

    Args:
        psf_grid: Array of shape (ny, nx, Kpsf, Kpsf) with each PSF normalized to sum=1.
        valid_mask: Optional boolean mask (ny, nx) of valid fields.
        min_k: Minimum basis count.
        max_k: Maximum basis count.
        energy_threshold: Target cumulative Frobenius energy (default 0.995 = 99.5%).
    """
    ny, nx, kh, kw = psf_grid.shape
    n_fields = ny * nx
    flat_psf = psf_grid.reshape(n_fields, kh * kw).astype(np.float64)

    if valid_mask is not None:
        v_flat = valid_mask.ravel()
        fit_matrix = flat_psf[v_flat] if np.any(v_flat) else flat_psf
    else:
        fit_matrix = flat_psf

    # Economy SVD: fit_matrix = U @ diag(S) @ Vt
    _, s_vals, vt = np.linalg.svd(fit_matrix, full_matrices=False)
    energy = np.cumsum(s_vals ** 2) / max(float(np.sum(s_vals ** 2)), 1e-15)

    # Choose K satisfying energy_threshold within [min_k, max_k]
    k_needed = int(np.searchsorted(energy, energy_threshold)) + 1
    k_eff = max(min(min_k, len(s_vals)), min(k_needed, max_k, len(s_vals)))
    retained = float(energy[k_eff - 1])

    basis_flat = vt[:k_eff]  # (K, kh*kw)
    # Project ALL fields (including border) onto the orthonormal basis
    weights = flat_psf @ basis_flat.T  # (n_fields, K)

    basis = basis_flat.reshape(k_eff, kh, kw).astype(np.float32)
    weights_grid = weights.T.reshape(k_eff, ny, nx).astype(np.float32)

    return SvdPsfDecomposition(
        basis=basis,
        weights_grid=weights_grid,
        singular_values=s_vals.astype(np.float32),
        energy_ratio=retained,
        num_components=k_eff,
    )


def interpolate_svd_weights_to_sensor(
    weights_grid: np.ndarray,
    distorted_x_mm: np.ndarray,
    distorted_y_mm: np.ndarray,
    valid_mask: np.ndarray,
    sensor_width_px: int,
    sensor_height_px: int,
    pixel_pitch_um: float,
) -> np.ndarray:
    """Interpolate sparse 2D field SVD weights (K, ny, nx) to sensor resolution (K, H, W)."""
    k_num = weights_grid.shape[0]
    pitch_mm = pixel_pitch_um * 1e-3
    h, w = sensor_height_px, sensor_width_px

    valid = valid_mask & np.isfinite(distorted_x_mm) & np.isfinite(distorted_y_mm)
    dist_u = distorted_x_mm[valid] / pitch_mm + (w - 1) * 0.5
    dist_v = -distorted_y_mm[valid] / pitch_mm + (h - 1) * 0.5
    pts = np.column_stack([dist_u, dist_v])

    gu, gv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    query = np.column_stack([gu.ravel(), gv.ravel()])

    # Interpolate all K channels simultaneously using vectorized LinearNDInterpolator
    vals = weights_grid[:, valid].T  # (N_valid, K)
    lin_interp = LinearNDInterpolator(pts, vals)
    near_interp = NearestNDInterpolator(pts, vals)

    dense = lin_interp(query)  # (H*W, K)
    nan_rows = np.any(np.isnan(dense), axis=1)
    if np.any(nan_rows):
        dense[nan_rows] = near_interp(query[nan_rows])

    return dense.T.reshape(k_num, h, w).astype(np.float32)


class FastSvdPsfConvolver:
    """Precomputed FFT spatially-varying PSF convolver (GPU PyTorch optional, fast SciPy FFT default)."""

    def __init__(
        self,
        svd_basis: np.ndarray,
        svd_weights_dense: np.ndarray,
        use_torch_if_available: bool = True,
    ) -> None:
        self.basis = np.asarray(svd_basis, dtype=np.float32)  # (K, Kh, Kw)
        self.weights = np.asarray(svd_weights_dense, dtype=np.float32)  # (K, H, W)
        self.k_num, self.kh, self.kw = self.basis.shape
        _, self.h, self.w = self.weights.shape

        # Precompute per-pixel DC normalization factor: sum_k w_k(x,y) * sum(B_k)
        basis_sums = np.sum(self.basis, axis=(1, 2), dtype=np.float64)  # (K,)
        dc = np.tensordot(basis_sums, self.weights, axes=([0], [0]))  # (H, W)
        self.inv_dc = (1.0 / np.where(np.abs(dc) > 1e-4, dc, 1.0)).astype(np.float32)

        # FFT padded size for linear convolution without circular wrap-around
        self.pad_y = self.kh // 2
        self.pad_x = self.kw // 2
        self.fft_h = next_fast_len(self.h + self.kh - 1)
        self.fft_w = next_fast_len(self.w + self.kw - 1)

        # Precompute rfft2 of every zero-centered basis kernel (shifted so center is at [0,0])
        basis_fft_list = []
        for k in range(self.k_num):
            padded = np.zeros((self.fft_h, self.fft_w), dtype=np.float32)
            padded[: self.kh, : self.kw] = self.basis[k]
            padded = np.roll(padded, (-self.pad_y, -self.pad_x), axis=(0, 1))
            basis_fft_list.append(rfft2(padded))
        self._basis_fft = np.stack(basis_fft_list, axis=0)  # (K, fft_h, fft_w//2+1)

        self._torch = None
        self._device = None
        if use_torch_if_available:
            try:
                import torch

                if torch.cuda.is_available():
                    self._torch = torch
                    self._device = torch.device("cuda")
                    self._basis_fft_t = torch.from_numpy(self._basis_fft).to(self._device)
                    self._weights_t = torch.from_numpy(self.weights).to(self._device)
                    self._inv_dc_t = torch.from_numpy(self.inv_dc).to(self._device)
            except ImportError:
                pass

    def convolve(self, image: np.ndarray) -> np.ndarray:
        """Apply spatially-varying asymmetric PSF convolution to a 2D float32 image (H, W)."""
        img = np.asarray(image, dtype=np.float32)
        if img.shape != (self.h, self.w):
            raise ValueError(f"Expected image shape {(self.h, self.w)}, got {img.shape}")

        if self._torch is not None:
            return self._convolve_torch(img)

        # Reflect-pad image to eliminate dark border artifacts during FFT convolution
        padded = np.zeros((self.fft_h, self.fft_w), dtype=np.float32)
        padded[: self.h, : self.w] = img
        # Replicate edges into pad zone
        if self.fft_h > self.h:
            padded[self.h :, : self.w] = img[-1:, :]
        if self.fft_w > self.w:
            padded[:, self.w :] = padded[:, self.w - 1 : self.w]

        img_fft = rfft2(padded)  # (fft_h, fft_w//2+1)
        # Single batched inverse FFT over all K basis components
        conv_stack = irfft2(img_fft[None, :, :] * self._basis_fft, s=(self.fft_h, self.fft_w))
        conv_crop = conv_stack[:, : self.h, : self.w]
        out = np.einsum("khw,khw->hw", self.weights, conv_crop, optimize=True)
        out = np.maximum(out * self.inv_dc, 0.0)
        return out.astype(np.float32)

    def _convolve_torch(self, img: np.ndarray) -> np.ndarray:
        torch = self._torch
        t_img = torch.from_numpy(img).to(self._device)
        padded = torch.zeros((self.fft_h, self.fft_w), dtype=torch.float32, device=self._device)
        padded[: self.h, : self.w] = t_img
        if self.fft_h > self.h:
            padded[self.h :, : self.w] = t_img[-1:, :]
        if self.fft_w > self.w:
            padded[:, self.w :] = padded[:, self.w - 1 : self.w]

        img_fft = torch.fft.rfft2(padded)
        conv_stack = torch.fft.irfft2(img_fft.unsqueeze(0) * self._basis_fft_t, s=(self.fft_h, self.fft_w))
        conv_crop = conv_stack[:, : self.h, : self.w]
        out = torch.sum(self._weights_t * conv_crop, dim=0) * self._inv_dc_t
        return torch.clamp(out, min=0.0).cpu().numpy()
