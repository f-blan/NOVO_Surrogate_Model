import torch
import numpy as np
from consts.misc import T_EDGES, R_EDGES, E_EDGES
from argparse import Namespace
from sklearn.preprocessing import QuantileTransformer
from scipy.interpolate import griddata
import math

SQRT2 = math.sqrt(2.0)

def shift_and_concatenate(
    x: torch.Tensor, n_shifts: int, forward_shift: bool
) -> torch.Tensor:
    ret = [x]
    for i in range(1, n_shifts):
        ret.append(torch.roll(x, shifts=-i if forward_shift else i, dims=0))
    return torch.cat(ret, dim=1)


def window_around_mean_E(x: torch.Tensor, N: int) -> torch.Tensor:
    """
    Given x of shape [B, C, H, E, W], compute for each batch‐sample b the mean
    position along dim E (weighted by intensity), then extract N elements
    centered on that position (zero‐padding at the borders). Returns a tensor
    of shape [B, C, H, N, W].

    Args:
        x:  input tensor, shape [B, C, H, E, W]
        N:  number of E‐positions to keep in the output window

    Returns:
        Tensor of shape [B, C, H, N, W].
    """
    """
    Given x of shape [B, C, H, E, W], compute for each (b, c) the weighted mean
    along E (weights = sum over H,W), then extract an N-length window around that
    mean index (zero-padding at the borders). Returns [B, C, H, N, W].

    Args:
        x: input tensor, shape [B, C, H, E, W]
        N: window size along E

    Returns:
        Tensor of shape [B, C, H, N, W].
    """
    B, C, H, E, W = x.shape

    # 1) Compute per-(B,C) weights along E
    weights = x.sum(dim=(2, 4))  # [B, C, E]
    denom = weights.sum(dim=2).clamp(min=1)  # avoid div-by-zero → [B, C]

    # 2) Weighted mean along E → [B, C]
    positions = torch.arange(E, device=x.device, dtype=x.dtype).view(1, 1, E)
    mean_pos = (weights * positions).sum(dim=2) / denom
    mean_idx = mean_pos.round().long().clamp(0, E - 1)  # integer in [0, E-1]

    # 3) How much padding on each side
    left_pad = (N - 1) // 2
    right_pad = N - left_pad - 1
    E_pad = E + left_pad + right_pad

    # 4) Zero-pad E dimension by hand
    x_pad = x.new_zeros(B, C, H, E_pad, W)
    x_pad[:, :, :, left_pad : left_pad + E, :] = x

    # 5) Build an index tensor of shape [B, C, H, N, W]
    #    for gathering the window around each mean_idx[b,c].
    offsets = torch.arange(N, device=x.device).view(1, 1, N)  # [1,1,N]
    idx_2d = mean_idx.unsqueeze(2) + offsets  # [B,C,N]
    idx = idx_2d.view(B, C, 1, N, 1).expand(B, C, H, N, W)  # [B,C,H,N,W]

    # 6) Gather along the padded E dimension (dim=3)
    out = torch.gather(x_pad, dim=3, index=idx)  # [B,C,H,N,W]
    return out


def mean_std_positions(x: torch.Tensor, bin_strat: str) -> torch.Tensor:
    B, C, H, E, W = x.shape
    device, dtype = x.device, x.dtype

    # convert edges to tensors and check lengths
    edges_H = torch.as_tensor(R_EDGES[bin_strat], device=device, dtype=dtype)
    edges_E = torch.as_tensor(E_EDGES[bin_strat], device=device, dtype=dtype)
    edges_W = torch.as_tensor(T_EDGES[bin_strat], device=device, dtype=dtype)

    if len(edges_E) != E+1:
        bin_strat=f'{bin_strat}resized_'
        edges_E = torch.as_tensor(E_EDGES[bin_strat], device=device, dtype=dtype)

    # compute bin centers
    centers_H = (edges_H[:-1] + edges_H[1:]) / 2  # [H]
    centers_E = (edges_E[:-1] + edges_E[1:]) / 2  # [E]
    centers_W = (edges_W[:-1] + edges_W[1:]) / 2  # [W]

    # total weight per (b, c)
    total = x.sum(dim=(2, 3, 4)).clamp_min(1)  # [B, C]

    # --- H dimension ---
    w_H = x.sum(dim=(3, 4))  # [B, C, H]
    coordsH = centers_H.view(1, 1, H)  # [1, 1, H]
    mean_H = (w_H * coordsH).sum(dim=2) / total  # [B, C]
    var_H = (w_H * (coordsH - mean_H.unsqueeze(2)) ** 2).sum(dim=2) / total
    std_H = torch.sqrt(var_H)  # [B, C]

    # --- E dimension ---
    w_E = x.sum(dim=(2, 4))  # [B, C, E]
    coordsE = centers_E.view(1, 1, E)  # [1, 1, E]
    mean_E = (w_E * coordsE).sum(dim=2) / total  # [B, C]
    var_E = (w_E * (coordsE - mean_E.unsqueeze(2)) ** 2).sum(dim=2) / total
    std_E = torch.sqrt(var_E)  # [B, C]

    # --- W dimension ---
    w_W = x.sum(dim=(2, 3))  # [B, C, W]
    coordsW = centers_W.view(1, 1, W)  # [1, 1, W]
    mean_W = (w_W * coordsW).sum(dim=2) / total  # [B, C]
    var_W = (w_W * (coordsW - mean_W.unsqueeze(2)) ** 2).sum(dim=2) / total
    std_W = torch.sqrt(var_W)  # [B, C]

    # stack into [B, C, 3]
    means = torch.stack([mean_H, mean_E, mean_W], dim=2)
    stds = torch.stack([std_H, std_E, std_W], dim=2)
    return means, stds


def compute_mean_energy(
    x: torch.Tensor, e_dim: torch.Tensor, keep_channels: bool = True
) -> torch.Tensor:
    if keep_channels:
        e_pdf = x.permute(1, 3, 0, 2, 4).flatten(2).sum(2)
    else:
        e_pdf = x.permute(0, 3, 1, 2, 4).flatten(2).sum(2)
    e_pdf = e_pdf / e_pdf.sum(1)[:, None]
    return (e_pdf * e_dim).sum(1).unsqueeze(1)


def int_dilate(
    dilate_mode: str,
    s: torch.Tensor,
    quantiler: QuantileTransformer,
    s_min: float = 0,
    s_max: float = 1,
    eps: float = 10e-6,
) -> torch.Tensor:
    transforms = {
        "none": lambda y: y,
        "log": lambda y: -torch.log((y - s_min).clamp(min=eps) / (s_max - s_min)),
        "neglog": lambda y: -torch.log1p(-y.clamp(max=1 - eps, min=eps)),
        "logit": lambda y: torch.log(y / (1 - y.clamp(max=1 - eps, min=eps))),
        "arcsin": lambda y: 2
        / torch.pi
        * torch.arcsin(torch.sqrt(y.clamp(max=1 - eps, min=eps))),
        "quantile": lambda y: torch.tensor(quantiler.transform(y.reshape(-1, 1))),
    }
    T = transforms[dilate_mode]
    return T(s)


def int_compress(
    dilate_mode: str,
    s: torch.Tensor,
    quantiler: QuantileTransformer,
    s_min: float = 0,
    s_max: float = 1,
    eps: float = 10e-6,
) -> torch.Tensor:
    inv_transforms = {
        "none": lambda y: y,
        "log": lambda y: s_min + torch.exp(-y) * (s_max - s_min),
        "neglog": lambda y: 1.0 - torch.exp(-y),
        "logit": lambda y: 1.0 / (1.0 + torch.exp(-y)),
        "arcsin": lambda y: torch.sin(0.5 * torch.pi * y.clamp(min=eps, max=1 - eps))
        ** 2,
        "quantile": lambda y: torch.tensor(
            quantiler.inverse_transform(y.reshape(-1, 1))
        ),
    }
    T = inv_transforms[dilate_mode]
    return T(s)


def distribute_1D_prob_mass(
    x: torch.Tensor,
    t_edges: torch.Tensor,
    reg_edges: torch.Tensor,
    areal: bool = True,
    weighted_average: bool = False,
) -> torch.Tensor:
    ret = torch.zeros((len(reg_edges) - 1, x.shape[1]))
    if weighted_average == True:
        weights = torch.zeros(reg_edges.shape)

    for i in range(len(t_edges) - 1):
        te_0 = t_edges[i]
        te_1 = t_edges[i + 1]
        if areal == False:
            t_factor = te_1 - te_0
        else:
            t_factor = torch.pi * ((te_1**2) - (te_0**2))
        for j in range(len(reg_edges) - 1):
            re_0 = reg_edges[j]
            re_1 = reg_edges[j + 1]
            overlap_low = max(te_0, re_0)
            overlap_high = min(te_1, re_1)

            if overlap_high > overlap_low:
                if areal == False:
                    frac = (overlap_high - overlap_low) / t_factor
                else:
                    frac = torch.pi * (overlap_high**2 - overlap_low**2) / t_factor

                if weighted_average == False:
                    ret[j, :] += x[i, :] * frac
                else:
                    ret[j, :] = (ret[j, :] * weights[j] + x[i, :] * frac) / (
                        frac + weights[j]
                    )
                    weights[j] += frac

    return ret


def _simple_redistribute(
    x: torch.Tensor, starting_edges: torch.Tensor, target_edges: torch.Tensor
):
    cur_bin_start = 1
    cur_bin_target = 1
    ret = torch.zeros_like(torch.tensor(target_edges))
    target_widths = target_edges[1] - target_edges[0]

    while (
        cur_bin_start <= len(starting_edges)
        and cur_bin_target <= len(target_edges)
        and x[cur_bin_start:].sum() > 0.00001 * x.sum()
    ):
        if starting_edges[cur_bin_start] <= target_edges[cur_bin_target]:
            ret[cur_bin_target - 1] += x[cur_bin_start - 1]
            cur_bin_start += 1
        else:
            n_to_distribute = 0
            while (
                cur_bin_target + n_to_distribute < len(target_edges)
                and starting_edges[cur_bin_start]
                > target_edges[cur_bin_target + n_to_distribute]
            ):
                n_to_distribute += 1
            left_bound = starting_edges[cur_bin_start - 1]
            right_bound = starting_edges[cur_bin_start]
            first_intersection = target_edges[cur_bin_target]
            over_bound = target_edges[cur_bin_target + n_to_distribute]
            over_bound_reached = target_edges[cur_bin_target + n_to_distribute - 1]

            init_weight = (first_intersection - left_bound) / (right_bound - left_bound)
            ending_weight = (right_bound - over_bound_reached) / (
                right_bound - left_bound
            )
            middle_weight = (over_bound_reached - first_intersection) / (
                right_bound - left_bound
            )

            ret[cur_bin_target - 1] += x[cur_bin_start] * init_weight
            ret[cur_bin_target + n_to_distribute - 1] += (
                x[cur_bin_start] * ending_weight
            )

            ret[cur_bin_target : cur_bin_target + n_to_distribute - 1] += (
                x[cur_bin_start] * middle_weight / (n_to_distribute - 1)
            )
            assert (
                x[cur_bin_start] * init_weight
                + x[cur_bin_start] * ending_weight
                + x[cur_bin_start] * middle_weight
                - x[cur_bin_start]
            ) < 0.001 * x[cur_bin_start]

            cur_bin_target += n_to_distribute
            cur_bin_start += 1
            if cur_bin_target + n_to_distribute >= len(target_edges):
                break

    return ret

def radial_to_xy(radial_pdf: torch.Tensor):
    """
    Convert an array of shape (N, M) (each row is a 1D PDF over M radial bins)
    into a shape (N, 2M, 2M) array where each depth-slice is the corresponding
    PDF in 2D (x,y), uniformly distributed over angles.

    Parameters
    ----------
    radial_pdf : np.ndarray, shape (N, M)
        radial_pdf[n, k] is the probability mass for radius-bin k at depth n.
        We assume each row radial_pdf[n] sums to 1 over k=0..M-1.

    Returns
    -------
    xy_pdf : np.ndarray, shape (N, 2M, 2M)
        xy_pdf[n, i, j] is the probability assigned to the cell at (i,j) in the
        2D grid corresponding to depth n.  Each 2D slice sums to 1.
    """
    # Check input
    radial_pdf = np.array(radial_pdf)

    if radial_pdf.ndim != 2:
        raise ValueError("Input must have shape (N, M).")
    N, M = radial_pdf.shape
    size = 2 * M  # the 2D grid will be size×size

    # 1) Build coordinate arrays (centered at 0).
    # We'll treat bin centers as x = i - M + 0.5, i=0..(2M-1). Same for y.
    coords = np.arange(size) - M + 0.5  # array of length 2M
    x_grid = coords.reshape(1, size)  # shape (1, 2M)
    y_grid = coords.reshape(size, 1)  # shape (2M, 1)

    # 2) Compute radius at each grid point (i,j):
    #      r[i,j] = sqrt(x^2 + y^2)
    r = np.sqrt(x_grid**2 + y_grid**2)  # shape (2M, 2M)

    # 3) Assign each cell to a radial‐bin index k = floor(r).
    #    If floor(r) >= M, it's outside our radial range → we treat those as zero later.
    bin_idx = np.floor(r).astype(int)  # shape (2M, 2M), values 0..∞
    # Create a “safe” version so we can index arrays without going out of bounds:
    safe_bin_idx = bin_idx.copy()
    safe_bin_idx[safe_bin_idx >= M] = 0  # temporarily map any out‐of‐range idx to 0

    # 4) Count how many cells fall into each bin k = 0..M-1:
    #    ring_counts[k] = # of (i,j) with floor(r[i,j]) == k
    ring_counts = np.array([np.sum(bin_idx == k) for k in range(M)], dtype=float)
    # It’s possible that ring_counts[k] == 0 for large k near M (e.g. if M is small),
    # but typically for a full 2D grid there will be >0 cells for each k < M.

    # 5) Build a “factor” matrix of shape (2M, 2M):
    #    factor[i,j] = 1 / ring_counts[k]  if 0 <= k < M,
    #                 = 0                  if k >= M.
    factor = np.zeros_like(r, dtype=float)  # shape (2M, 2M)
    for k in range(M):
        if ring_counts[k] > 0:
            mask = bin_idx == k
            factor[mask] = 1.0 / ring_counts[k]
        # if ring_counts[k] == 0, leave factor[...] = 0 for that k.

    # Now: for each depth n, we want
    #    xy_pdf[n, i, j] = radial_pdf[n, k] * (1 / ring_counts[k])
    # whenever floor(r[i,j]) = k < M, else zero.
    # We can do that in one broadcasted step:
    #
    #   radial_pdf has shape (N, M).
    #   safe_bin_idx has shape (2M, 2M) but values in 0..M-1.
    #
    #   radial_pdf[:, safe_bin_idx]  → shape (N, 2M, 2M), where each (n,i,j) picks
    #                                 radial_pdf[n, safe_bin_idx[i,j]].
    #
    #   Multiply that by factor[None, :, :] to get final shape (N, 2M, 2M).

    # Step A: pick out radial values for each (i,j) via advanced indexing
    #        This yields an array of shape (N, 2M, 2M).
    radial_vals_on_grid = radial_pdf[:, safe_bin_idx]  # shape (N, 2M, 2M)

    # Step B: multiply by factor so that ∑_{i,j} xy_pdf[n,i,j] = ∑_k radial_pdf[n,k].
    xy_pdf = radial_vals_on_grid * factor[np.newaxis, :, :]  # shape (N, 2M, 2M)

    return torch.tensor(xy_pdf)

def radial_to_2d(radial_counts, bin_edges):
    """
    Convert a 1D radial distribution (counts per radial bin) into a 2D density map
    in the xy-plane, where the density at each pixel reflects the radial counts
    spread uniformly over each annular bin.

    Parameters
    ----------
    radial_counts : array-like of shape (M,)
        Number of particles in each radial bin.
    bin_edges : array-like of shape (M+1,)
        Edges of the radial bins (e.g., [r0, r1, ..., rM]).

    Returns
    -------
    density_2d : 2D numpy array
        A square grid of size (N, N), where N is chosen so that the maximum radius bin
        fits in the grid. Each pixel’s value is the density (counts per pixel)
        corresponding to the radial bin it belongs to.
    """
    radial_counts = np.asarray(radial_counts)
    bin_edges = np.asarray(bin_edges)
    M = len(radial_counts)
    R_max = bin_edges[-1]

    # Choose a grid that spans from -R_max to +R_max (1 unit per pixel)
    # Make grid_size odd so there’s an exact center pixel at (0,0)
    grid_size = int(np.ceil(2 * R_max)) + 1
    center = grid_size // 2

    # Build coordinate arrays
    coords = np.arange(grid_size) - center
    X, Y = np.meshgrid(coords, coords, indexing="xy")
    R = np.sqrt(X**2 + Y**2)

    # Digitize each pixel’s radius into a bin index: bins are [bin_edges[i], bin_edges[i+1])
    bin_indices = np.digitize(R, bin_edges) - 1  # shift to 0-based indices

    # Prepare the output 2D map (initialized to zero)
    density_2d = np.zeros((grid_size, grid_size), dtype=float)

    # For each radial bin i, find how many pixels fall into that annulus...
    # then assign each one the count / (number of pixels in that bin).
    for i in range(M):
        mask = bin_indices == i
        num_pixels = np.count_nonzero(mask)
        if num_pixels > 0:
            density_2d[mask] = radial_counts[i] / num_pixels

    return density_2d

def vect_app1(profile1D, l, critDim):
    a = np.arange(critDim) ** 2
    r2D = np.sqrt(a[:, None] + a)
    out = profile1D[(l + r2D).astype(int)]
    return out

def max_projection_vector(t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """
    Given two tensors of shape [B, 1, H, W, D], computes for each spatial axis
    (H, W, D) the projection (sum over the other dims), then returns a length‑3
    tensor whose entries are the maximum projection‐value (over all B and both inputs)
    along H, W, and D respectively.
    """
    def projections(x):
        # x: [B,1,H,W,D]
        # project onto H by summing over channel, W, D → [B,H]
        pH = x.sum(dim=(1, 3, 4))
        # project onto W by summing over channel, H, D → [B,W]
        pW = x.sum(dim=(1, 2, 4))
        # project onto D by summing over channel, H, W → [B,D]
        pD = x.sum(dim=(1, 2, 3))
        return pH, pW, pD

    # get the three projections for each tensor
    pH1, pW1, pD1 = projections(t1)
    pH2, pW2, pD2 = projections(t2)

    # take the maximum over the batch‐dim and across both tensors for each projection
    max_H = torch.max(pH1.max(), pH2.max())
    max_W = torch.max(pW1.max(), pW2.max())
    max_D = torch.max(pD1.max(), pD2.max())

    # return a length-3 vector: [max over H–projection, max over W–projection, max over D–projection]
    return torch.stack([max_H, max_W, max_D])

def sample_from_grid(args: Namespace, pdf: torch.Tensor, N: int, jitter: bool = True):
    """
    pdf: shape (X, Y, Z), non‐negative. Need not sum to 1.
    N: number of samples
    jitter: if True, will add uniform noise within each grid cell to get continuous coords.
    Returns: tensor of shape (N, 3) with sampled (i,j,k) coords or continuous (x,y,z) in grid units.
    """
    device = pdf.device
    # 1) normalize to sum=1
    pdf = pdf / pdf.sum()

    # 2) flatten and build CDF
    flat_pdf = pdf.view(-1)
    cdf = torch.cumsum(flat_pdf, dim=0)

    # 3) draw N uniforms and invert CDF
    u = torch.rand(int(N), device=device)
    idx = torch.searchsorted(cdf, u)

    # 4) convert linear idx → integer grid coordinates (i,j,k)
    X, Y, Z = pdf.shape
    i = idx // (Y*Z)
    rem = idx % (Y*Z)
    j = rem // Z
    k = rem % Z
    coords = torch.stack([i, j, k], dim=1).float()  # shape (N,3)

    if jitter:
        # add uniform [0,1) inside each cell
        coords += torch.rand_like(coords)
    
    coords[:, 0] = interpolate_coords(coords[:, 0], torch.tensor(R_EDGES[args.secondary_bin_strat]), False)
    coords[:, 1] = interpolate_coords(coords[:, 1], torch.tensor(E_EDGES[args.secondary_bin_strat]), False)
    coords[:, 2] = interpolate_coords(coords[:, 2], torch.tensor(T_EDGES[args.secondary_bin_strat]), False)

    return coords

def interpolate_coords(coords: torch.Tensor,
                       bin_edges: torch.Tensor,
                       extrapolate: bool = False) -> torch.Tensor:
    """
    Given floating-point bin indices `coords` and 1D `bin_edges` of physical values
    (length >= 2), return interpolated physical values.

    coords: any-shape tensor of floats. Interpret each value as a position in bin-index
            space: 0.0 corresponds to bin_edges[0], 1.0 to bin_edges[1], etc.
    bin_edges: shape (M,), physical values at integer bin-edge positions.
    extrapolate: if False, coords outside [0, M-1] are clamped; if True, they are
                 linearly extrapolated using the first/last interval.

    Returns: tensor same shape as coords with interpolated physical values.
    """
    if bin_edges.ndim != 1 or bin_edges.numel() < 2:
        raise ValueError("bin_edges must be a 1D tensor with at least 2 elements")
    M = bin_edges.shape[0]
    # Floor index and next index
    idx = torch.floor(coords).long()  # base bin index
    frac = coords - idx.to(coords.dtype)  # fraction toward next edge

    if extrapolate:
        # allow idx to be outside [0, M-2]; we will gather with clamping for edges
        idx_lo = torch.clamp(idx, min=0, max=M - 1)
        idx_hi = torch.clamp(idx + 1, min=0, max=M - 1)
    else:
        # clamp coords so that idx in [0, M-2] and frac in [0,1]
        coords_clamped = torch.clamp(coords, min=0.0, max=float(M - 1))
        idx = torch.floor(coords_clamped).long()
        frac = coords_clamped - idx.to(coords_clamped.dtype)
        idx_lo = torch.clamp(idx, min=0, max=M - 2)
        idx_hi = idx_lo + 1

    left = bin_edges[idx_lo]
    right = bin_edges[idx_hi]
    return left + frac * (right - left)

def _gaussian_bin_probs_batched(edges, mu, sigma, eps=1e-12):
    """
    edges: 1D (Bv+1,)
    mu, sigma: (B,) batched
    returns: (B, Bv) probabilities per bin along this axis
    """
    if (edges[1:] <= edges[:-1]).any():
        raise ValueError("edges must be strictly increasing")

    B = mu.shape[0]
    Bv = edges.numel() - 1

    # safe sigma for CDF eval
    safe_sigma = torch.clamp(sigma, min=eps)
    z = (edges[None, :] - mu[:, None]) / (SQRT2 * safe_sigma[:, None])
    Phi = 0.5 * (1.0 + torch.erf(z))
    p = Phi[:, 1:] - Phi[:, :-1]
    p = torch.clamp(p, min=0)

    row_sum = p.sum(dim=1, keepdim=True)
    p = torch.where(row_sum > 0, p / row_sum, p)

    # exact sigma==0 → place all mass in the containing bin
    zero_mask = sigma <= eps
    if zero_mask.any():
        p[zero_mask] = 0.0
        idx = torch.searchsorted(edges, mu[zero_mask], right=True) - 1
        idx = idx.clamp(0, Bv - 1)
        p[zero_mask, idx] = 1.0

    return p  # (B, Bv)

def generate_pdf_from_moments(
    args: Namespace,
    moments: torch.Tensor,                 # shape [B, 3, 2]
    as_density=False,
    eps=1e-12,
)->torch.Tensor:
    """
    Build a batch of 3D probability tensors over nonuniform bins assuming independence.
    moments[b, d, 0] = mean of dim d,   moments[b, d, 1] = std of dim d
    Returns:
      P: (B, Bx, By, Bz)
      If as_density=True, also returns (P, D, V) with D = P / V and V shape (Bx,By,Bz)
    """
    edges_x = R_EDGES[args.bin_strat]
    edges_y = E_EDGES[args.bin_strat]
    edges_z = T_EDGES[args.bin_strat]
    if moments.ndim != 3 or moments.shape[1:] != (3, 2):
        raise ValueError("moments must have shape [B, 3, 2]")

    device = moments.device
    dtype = moments.dtype

    # Put edges on same device/dtype
    ex = torch.as_tensor(edges_x, device=device, dtype=dtype)
    ey = torch.as_tensor(edges_y, device=device, dtype=dtype)
    ez = torch.as_tensor(edges_z, device=device, dtype=dtype)

    B = moments.shape[0]
    mu_x, sx = moments[:, 0, 0], moments[:, 0, 1]
    mu_y, sy = moments[:, 1, 0], moments[:, 1, 1]
    mu_z, sz = moments[:, 2, 0], moments[:, 2, 1]

    # Marginal bin probabilities per axis
    px = _gaussian_bin_probs_batched(ex, mu_x, sx, eps=eps)  # (B, Bx)
    py = _gaussian_bin_probs_batched(ey, mu_y, sy, eps=eps)  # (B, By)
    pz = _gaussian_bin_probs_batched(ez, mu_z, sz, eps=eps)  # (B, Bz)

    # Outer product per batch
    P = px[:, :, None, None] * py[:, None, :, None] * pz[:, None, None, :]  # (B,Bx,By,Bz)

    if not as_density:
        return P

    # Voxel volumes (same for all batches)
    dx = ex[1:] - ex[:-1]
    dy = ey[1:] - ey[:-1]
    dz = ez[1:] - ez[:-1]
    V = torch.einsum('i,j,k->ijk', dx, dy, dz)  # (Bx,By,Bz)

    D = P / V[None, :, :, :]
    return P, D, V

def _radial_to_xy_from_flux(
    radii: np.ndarray, sigma: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    """
    Given:
        radii : 1D array of length N, linearly spaced from 0 to R_max = (N-1)*dr
        sigma : 1D array of length N, giving surface density Sigma(r_i) at each radial distance r_i

    Returns:
        A 2D square numpy array of shape (2*(N-1)+1, 2*(N-1)+1) where each pixel’s value is
        the interpolated surface density at its distance from the center.  Pixels beyond R_max are zero.
    """
    if radii.ndim != 1 or sigma.ndim != 1:
        raise ValueError("Both 'radii' and 'sigma' must be 1D arrays.")
    if radii.shape != sigma.shape:
        raise ValueError("'radii' and 'sigma' must have the same length.")
    if len(radii) < 2:
        raise ValueError("Need at least two radial points to define a grid.")

    # Compute dr from the linear spacing.
    dr = radii[1] - radii[0]
    # Confirm uniform spacing (up to a small tolerance)
    if not np.allclose(np.diff(radii), dr, atol=1e-8):
        raise ValueError("The 'radii' array must be linearly spaced.")

    N = len(radii)
    grid_radius = N - 1
    size = 2 * grid_radius + 1

    # Build index arrays from -grid_radius to +grid_radius
    coords = np.arange(size) - grid_radius
    xx, yy = np.meshgrid(coords, coords, indexing="xy")

    # Compute physical radius for each (i,j)
    rr = np.sqrt((xx * dr) ** 2 + (yy * dr) ** 2)

    # Interpolate sigma(r) onto rr;
    #   for r < radii[0], use sigma[0];
    #   for r > radii[-1], use 0
    interp_vals = np.interp(
        rr.flat, radii, sigma, left=sigma[0], right=0.0  # flatten to 1D for np.interp
    )

    # Reshape back to (size, size)
    distribution_2d = interp_vals.reshape((size, size))
    distribution_2d = distribution_2d / distribution_2d.sum()

    grid = rr[len(rr) // 2]
    positions = np.arange(len(grid) // 2)
    grid[positions] = -grid[positions]
    return distribution_2d, grid

def radial_to_xy_from_flux(
    radii: np.ndarray, sigma: np.ndarray, counts: np.ndarray
) -> np.ndarray:
    ret = []
    radii = 0.5 * (radii[1:] + radii[:-1])
    for i, s in enumerate(sigma):
        distr, grid = _radial_to_xy_from_flux(radii, s, counts[i])
        ret.append(distr)

    return np.stack(ret, axis=0), grid
