import torch
from typing import Tuple, Dict
import numpy as np
import torch.nn.functional as F
from sklearn.preprocessing import MaxAbsScaler, StandardScaler
from consts.proton_therapy import EPSILON, Z_RES, CT_MIN, CT_MAX
from argparse import Namespace

PDF_MODES = ["clip", "min_scale", "quantile", ""]
PDF_MODE = 1


class UnitGaussianNormalizer(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.eps = torch.tensor(EPSILON)
        self.is_fitted = False

    def fit(self, x: torch.Tensor):
        self.mean = torch.mean(x, dim=None, keepdim=True).to(self.device)
        self.squared_mean = torch.mean(x**2, dim=None, keepdim=True).to(self.device)
        self.std = torch.std(x, dim=None, keepdim=True).to(self.device)
        self.is_fitted = True

    def forward(self, x: torch.Tensor):
        return (x - self.mean) / (self.std + self.eps)

    def backward(self, x: torch.Tensor):
        return x * (self.std + self.eps) + self.mean

    def to(self, device: str):
        self.device = device
        super().to(device)
        self.eps.to(device)

        if self.is_fitted:
            self.mean.to(device)
            self.squared_mean.to(device)
            self.std.to(device)

class ScalerTensor(torch.nn.Module):
    def __init__(self, args):
        super().__init__()
        self.eval()

        match args.tensor_scaler:
            case "max_abs":
                self.scaler = MaxAbsScaler()
            case "standard":
                self.scaler = StandardScaler()

    def fit(self, x: torch.Tensor):
        self.scaler.fit(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.scaler.transform(x))

    def backward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.tensor(self.scaler.inverse_transform(x))

class Identity(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def fit(self, x=torch.Tensor):
        pass

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        return imgs

    def backward(self, imgs: torch.Tensor) -> torch.Tensor:
        return imgs

class MaxNorm(torch.nn.Module):
    def forward(self, imgs: torch.Tensor, start_dim: int = 1) -> torch.Tensor:
        if len(imgs.shape) == 5:
            return (
                imgs
                / torch.amax(imgs, dim=[i for i in range(start_dim, len(imgs.shape))])[
                    :, None, None, None, None
                ]
            )
        else:
            return (
                imgs
                / torch.amax(imgs, dim=[i for i in range(start_dim, len(imgs.shape))])[
                    :, None, None, None
                ]
            )

def clean_img(imgs: torch.Tensor) -> torch.Tensor:
    imgs = (
        imgs
        - torch.quantile(imgs.flatten(1), 0.02, dim=1, interpolation="linear")[
            :, None, None, None, None, None
        ]
    )
    return torch.clip(imgs / imgs.max(), min=0.0, max=1.0)


class PDFNorm(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.epsilon = 10e-12
        match PDF_MODES[PDF_MODE]:
            case "clip":
                self.forward = self.forward_clip
            case "min_scale":
                self.forward = self.forward_min_scale
            case "quantile":
                self.forward = self.forward_quantile
            case _:
                self.forward = self.identity

    def forward_clip(self, imgs: torch.Tensor, start_dim: int = 1) -> torch.Tensor:
        imgs = torch.clip(imgs, min=0, max=1.0)
        if len(imgs.shape) == 5:
            return (
                imgs
                / torch.sum(imgs, dim=[i for i in range(start_dim, len(imgs.shape))])[
                    :, None, None, None, None
                ]
            )
        else:
            return (
                imgs
                / torch.sum(imgs, dim=[i for i in range(start_dim, len(imgs.shape))])[
                    :, None, None, None
                ]
            )

    def forward_min_scale(self, imgs: torch.Tensor, start_dim: int = 1) -> torch.Tensor:
        imgs = torch.clip(imgs, min=0, max=1.0) + self.epsilon
        return imgs / imgs.flatten(2).sum(2)[:, :, None, None, None]

    def forward_quantile(self, imgs: torch.Tensor, start_dim: int = 1) -> torch.Tensor:
        imgs = clean_img(imgs)
        if len(imgs.shape) == 5:
            return (
                torch.clip(imgs, min=0, max=1.0)
                / torch.sum(imgs, dim=[i for i in range(start_dim, len(imgs.shape))])[
                    :, None, None, None, None
                ]
            )
        else:
            return (
                torch.clip(imgs, min=0, max=1.0)
                / torch.sum(imgs, dim=[i for i in range(start_dim, len(imgs.shape))])[
                    :, None, None, None
                ]
            )

    def identity(self, imgs: torch.Tensor) -> torch.Tensor:
        return imgs

class GaussianBlur3D(torch.nn.Module):
    def __init__(
        self,
        args: Namespace,
        kernel_size: Tuple[int, int, int] = (3, 3, 3),
        sigma: float = 0.2,
        p: float = 0.3,
    ):
        super().__init__()
        self.kernel_size = (args.kernel_size, args.kernel_size, args.kernel_size)
        self.sigma = args.sigma
        self.p = 1.0

    def gaussian_kernel_3d(self):
        """Creates a 3D Gaussian kernel."""
        size = self.kernel_size[0]
        kernel = np.fromfunction(
            lambda x, y, z: (
                (1.0 / (2 * np.pi * self.sigma**2))
                * np.exp(
                    -(
                        (x - (size // 2)) ** 2
                        + (y - (size // 2)) ** 2
                        + (z - (size // 2)) ** 2
                    )
                    / (2 * self.sigma**2)
                )
            ),
            (size, size, size),
        )
        kernel = kernel / kernel.sum()  # Normalize the kernel
        kernel = torch.tensor(kernel, dtype=torch.float32)
        return kernel.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, depth, height, width)

    def forward(self, imgs: torch.Tensor):
        if np.random.random() > self.p:
            return imgs
        kernel = self.gaussian_kernel_3d()
        kernel = kernel.to(
            imgs.device
        )  # Ensure kernel is on the same device as input_data
        padding = self.kernel_size[0] // 2
        blurred_data = F.conv3d(imgs, kernel, padding=padding)
        return blurred_data

class RadialNorm3D(torch.nn.Module):
    def __init__(self, areas: np.ndarray, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.areas = torch.tensor(areas).to(self.device)

    def forward(self, imgs: torch.Tensor):
        return imgs.to(self.device) / self.areas[None, None, :, None, None]

    def backward(self, imgs: torch.Tensor):
        return imgs.to(self.device) * self.areas[None, None, :, None, None]

def c_wet_preprocess(
    x: torch.Tensor,
    additional_inputs: Dict,
    batched: bool = False,
    norm: bool = True,
    device: str = "cpu",
) -> torch.Tensor:
    wet = additional_inputs["water_eq_thickness"].to(device)
    th = additional_inputs["abs_thickness"].to(device)

    if norm:
        max_step = additional_inputs["wet_step"].to(device)
        wet = wet / (max_step[:, None] * Z_RES)
        th = th / (max_step[:, None] * Z_RES)
    ret = torch.zeros(
        (
            x.shape[0],
            x.shape[1] + wet.shape[1] + th.shape[1],
            x.shape[2],
            x.shape[3],
            x.shape[4],
        )
    ).to(device)
    ret[:, : x.shape[1]] += x
    ret[:, x.shape[1] : x.shape[1] + 1] += wet[:, :, None, None, None]
    ret[:, x.shape[1] + 1 : x.shape[1] + 2] += th[:, :, None, None, None]

    return ret

def c_ct_preprocess(
    x: torch.Tensor,
    additional_inputs: Dict,
    batched: bool = False,
    norm: bool = True,
    device: str = "cpu",
) -> torch.Tensor:
    cts = additional_inputs["ct_nums"]
    if norm:
        cts = (cts - CT_MIN) / CT_MAX
    ret = torch.zeros(
        (x.shape[0], x.shape[1] + cts.shape[1], x.shape[2], x.shape[3], x.shape[4])
    ).to(device)
    ret[:, : x.shape[1]] += x
    ret[:, x.shape[1] :] += cts[:, :, None, None, None]
    return ret