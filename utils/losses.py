import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from consts.proton_therapy import N_MAX_NEUTRONS, CT_MIN, CT_MAX
from consts.misc import SHAPES, R_EDGES, E_EDGES, T_EDGES
from consts.env_consts import IS_CLUSTER
from data_classes.transforms import PDFNorm
from utils.tensor_ops import window_around_mean_E, mean_std_positions
from scipy.stats import wasserstein_distance

import warnings

from typing import Tuple, Any, Dict
import torch
from scipy.stats import entropy
from sklearn.metrics import mutual_info_score
from consts.exceptions import FunctionNotImplementedException
from argparse import Namespace

if IS_CLUSTER:
    import geomloss

class BaseCriterion(nn.Module):
    def __init__(self, weighted: bool = False):
        super().__init__()
        self.steepness = torch.tensor(10)
        self.weighted = weighted
        self.threshold = torch.tensor(0.3)
        self.epsilon = 1e-12

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ) -> torch.Tensor:
        pass

    def _weight_function(self, intensities: torch.Tensor, steepness: float):
        return torch.where(
            intensities <= self.threshold,
            (torch.exp(steepness * intensities) - 1)
            / (torch.exp(self.threshold * steepness) - 1),
            1,
        )

    def forward(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        if self.weighted == False:
            return self.loss_fn(actual, pred, input, additional_inputs).mean()
        weights = self._weight_function(
            (additional_inputs["ct_nums"] - CT_MIN) / CT_MAX, self.steepness
        ).squeeze()
        loss_per_sample = (
            self.loss_fn(actual, pred, input, additional_inputs).flatten(1).mean(1)
        )
        weights = weights.to(loss_per_sample.device)
        weighted_loss = (loss_per_sample * weights).sum() / weights.sum()
        return weighted_loss


class BaseMSELoss(BaseCriterion):
    def __init__(self, weighted: bool = False):
        super().__init__(weighted)
        self.mse = nn.MSELoss(reduction="none")

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        return self.mse(actual, pred)


class BaseMAELoss(BaseCriterion):
    def __init__(self, weighted: bool = False):
        super().__init__(weighted)
        self.mae = nn.L1Loss(reduction="none")

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        return self.mae(actual, pred)


class RMSLELoss(BaseCriterion):
    def __init__(self, weighted: bool = False):
        super().__init__(weighted)
        self.mse = nn.MSELoss(reduction="none")

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        return torch.sqrt(self.mse(torch.log(pred + 1), torch.log(actual + 1)))


class WMAELoss(BaseCriterion):
    def __init__(self, weighted: bool = False):
        super().__init__(weighted)
        self.mae = nn.L1Loss(reduction="none")
        self.epsilon = 0.001

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        w_mat = actual + self.epsilon
        w_pred = w_mat * pred
        w_actual = w_mat * actual
        return self.mae(w_pred, w_actual)


class MaskMAELoss(BaseCriterion):
    def __init__(self, weighted: bool = False):
        super().__init__(weighted)
        self.mae = nn.L1Loss(reduction="none")

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        w_mat = actual > self.epsilon
        w_pred = w_mat * pred
        w_actual = w_mat * actual
        return self.mae(w_pred, w_actual)


class WassersteinLoss(BaseCriterion):
    def __init__(self, args: Namespace, weighted: bool = False):
        super().__init__(weighted)
        self.device = args.device
        self.epsilon = 1e-12
        if IS_CLUSTER and self.device == "cuda":
            self.pdf_norm = PDFNorm()
            self.loss = geomloss.SamplesLoss(
                "sinkhorn", p=1, blur=0.05, debias=False, backend="multiscale"
            )
            shape = (
                SHAPES[args.bin_strat]
                if args.model[-1] != "n"
                else SHAPES[args.secondary_bin_strat]
            )
            grid_x, grid_y, grid_z = torch.meshgrid(
                torch.arange(shape[0], dtype=torch.float32),
                torch.arange(shape[1], dtype=torch.float32),
                torch.arange(shape[2], dtype=torch.float32),
                indexing="ij",
            )
            self.coords = torch.stack(
                [grid_x.flatten(), grid_y.flatten(), grid_z.flatten()], dim=1
            ).to(args.device)
        else:
            self.loss = lambda x, y: torch.zeros(
                x.shape[0], dtype=torch.float64
            ).unsqueeze(1)

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        if IS_CLUSTER and self.device == "cuda":
            cur_loss = 0.0
            pdf_target = (self.pdf_norm(actual) + self.epsilon).to(self.device)
            pdf_prediction = (self.pdf_norm(pred) + self.epsilon).to(self.device)
            ret = []
            for b in range(actual.shape[0]):
                for c in range(actual.shape[1]):
                    cur_loss += self.loss(
                        pdf_target[b, c].flatten(),
                        self.coords,
                        pdf_prediction[b, c].flatten(),
                        self.coords,
                    ).item()
            return torch.tensor(cur_loss / (actual.shape[0] * actual.shape[1]))
        else:
            return self.loss(actual, pred)


class WassersteinMomentsLoss(BaseCriterion):
    def __init__(self, args: Namespace, moment_i: int, weighted=False):
        super().__init__(weighted)
        self.device = args.device
        self.epsilon = 1e-12
        self.moment_i = moment_i
        self.pdf_norm = PDFNorm()

        self.loss = lambda x, y: self.sp_emd(
                x, y
            )
    
    def sp_emd(self, x: torch.Tensor, y: torch.Tensor, res: int = 10000):
        dims = list(range(3))
        dims.insert(0, dims.pop(self.moment_i))
        cur_loss = 0.0
        for b in range(x.shape[0]):
            for c in range(x.shape[1]):
                u = (
                    self.pdf_norm(x)[b, c]
                    .squeeze()
                    .permute(*dims)
                    .flatten(1)
                    .sum(1)
                    .to("cpu")
                )
                v = (
                    self.pdf_norm(y)[b, c]
                    .squeeze()
                    .permute(*dims)
                    .flatten(1)
                    .sum(1)
                    .to("cpu")
                )
                supp = np.arange(u.shape[0])
                cur_loss += wasserstein_distance(supp, supp, u, v)
        return torch.tensor(cur_loss / (x.shape[0] * x.shape[1]))
    
    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        dims = list(range(3))
        dims.insert(0, dims.pop(self.moment_i))
        return self.loss(actual, pred)
    
class CenteredMAELoss(BaseCriterion):
    def __init__(self, weighted: bool = False):
        super().__init__(weighted)
        self.mae = nn.L1Loss(reduction="none")
        self.pdf_norm = PDFNorm()

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        pdf_target = self.pdf_norm(actual) + self.epsilon
        pdf_prediction = self.pdf_norm(pred) + self.epsilon
        centered_actual = window_around_mean_E(pdf_target, 30)
        centered_pred = window_around_mean_E(pdf_prediction, 30)

        return self.mae(centered_actual, centered_pred)


class MeansMAELoss(BaseCriterion):
    def __init__(self, args: Namespace, weighted: bool = False):
        super().__init__(weighted)
        self.mae = nn.L1Loss(reduction="none")
        self.pdf_norm = PDFNorm()
        self.bin_strat = args.bin_strat
        self.secondary_bin_strat = args.secondary_bin_strat

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        pdf_target = self.pdf_norm(actual) + self.epsilon
        pdf_prediction = self.pdf_norm(pred) + self.epsilon
        actual_means, actual_stds = mean_std_positions(
            pdf_target, self.secondary_bin_strat
        )
        actual_means = (
            actual_means
            / torch.tensor(
                [
                    R_EDGES[self.secondary_bin_strat][-1],
                    E_EDGES[self.secondary_bin_strat][-1],
                    T_EDGES[self.secondary_bin_strat][-1],
                ],
                device=actual.device.type,
            )[2:][None, None, :]
        )
        pred_means, pred_stds = mean_std_positions(
            pdf_prediction, self.secondary_bin_strat
        )
        pred_means = (
            pred_means
            / torch.tensor(
                [
                    R_EDGES[self.secondary_bin_strat][-1],
                    E_EDGES[self.secondary_bin_strat][-1],
                    T_EDGES[self.secondary_bin_strat][-1],
                ],
                device=actual.device.type,
            )[2:][None, None, :]
        )

        return self.mae(actual_means, pred_means)


class EvalLoss(BaseCriterion):
    def __init__(self, weighted: bool = False, mode: str = ""):
        super().__init__(weighted)
        self.pdf_norm = PDFNorm()
        self.epsilon = 1e-12
        self.mode = mode

    def loss_fn(
        self,
        actual: torch.Tensor,
        pred: torch.Tensor,
        input: torch.Tensor = None,
        additional_inputs: Dict = None,
    ):
        pdf_target = self.pdf_norm(actual) + self.epsilon
        pdf_prediction = self.pdf_norm(pred) + self.epsilon
        match self.mode:
            case "balanced_loss":
                per_pdf = (
                    nn.functional.mse_loss(actual, pred, reduction="none")
                    .flatten(1)
                    .sum(1, keepdim=True)
                )
                return per_pdf / ((actual > 0.001).flatten(1).sum(1, keepdim=True))
            case "prob_loss":
                return (
                    nn.functional.l1_loss(pdf_target, pdf_prediction, reduction="none")
                    .flatten(1)
                    .sum(1, keepdim=True)
                )
            case "prob_loss_bal":
                per_pdf = (
                    nn.functional.l1_loss(pdf_target, pdf_prediction, reduction="none")
                    .flatten(1)
                    .sum(1, keepdim=True)
                )
                return per_pdf / ((actual > 0.00001).flatten(1).sum(1, keepdim=True))
            case "prob_loss_per_pdf":
                per_pdf = (
                    nn.functional.l1_loss(pdf_target, pdf_prediction, reduction="none")
                    .flatten(1)
                    .sum(1, keepdim=True)
                )
                return per_pdf / (2 * actual.shape[1])
            case "kl_divergence":
                return torch.ones((actual.shape[0], 1)) + entropy(
                    actual[0].flatten().to("cpu") + self.epsilon,
                    pred[0].flatten().to("cpu") + self.epsilon,
                    nan_policy="raise",
                )
            case "kl_pdf_divergence":
                return torch.ones((actual.shape[0], 1)) + entropy(
                    pdf_target[0].flatten().to("cpu"),
                    pdf_prediction[0].flatten().to("cpu"),
                    nan_policy="raise",
                )
            case "mi_score":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return torch.ones((actual.shape[0], 1)) + mutual_info_score(
                        actual[0].flatten().to("cpu"), pred[0].flatten().to("cpu")
                    )
            case "mi_pdf_score":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    return torch.ones((actual.shape[0], 1)) + mutual_info_score(
                        pdf_target[0].flatten().to("cpu"),
                        pdf_prediction[0].flatten().to("cpu"),
                    )
            case "chi_score":
                return (
                    (
                        ((pdf_target - pdf_prediction) ** 2)
                        / (pdf_target + pdf_prediction)
                    )
                    .flatten(1)
                    .sum(1, keepdim=True)
                )
            case "main_loss":
                per_pdf =(
                    nn.functional.l1_loss(pdf_target, pdf_prediction, reduction="none")
                    .flatten(1)
                    .sum(1, keepdim=True)
                )
                return per_pdf / (2 * actual.shape[1])
            case _:
                raise FunctionNotImplementedException(
                    f"Chosen loss {self.mode}, but it is not implemented!"
                )
            
def get_eval_losses(
    args: Namespace, quick_mode: bool = False
) -> Dict[str, BaseCriterion]:
    weighted = args.ct_weight
    if quick_mode == False:
        ret_dict = {
            "prob_loss_per_pdf": EvalLoss(weighted, "prob_loss_per_pdf"),
            "kl_pdf_divergence": EvalLoss(weighted, "kl_pdf_divergence"),
            "mi_pdf_score": EvalLoss(weighted, "mi_pdf_score"),
            "chi_score": EvalLoss(weighted, "chi_score"),
            "main_loss": EvalLoss(weighted, "main_loss"),
            "emd_loss": WassersteinLoss(args, weighted),
            "emd_r_loss": WassersteinMomentsLoss(args, 0, weighted),
            "emd_e_loss": WassersteinMomentsLoss(args, 1, weighted),
            "emd_t_loss": WassersteinMomentsLoss(args, 2, weighted),
            "center_mae": CenteredMAELoss(weighted),
            "means_mae": MeansMAELoss(args, weighted),
        }
    else:
        ret_dict = {
            "prob_loss_per_pdf": EvalLoss(weighted, "prob_loss_per_pdf"),
            "main_loss": EvalLoss(weighted, "main_loss"),
        }

    return ret_dict