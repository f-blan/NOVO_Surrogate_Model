from neuralop.models import TFNO
import neuralop
import torch.nn as nn
import torch.nn.functional as F
import torch
from typing import Tuple, Any, Dict
from argparse import Namespace
from data_classes.transforms import GaussianBlur3D, PDFNorm
import torchvision
import os
import pickle
import shutil
from consts.exceptions import InvalidArgumentException
from consts.misc import SHAPES, E_EDGES
import logging

from models.BaseModels import BaseDL

from utils.losses import (
    BaseMAELoss,
)
from utils.tensor_ops import mean_std_positions
from data_classes.transforms import (
    c_wet_preprocess, c_ct_preprocess
)
import wandb

import warnings
warnings.filterwarnings(
    "ignore",
    message=r"Using a non-tuple sequence for multidimensional indexing is deprecated",
    category=UserWarning,
    module=r"neuralop\.layers\.spectral_convolution"
)

warnings.filterwarnings(
    "ignore",
    message=r"Using a non-tuple sequence for multidimensional indexing is deprecated",
    category=UserWarning,
    module=r"torch"
)

class FNONet(BaseDL):
    """
    Main class implementing all Fourier Neural Operator architectures.
    Subclasses BaseDL.
    """
    def __init__(
        self,
        args: Namespace,
        in_channels: int,
        out_channels: int,
        n_modes: Tuple[Any] = (24, 24),
        transport_model: bool = True,
        het_model: bool = False,
    ):
        super(FNONet, self).__init__(args)
        self.mse = nn.MSELoss(reduction="mean")

        self.het_model = het_model
        self.het_impl = args.het_impl
        self.input_shape = SHAPES[args.bin_strat]
        self.output_shape = (
            SHAPES[args.bin_strat]
            if transport_model
            else SHAPES[args.secondary_bin_strat]
        )
        self.out_bin_strat = (
            args.bin_strat if transport_model else args.secondary_bin_strat
        )
        self.preproc_str = args.preproc_str
        self.e_dim = torch.tensor(
            E_EDGES[args.secondary_bin_strat]
        )  # torch.tensor(args.output_dims[1]).to(args.device)
        self.e_dim = (self.e_dim[:-1] + self.e_dim[1:]) / 2
        self.e_dim = self.e_dim.to(args.device)
        self.do_tf = "tf" in args.aug_str
        self.tf_p = 0.5
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.wet_step = args.wet_step

        match args.train_loss:
            case "mae":
                self.criterion = BaseMAELoss()
            
            case _:
                raise InvalidArgumentException(
                    f"Chosen loss {args.train_loss} is not implemented"
                )

        self.n_modes = n_modes

        self.binning_strat = args.bin_strat

        # Declare the Tensorized FNO: parameters as in https://github.com/neuraloperator/neuraloperator/blob/main/scripts/train_navier_stokes.py
        self.no = TFNO(
            n_modes=n_modes,  # Number of Fourier mode of the FFT (per dimension)
            hidden_channels=args.hidden_channels,  # Number of channels of v(x) in hidden layers
            projection_channel_ratio=args.proj_ratio,  # Number of projection channels in the last layer wrt
            lifting_channels=args.lift_channels,
            projection_channels=args.projection_channels,
            rank=1.0,  # Rank of the tensor factorization of the Fourier weights
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            n_layers=4,  # Number of hidden fourier layers
            domain_padding=args.domain_padding,  # Other parameter optimized for learning Navier-Stokes PDE
            domain_padding_mode=args.domain_padding_mode,
            fft_norm="forward",
            skip="soft-gating",
            implementation="reconstructed",
            use_mlp=args.use_mlp,  # Add a Multilayer Perceptron after every Fourier layer
            mlp_expansion=0.5,
            fno_block_precision="full",
            positional_embedding=args.positional_embedding
        )
        logging.info(f"Model has {self.count_params()} parameters")
        if args.use_wandb:
            wandb.log({"n_params": self.count_params()})

    def count_params(self)->int:
        """
        Counts the trainable parameters within the deep model.

        Returns:
            int: number of trainable parameters. 
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def _het_preprocess(self, x: torch.Tensor, additional_inputs: Dict) -> torch.Tensor:
        """
        Function to implement heterogeneity within the network inputs. Defined modalities are:
            -   c_wet: before forwading, ct numbers are converted to Water Equivalent Thicknesses, which are broadcasted and stacked along the channel dimension together with the absolute thickness traversed.

        Args:
            x (torch.Tensor): input PDFs.
            additional_inputs (Dict): dictionary containing additional inputs required to perform the preprocessing.

        Returns:
            torch.Tensor: the preprocessed tensors.
        """
        match self.het_impl:
            case "c_ct":
                if additional_inputs["ct_nums"].device.type != self.device:
                    additional_inputs["ct_nums"] = additional_inputs["ct_nums"].to(
                        self.device
                    )
                if additional_inputs["ct_nums"].shape[1] < self.out_channels:
                    additional_inputs["ct_nums"] = torch.cat(
                        (
                            additional_inputs["ct_nums"],
                            torch.zeros(
                                (
                                    additional_inputs["ct_nums"].shape[0],
                                    self.out_channels
                                    - additional_inputs["ct_nums"].shape[1],
                                ),
                                device=additional_inputs["ct_nums"].device,
                            ),
                        ),
                        dim=1,
                    )

                x = c_ct_preprocess(
                    x, additional_inputs, batched=self.training, device=self.device
                )
            case "c_wet":
                if additional_inputs["water_eq_thickness"].device.type != self.device:
                    additional_inputs["water_eq_thickness"] = additional_inputs[
                        "water_eq_thickness"
                    ].to(self.device)
                if additional_inputs["abs_thickness"].device.type != self.device:
                    additional_inputs["abs_thickness"] = additional_inputs[
                        "abs_thickness"
                    ].to(self.device)
                x = c_wet_preprocess(
                    x, additional_inputs, batched=self.training, device=self.device
                )
        return x

    def forward(self, x: torch.Tensor, additional_inputs: Dict = None) -> torch.Tensor:
        """
        Regular forward method from nn.Module. Forwards the input through the model and returns the prediction.

        Args:
            x (torch.Tensor): input tensor.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for the forwarding operation.

        Returns:
            torch.Tensor: the prediction.
        """
        if self.training:
            x = self.aug(x)
        if self.het_model:
            x = self._het_preprocess(x, additional_inputs)
        x = self.no(x)
        return x

    def predict(
        self, input: torch.Tensor, additional_inputs: Dict = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Overridden from BaseModel.
        Wrapper calling the forward method and performing minor pre- and post-processing.
        Also computes statistical moments, but returns a dummy value for the predicted intensity.

        Args:
            input (torch.Tensor): input PDFs.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for the prediction.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple containing the predicted PDF, statistical moments, and a dummy value representing predicted intensity.
        """
        
        with torch.inference_mode():
            input = self.input_norm(input)
            ret = self.forward(input, additional_inputs)
            ret = self.output_norm.backward(ret)
            pdf_norm = PDFNorm()
            abs_ret = self.invert_tensors_to_abs_counts(None, ret, secondary_bin_strat=self.out_bin_strat, preproc_str=self.preproc_str)
            ret_mean, ret_std = mean_std_positions(pdf_norm.forward(abs_ret), self.out_bin_strat)
            return (
                ret,
                torch.stack((ret_mean, ret_std), dim=3),
                torch.ones((self.out_channels, 1)) * -1,
            )

    def loss(
        self,
        target: torch.Tensor,
        prediction: torch.Tensor,
        input: torch.Tensor,
        additional_inputs: Dict = None,
    ) -> torch.Tensor:
        """
        Overridden from BaseModel.
        Returns the training criterion. See __init__ method for options.

        Args:
            target (torch.Tensor): ground truth PDF.
            prediction (torch.Tensor): predicted PDF.
            input (torch.Tensor): input PDF.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for loss computation.

        Returns:
            torch.Tensor: loss value.
        """
        return self.criterion(target, prediction, input, additional_inputs)


class FNO3DStepper(FNONet):
    """
    FNO variant working on 3D PDFs.
    Implements more sofisticated methods for inner state computation, and for saving/loading models.
    """
    def __init__(
        self,
        args: Namespace,
        n_modes: Tuple[Any] = (24, 24),
        in_channels: int = 1,
        out_channels: int = 1,
        transport_model: bool = True,
        het_model: bool = False,
    ):
        super().__init__(
            args,
            in_channels,
            out_channels,
            n_modes,
            transport_model=transport_model,
            het_model=het_model,
        )
        self.aug = []

        self.aug = torchvision.transforms.Compose(self.aug)

        if args.device == "cuda":
            num_gpus = torch.cuda.device_count()
            logging.info(f"Using {num_gpus} for training the FNO (todo)")
            # self.no = nn.DataParallel(self.no
            # self.no.to(args.device)

    def get_latent_dim(self) -> int:
        return self.n_modes[0] * self.n_modes[1] * self.n_modes[2]

    def _extract_modes(self, x: torch.Tensor) -> torch.Tensor:
        ret = torch.fft.rfftn(x.float(), norm="backward", dim=[-3, -2, -1])

        mid_x, mid_y, mid_z = ret.shape[-3] // 2, ret.shape[-2] // 2, ret.shape[-1] // 2
        m = [2, 2, 6]  # [max(2, self.n_modes[i]) for i in range(len(self.n_modes))]
        return ret[
            :,
            :,
            mid_x - m[0] // 2 : mid_x + m[0] // 2,
            mid_y - m[1] // 2 : mid_y + m[1] // 2,
            mid_z - m[2] // 2 : mid_z + m[2] // 2,
        ]

    def _save_model_to_fs(self, args: Namespace, metadata: Dict, out_folder: str):
        """
        Overridden from BaseModel.
        Adds model-specific metadata to the metadata dictionary and saves it in the appropriate folder together with model checkpoint.

        Args:
            args (Namespace): object containing the run's arguments.
            metadata (Dict): dictionary containing more model-independent metadata.
            out_folder (str): output folder where to store the model.
        """
        metadata["f_modes_r"] = args.f_modes_r
        metadata["f_modes_e"] = args.f_modes_e
        metadata["f_modes_t"] = args.f_modes_t
        metadata["hidden_channels"] = self.no.hidden_channels
        metadata["in_channels"] = self.in_channels
        metadata["out_channels"] = self.out_channels
        metadata["use_mlp"] = args.use_mlp
        metadata["domain_padding"] = args.domain_padding
        metadata["domain_padding_mode"] = args.domain_padding_mode
        metadata["positional_embedding"] = args.positional_embedding

        with open(os.path.join(out_folder, "metadata.pkl"), "wb") as f:
            pickle.dump(metadata, f)

        shutil.copyfile(args.best_model_path, os.path.join(out_folder, "ts_3dfno.pt"))
        super()._save_model_to_fs(args, metadata, out_folder)

    def load(self, args: Namespace):
        """
        Overridden from BaseModel.
        Loads model-specific metadata and the model itself from the provided folder in the arguments.
        Also sets flags for evaluation mode.

        Args:
            args (Namespace): object containing the run's arguments.
        """
        super().load(args)

        ckpt = os.path.join(args.model_folder, "ts_3dfno.pt")

        if os.path.exists(ckpt) == False:
            InvalidArgumentException(
                f"folder {ckpt} does not contain the ts_3dfno.pt checkpoint file"
            )
        state= torch.load(ckpt, weights_only=False, map_location=args.device)
        _ = state.pop('_metadata', None)
        self.load_state_dict(state)
        self.to(args.device)
        self.eval()
