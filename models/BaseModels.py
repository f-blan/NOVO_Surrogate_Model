import torch.nn as nn
import torch
import numpy as np
from torch.utils.data.dataloader import DataLoader
import logging
from tqdm import tqdm
import os
import sys

from utils.wandb_utils import increment_logs
from data_classes.BaseSimDataset import BaseSimDataset
from data_classes.transforms import PDFNorm, RadialNorm3D

from argparse import Namespace

from typing import List, Any, Tuple, Callable

from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data.dataloader import DataLoader
from torch import optim

import wandb

from typing import Dict

import matplotlib.pyplot as plt
from consts.exceptions import FunctionNotImplementedException
from consts.misc import N_DIMS
import pickle
from data_classes.transforms import UnitGaussianNormalizer, Identity
from utils.losses import BaseCriterion, get_eval_losses, BaseMSELoss
from consts.misc import R_EDGES
from consts.proton_therapy import EPSILON


class BaseModel(nn.Module):
    """
    Main class implementing a generic model to be used for either stepping, reduction, or regression.
    Overrides nn.Module, but this does not necessarily implements a torch model.

    Provides an interface for methods:
        do_training: performs all relevant procedures to fit and validate the model.
        do_evaluation: performs evaluation of the model on a validation set.
        predict: for stepper models, this method receives an input pdf and a dictionary which need to be used to generate the output pdf.
        _save_model_to_fs: implements required procedures to save the model and its metadata in the related run folder.
        load: given a folder from a previous run, defines procedures to load the model and all its metadata. 
    """
    def __init__(self, args: Namespace, in_channels: int = 1, out_channels: int = 1):
        super(BaseModel, self).__init__()
        self.is_legacy = False
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.predict_method = lambda input, additional: (
            FunctionNotImplementedException(
                "prediction method not implemented for this model class"
            ).throw_yourself()
        )
        self.input_norm = Identity()
        self.output_norm = Identity()
        self.eval_losses = get_eval_losses(args)
        self.preproc_str = args.preproc_str

    def eval_loss(
        self,
        target: torch.Tensor,
        prediction: torch.Tensor,
        input: torch.Tensor,
        additional_inputs: Dict = None,
        train_criterion: BaseCriterion = None,
    ) -> Tuple[torch.Tensor, Dict]:
        """
        Evaluates predicted PDFs based on the target and all losses in self.eval_losses. Might also make use of the input pdf and additional inputs.

        Args:
            target (torch.Tensor): ground truth PDF.
            prediction (torch.Tensor): predicted PDF.
            input (torch.Tensor): input PDF.
            additional_inputs (Dict, optional): dictionary containing additional inputs that may be relevant to the different losses.
            train_criterion (BaseCriterion, optional): Main loss used for training.

        Returns:
            Tuple[torch.Tensor, Dict]: tuple containing the loss relevant for validation and a dictionary with one entry for each loss function in self.eval_losses
        """
        additional_metrics = {}

        for l in self.eval_losses.keys():
            additional_metrics[l] = self.eval_losses[l].forward(
                target, prediction, input, additional_inputs
            )

        if train_criterion is None:
            ret_loss = additional_metrics["main_loss"]
        else:
            ret_loss = train_criterion(target, prediction, input, additional_inputs)
        return ret_loss, additional_metrics

    def predict(
        self, input: torch.Tensor, additional_inputs: Dict = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Given an input PDF and additional inputs, compute the output PDF.

        Args:
            input (torch.Tensor): the input PDF, normalized processed as present in the dataset class.
            additional_inputs (Dict, optional): dictionary containing additional inputs that may be required to perform the prediction (ex. ct number).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple containing the predicted PDF, the mean along the energy, and the intensity. The last two returns are mostly deprecated and can be returned as dummy values.
        """
        return self.predict_method(input, additional_inputs)

    def get_n_params(self) -> int:
        """.
        Returns:
            int: number of parameters of the model.
        """
        pass

    def do_training(
        self, train_ds: BaseSimDataset, val_ds: BaseSimDataset, args: Namespace
    )->float:
        """
        Method to be overridden.
        Defines procedures to train and validate the model.

        Args:
            train_ds (BaseSimDataset): training dataset.
            val_ds (BaseSimDataset): validation dataset.
            args (Namespace): object containing the run's arguments.

        Returns:
            float: main loss on validation set.
        """
        pass

    def do_evaluation(
            self, ds: BaseSimDataset, depths: torch.Tensor, args: Namespace
        )-> Tuple[float, torch.Tensor, dict]:
        """
        Method to be overridden.
        Defines procedures to evaluate the model on an evaluation set.

        Args:
            ds (BaseSimDataset): evaluation dataset.
            depths (np.ndarray): unique depths of all layers within the dataset.
            args (Namespace): object containing the run's arguments.

        Returns:
            Tuple[float, torch.Tensor, dict]: the main loss on the dataset, its value per-depth, and an additional dictionary containing a value for each loss in self.eval_losses.
        """
        pass

    def ml_train(
        self, train_ds: BaseSimDataset, val_ds: BaseSimDataset, args: Namespace
    ):
        """
        Deprecated interface method for non-dl models.

        Args:
            train_ds (BaseSimDataset): training dataset.
            val_ds (BaseSimDataset): validation dataset.
            args (Namespace): object containing the run's arguments.
        """
        pass

    def ml_test(
        self, ds: BaseSimDataset, depths: np.ndarray, args: Namespace
    ) -> Tuple[float, torch.Tensor, dict]:
        """
        Deprecated interface method for non-dl models.

        Args:
            ds (BaseSimDataset): evaluation dataset.
            depths (np.ndarray): unique depths of all layers within the dataset.
            args (Namespace): object containing the run's arguments.

        Returns:
            Tuple[float, torch.Tensor, dict]: the main loss on the dataset, its value per-depth, and an additional dictionary containing a value for each loss in self.eval_losses.
        """
        pass

    def dl_train(
        self,
        args: Namespace,
        train_ds: BaseSimDataset,
        val_ds: BaseSimDataset,
        depths: np.ndarray,
    ) -> Tuple[List[float], List[float], int, List[float]]:
        """
        Called by do_training for Deep learning methods. Overridden by the BaseDL class.

        Args:
            args (Namespace): object containing the run's arguments.
            train_ds (BaseSimDataset): training dataset.
            val_ds (BaseSimDataset): validation dataset.
            depths (np.ndarray): unique depths of all layers within the dataset.

        Returns:
            float: validation loss. 
        """
        pass

    def dl_evaluate(
        self, dl: DataLoader, criterion: Callable, depths: np.ndarray, args: Namespace
    ) -> Tuple[float, torch.Tensor, dict]:
        """
        Called by do_evaluation for Deep learning methods. Overridden by the BaseDL class.

        Args:
            dl (DataLoader): evaluation DataLoader.
            criterion (Callable): main evaluation criterion.
            depths (np.ndarray): unique depths of all layers within the dataset.
            args (Namespace): object containing the run's arguments.

        Returns:
            Tuple[float, torch.Tensor, dict]: the main loss on the dataset, its value per-depth, and an additional dictionary containing a value for each loss in self.eval_losses.
        """
        pass

    def save_decision(self, args: Namespace):
        """
        Decide whether to save the current checkpoint. Mainly used for debugging purposes.

        Args:
            args (Namespace): object containing the run's arguments.
        """
        if args.model[-1] == "n" or args.debug:
            torch.save(self.state_dict(), args.best_model_path)

    def get_latent_dim(self) -> int:
        """
        Get size of the latent dimension.

        Returns:
            int: size.
        """
        pass

    def prop_evaluate(
        self,
        epoch: int,
        args: Namespace,
        ds: BaseSimDataset,
        prev_loss: float,
        int_only: bool = False
    ) -> Dict:
        """
        Additional validation method for the proton transport task.
        Performs fast surrogate-level evaluation where compounding errors for each simulation are taken into account.
        As in the surrogate evaluation, creates a SimIterator for each simulation in the dataset, and generates them
        one by one. Performed evaluation is however shallow. 

        Args:
            epoch (int): current epoch number.
            args (Namespace): object containing the run's arguments.
            ds (BaseSimDataset): validation dataset.
            prev_loss (float): previous loss.

        Returns:
            Dict: dictionary containing the propagated loss and the MAE for the predicted intensity. Dummy values are inserted based on the kind of model.
        """
        if ds.particle_name != "protons":
            return {"prob_loss_per_pdf": 10001, "out_int_mae": prev_loss * 1.001}

        if epoch % args.prop_period != 0:
            return {"prob_loss_per_pdf": prev_loss * 1.01}

        if "surrogates" not in sys.modules:
            # circular import (ahimé!) to reuse surrogate code
            from models.surrogates import BaseSurrogate

        surrogate = BaseSurrogate(args, from_file=False)
        surrogate.model = self
        surrogate.quick_mode = True
        self.eval_losses = get_eval_losses(args, quick_mode=True)

        n_training_samples, img_size, n_channels, depths = ds.get_data_shape()
        logging.info(f"Performing prop analysis")
        args.mode = "prop"
        args.start = "start"
        for sim in ds.get_sims_iterator(args):
            _, res_df, _ = surrogate.do_evaluation(args, sim, depths * 10, ds)
        return {
            "prob_loss_per_pdf": torch.tensor(res_df["e_prob_loss_per_pdf"].mean()),
            "out_int_mae": torch.tensor(res_df["d_out_int_mae"].mean()),
        }

    def _get_metadata(self, args: Namespace) -> Dict:
        """
        Method to be overridden.
        Returns a dictionary with the relevant metadata for the current model.

        Args:
            args (Namespace): object containing the run's arguments.

        Returns:
            Dict: dictionary containing the metadata.
        """
        logging.info(f"_get_metadata not implemented")

    def _save_model_to_fs(self, args: Namespace, metadata: Dict, out_folder: str):
        """
        Mehtod to be overridden.
        Saves the current model in the current run's folder along with its metadata.

        Args:
            args (Namespace): object containing the run's arguments.
            metadata (Dict): model's metadata.
            out_folder (str): folder where to store the model.
        """
        logging.info(f"Model could not be saved, method not implemented")

    def save(self, args: Namespace, val_loss: float):
        """
        Main method to save the current model.
        Decides whether the current model should be saved based on performances.
        Takes care of saving model-independent metadata, including specifics of the dataset used.
        calls self._save_model_to_fs which needs to be overridden to save model-specific metadata as well as the model itself.


        Args:
            args (Namespace): object containing the run's arguments.
            val_loss (float): current validation loss.
        """
        out_f = os.path.join(args.output_folder, "model_folder")
        if os.path.exists(out_f) == False:
            os.mkdir(out_f)
            prev_val_loss = 10e50
        else:
            with open(os.path.join(out_f, "metadata.pkl"), "rb") as metadata_f:
                best_metadata = pickle.load(metadata_f)
            prev_val_loss = best_metadata["val_loss"]

        logging.info(f"Saving model with optimal performance")
        metadata = {
            "val_loss": val_loss,
            "bin_strat": args.bin_strat,
            "model": args.model,
            "model_scope": args.model_scope,
            "preproc_str": args.preproc_str,
            "input_folder": args.orig_input_folder,
            "use_neutron_shape": args.use_neutron_shape,
            "norm_strat": args.norm_strat,
            "het_impl": args.het_impl,
            "bin_strat": args.bin_strat,
            "secondary_bin_strat": args.secondary_bin_strat,
            "train_msteps": args.train_msteps,
            "surr_int_only": args.surr_int_only,
            #'secondary_test_folder': args.secondary_test_folder,
            "int_rnormed": args.int_rnormed,
            "wet_step": args.wet_step,
        }

        if hasattr(args, "neutron_input_folder"):
            metadata["neutron_input_folder"] = args.orig_neutron_input_folder

        if prev_val_loss < val_loss and args.save_anyway == False:
            logging.info(f"not saving the model due to performances being suboptimal")
            return
        elif args.save_anyway:
            anyway_folder = os.path.join(args.output_folder, "runs")
            if os.path.exists(anyway_folder) == False:
                os.mkdir(anyway_folder)
            id = len(os.listdir(anyway_folder))
            run_folder = os.path.join(anyway_folder, f"{id}")
            os.mkdir(run_folder)
            self._save_model_to_fs(args, metadata, run_folder)

        if prev_val_loss > val_loss:
            self._save_model_to_fs(args, metadata, out_f)

    def load(self, args: Namespace):
        """
        Method to be overridden.
        When performing surrogate-level evaluation or evaluation of the integrated surrogate, this method takes care of loading the model from the model folder.

        Args:
            args (Namespace): object containing the run's arguments.
        """
        FunctionNotImplementedException(
            f"Could not load the model, method not implemented"
        )

    def invert_tensors_to_abs_counts(
        self,
        args: Namespace,
        maps: torch.Tensor,
        intensities: torch.Tensor = None,
        is_gt: bool = False,
        secondary_bin_strat: str = None,
        preproc_str: str = None
    ) -> torch.Tensor:
        """
        Method to process the PDFs from the format used by the current model to the absolute counts.

        Args:
            args (Namespace): object containing the run's arguments.
            maps (torch.Tensor): PDFs in the format used by the model.
            intensities (torch.Tensor, optional): intensity of each PDF. If provided, returned tensors represent the absolute counts.
            is_gt (bool, optional): Whether the input maps are ground truths or predictions.

        Returns:
            torch.Tensor: processed PDFs without any model-specific preprocessing.
        """
        if secondary_bin_strat is None:
            secondary_bin_strat = args.secondary_bin_strat
            preproc_str = args.preproc_str

        pdf_norm = PDFNorm()
        edges = R_EDGES[secondary_bin_strat]
        areas = np.array(
            [np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) for i in range(len(edges) - 1)]
        )
        rad_norm = RadialNorm3D(areas)

        if "_rba_" in preproc_str:
            if is_gt == False:
                clip = torch.clip(maps, max=1, min=0) + EPSILON
                clip[clip < 1 / (clip.shape[2] * clip.shape[3]) * clip.shape[4]] = 0
            else:
                clip = maps
            ret = pdf_norm(rad_norm.backward(clip))
            if intensities is not None:
                ret = ret * intensities[:, None, None, None, None]
            return ret
        if "_rb_" not in preproc_str:
            ret = pdf_norm(maps)
            if intensities is not None:
                ret = ret * intensities[:, None, None, None, None]
            return ret

        if is_gt == False:
            clip = torch.clip(maps, max=1, min=0) + EPSILON
            clip[clip < 1 / (clip.shape[2] * clip.shape[3]) * clip.shape[4]] = 0
        else:
            clip = maps
        pdf_maps = pdf_norm(clip)
        r_inv_maps = rad_norm.backward(pdf_maps)
        ret = pdf_norm(r_inv_maps)
        if intensities is not None:
            ret = ret * intensities[:, None, None, None, None]
        return ret

    def transform_tensors_to_model_input(
        self, args: Namespace, maps: torch.Tensor, transforms
    ) -> torch.Tensor:
        """
        Applies preprocessing to PDFs and turns them in the format used by the model.

        Args:
            args (Namespace): object containing the run's arguments.
            maps (torch.Tensor): maps in the absolute counts format (with intensity).
            transforms (_type_): transform object used by the dataset tailored for the current model.

        Returns:
            torch.Tensor: PDFs in the format used by the model.
        """
        if len(maps.shape) > 5:
            transforms = torch.vmap(transforms, in_dims=0, out_dims=0)
        return transforms(maps)


class BaseDL(BaseModel):
    def __init__(self, args: Namespace):
        super().__init__(args)
        self.loss_name = "Mean Squared Error"
        self.is_legacy = True
        self.device = args.device
        self.model_scope = args.model_scope
        self.criterion = BaseMSELoss()

        if args.std_strat == "ugauss":
            self.input_norm = UnitGaussianNormalizer()
            self.output_norm = UnitGaussianNormalizer()
        else:
            self.input_norm = Identity()
            self.output_norm = Identity()

        self.input_norm.to(args.device)
        self.output_norm.to(args.device)

    def predict(
        self, input: torch.Tensor, additional_inputs: Dict = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Given an input PDF and additional inputs, compute the output PDF.
        Overridden to be performed on Deep learning models at inference time.

        Args:
            input (torch.Tensor): the input PDF, normalized and processed as present in the dataset class.
            additional_inputs (Dict, optional): dictionary containing additional inputs that may be required to perform the prediction (ex. ct number).

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor]: Tuple containing the predicted PDF, the mean along the energy, and the intensity. The last two returns are mostly deprecated and can be returned as dummy values.
        """
        with torch.inference_mode():
            return (
                self.output_norm.backward(self(self.input_norm(input.to(self.device)))),
                torch.ones((input.shape[0], self.out_channels, N_DIMS, 2)) * -1,
                torch.ones((self.out_channels, 1)) * -1,
            )

    def loss(self,
        target: torch.Tensor,
        prediction: torch.Tensor,
        input: torch.Tensor,
        additional_inputs: Dict = None,
        )-> torch.Tensor:
        """
        Function defining the main training loss. To be overridden.

        Args:
            target (torch.Tensor): ground truth PDF.
            prediction (torch.Tensor): predicted PDF.
            input (torch.Tensor): input PDF.
            additional_inputs (Dict, optional): dictionary containing additional inputs required for loss computation.

        Returns:
            torch.Tensor: loss value.
        """
        pass

    def do_training(
        self, train_ds: BaseSimDataset, val_ds: BaseSimDataset, args: Namespace
    )-> float:
        """
        Overridden from BaseModel.
        Specific to deep learning models, calls self.dl_train.

        Args:
            train_ds (BaseSimDataset): the training dataset.
            val_ds (BaseSimDataset): the validation dataset.
            args (Namespace): object containing the run's arguments.

        Returns:
            float: main validation loss.
        """
        n_training_samples, img_size, n_channels, depths = train_ds.get_data_shape()
        return self.dl_train(args, train_ds, val_ds, depths)

    def do_evaluation(
        self, ds: BaseSimDataset, depths: torch.Tensor, args: Namespace
    ) -> Tuple[float, torch.Tensor, Dict]:
        """
        Overridden from BaseModel.
        Specific to deep learning models, calls self.dl_evaluate

        Args:
            ds (BaseSimDataset): evaluation dataset.
            depths (np.ndarray): unique depths of all layers within the dataset.
            args (Namespace): object containing the run's arguments.

        Returns:
            Tuple[float, torch.Tensor, dict]: the main loss on the dataset, its value per-depth, and an additional dictionary containing a value for each loss in self.eval_losses.
        """
        logging.info(f"Using same loss criterions as in training")
        criterion = lambda preds, labels, inputs, additional_inputs: self.eval_loss(
            labels, preds, inputs, additional_inputs
        )
        dl = DataLoader(ds, batch_size=1, num_workers=args.num_workers, shuffle=False)
        loss, loss_by_depth, additional_metrics = self.dl_evaluate(
            dl, criterion, depths, args, "test"
        )
        return loss, loss_by_depth, additional_metrics

    def _save_model_to_fs(self, args: Namespace, metadata: Dict, out_folder: str):
        """
        Overridden from BaseModel.
        Specific to deep learning models. Saves the learned normalization layers. 
        Further model-specific objects need to be saved in other overridden methods. 

        Args:
            args (Namespace): object containing the run's arguments.
            metadata (Dict): dictionary containing the model's metadata.
            out_folder (str): output folder where to store the model and its metadata.
        """
        self.input_norm.to("cpu")
        self.output_norm.to("cpu")
        with open(os.path.join(out_folder, "input_norm.pkl"), "wb") as f:
            pickle.dump(self.input_norm, f)
        with open(os.path.join(out_folder, "output_norm.pkl"), "wb") as f:
            pickle.dump(self.output_norm, f)

    def load(self, args: Namespace):
        """
        Overridden from BaseModel.
        Specific to deep learning models. Loads learned normalization layers, moves their weights to used device and sets some flags.
        Further model-specific objects need to be loaded in other overridden methods. 

        Args:
            args (Namespace): object containing the run's arguments.
        """
        # torch.serialization.register_package(0, lambda x: x.device.type, lambda x, _: x.cpu())
        with open(os.path.join(args.model_folder, "input_norm.pkl"), "rb") as f:
            self.input_norm = pickle.load(f)
        with open(os.path.join(args.model_folder, "output_norm.pkl"), "rb") as f:
            self.output_norm = pickle.load(f)

        self.input_norm.is_fitted = True
        self.output_norm.is_fitted = True
        self.input_norm.to(args.device)
        self.output_norm.to(args.device)

    def _loss_iter(
        self, args: Namespace, criterion: Callable, batch: Tuple[Any]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Perform a single iteration of forwading and loss computation.

        Args:
            args (Namespace): object containing the run's arguments.
            criterion (Callable): training criterion.
            batch (Tuple[Any]): batch containing input tensors.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: tuple containing the loss for the current batch as well as the predicted tensors.
        """
        inputs, labels, _, additional_inputs = batch

        inputs = inputs.to(args.device)
        labels = labels.to(args.device)

        inputs, labels = self.input_norm(inputs), self.output_norm(labels)

        preds = self(inputs, additional_inputs[4])

        loss = criterion(labels, preds, inputs, additional_inputs[4])
        return loss, preds

    def train_one_epoch(
        self,
        dl: DataLoader,
        optimizer: optim,
        criterion: Callable,
        scheduler: LRScheduler,
        args: Namespace,
    ) -> float:
        """
        Infrastructure function for training for a single epoch.
        Discriminates execution based on the different training modealities within the application.

        Args:
            dl (DataLoader): training DataLoader.
            optimizer (optim): Optimizer for the model weights.
            criterion (Callable): Training criterion.
            scheduler (LRScheduler): Learning rate scheduler.
            args (Namespace): object containing the run's arguments.

        Returns:
            float: the current validation loss.
        """
        tot_loss = 0
        self.train()
        with tqdm(
            total=len(dl),
            desc=f"TRAINING with lr = {scheduler.get_last_lr()}",
            unit="batch",
        ) as pbar:
            for i, batch in enumerate(dl):
                if i > len(dl):
                    return tot_loss / (len(dl.dataset))
                if (
                    dl.dataset.training_modality == "standard"
                    or dl.dataset.training_modality == "wet_training"
                ):
                    loss, _ = self._loss_iter(args, criterion, batch)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                tot_loss += loss.item()
                pbar.update(1)

                if args.debug:
                    break
        return tot_loss / (len(dl.dataset))

    def dl_train(
        self,
        args: Namespace,
        train_ds: BaseSimDataset,
        val_ds: BaseSimDataset,
        depths: torch.Tensor,
    ) -> Tuple[BaseModel, List[float], List[float], int, List[float]]:
        """
        Function specific to deep learning models to perform trainings. 
        Allocates all objects required for training and instantiates dataloaders.
        Trains the model epoch-by-epoch, performing some basic validation and optionally calling self.prop_evaluate.
        At the end of each epoch, decides whether to store the current model, or to perform early stopping.

        Args:
            args (Namespace): object containing the run's arguments.
            train_ds (BaseSimDataset): Training dataset.
            val_ds (BaseSimDataset): Validation dataset.
            depths (torch.Tensor): unique depths of all layers within the dataset.

        Returns:
            float: the validation loss at the best epoch.
        """
        self.to(args.device)

        criterion = self.loss
        logging.info(f"Using loss {self.loss_name}")

        logging.info(
            f"Instantiating Adam Optimizer with starting learning rate {args.lr}"
        )
        optimizer = optim.Adam(self.parameters(), lr=args.lr)

        logging.info(
            f"Using LR reducer scheduler with patience {args.patiences[0]} and factor 0.5"
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, "min", patience=args.patiences[0], factor=0.5
        )

        logging.info(f"Fitting the normalizers on training data")
        self.input_norm.fit(train_ds.input_maps)
        self.output_norm.fit(train_ds.output_maps)
        self.input_norm.eval()
        self.output_norm.eval()
        self.input_norm.to(args.device)
        self.output_norm.to(args.device)

        logging.info(f"Instantiating dataloaders with batch size {args.batch_size}")
        train_dl = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
        )
        val_dl = DataLoader(
            val_ds,
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            shuffle=True,
        )

        self.eval_losses = get_eval_losses(args, True)

        train_losses = []
        val_losses = []
        best_val_loss = 10e20
        best_val_prop_loss = 1
        prop_metrics = {"prob_loss_per_pdf": best_val_prop_loss}
        patience = 0

        logging.info(f"Starting training for {args.epochs} epochs")
        for epoch in range(1, args.epochs + 1):
            logging.info(f"TRAINING EPOCH {epoch}")

            train_losses.append(
                self.train_one_epoch(train_dl, optimizer, criterion, scheduler, args)
            )

            logging.info(f"VALIDATING EPOCH {epoch}")
            val_loss, loss_by_depth, additional_metrics = self.dl_evaluate(
                val_dl, criterion, depths, args, "val"
            )

            # val_loss = additional_metrics['main_loss']

            val_pdf_loss = additional_metrics["prob_loss_per_pdf"]
            prop_metrics = self.prop_evaluate(
                epoch, args, val_ds, prop_metrics["prob_loss_per_pdf"]
            )
            val_losses.append(val_loss)

            logging.info(f"FINISHED EPOCH {epoch}")
            logging.info(f"Train Loss: {train_losses[-1]}")
            logging.info(f"Val Loss: {val_losses[-1]}")

            if args.use_wandb:
                metrics = {
                    "train/train_loss": train_losses[-1],
                    "val/val_main_loss": val_loss,
                    "val_pdf_loss": val_pdf_loss,
                    "val_prop_loss": prop_metrics["prob_loss_per_pdf"],
                    "epoch": epoch,
                }
                for am in additional_metrics.keys():
                    metrics[am] = additional_metrics[am]
                wandb.log(metrics)

            if best_val_prop_loss > prop_metrics["prob_loss_per_pdf"]:
                patience = 0
                logging.info(
                    f"Found a better model for propagation!!! Loss is {prop_metrics['prob_loss_per_pdf']}!!! Patiences are reset and checkpoint is saved!"
                )
                best_val_prop_loss = prop_metrics["prob_loss_per_pdf"]
                torch.save(self.state_dict(), args.best_model_path)
                best_e = epoch

            if val_losses[-1] > best_val_loss:
                patience += 1
                if patience >= args.patiences[1]:
                    logging.info(f"Early stopping condition met. Exiting training")
                    break
            else:
                patience = 0
                best_val_loss = val_losses[-1]
                logging.info(
                    f"Best model found according to training loss! Patiences are reset, but checkpoint is not necessarily saved!"
                )
                self.save_decision(args)

            scheduler.step(val_loss)

            if args.debug:
                break

        logging.info(f"Training procedure terminated")

        logging.info(f"Logging result plots")

        logging.info(f"Logging train/val loss history")
        x = np.linspace(0, epoch, epoch)

        plt.plot(x, train_losses, color="cyan", alpha=0.6, label="train loss")
        plt.plot(x, val_losses, color="orange", alpha=0.6, label="val loss")
        plt.legend()
        plt.grid()

        plt.title("Train/Val loss")
        plt.xlabel("Epoch num")
        plt.ylabel("Average Loss (Cross Entropy)")

        plt.savefig(
            os.path.join(args.output_folder, "imgs", f"{args.cur_exp}_loss_history.png")
        )
        plt.close()

        if args.use_wandb:
            wandb.log({"val_loss": best_val_loss, "val_prop_loss": best_val_prop_loss})

        return best_val_prop_loss

    def _eval_iter(
            self, args: Namespace, criterion: Callable, batch: Tuple[Any]
        )-> Tuple[Tuple[torch.Tensor, Dict], torch.Tensor]:
        """
        Perform prediction of a single batch and evaluates the results.

        Args:
            args (Namespace): object containing the run's arguments.
            criterion (Callable): main training criterion.
            batch (Tuple[Any]): input batch.

        Returns:
            Tuple[Tuple[torch.Tensor, Dict], torch.Tensor]: the return of self.eval_losses together with the predictions.
        """
        (
            inputs,
            labels,
            batch_depths,
            (
                input_intensities,
                output_intensities,
                layer_ids,
                simulation_ids,
                additional_inputs,
            ),
        ) = batch
        inputs = inputs.to(args.device)
        labels = labels.to(args.device)

        preds, _, _ = self.predict(
            inputs, additional_inputs
        )  # self.output_norm(self(self.input_norm(inputs),additional_inputs))

        return (
            self.eval_loss(labels, preds, inputs, additional_inputs, self.criterion),
            preds,
        )

    def dl_evaluate(
        self,
        dl: DataLoader,
        criterion: Callable,
        depths: np.ndarray,
        args: Namespace,
        split: str,
    ) -> Tuple[float, torch.Tensor, Dict]:
        """
        Called by do_evaluation for deep models.
        Basic evaluation on an evaluation dataset. Discriminates between different train modalities.

        Args:
            dl (DataLoader): evaluation DataLoader.
            criterion (Callable): main Training criterion
            depths (np.ndarray): unique depths of all layers within the dataset.
            args (Namespace): object containing the run's arguments.
            split (str): the dataset's split.

        Returns:
            Tuple[float, torch.Tensor, dict]: the main loss on the dataset, its value per-depth, and an additional dictionary containing a value for each loss in self.eval_losses.
        """
        loss_by_depth = np.zeros(depths.shape)
        depth_counts = np.zeros(depths.shape)

        wdb_logs = {}
        mae = nn.L1Loss()
        tot_am = {}

        self.eval()
        tot_loss = 0
        with torch.inference_mode():
            with tqdm(total=len(dl), desc=f"VALIDATING", unit="batch") as pbar:
                for i, batch in enumerate(dl):
                    if (
                        dl.dataset.training_modality == "standard"
                        or dl.dataset.training_modality == "wet_training"
                    ):
                        (
                            inputs,
                            labels,
                            batch_depths,
                            (
                                input_intensities,
                                output_intensities,
                                layer_ids,
                                simulation_ids,
                                additional_inputs,
                            ),
                        ) = batch
                        (loss, additional_metrics), preds = self._eval_iter(
                            args, self.criterion, batch
                        )

                    for am in additional_metrics.keys():
                        if am not in tot_am:
                            tot_am[am] = 0
                        tot_am[am] += additional_metrics[am].item()

                    tot_loss += loss.item()

                    depth_i = np.argmax(depths == float(batch_depths[0]))
                    loss_by_depth[depth_i] += loss
                    depth_counts[depth_i] += dl.batch_size

                    pbar.update(1)
                    if split == "test" and args.use_wandb and i < args.max_wandb_logs:
                        wdb_logs = increment_logs(
                            wdb_logs,
                            inputs,
                            preds,
                            labels,
                            layer_ids,
                            simulation_ids,
                            input_intensities,
                            output_intensities,
                            batch_depths,
                            i,
                            loss,
                        )

                    if args.debug:
                        break

        for am in tot_am:
            tot_am[am] = tot_am[am] / len(dl.dataset)

        return tot_loss / (len(dl.dataset)), loss_by_depth / depth_counts, tot_am

    def get_n_params(self) -> int:
        model_parameters = filter(lambda p: p.requires_grad, self.parameters())
        return sum([np.prod(p.size()) for p in model_parameters])