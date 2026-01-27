import torch.utils.data as data
import torchvision.transforms as transforms
from torchvision.transforms import Compose
from typing import Tuple, Any
import numpy as np
import torch
import os
import pandas as pd
from argparse import Namespace
import logging
from data_classes.transforms import MaxNorm, PDFNorm, RadialNorm3D

from typing import Tuple, Iterator, Dict

import matplotlib.pyplot as plt
from consts.proton_therapy import RANGE_TH, E_NORM_F, I_NORM_F, MAX_I
from consts.misc import R_EDGES
from consts.exceptions import FunctionNotImplementedException, InvalidArgumentException
from utils.tensor_ops import generate_pdf_from_moments
from utils.medical_utils import e_spread_function
import re
import pickle as pkl
import torch
from utils.tensor_ops import (
    shift_and_concatenate,
    compute_mean_energy,
    mean_std_positions,
)
from utils.medical_utils import get_water_equivalent_thickness

import collections.abc
from itertools import islice

class SimIterator:
    """
    Class containing all data related to a single simulation.
    Used for surrogate-level evaluation.
    """
    def __init__(
        self,
        name: str,
        input_maps: torch.Tensor,
        input_intensities: torch.Tensor,
        input_intensities_u: torch.Tensor,
        output_maps: torch.Tensor,
        output_intensities: torch.Tensor,
        output_intensities_u: torch.Tensor,
        depths: torch.Tensor,
        input_moments: torch.Tensor,
        output_moments: torch.Tensor,
        ct_nums: torch.Tensor,
        mat_ids: torch.Tensor,
        mat_densities: torch.Tensor,
        starting_e: torch.Tensor,
        water_eq_thickness: torch.Tensor,
        absolute_thickness: torch.Tensor,
        wet_step: float,
        device: str,
        start_index: int,
        dose_delivered: torch.Tensor = None,
    ):

        self.name = name
        self.input_maps = input_maps
        self.output_maps = output_maps
        self.input_intensities = input_intensities
        self.input_intensities_u = input_intensities_u
        self.output_intensities = output_intensities
        self.output_intensities_u = output_intensities_u
        self.depths = depths.unsqueeze(1)
        self.ct_nums = ct_nums
        self.mat_ids = mat_ids
        self.mat_densities = mat_densities
        self.device = device
        self.starting_e = torch.ones(starting_e.shape) * input_moments[:, 0, 1, 0].max()
        self.primary_intensity = self.input_intensities_u[0]
        range_threshold = RANGE_TH
        self.start_index = start_index
        self.input_moments = input_moments
        self.output_moments = output_moments
        self.sim_energy = float(name.split("MeV")[0])
        self.water_eq_thickness = water_eq_thickness
        self.absolute_thickness = absolute_thickness
        self.wet_step = torch.tensor([wet_step])
        self.dose_delivered = dose_delivered

        self.range = self.depths[
            np.argmax(output_intensities < self.primary_intensity * range_threshold)
        ]
        if self.range == 0:
            self.range = len(self.depths)

        self.cur = -1
        self.z_res = self.depths[1] - self.depths[0]

    def process_for_wet_surrogate(self):
        index_keeps = self.depths[1:] != self.depths[:-1]
        for name, val in vars(self).items():
            if isinstance(val, torch.Tensor):
                # 1) compute your new tensor
                new_val = val
                # 2) set it back onto the object
                setattr(self, name, new_val)

    def get_entering_map(self) -> torch.Tensor:
        return self.input_maps[0]

    def adjust_to_length(self, l: int):
        for attr, val in list(vars(self).items()):
            if isinstance(val, collections.abc.Sequence) and not isinstance(
                val, (str, bytes, bytearray)
            ):
                setattr(self, attr, val[:l])
            elif (
                isinstance(val, collections.abc.Iterable)
                and isinstance(val, torch.Tensor)
                and val.dim() != 0
                and val.shape[0] >= l
            ):
                setattr(self, attr, val[:l])

    def get_cur(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, bool, Tuple[int, int, int, float, float]]:
        add_ret = {
            "input_intensity": self.input_intensities[[self.cur], :].to(self.device),
            "input_intensity_u": self.input_intensities_u[[self.cur]].to(self.device),
            "out_intensity": self.output_intensities[[self.cur], :].to(self.device),
            "out_intensity_u": self.output_intensities_u[[self.cur]].to(self.device),
            "depth": self.depths[self.cur].to(self.device),
            "input_moments": self.input_moments[[self.cur]].to(self.device),
            "output_moments": self.output_moments[[self.cur]].to(self.device),
            "ct_num": self.ct_nums[[self.cur]].to(self.device),
            "mat_id": self.mat_ids[[self.cur]].to(self.device),
            "mat_density": self.mat_densities[[self.cur]].to(self.device),
            "starting_e": self.starting_e[[self.cur]].to(self.device),
            "cur_index": self.start_index + self.cur,
            "ct_num": self.ct_nums[[self.cur]].to(self.device),
            "water_eq_thickness": self.water_eq_thickness[[self.cur]].to(self.device),
            "abs_thickness": self.absolute_thickness[[self.cur]].to(self.device),
            "wet_step": self.wet_step,
        }
        return (
            self.input_maps[self.cur].to(self.device).unsqueeze(dim=0),
            self.output_maps[self.cur].to(self.device).unsqueeze(dim=0),
            self.output_intensities[self.cur] <= self.primary_intensity * RANGE_TH,
            add_ret,
        )

    def get_iterator(
        self,
    ) -> Iterator[
        Tuple[torch.Tensor, torch.Tensor, bool, Tuple[int, int, int, float, float]]
    ]:
        while self.cur < len(self.depths) - 1:
            self.cur += 1
            yield self.get_cur()

    def skip_positions(self, n: int):
        self.cur += n - 1

class BaseSimDataset(data.Dataset):
    """
    Class for containing an entire dataset of simulations with different starting energy and phantom composition.
    Stores the PDFs at each layer as well as the intensity and other metadata.

    """
    def __init__(self, split: str, args: Namespace, skip_loading: bool = False) -> None:
        logging.info(f"reading split {split}")
        self.split = split

        self.debug = args.debug                                             # Whether debug mode is enabled
        self.particle_name = "protons"                                      # Particle type represented in the dataset's output maps
        self.n_primaries = args.n_primaries

        self.bin_strat = args.bin_strat                                     # Binning strategy used for the input
        self.secondary_bin_strat = args.secondary_bin_strat                 # Binning strategy used for the output

        self.input_folder = os.path.join(args.input_folder, split)
        self.input_maps = []                                                # Input images
        self.output_maps = []                                               # Output images
        self.labels = []                                                    # Identifier of the simulation + layer of the image pair
        self.input_intensities = []                                         # Input intensity in the layer
        self.output_intensities = []                                        # Output intensity in the layer
        
        self.ct_nums = []                                                   # CT number of the layer
        self.mat_ids = []                                                   # Material ID of the layer
        self.mat_densities = []                                             # Material density of the layer
        self.depths = []                                                    # Depth of the layer in mm
        self.abs_pos = []                                                   # Position of the layer in the respective simulation
        self.max_pos = []                                                   # Maximum absolute position for the current simulation
        self.sim_depths = []                                                # Maximum depth for the current simulation
        self.sims = []                                                      # Names of each simulation
        self.dims = None
        self.output_dims = None
        self.dose_delivered = []

        self.ranges = []

        self.input_mean_e = []                                              # The average energy of the particles entering the layer
        self.output_mean_e = []                                             # The average energy of the particles exiting the layer

        self.energy_losses = (
            []
        )                                                                   # The average energy lost by each particle after exiting the layer

        self.het = args.model[0] == "h"

        # Compute the spatial area occupied by each R bin within the input and output discretizations
        edges = R_EDGES[self.bin_strat]                                     
        self.input_areas = np.array(
            [np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) for i in range(len(edges) - 1)]
        )

        edges = R_EDGES[self.secondary_bin_strat]
        self.output_areas = np.array(
            [np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) for i in range(len(edges) - 1)]
        )

        # Take the preprocessing pipeline
        self.input_transforms, self.output_transforms = self._get_transforms(args)

        if skip_loading:
            logging.info(f"Loading of the dataset has been skipped")
            return

        logging.info(f"Reading split directory {self.input_folder}")
        self._read_dataset(args, self.input_folder)

        # Fluences in absolute counts
        self.input_maps_abs_counts = torch.clone(self.input_maps.float())
        self.output_maps_abs_counts = torch.clone(self.output_maps.float())
        
        # Fluences after transformations
        self.input_maps = self.input_transforms(self.input_maps).float()
        self.output_maps = self.output_transforms(self.output_maps).float()

        # Normalized intensities
        self.input_intensities = torch.tensor(self.input_intensities, dtype=torch.float64)
        self.output_intensities = torch.tensor(self.output_intensities, dtype=torch.float64)

        self.input_intensities_normed = (self.input_intensities / MAX_I).unsqueeze(1)
        self.output_intensities_normed = (self.output_intensities / MAX_I).unsqueeze(1)

        # Mean and standard deviation along all dimensions. Shape is [B, 3, 2], where 3 is the number of dimensions, 2 stands for the moment (mean and std)
        input_means, input_stds = mean_std_positions(
            self.input_maps_abs_counts,
            self.bin_strat
        )
        output_means, output_stds = mean_std_positions(
            self.output_maps_abs_counts,
            self.bin_strat if args.model[-1] != "n" else self.secondary_bin_strat,
        )

        self.input_moments = torch.stack((input_means, input_stds), dim=3)
        self.output_moments = torch.stack((output_means, output_stds), dim=3)

        self.depths = torch.tensor(self.depths)
        self.abs_pos = torch.tensor(self.abs_pos)
        self.max_pos = torch.tensor(self.max_pos)
        self.sim_depths = torch.tensor(self.sim_depths)
        self.ct_nums = torch.tensor(self.ct_nums)
        self.mat_ids = torch.tensor(self.mat_ids)
        self.mat_densities = torch.tensor(self.mat_densities)
        self.dose_delivered = torch.tensor(self.dose_delivered)

        # Geometry functions from the CT number and input energy of the proton beam
        self.water_eq_thickness = get_water_equivalent_thickness(
            self.mat_ids, self.mat_densities, self.input_moments[:, 0, 1, 0]
        )
        self.absolute_thickness = torch.ones_like(self.water_eq_thickness) * 0.5

        self.wet_step = args.wet_step                                                       # q_max from the paper                                     

        self.z_res = self.depths[1] - self.depths[0]
        self.starting_e = self._extract_starting_energies()
        args.output_dims = self.output_dims
        self.aug_str = args.aug_str
        self.orig_length = self.input_maps.shape[0]
        self.device = args.device
        self.in_channels = args.in_channels
        self.out_channels = args.out_channels
        self.training_modality = args.train_modality
        self.train_msteps = args.train_msteps
        unique_strings = list(set(self.sims))
        string_to_int = {s: i for i, s in enumerate(unique_strings)}
        int_list = [string_to_int[s] for s in self.sims]
        self.sim_ids = (
            torch.tensor(int_list)
            if self.split == "train"
            else torch.tensor(int_list) + 100
        )
        if self.split == "test":
            self.sim_ids = self.sim_ids + 100

        if self.training_modality != "multi-step" and self.train_msteps != 1:
            raise Exception(
                f"Using non-standard combination of train_modality {self.training_modality} and train_msteps {self.train_msteps}"
            )

        if args.het_impl == "c_wet":
            self.extend_to_wet()

            if self.training_modality != "standard":
                raise InvalidArgumentException(
                    f"Attempting to train a wet fno model in non-standard train modality. This is not implemented"
                )
            self.training_modality = "wet_training"
    
    def extend_to_wet(self):
        """
        Extends the current dataset to allow WET training and evaluation

        For trainin split, the amount of data points is inflated by considering all possible pairs of layers with difference between 1 and self.wet_step in their abs_pos.
        For validation and test split, the data points are not inflated. The dataset is divided in non-overlapping windows of length of self.wet_step,
        all datapoints in the window are modified to have the first point in the window as the input and the current point as the output. Water equivalent thickness
        are also turned into the sum of all WETs between the input and output data point.
        """
        logging.info(f"Extending to c_wet fno implementation")
        logging.info(f"Inflating the dataset for up to {self.wet_step}")
        cur_output_maps = shift_and_concatenate(self.output_maps, self.wet_step, True)
        cur_absolute_thicknesses = shift_and_concatenate(
            self.absolute_thickness.unsqueeze(1), self.wet_step, True
        )
        cur_water_eq_thicknesses = shift_and_concatenate(
            self.water_eq_thickness.unsqueeze(1), self.wet_step, True
        )

        for i in range(1, self.wet_step):
            cur_output_maps[np.where(self.max_pos - self.abs_pos <= i), i] = 0
            cur_absolute_thicknesses[np.where(self.max_pos - self.abs_pos <= i), i] = 0
            cur_water_eq_thicknesses[np.where(self.max_pos - self.abs_pos <= i), i] = 0

        final_inps = []
        final_outs = []
        final_abs_thick = []
        final_water_eq_thick = []
        final_depths = []
        final_sims = []
        final_cts = []

        if self.split == "train":
            for i in range(cur_output_maps.shape[0]):
                cur_max_pos = self.max_pos[i]
                cur_abs_pos = self.abs_pos[i]
                for j in range(cur_output_maps.shape[1]):
                    pos = i + j
                    final_inps.append(self.input_maps[i : i + 1])
                    final_depths.append(
                        self.depths[pos : pos + 1]
                        if pos < len(self.depths)
                        else torch.tensor([0])
                    )
                    final_outs.append(cur_output_maps[i : i + 1, j : j + 1])
                    final_abs_thick.append(
                        cur_absolute_thicknesses[i : i + 1, : j + 1].sum().unsqueeze(0)
                    )
                    final_water_eq_thick.append(
                        cur_water_eq_thicknesses[i : i + 1, : j + 1].sum().unsqueeze(0)
                    )
                    final_sims.append(self.sims[i])
                    final_cts.append(self.ct_nums[i:i+1])
        else:
            i = 0
            while i < len(self.input_maps)-1:
                cur_max_pos = self.max_pos[i]
                cur_abs_pos = self.abs_pos[i]
                for j in range(self.wet_step):
                    pos = i + j
                    if cur_abs_pos + j >= cur_max_pos:
                        leftover = j - 1
                        break
                    final_inps.append(self.input_maps[i : i + 1])
                    final_depths.append(self.depths[i + j : i + j + 1])
                    final_outs.append(cur_output_maps[i : i + 1, j : j + 1])
                    final_abs_thick.append(
                        cur_absolute_thicknesses[i : i + 1, : j + 1].sum().unsqueeze(0)
                    )
                    final_water_eq_thick.append(
                        cur_water_eq_thicknesses[i : i + 1, : j + 1].sum().unsqueeze(0)
                    )
                    final_sims.append(self.sims[i])
                    final_cts.append(self.ct_nums[i:i+1])
                    leftover = j

                i += leftover + 1
                
            final_inps = final_inps[: len(self.input_maps)]
        self.sims = final_sims
        self.depths = torch.cat(final_depths, dim=0)
        self.water_eq_thickness = torch.cat(final_water_eq_thick, dim=0).unsqueeze(1)
        self.absolute_thickness = torch.cat(final_abs_thick, dim=0).unsqueeze(1)
        self.input_maps = torch.cat(final_inps, dim=0)
        self.output_maps = torch.cat(final_outs, dim=0)
        self.ct_nums = torch.cat(final_cts, dim=0)
    
    def _get_shape_transform(self) -> torch.nn.Module:
        """
        Define how to reshape the input and output tensors so that their shapes match.

        Returns:
            torch.nn.Module: reshaping transformation.
        """
        return torch.nn.Upsample(size=self.tensor_shapes[:3], mode="trilinear")

    def _get_transforms(self, args: Namespace) -> Compose:
        """
        Get transforms to be aplpied to the data.

        Args:
            args (Namespace): object containing the run's arguments.

        Returns:
            Compose: transform pipeline.
        """
        ret = []

        ret.append(self._get_shape_transform())

        match args.norm_strat:
            case "max":
                ret.append(MaxNorm())
            case "pdf":
                ret.append(PDFNorm())

        return Compose(ret), Compose(ret)
    
    def get_sims_iterator(
        self, args: Namespace, sim: str = ""
    ) -> Iterator[SimIterator]:
        """
        Create a SimIterator object for each simulation within the dataset.

        Args:
            args (Namespace): object containing the run's arguments.
            sim (str, optional): allows specifying which simulation in particular needs to be yielded. If empty, fetches all simulations within the dataset.

        Yields:
            Iterator[SimIterator]: an iterator object containing all requested simulations in the form of a SimIterator.
        """
        sim_paths = {}
        if sim == "":
            sim_set = set(self.sims)
        else:
            sim_set = set([sim])
        for sim_path in sim_set:
            sim_paths[sim_path] = []

        for i, sim_path in enumerate(self.sims):
            if sim_path in sim_set:
                sim_paths[sim_path].append(i)

        for sim_path in sim_paths.keys():
            ids = np.array(sim_paths[sim_path])
            yield SimIterator(
                sim_path,
                self.input_maps[ids],
                self.input_intensities_normed[ids],
                self.input_intensities[ids],
                self.output_maps[ids],
                self.output_intensities_normed[ids],
                self.output_intensities[ids],
                self.depths[ids],
                self.input_moments[ids],
                self.output_moments[ids],
                self.ct_nums[ids],
                self.mat_ids[ids],
                self.mat_densities[ids],
                self.starting_e[ids],
                self.water_eq_thickness[ids],
                self.absolute_thickness[ids],
                self.wet_step,
                args.device,
                ids.min(),
                dose_delivered= None if len(self.dose_delivered) == 0 else self.dose_delivered[ids],
            )

    def _extract_starting_energies(self):
        ret = []
        for i, s in enumerate(self.sims):
            ret.append(float(re.search(r"[-+]?\d*\.\d+|\d+", s).group()))
        return torch.tensor(ret)

    def get_proton_maps(self, shift: int = 1, sim_order: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the input and output PDFs. Used for creating the training dataset in the stats predictor classes.

        Args:
            shift (int, optional): Whether a shift should be applied. Not relevant in this class.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: input and output maps
        """
        return self.input_maps, self.output_maps

    def get_per_sim_removed_data(self, remove_n: int = 1, sim_order: torch.Tensor = None) -> Dict:
        """
        For each simulation in the dataset, return a subset of the simulated layers' properties by removing remove_n ones from the end of the simulation

        Args:
            remove_n (int, optional): number of layers to be removed from the end of each simulation. Defaults to 1.
            sim_order (torch.Tensor, optional): set the order of the simulations within the returned dictionary. Defaults to None (random order).

        Returns:
            Dict: dictionary containing the most important features for each layer
        """
        ds_feats = {
            "ct_nums": [],
            "starting_e": [],
            "depths": [],
            "output_intensities": [],
            "input_intensities": [],
            "mat_densities": [],
            "mat_ids": [],
            "input_moments": [],
        }
        for sim in sim_order if sim_order is not None else self.sim_ids:
            idxs = self.starting_e == sim
            for k in ds_feats.keys():
                if remove_n == 0:
                    ds_feats[k].append(getattr(self, k)[idxs])
                else:
                    ds_feats[k].append(getattr(self, k)[idxs][:-remove_n])
        for k in ds_feats.keys():
            ds_feats[k] = torch.concatenate(ds_feats[k], dim=0)
        return ds_feats

    def get_additional_inputs(self, i: int = None) -> Dict:
        """
        Method to obtain additional inputs related to a given index. Used in surrogate-level evaluation.

        Args:
            i (int, optional): when provided, only returns additional inputs related to index i. Otherwise, return the entire data.

        Raises:
            FunctionNotImplementedException: raised when teacher forcing paradigm is in place.

        Returns:
            Dict: dictionary containing all additional data auxiliary to pdfs.
        """
        if i is None:
            if "tf" in self.aug_str:
                raise FunctionNotImplementedException(
                    f"The teacher forcing paradigm is not implemented for additional inputs without index"
                )
            return {
                "mean": self.input_mean_e_normed,
                "intensity": self.input_intensities_normed,
                "depth": self.depths,
                "starting_e": self.starting_e,
                "i_unnormed": self.input_intensities,
                "out_dephs": self.depths,
                "ct_nums": self.ct_nums,
                "densities": self.mat_densities,
                "mat_ids": self.mat_ids,
                "input_areas": self.input_areas,
                "output_areas": self.output_areas,
            }
        # max_lag = self.abs_pos[i]
        # time_lags = self.input_maps[i - min(max_lag, self.time_lag_degree): i]
        # if max_lag < self.time_lag_degree:
        #    time_lags = torch.cat(torch.zeros_like(self.input_maps[i]).unsqueeze(0), time_lags)
        return {
            "intensity": self.input_intensities_normed[:i:],
            "depth": self.depths[:i:],
            "starting_e": self.starting_e[:i:],
            "i_unnormed": self.input_intensities[:i:],
            "lago_depths": self.depths[i : i + self.out_channels],
            "lago_intensities": self.output_intensities[i : i + self.out_channels],
            "lago_means": self.output_mean_e[i : i + self.out_channels],
            "lago_moments": self.output_moments[i : i + self.out_channels].permute(
                (1, 0, 2, 3)
            ),
            "lagi_depths": self.depths[max(0, i - self.in_channels) : i + 1],
            "ct_nums": self.ct_nums[i : i + self.out_channels],
            "densities": self.mat_densities[i : i + self.out_channels],
            "mat_ids": self.mat_ids[i : i + self.out_channels],
            "input_areas": self.input_areas,
            "output_areas": self.output_areas,
        }
    
    def _read_dataset(self, args: Namespace, input_folder: str) -> None:
        """
        Method to be overridden by subclasses based on the kind of dataset that needs to be read.
        The implementation within this class is related to older versions of the datasets.

        Args:
            args (Namespace): object containing the run's arguments.
            input_folder (str): folder containing all simulations.
        """
        pass

    def _read_directory(
        self,
        directory: str,
        simulation_name: str,
        layer_name: str,
    ) -> bool:
        """
        Deprecated method to be overridden by subclasses for reading a given simulation directory.

        Args:
            directory (str): path of the simulation directory.
            simulation_name (str): simulation name.
            layer_name (str): name of the layer to be read.

        Returns:
            bool: whether reading was successful or not.
        """
        logging.info("CALLING SUPERCLASS DIRECTORY READING")
    
    def _standard_getitem(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]]:
        """
        Standard implementation of __getitem__.

        Args:
            index (int): index of the requested datapoint.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]]: as in the __getitem__ method.
        """
        add_inps = self.get_additional_inputs(index)

        return (
            self.input_maps[index],
            self.output_maps[index],
            self.depths[index],
            (
                self.input_intensities[index],
                self.output_intensities[index],
                self.labels[index],
                self.sims[index],
                {
                    "ct_nums": add_inps["ct_nums"],
                    "densities": add_inps["densities"],
                    "intensities": add_inps["lago_intensities"],
                },
            ),
        )

    def _wet_getitem(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]]:
        """
        Getitem implementation for the WET training modality.

        Args:
            index (int): index of the requested datapoint.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict]]: as in the main method, but the dict contains wet-related arguments.
        """
        return (
            self.input_maps[index],
            self.output_maps[index],
            self.depths[index],
            (
                torch.zeros((1)),
                torch.zeros((1)),
                torch.zeros((1)),
                torch.zeros((1)),
                {
                    "abs_thickness": self.absolute_thickness[index],
                    "water_eq_thickness": self.water_eq_thickness[index],
                    "ct_nums": self.ct_nums[index],
                    "wet_step": self.wet_step,
                },
            ),
        )

    def __getitem__(
        self, index: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[Any]]:
        """
        Returns the datapoint at the given index. Returns additional inputs that can also be batched.
        Implemented in several ways depending on the training modality.

        Args:
            index (int): index of the requested datapoint.

        Raises:
            FunctionNotImplementedException: raised on unknown training modalities.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Tuple[Any]]: the input pdf, output pdf, output depth, and a tuple containing several additional inputs. 
        """
        match self.training_modality:
            case "standard":
                return self._standard_getitem(index)
            case "wet_training":
                return self._wet_getitem(index)
            case _:
                raise FunctionNotImplementedException(
                    f"Attempting to train with modality {self.training_modality}, but it is not implemented"
                )
    
    def __len__(self) -> int:
        """
        Returns the length of the dataset. Overridden from the torch Dataset class.

        Returns:
            int: length of the dataset.
        """
        return len(self.input_maps)

    def to_df(
        self, args: Namespace
    ) -> pd.DataFrame:
        dataframe = {
            "sim_name": self.sims,
            "sim_energy": self.starting_e,
            "abs_pos": self.abs_pos,
            "cur_depth": self.depths,
            "sim_depth": self.sim_depths,
            "input_intensity_unnormed": self.input_intensities,
            "input_intensity": self.input_intensities_normed,
            "output_intensity_unnormed": self.output_intensities,
            "output_intensity": self.output_intensities_normed,
            "ct_num": self.ct_nums,
            "mat_density": self.mat_densities,
        }
        for k in dataframe.keys():
            if isinstance(dataframe[k], torch.Tensor) or isinstance(
                dataframe[k], np.ndarray
            ):
                dataframe[k] = dataframe[k].flatten().squeeze()

        return pd.DataFrame(dataframe)