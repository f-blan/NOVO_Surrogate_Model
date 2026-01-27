from argparse import Namespace
from data_classes.ParticleDataset3D import ParticleDataset3D
from data_classes.ProtonsDataset3D import ProtonsDataset3D
import xarray as xr
from typing import List, Tuple
import os

from consts.exceptions import DataInconsistencyException
from consts.proton_therapy import RANGE_TH
import torch


class NeutronsDataset3D(ProtonsDataset3D):
    """
    Subclasses ProtonsDataset3D and override properties and methods to allow correct reading of neutron datasets.

    """
    def __init__(self, split: str, args: Namespace, skip_loading: bool = False) -> None:
        self.input_filter_threshold = 0.00001
        self.output_filter_threshold = 0.000001
        self.absolute_threshold = 100
        self.particle_name = "protons"
        self.secondary_bin_strat = args.secondary_bin_strat
        self.bin_strat = self.secondary_bin_strat
        self.first_read = False
        self.use_neutrons_shape = args.use_neutron_shape
        self.secondary_tensor_shapes = args.tensor_shapes[args.secondary_bin_strat][:3]

        if hasattr(args, "neutron_input_folder") == False:
            args.neutron_input_folder = args.input_folder

        if hasattr(self, "output_filter_threshold") == False:
            self.output_filter_threshold = RANGE_TH
        ParticleDataset3D.__init__(self, split, args, skip_loading)

        self.particle_name = "neutrons"

    def check_depth_condition(self, input_depth: float, output_depth: float) -> bool:
        return input_depth != output_depth / 10

    def get_proton_maps(self, shift: int = 1, sim_order: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return the input and output PDFs. 
        Used for creating the training dataset in the stats predictor classes for predicting the neutron intensity, and when args.use_proton_feats is set to true.
        As in those cases the dataset doesn't load automatically the output tensors for the proton task, these are obtained by shifting the input data by one position.

        Args:
            shift (int, optional): How large should the shift in positions be between an input tensor and the output one.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: input and output maps
        """
        ret_inp = []
        ret_out = []
        for sim in sim_order:
            idxs = self.starting_e == sim
            cur_maps = self.input_maps[idxs]
            ret_inp.append(cur_maps[:-shift])
            ret_out.append(cur_maps[shift:])
        return torch.concatenate(ret_inp, dim=0), torch.concatenate(ret_out, dim=0)

    def _get_shape_transform(self) -> torch.nn.Module:
        """
        Define how to reshape the input and output tensors so that their shapes match.

        Returns:
            torch.nn.Module: reshaping transformation.
        """
        if self.use_neutrons_shape == False:
            return torch.nn.Upsample(size=self.tensor_shapes[:3], mode="trilinear")
        else:
            return torch.nn.Upsample(
                size=self.secondary_tensor_shapes[:3], mode="trilinear"
            )

    def _check_consistency(
        self, i_cube: xr.DataArray, o_cube: xr.DataArray, z_i: float, z_o: float
    ) -> Tuple[xr.DataArray, xr.DataArray]:
        """
        Overridden from ProtonsDataset3D.
        Check whether the provided input and output cube follow the expected formats.
        Removes envelopes of the .nc files and returns the actual data cubes.

        Args:
            i_cube (xr.DataArray): xarray enveloping the input cube.
            o_cube (xr.DataArray): xarray enveloping the output cube
            z_i (float): input depth.
            z_o (float): output depth.

        Raises:
            DataInconsistencyException: when provided cubes don't follow the expected format.

        Returns:
            Tuple[xr.DataArray, xr.DataArray]: return the actual cubes containing the PDF data along with metadata.
        """
        if (
            f"{self.particle_name}_{z_i}_all_data" not in i_cube.data_vars
            or f"{self.particle_name}_{z_o}_all_data" not in o_cube.data_vars
        ):
            if (
                hasattr(i_cube.__xarray_dataarray_variable__, "description") == False
                or f"neutrons_{z_o*10}_all_data" not in o_cube
            ):
                raise DataInconsistencyException(
                    f"The provided data cube {i_cube} or {o_cube} doesn't contain data in the recognized format"
                )
            else:
                return (
                    i_cube.__xarray_dataarray_variable__,
                    o_cube[f"neutrons_{z_o*10}_all_data"],
                )
        else:
            return (
                i_cube[f"{self.particle_name}_{z_i}_all_data"],
                o_cube[f"neutrons_{z_o}_all_data"],
            )

    def _out_th_condition(
        self, out_particles: int, primary_intensity: int, input_intensity: int
    ) -> bool:
        """
        Overridden from ProtonsDataset3D.
        Checks whether range has been reached according to a threshold between intensities.
        Condition is typically reached when input intensity is below 10k and the produced particles are below a small percentage of the input.
        This could be revised.

        Args:
            out_particles (int): current output intensity.
            primary_intensity (int): starting primary intensity.
            input_intensity (int): current input intensity.

        Returns:
            bool: whether range has been reached or not.
        """
        if input_intensity < 10000:
            return (
                out_particles < primary_intensity * self.output_filter_threshold
            ) or (out_particles < self.absolute_threshold)
        else:
            return False

    def _get_output_name(
        self,
        simulation_dir: str,
        listdir: List[str],
        i: int,
        cube_name: str,
        sim_name: str,
        args: Namespace,
    ) -> Tuple[str, str]:
        """
        Overridden from ParticleDataset3D.
        Given an input cube, get the name and path of its output. 
        For Neutrons dataset, the args.neutron_input_folder needs to be checked for outputs respecting all relevant conditions.
        Can also locate files for datasets with a different primary intensity.

        Args:
            simulation_dir (str): directory of the simulation.
            listdir (List[str]): list of all files with relevant binning_strategy within the directory.
            i (int): index of the input within listdir.
            cube_name (str): name of the input file.
            sim_name (str): name of the simulation.
            args (Namespace): object containing the run's arguments.

        Returns:
            Tuple[str, str]: tuple containing the output path and name.
        """
        depth = float(cube_name.split("_")[-2])
        if self.split == "test":
            neutron_sim_folder = os.path.join(
                (
                    args.secondary_test_folder
                    if args.secondary_test_folder != ""
                    else args.neutron_input_folder
                ),
                self.split,
                sim_name,
            )
        else:
            neutron_sim_folder = os.path.join(
                args.neutron_input_folder, self.split, sim_name
            )
        if os.path.exists(neutron_sim_folder) == False:
            raise DataInconsistencyException(
                f"You are asking for neutron data for sim {sim_name}, but folder {neutron_sim_folder} does not exist!"
            )
        neutron_file = os.path.join(
            neutron_sim_folder,
            f"{self.secondary_bin_strat}cube_neutrons_{depth}_data.nc",
        )
        return neutron_file, f"{self.secondary_bin_strat}cube_neutrons_{depth}_data.nc"
