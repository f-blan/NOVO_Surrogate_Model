from argparse import Namespace
from data_classes.ParticleDataset3D import ParticleDataset3D
import xarray as xr
from typing import Tuple

from consts.exceptions import DataInconsistencyException
import logging
from consts.proton_therapy import RANGE_TH
from consts.misc import R_EDGES, E_EDGES, T_EDGES
import os
import numpy as np
import matplotlib.pyplot as plt


class ProtonsDataset3D(ParticleDataset3D):
    """
    Subclass of ParticleDataset3D implementing reading and basic transformations for the proton data.

    """
    def __init__(self, split: str, args: Namespace, skip_loading: bool = False) -> None:
        self.input_filter_threshold = 0.00001
        self.particle_name = "protons"
        self.first_read = False

        if hasattr(self, "output_filter_threshold") == False:
            self.output_filter_threshold = RANGE_TH
        super().__init__(split, args, skip_loading)

    def _check_consistency(
        self, i_cube: xr.DataArray, o_cube: xr.DataArray, z_i: float, z_o: float
    ) -> Tuple[xr.DataArray, xr.DataArray]:
        """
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
                or hasattr(o_cube.__xarray_dataarray_variable__, "description") == False
            ):
                raise DataInconsistencyException(
                    "The provided data cube doesn't contain data in the recognized format"
                )
            else:
                return (
                    i_cube.__xarray_dataarray_variable__,
                    o_cube.__xarray_dataarray_variable__,
                )
        else:
            return (
                i_cube[f"{self.particle_name}_{z_i}_all_data"],
                o_cube[f"{self.particle_name}_{z_o}_all_data"],
            )

    def _out_th_condition(
        self, out_particles: int, primary_intensity: int, input_intensity: int
    ) -> bool:
        """
        Checks whether range has been reached according to a threshold between intensities.
        Condition is typically reached when output intensity is 1% or below of the primary intensity.

        Args:
            out_particles (int): current output intensity.
            primary_intensity (int): starting primary intensity.
            input_intensity (int): current input intensity.

        Returns:
            bool: whether range has been reached or not.
        """
        return out_particles < primary_intensity * self.output_filter_threshold

    def _radial_unnorm(self, x: np.ndarray) -> np.ndarray:
        """
        Given a tensor representing the flux of particles, turn it into absolute counts per-bin.

        Args:
            x (np.ndarray): the flux tensor.

        Returns:
            np.ndarray: tensor containing absolute counts.
        """
        return (x * self.input_areas[:, None, None] * self.n_primaries) / 100

    def check_depth_condition(self, input_depth: float, output_depth: float) -> bool:
        return False

    def _radial_norm(self, x: np.ndarray) -> np.ndarray:
        """
        Given a tensor representing the absolute particles, turn it into flux per-bin.

        Args:
            x (np.ndarray): the absolute counts tensor.

        Returns:
            np.ndarray: tensor containing flux per-bin.
        """
        return x / self.input_areas[:, None, None]  # TODO: double check!

    def _read_cube(
        self,
        args: Namespace,
        simulation_name: str,
        i_cube_name: str,
        i_cube_file: str,
        o_cube_name: str,
        o_cube_file: str,
        count_gt: bool = False,
        primary_intensity: int = -1,
    ) -> Tuple[bool, int]:
        """
        Given some input and output cube, reads both, checks for conditions for continuing to read the current simulation, 
        and stores all relevant data for the given depth at the current simulation. 

        Args:
            args (Namespace): object containing the run's arguments.
            simulation_name (str): name of the current simulation.
            i_cube_name (str): name of the current input cube.
            i_cube_file (str): path of the current input cube.
            o_cube_name (str): name of the current output cube.
            o_cube_file (str): path of the current output cube.
            count_gt (bool, optional): Whether to read the ground truth intensity provided in the .nc files, or to use the intensity as derived from the data tensors.
            primary_intensity (int, optional): value of the primary intensity. Set by the first call for the given simulation.

        Raises:
            DataInconsistencyException: when the read data does not respect the expected format, or when data that is unphysical is read.

        Returns:
            Tuple[bool, int]: tuple indicating whether the range has been met, and the primary intensity for the given simulation.
        """
        i_cube = xr.open_dataset(i_cube_file)

        if os.path.exists(o_cube_file) == False:
            logging.info(f"Dropping {simulation_name}: could not find output file")
            return False, primary_intensity

        o_cube = xr.open_dataset(o_cube_file)

        z_i = float(i_cube_name.split("_")[-2])
        z_o = float(o_cube_name.split("_")[-2])

        input_xr, output_xr = self._check_consistency(i_cube, o_cube, z_i, z_o)

        input_map = input_xr.data
        output_map = output_xr.data

        if self.first_read == False:
            self.dims = (input_xr["R"].data, input_xr["E"].data, input_xr["Theta"].data)
            self.output_dims = (
                output_xr["R"].data,
                output_xr["E"].data,
                output_xr["Theta"].data,
            )
            if self.het == False:
                edges_i = np.concatenate(
                    (
                        self.dims[0] - self.dims[0][0],
                        [self.dims[0][-1] + self.dims[0][0]],
                    )
                )
            else:
                edges_i = R_EDGES[self.bin_strat]
                edges_o = R_EDGES[self.secondary_bin_strat]
            self.input_areas = np.array(
                [
                    np.pi * (edges_i[i + 1] ** 2 - edges_i[i] ** 2)
                    for i in range(len(edges_i) - 1)
                ]
            )
            self.output_areas = np.array(
                [
                    np.pi * (edges_o[i + 1] ** 2 - edges_o[i] ** 2)
                    for i in range(len(edges_o) - 1)
                ]
            )
            self.first_read = True

        input_map = self._radial_unnorm(input_map)
        if args.model[-1] != "n":
            output_map = self._radial_unnorm(output_map)

        if primary_intensity == -1:
            self.dims = (input_xr["R"].data, input_xr["E"].data, input_xr["Theta"].data)
            primary_intensity = int(input_map.sum())

        if np.isinf(input_map).any() or np.isnan(input_map).any():
            raise DataInconsistencyException(
                f"Input cube has f{input_map.isinf().sum()} inf and {input_map.isnan().sum()} values"
            )

        if np.isinf(output_map).any() or np.isnan(output_map).any():
            raise DataInconsistencyException(
                f"Output cube has f{input_map.isinf().sum()} inf and {input_map.isnan().sum()} values"
            )

        if input_map.sum() < primary_intensity * self.input_filter_threshold:
            logging.info(f"Dropping {simulation_name}: input intensity is too low")
            return False, primary_intensity

        if self._out_th_condition(output_map.sum(), primary_intensity, input_map.sum()):
            logging.info(
                f"Dropping {simulation_name}: output intensity is too low (i: {input_map.sum()}, o: {output_map.sum()}). Last read cube is {o_cube_file}"
            )
            return False, primary_intensity

        if self.check_depth_condition(
            input_xr.attrs["depth"], output_xr.attrs["depth"]
        ):
            raise DataInconsistencyException(
                f"The two input and output xarrays are too distant in depth ({input_xr.attrs['depth']}-{output_xr.attrs['depth']})"
            )

        self.input_mean_e.append(input_xr.attrs["tot_means"][1])
        self.output_mean_e.append(output_xr.attrs["tot_means"][1])
        self.energy_losses.append(
            input_xr.attrs["tot_means"][1] - output_xr.attrs["tot_means"][1]
        )

        input_intensity = (
            int(input_map.sum()) if count_gt == False else i_cube.attrs["true_count"]
        )
        output_intensity = (
            int(output_map.sum()) if count_gt == False else o_cube.attrs["true_count"]
        )

        if input_map.sum() <= output_map.sum():
            # TODO: understand why this can happen and fix properly
            input_intensity, output_intensity = (output_intensity, input_intensity)

        if input_map.sum() == 0 or output_map.sum() == 0:
            raise DataInconsistencyException(
                f"Input and/or output have 0 sums ({input_map.sum()}, {output_map.sum()}), which will cause division by zero"
            )

        self.input_intensities.append(input_intensity)
        self.output_intensities.append(output_intensity)

        self.labels.append(f"{simulation_name}_{i_cube_name}")
        self.cube_metadata.append((simulation_name, i_cube_name, o_cube_name))

        if (
            "CTN" not in input_xr.attrs
            or "matID" not in input_xr.attrs
            or "density" not in input_xr.attrs
        ):
            self.ct_nums.append(130)
            self.mat_ids.append(-1)
            self.mat_densities.append(1.19)  # taken from Schneider et al.
        else:
            self.ct_nums.append(input_xr.attrs["CTN"])
            self.mat_ids.append(input_xr.attrs["matID"])
            self.mat_densities.append(input_xr.attrs["density"])

        if self.keep_in_memory:
            self.input_maps.append(input_map.T)
            self.output_maps.append(output_map.T)

        return True, primary_intensity
