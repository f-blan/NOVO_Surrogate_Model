from argparse import Namespace
from data_classes.BaseSimDataset import BaseSimDataset
import numpy as np
from torchvision.transforms import Compose
import os
import logging
import torch
from typing import List, Tuple
from data_classes.transforms import MaxNorm, Identity, GaussianBlur3D

import xarray as xr

class ParticleDataset3D(BaseSimDataset):
    """
    Subclass of BaseSimDataset implementing some interface methods for 3D datasets.

    """
    def __init__(self, split: str, args: Namespace, skip_loading: bool = False) -> None:
        self.tensor_shapes = args.tensor_shapes[args.bin_strat][:3]
        self.cube_metadata = []
        self.keep_in_memory = args.keep_in_memory == "y"
        self.input_areas = None
        self.output_areas = None
        self.dims = None
        self.output_dims = None

        super().__init__(split, args, skip_loading)
    
    def _get_transforms(self, args:Namespace):
        """
        Get the transforms to be applied to the data:
            "max": normalize the PDFs to their own maximum value.
            "pdf": normalize the PDFs on their sum.
            _: no normalization, networks will receive absolute counts.

        Args:
            args (Namespace): object containing the run's arguments.

        Returns:
            Compose: transform pipeline.
        """
        ret_input = []
        ret_output = []

        ret_input.append(self._get_shape_transform())
        ret_output.append(self._get_shape_transform())

        match args.norm_strat:
            case "max":
                ret_input.append(MaxNorm())
                ret_output.append(MaxNorm())
            case _:
                ret_input.append(Identity())
                ret_output.append(Identity())

        if "_gb_" in args.aug_str:
            ret_input.append(GaussianBlur3D(args))
            if self.split == 'train':
                ret_output.append(GaussianBlur3D(args))

        return Compose(ret_input), Compose(ret_output)
    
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
        Given an input cube, get the name and path of its output. 
        Straightforward for proton task, but needs to be overridden for Neutrons datasets.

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
        return os.path.join(simulation_dir, listdir[i + 1]), listdir[i + 1]
    
    def _get_inputs_list(self, simulation_dir: str) -> List[str]:
        """
        Given a directory containin a simulation, return all files with expected binning strategy and protons as the particle.

        Args:
            simulation_dir (str): path of the simulation directory.

        Returns:
            List[str]: list containing all files within the simulation directory with protons as the particle and the expected binning strategy.
        """
        listdir = os.listdir(simulation_dir)
        listdir = list(
            filter(lambda x: self.bin_strat in x and self.particle_name in x, listdir)
        )
        listdir.sort(key=lambda x: float(x.split("_")[-2]))
        return listdir

    def _read_dataset(self, args: Namespace, input_folder: str) -> None:
        """
        Overridden method to read the entire dataset given its input folder.
        For each simulation, looks for all relevant input files and process them one by one by calling method _read_cube, which is overridden by subclasses.
        Also implements early stopping when debug flags are set.

        Args:
            args (Namespace): object containing the run's arguments.
            input_folder (str): folder containing all simulations.
        """
        sims_folder = os.listdir(input_folder)
        sims_folder.sort(key=lambda x: abs(float(x.split('MeV')[0]) - args.sims_e_sorting))
        for i, simulation_name in enumerate(sims_folder):
            if i >= args.n_sims_to_load:
                break
            if simulation_name[:-3] == "csv":
                continue
            # Simulation level

            simulation_dir = os.path.join(input_folder, simulation_name)

            listdir = self._get_inputs_list(simulation_dir)

            start_d = float(listdir[0].split("_")[-2])
            primary_intensity = -1

            for k, cube_name in enumerate(listdir):
                if k >= len(listdir) - 1:
                    continue
                i_cube_file = os.path.join(simulation_dir, cube_name)
                o_cube_file, o_cube_name = self._get_output_name(
                    simulation_dir, listdir, k, cube_name, simulation_name, args
                )

                before_range, primary_intensity = self._read_cube(
                    args,
                    simulation_name,
                    cube_name,
                    i_cube_file,
                    o_cube_name,
                    o_cube_file,
                    primary_intensity=primary_intensity,
                )
                if before_range:
                    self.read_dose(args, i_cube_file)
                    self.depths.append(
                        round(float(cube_name.split("_")[-2]) - start_d, 4)
                    )
                    self.abs_pos.append(k)
                    self.sims.append(simulation_name)
                else:
                    for j in range(k):
                        self.sim_depths.append(self.depths[-1])
                        self.max_pos.append(k)
                    break

            if self.debug and before_range:
                for j in range(k):
                    self.sim_depths.append(self.depths[-1])
                    self.max_pos.append(k)
                break

        if len(self.max_pos) == 0:
            for j in range(k):
                self.sim_depths.append(self.depths[-1])
                self.max_pos.append(k - 1)

        if len(self.dose_delivered) != len(self.input_maps):
            self.dose_delivered = []

        # Turn to Tensors. Shape = [Batch Index, N_Channels = 1, Theta, Energy]
        logging.info(
            f"Maps have shape [{len(self.input_maps)}, {self.input_maps[0].shape}], turning to tensors"
        )

        if self.keep_in_memory:
            self.input_maps = torch.Tensor(
                np.expand_dims(np.array(self.input_maps), axis=4)
            ).permute(0, 4, 3, 2, 1)
            self.output_maps = torch.Tensor(
                np.expand_dims(np.array(self.output_maps), axis=4)
            ).permute(0, 4, 3, 2, 1)
    
    def get_out_data_shape(self) -> Tuple[int, torch.Size, int, np.ndarray]:
        """
        Returns the shape of the output.

        Returns:
            Tuple[int, torch.Size, int, np.ndarray]: length of the dataset, shape of the PDF space, channel dimension, unique depths. 
        """
        if self.keep_in_memory:
            return (
                self.output_maps.shape[0],
                (self.output_maps.shape[2:5]),
                self.output_maps.shape[1],
                np.sort(np.unique(self.depths)),
            )
        else:
            return (
                len(self.output_intensities),
                self.tensor_shapes[3:],
                1,
                np.sort(np.unique(self.depths)),
            )

    def get_data_shape(self) -> Tuple[int, torch.Size, int, np.ndarray]:
        """
        Returns the shape of the input.

        Returns:
            Tuple[int, torch.Size, int, np.ndarray]: length of the dataset, shape of the PDF space, channel dimension, unique depths. 
        """
        if self.keep_in_memory:
            return (
                self.input_maps.shape[0],
                (self.input_maps.shape[2:5]),
                self.input_maps.shape[1],
                np.sort(np.unique(self.depths)),
            )
        else:
            return (
                len(self.input_intensities),
                self.tensor_shapes[3:],
                1,
                np.sort(np.unique(self.depths)),
            )
    
    def _read_cube(
        self,
        args: Namespace,
        simulation_name: str,
        i_cube_name: str,
        i_cube_file: str,
        o_cube_name: str,
        o_cube_file: str,
    ):
        pass

    def read_dose(self, args: Namespace, proton_file: str):
        cur_dir = os.path.dirname(proton_file)
        proton_name = os.path.basename(proton_file)
        dose_name = f"{args.bin_strat}cube_dose_{float(proton_name.split('_')[-2])}_data.nc"

        dose_file = os.path.join(cur_dir, dose_name)
        if os.path.exists(dose_file) == False:
            return
        dose_cube = xr.open_dataset(dose_file).__xarray_dataarray_variable__
        self.dose_delivered.append(dose_cube.data)