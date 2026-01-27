import torch
from argparse import Namespace
import pandas as pd
from typing import Tuple, List, Self
import os
from consts.misc import R_EDGES, E_EDGES, T_EDGES
import xarray as xr
from data_classes.transforms import PDFNorm
from utils.tensor_ops import sample_from_grid
import logging
class SimResult:
    """
    Utility class for containing the output of a surrogate. Supports methods for retaining the original output
    as produced by the model, and conversions to allow transformations to flux-based versions of the output.
    """
    def __init__(self, args: Namespace, preds_nn: torch.Tensor, gts_nn: torch.Tensor = None, first_input: torch.Tensor = None, res_df: pd.DataFrame = None, metrics_over_depth: torch.Tensor = None):
        self.orig_gts = gts_nn
        self.orig_preds = preds_nn
        self.orig_first_input = first_input 
        self.orig_res_df = res_df
        self.orig_metrics_over_depth = metrics_over_depth
        self.model_name = args.model
        self.is_pdf = 'int' not in args.model

        self.orig_preproc_str = args.preproc_str 
    
    def turn_to_model_inputs(self, args: Namespace)->Tuple[torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame]:
        pass

class InferenceResult(SimResult):
    """
    More specific class handling the simulation of a whole surrogate run, including, proton, neutron and intensity results.
    Supports multiple simulations at a time.
    """
    def __init__(self, proton_preds: torch.Tensor, neutron_preds: torch.Tensor, res_df: pd.DataFrame, ids: List[str], starting_es: List[str], first_input: torch.Tensor):
        self.proton_preds = proton_preds
        self.res_df = res_df
        self.orig_prompt = first_input
        self.sim_ids = ids
        self.starting_es = starting_es

        self.neutron_preds = neutron_preds

        self.gamma_preds = None
    
    def __add__(self, other: Self) -> Self:
        new_proton_preds = torch.concatenate([self.proton_preds, other.proton_preds])
        new_neutron_preds = torch.concatenate([self.neutron_preds, other.neutron_preds])
        new_prompt = torch.concatenate([self.orig_prompt, other.orig_prompt])
        new_df = pd.concat((self.res_df, other.res_df))
        self.sim_ids.extend(other.sim_ids)
        self.starting_es.extend(other.starting_es)

        return InferenceResult(new_proton_preds, new_neutron_preds, new_df, self.sim_ids, self.starting_es, new_prompt)


    def to_fs(self, args:Namespace, proton_args: Namespace, neutron_args: Namespace):
        folder_path = os.path.join(args.output_folder, 'inference_results')
        os.mkdir(folder_path)
        self.res_df.to_csv(os.path.join(folder_path, 'results_summary.csv'))
        os.mkdir(os.path.join(folder_path, 'sims'))
        
        r_protons = (R_EDGES[proton_args.secondary_bin_strat][:-1] + R_EDGES[proton_args.secondary_bin_strat][1:]) / 2
        e_protons = (E_EDGES[proton_args.secondary_bin_strat][:-1] + E_EDGES[proton_args.secondary_bin_strat][1:]) / 2
        t_protons = (T_EDGES[proton_args.bin_strat][:-1] + T_EDGES[proton_args.bin_strat][1:]) / 2

        r_neutrons = (R_EDGES[neutron_args.secondary_bin_strat][:-1] + R_EDGES[neutron_args.secondary_bin_strat][1:]) / 2
        e_neutrons = (E_EDGES[neutron_args.secondary_bin_strat][:-1] + E_EDGES[neutron_args.secondary_bin_strat][1:]) / 2
        t_neutrons = (T_EDGES[neutron_args.secondary_bin_strat][:-1] + T_EDGES[neutron_args.secondary_bin_strat][1:]) / 2
        
        for i,s in enumerate(range(self.proton_preds.shape[0])):
            logging.info(f'Storing sim {self.starting_es[i]}MeV')
            sim_folder = os.path.join(folder_path, 'sims', f'{self.starting_es[i]}MeV_05mm_800layers' if args.inference_save_mode !='dummy' else 'tmp')
            csv_folder = os.path.join(folder_path, 'sims', 'parsed_outs_csvs')
            if os.path.exists(csv_folder) == False:
                os.mkdir(csv_folder)
            if os.path.exists(sim_folder) == False:
                os.mkdir(sim_folder)
            cur_df = self.res_df[self.res_df['sim_energy'] == self.starting_es[i].item()]
            cur_proton_intensities = torch.tensor(cur_df['proton_int_preds'])
            cur_neutron_intensities = torch.tensor(cur_df['neutron_int_preds'])
            cur_df['depths'] = (cur_df['d_depths']/10)+0.025

            cur_proton_layer = (self.proton_preds[s]*cur_proton_intensities[:, None, None, None, None]).to(dtype=torch.int).squeeze()
            cur_neutron_layer = (self.neutron_preds[s]*cur_neutron_intensities[:, None, None, None, None]).to(dtype=torch.int).squeeze()
            for layer_i in range(self.proton_preds.shape[1]):
                logging.info(f'{self.starting_es[i]}MeV at depth {cur_df['depths'][i]} has {cur_neutron_intensities[layer_i]} neutrons')
                if cur_proton_intensities[i] <= cur_proton_intensities[0]*0.01 or layer_i >= args.inference_maxlen:
                    logging.info(f'Fininshed with sim {self.starting_es[i]}MeV, cur_intensity: {cur_proton_intensities[i]} was last intensity and {layer_i} was last layer')
                    break

                proton_xr = xr.DataArray(
                    data=cur_proton_layer[layer_i],
                    dims = ['R', 'E', 'Theta'],
                    coords= {'R': r_protons, 'E': e_protons, 'Theta': t_protons},
                    attrs=dict(
                        description=f'pdf for R-E-Theta',
                        depth=cur_df['depths'][i]+0.05,
                        particle='protons',
                    )
                )

                neutron_xr = xr.DataArray(
                    data=cur_neutron_layer[layer_i],
                    dims = ['R', 'E', 'Theta'],
                    coords= {'R': r_neutrons, 'E': e_neutrons, 'Theta': t_neutrons},
                    attrs=dict(
                        description=f'pdf for R-E-Theta',
                        depth=cur_df['depths'][i],
                        particle='neutrons',
                    )
                )
                proton_xr.to_netcdf(os.path.join(sim_folder, f'{proton_args.secondary_bin_strat}cube_protons_{cur_df['depths'][i]+0.05:.3f}_data.nc'))
                neutron_xr.to_netcdf(os.path.join(sim_folder, f'{neutron_args.secondary_bin_strat}cube_neutrons_{cur_df['depths'][i]:.3f}_data.nc'))
                neutron_points = sample_from_grid(neutron_args, cur_neutron_layer[layer_i].squeeze(), max(cur_neutron_intensities[layer_i], 1), True)
            
                cur_phase_space = {'r': neutron_points[:, 0]/10, 'e': neutron_points[:, 1], 'theta': neutron_points[:, 2]}
                cur_phase_space['alpha'] = torch.rand(cur_phase_space['r'].shape) * 360
                cur_phase_space['phi'] = torch.rand(cur_phase_space['r'].shape) * 360
                cur_phase_space['z'] = torch.rand(cur_phase_space['r'].shape)*(cur_df['depths'][i]+0.025-(cur_df['depths'][i]-0.025))*(cur_df['depths'][i]+0.025)

                cur_phase_space = pd.DataFrame(cur_phase_space)
                cur_phase_space.to_csv(os.path.join(csv_folder, f'neutrons_{self.starting_es[i]}MeV.csv' if args.inference_save_mode !='dummy' else 'tmp.csv'))

            fi_xa = xr.DataArray(
                    data=self.orig_prompt[s].squeeze(),
                    dims = ['R', 'E', 'Theta'],
                    coords= {'R': r_protons, 'E': e_protons, 'Theta': t_protons},
                    attrs=dict(
                        description=f'pdf for R-E-Theta',
                        depth=0.025,
                        particle='protons',
                    )
                )
            fi_xa.to_netcdf(os.path.join(sim_folder, f'{proton_args.secondary_bin_strat}cube_protons_0.025_data.nc'))




    
