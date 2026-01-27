import torch
from typing import List, Dict, Callable
from utils.tensor_ops import mean_std_positions
from argparse import Namespace
import pandas as pd
from consts.misc import SHAPES
import time

def get_df_from_inference(args: Namespace,
                          proton_args: Namespace,
                          neutron_args: Namespace, 
                          first_inputs: torch.Tensor, 
                          pred_moments: torch.Tensor, 
                          sim_energies: List[str], 
                          sim_ids: List[str], 
                          additional_inputs: Dict[str, torch.Tensor], 
                          maxlen: int, 
                          proton_times: torch.Tensor,
                          neutron_times: torch.Tensor,
                          proton_regress_func: Callable[[Namespace, pd.DataFrame, List[str], str, int], torch.Tensor],
                          neutron_regress_func: Callable[[Namespace, pd.DataFrame, List[str], str, int], torch.Tensor],
                          task: str = 'proton'):
    f_means, f_stds = mean_std_positions(first_inputs, proton_args.bin_strat)
    depths = torch.linspace(0, maxlen*0.5, maxlen+1)
    res_df = None

    for s in range(0, first_inputs.shape[0]):
        sim_start = time.time()
        df_content = {
            'sim_id' : [sim_ids[s].item() for i in range(maxlen)][:args.inference_maxlen-1],
            'sim_energy': [sim_energies[s].item() for i in range(maxlen)][:args.inference_maxlen-1], 
            'ct_num': additional_inputs['ct_nums'][s].to('cpu')[:args.inference_maxlen-1], 
            'mat_id': additional_inputs['mat_ids'][s].to('cpu')[:args.inference_maxlen-1],
            'density': additional_inputs['mat_densities'][s].to('cpu')[:args.inference_maxlen-1],
            'd_depths': depths[:args.inference_maxlen-1], 
            'd_e_mean_input': torch.cat([f_means[s, 0:1, 1], pred_moments[s, :-1, 0, 1, 0]])[:args.inference_maxlen-1], 
            'd_e_std_input': torch.cat([f_stds[s, 0:1, 1], pred_moments[s, :-1, 0, 1, 1]])[:args.inference_maxlen-1],
            'd_t_mean_input': torch.cat([f_means[s, 0:1, 2], pred_moments[s, :-1, 0, 2, 0]])[:args.inference_maxlen-1],
            'd_t_std_input': torch.cat([f_stds[s, 0:1, 2], pred_moments[s, :-1, 0, 2, 1]])[:args.inference_maxlen-1],
            'd_e_mean_pred': pred_moments[s, :, 0, 1, 0][:args.inference_maxlen-1],
            'd_e_std_pred': pred_moments[s, :, 0, 1, 1][:args.inference_maxlen-1],
            'd_t_mean_pred': pred_moments[s, :, 0, 2, 0][:args.inference_maxlen-1],
            'd_t_std_pred': pred_moments[s, :, 0, 2, 1][:args.inference_maxlen-1],
            'proton_layer_time': proton_times[:args.inference_maxlen-1],
            'neutron_layer_time': neutron_times[:args.inference_maxlen-1],
            }
        cur_df = pd.DataFrame(df_content)
        
        cur_proton_int_preds = proton_regress_func(
            proton_args,
            cur_df,
            ["d_t_mean_input", "d_e_mean_input", "ct_num"],
            "relative_pos",
            proton_args.primary_intensity,
        )
        cur_df[f'proton_int_preds'] = cur_proton_int_preds

        cur_neutron_int_preds = neutron_regress_func(
            neutron_args,
            cur_df,
            ["d_t_mean_input", "d_e_mean_input", "ct_num"],
            "relative_pos",
            neutron_args.primary_intensity,
        )
        cur_df[f'neutron_int_preds'] = cur_neutron_int_preds

        if res_df is None:
             res_df=cur_df
        else:
             res_df = pd.concat([res_df, cur_df])

        sim_end = time.time()
        cur_df[f'intensity_pred_time'] = [sim_end-sim_start for i in range(maxlen)][:args.inference_maxlen-1]

    return res_df

def update_dataframe(
        df: pd.DataFrame,
        additional_metrics: Dict,
        metrics_over_depth: Dict,
        i: int,
        j: int,
        forward_time: float,
        eval_time: float,
        starting_e: torch.Tensor,
        start_i: int,
        ct_num: torch.Tensor,
        density: torch.Tensor,
        mat_id: torch.Tensor,
    )-> pd.DataFrame:
        row = {
            "sim_name": f'{starting_e[0].item():.1f}MeV_05mm_800layers',
            "sim_energy": starting_e[0].item(),
            "forward_time": forward_time,
            "eval_time": eval_time,
            "relative_pos": i + j - start_i,
            "ct_num": ct_num.flatten().item(),
            "density": density.flatten().item(),
            "mat_id": mat_id.flatten().item(),
        }
        for m in additional_metrics.keys():
            row[f"e_{m}"] = additional_metrics[m].item()
        for m in metrics_over_depth.keys():
            row[f"d_{m}"] = metrics_over_depth[m][i + j]
        df.loc[len(df)] = row

        return df

def get_dataframe(args: Namespace, metrics_over_depth: Dict, latent_dim: int, eval_loss: Callable[[torch.Tensor], None])->pd.DataFrame:
        """
        Instantiate dataset holding results as well as secondary features of the generated tensors.

        Args:
            args (Namespace): object containing the run's arguments.
            metrics_over_depth (Dict): examples of metrics over depth (dummy values).
            latent_dim (int): length of the latent dimension

        Returns:
            pd.Dataframe: empty dataframe containing all required columns.
        """
        columns = [
            "sim_name",
            "sim_energy",
            "forward_time",
            "eval_time",
            "iter_time",
            "relative_pos",
            "ct_num",
            "density",
            "mat_id",
        ]
        R, E, T, _ = SHAPES[args.secondary_bin_strat]
        dummy_loss, dummy_add_m = eval_loss(
            torch.rand((1, 1, R, E, T)),
            torch.rand((1, 1, R, E, T)),
            torch.rand((1, 1, R, E, T)),
            None,
        )
        for m in dummy_add_m.keys():
            columns.append(f"e_{m}")
        for m in metrics_over_depth.keys():
            columns.append(f"d_{m}")
        if "xgb" in args.model:
            for inner_s in range(latent_dim):
                columns.append(f"input_latent_{inner_s}")
                columns.append(f"output_latent_{inner_s}")
                columns.append(f"gt_latent_{inner_s}")

        return pd.DataFrame(columns=columns)