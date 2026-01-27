from argparse import Namespace
from models.surrogates import BaseSurrogate
import logging
from data_classes.make_dataset import make_dataset
from utils.wandb_utils import log_surrogate_results, log_mean_std_metrics
import numpy as np
import os
import pandas as pd
from data_classes.BaseSimDataset import BaseSimDataset
from utils.beam_plots import error_plots
import wandb
from data_classes import ParticleDataset3D
import torch
from torchvision.transforms import Compose
from utils.tensor_ops import mean_std_positions
from models.BaseModels import BaseModel
from data_classes.SimResult import SimResult
from data_classes.transforms import RadialNorm3D

def evaluate_surrogate(
    args: Namespace,
    test_ds: ParticleDataset3D,
    surrogate: BaseSurrogate,
    prefix: str = "",
):
    n_training_samples, img_size, n_channels, depths = test_ds.get_data_shape()
    depth_counts = test_ds.get_depth_counts()

    n_sims = 0
    test_loss_sc = None
    if args.mode == "no_prop" or args.model[-1] == "n" or 'int' in args.model:
        logging.info(f"Doing a sanity check")
        (
            test_loss_sc,
            loss_by_depth,
            additional_metrics_sc,
        ) = surrogate.model.do_evaluation(test_ds, depths, args)
        logging.info(
            f"Test loss is {test_loss_sc}, loss by depth is {loss_by_depth}, pdf loss is {additional_metrics_sc['prob_loss_per_pdf']}"
        )

    res_df = None
    sim_eval_df = None
    ret_pdfs = []

    logging.info(f"Replicating simulations")
    for sim in test_ds.get_sims_iterator(args):
        logging.info(f"Making surrogate for sim {sim.name}")
        pred_pdfs, cur_df, sim_eval = surrogate.do_evaluation(
            args, sim, depths, test_ds
        )
        ret_pdfs.append(pred_pdfs)
        if res_df is None:
            res_df = cur_df
            sim_eval_df = pd.DataFrame([sim_eval])
        else:
            res_df = pd.concat((res_df, cur_df))
            sim_eval_df = pd.concat((sim_eval_df, pd.DataFrame([sim_eval])))
    if test_loss_sc is not None:
        res_df, sim_eval_df = eval_from_df(
            args,
            surrogate,
            res_df,
            sim_eval_df,
            test_ds,
            test_loss_sc,
            additional_metrics_sc["prob_loss_per_pdf"],
        )
    else:
        res_df, sim_eval_df = eval_from_df(
            args, surrogate, res_df, sim_eval_df, test_ds
        )
    return torch.cat(ret_pdfs, dim=0), res_df, sim_eval_df

def eval_from_df(
    args: Namespace,
    surrogate: BaseSurrogate,
    res_df: pd.DataFrame,
    sim_eval_df: pd.DataFrame,
    test_ds: BaseSimDataset,
    test_loss_sc: float = None,
    pdf_loss_sc: float = None,
    prefix: str = "",
):
    logging.info(
        f"Evaluating from dataframe. Simulations are: {list(res_df['sim_energy'].unique())}"
    )
    logging.info(
        f"Length of the dataset: {len(test_ds)}, len of the dataframe: {len(res_df)}"
    )
    # n_training_samples, img_size, n_channels, depths = test_ds.get_data_shape()
    depths = sorted(res_df["d_depths"].unique())
    logging.info(f"Depths: {depths}")
    avg_metrics, mean_metrics, std_metrics, min_metrics, max_metrics = (
        {},
        {},
        {},
        {},
        {},
    )
    res_df["Mean Energy MAE (MeV)"] = (
        res_df["d_e_mean_output"] - res_df["d_e_mean_pred"]
    )
    res_df["Mean Radius MAE (mm)"] = res_df["d_r_mean_output"] - res_df["d_r_mean_pred"]
    res_df["Mean Theta MAE (degrees)"] = (
        res_df["d_t_mean_output"] - res_df["d_t_mean_pred"]
    )
    res_df["PDF-MAE (%)"] = res_df["e_prob_loss_per_pdf"]
    res_df["PDF Wass. Dist. (% * u)"] = res_df["e_emd_loss"]
    res_df["Energy Wass. Dist. (% * u)"] = res_df["e_emd_e_loss"]
    res_df["Radius Wass. Dist. (% * u)"] = res_df["e_emd_r_loss"]
    res_df["Theta Wass. Dist. (% * u)"] = res_df["e_emd_t_loss"]

    errors = [
        "Mean Energy MAE (MeV)",
        "Mean Radius MAE (mm)",
        "Mean Theta MAE (degrees)",
        "PDF-MAE (%)",
        "PDF Wass. Dist. (% * u)",
        "Energy Wass. Dist. (% * u)",
        "Radius Wass. Dist. (% * u)",
        "Theta Wass. Dist. (% * u)",
    ]

    res_df.to_csv(os.path.join(args.output_folder, f"{prefix}_results_by_layers.csv"))
    sim_eval_df.to_csv(os.path.join(args.output_folder, f"{prefix}_sim_evaluation.csv"))

    sim_energies = []
    for s in list(set(test_ds.sims)):
        sim_energies.append(float(s.split("MeV")[0]))
    sim_energies.sort()
    error_plots(res_df, errors, sim_energies, res_df["sim_energy"].unique(), args)
    if surrogate.quick_mode:
        return res_df, sim_eval_df

    simulated_depths = res_df["d_depths"].unique()
    simulated_depths.sort()
    for k in res_df.columns:
        if k[:2] == "d_" or k[:2] == "e_" or k in errors:
            metric_key = k[2:] if k not in errors else k
            avg_metrics[metric_key] = np.zeros(len(depths))
            for i, depth in enumerate(simulated_depths):
                avg_metrics[metric_key][i] = res_df[res_df["d_depths"] == depth][
                    k
                ].mean()

            mean_metrics[metric_key] = res_df[k].mean()
            min_metrics[metric_key] = res_df[k].min()
            max_metrics[metric_key] = res_df[k].max()
            logging.info(
                f"Average {metric_key}: {mean_metrics[metric_key]}. Min: {min_metrics[metric_key]}. Max: {max_metrics[metric_key]}"
            )

    logging.info(f"Plotting metrics. Length is {len(avg_metrics[metric_key])}")

    # prop_pred_vs_valtest(args, args.output_folder, 'results_by_layers.csv', args.mode, mkdir=False, plot_val=False, add_mode=False)

    if args.use_wandb:
        if test_loss_sc is not None:
            wandb.summary["sanity_check_loss"] = test_loss_sc
            wandb.summary["sanity_check_pdf_loss"] = pdf_loss_sc

    return res_df, sim_eval_df

def fix_data_for_model_input(
    args: Namespace,
    cur_df: pd.DataFrame,
    gt_abs_counts: torch.Tensor,
    pred_abs_counts: torch.Tensor,
    first_input: torch.Tensor,
    proton_preds: torch.Tensor,
    transforms: Compose,
    model: BaseModel,
    sim_out: SimResult,
    change_df: bool = True,
) -> pd.DataFrame:

    if sim_out.orig_preproc_str != args.preproc_str:
        first_input = model.transform_tensors_to_model_input(args, first_input, transforms)
        preds = model.transform_tensors_to_model_input(args, pred_abs_counts, transforms)
        proton_preds = model.transform_tensors_to_model_input(args, proton_preds, transforms)
    elif args.model[-1] == 'n':
        preds = pred_abs_counts
        proton_preds = proton_preds
        for t in transforms.transforms:
            if isinstance(t, RadialNorm3D):
                continue
            first_input = t(first_input)
            preds = t(preds)
            proton_preds = t(proton_preds)
    else:
        first_input = sim_out.orig_first_input
        preds = sim_out.orig_preds
        proton_preds = sim_out.orig_preds
    
    res_df = cur_df.copy()
    
    if change_df == False:
        return res_df, preds

    fi_mean, fi_stds = mean_std_positions(first_input, args.bin_strat)
    pred_mean, pred_stds = mean_std_positions(preds, args.bin_strat)
    proton_mean, proton_stds = mean_std_positions(proton_preds, args.bin_strat)

    if args.model[-1] == 'n' and args.use_proton_feats == False:
        raise NotImplementedError(f'Neutrons regressors for non integrated surrogate does is not implemented without use_proton_feats')

    if args.model[-1] != 'n':
        res_df["d_e_mean_pred"] = pred_mean[:, 0, 1]
        res_df["d_e_std_pred"] = pred_stds[:, 0, 1]
        res_df["d_t_mean_pred"] = pred_mean[:, 0, 2]
        res_df["d_t_std_pred"] = pred_stds[:, 0, 2]
    else:
        res_df["d_e_mean_pred"] = proton_mean[:, 0, 1]
        res_df["d_e_std_pred"] = proton_stds[:, 0, 1]
        res_df["d_t_mean_pred"] = proton_mean[:, 0, 2]
        res_df["d_t_std_pred"] = proton_stds[:, 0, 2]

    res_df["d_e_mean_input"] = res_df["d_e_mean_pred"].shift(
        1, fill_value=fi_mean[0, 0, 1].item()
    )
    res_df["d_t_mean_input"] = res_df["d_t_mean_pred"].shift(
        1, fill_value=fi_mean[0, 0, 2].item()
    )
    res_df["d_e_std_input"] = res_df["d_e_std_pred"].shift(
        1, fill_value=fi_stds[0, 0, 1].item()
    )
    res_df["d_t_std_input"] = res_df["d_t_std_pred"].shift(
        1, fill_value=fi_stds[0, 0, 2].item()
    )


    return res_df, preds