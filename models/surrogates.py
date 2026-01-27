from argparse import Namespace
from data_classes.BaseSimDataset import SimIterator
from data_classes.ParticleDataset3D import ParticleDataset3D
from typing import Dict
import os
from os.path import exists, join
from consts.exceptions import InvalidArgumentException
import pickle
from models.make_model import make_model
from models.BaseModels import BaseModel
from infrastructure.argument_parser import set_args_from_dict
from typing import Tuple, List, Callable, Dict
from data_classes.transforms import PDFNorm, Identity

from consts.misc import SHAPES, R_EDGES, E_EDGES, T_EDGES
from consts.proton_therapy import RADIAL_MAX_RANGE, MAX_E, MAX_I, EPSILON
from consts.env_consts import IS_CLUSTER
from utils.tensor_ops import mean_std_positions
from models.stats_predictors import BaseStatPredictor
import torch
from data_classes.SimResult import SimResult

import matplotlib.pyplot as plt
import time

import logging
import numpy as np

from utils.medical_utils import get_gamma_pass_rate, get_range_metrics, get_water_equivalent_thickness
from utils.pandas_utils import update_dataframe, get_dataframe

from utils.plot_utils import (
    log_phantom_state_gif,
)
from utils.beam_plots import plot_3d_sim, plot_per_dim_hist
import pandas as pd


class BaseSurrogate:
    """
    Class imlementing the surrogate-level evaluation. The main difference between this and the regular evaluation on a PDF-by-PDF level is the introduction
    of compounding errors in the proton transport task, but also the evaluation of more metrics related to the whole simulation.

    This reads a single model (either a stepper or a regressor) and changes the application arguments according to its metadata.
    Then it performs a prediction pipeline similar to the one used at inference, for each simulation, followed by comprehensive evaluation and production of plots.

    """
    def __init__(self, args: Namespace, from_file: bool = True):
        model_f = args.model_folder
        self.quick_mode = args.quick_mode == "y"

        if from_file == False:
            self.int_only = args.surr_int_only
            return

        if exists(join(model_f, "metadata.pkl")) == False:
            raise InvalidArgumentException(f"Could not find metadata file in {model_f}")

        with open(join(model_f, "metadata.pkl"), "rb") as f:
            metadata = pickle.load(f)

        if "model_scope" not in metadata:
            metadata["model_scope"] = "pdf"
        set_args_from_dict(args, metadata)

        to_join = (
            args.data_path_local if IS_CLUSTER == False else args.data_path_cluster
        )
        args.input_folder = os.path.normpath(os.path.join(to_join, args.input_folder))
        args.neutron_input_folder = os.path.normpath(
            os.path.join(to_join, args.neutron_input_folder)
        )
        args.secondary_test_folder = os.path.normpath(
            os.path.join(to_join, args.secondary_test_folder)
        )
        args.neutrons_1e9_folder = os.path.normpath(
            os.path.join(to_join, args.neutrons_1e9_folder)
        )

        self.het_model = args.model[0] == "h"
        if args.model[-1] != "n":
            args.secondary_bin_strat = args.bin_strat

        self.int_only = args.surr_int_only

    def set_model(
        self, img_size: Tuple[int, int, int], n_channels: int, args: Namespace
    ):
        """
        Instantiate the model used by this surrogate.

        Args:
            img_size (Tuple[int, int, int]): size of the PDFs.
            n_channels (int): number of channels of the model.
            args (Namespace): object containing the run's arguments.
        """
        self.model: BaseModel = make_model(
            img_size, n_channels, args, tweak_channels=False
        )

        self.model.load(args)
        self.model.eval()

    def get_metadata(self):
        return self.metadata

    def _set_prop_inputs(
        self,
        args: Namespace,
        i: int,
        prop: str,
        true_input_pdf: torch.Tensor,
        cur_input: torch.Tensor,
        cur_moments: torch.Tensor,
        cur_intensity: torch.Tensor,
        cur_wet: torch.Tensor,
        cur_intensity_ratio: torch.Tensor,
        primary_intensity: torch.Tensor,
        true_output_pdf: torch.Tensor,
        add_inp: Dict,
    ):
        """
        While predicting either PDFs or intensities as the surrogate processes layers one step at a time, this function
        ensures that the model is forwarded with the right PDFs and additional inputs. This is meant to potentially provide *some* future values
        that are not normally not available at inference, but this is done only for evaluation purposes (models are not supposed to use them).

        Args:
            args (Namespace): object containing the run's arguments.
            i (int): current absolute position of the layer within the simulation.
            prop (str): whether we are enabling compounding errors coming from the propagation.
            true_input_pdf (torch.Tensor): the clean input without any compounding error noise.
            cur_input (torch.Tensor): the input that is currently going to be fed to the model.
            cur_moments (torch.Tensor): statistical moments of the current input.
            cur_intensity (torch.Tensor): intensity computed in the last iteration. Can be a dummy value if the current model is not a regressor.
            cur_wet (torch.Tensor): current accumulated water equivalent thickness. Computed by using mean energies of all previous predicted PDFs. Reset to 0 when traversed layers exceed the model's maximum step.
            cur_intensity_ratio (torch.Tensor): current ground truth ratio between the intensity and the primary intensity.
            primary_intensity (torch.Tensor): primary intensity of the simulation.
            true_output_pdf (torch.Tensor): ground truth output PDF.
            add_inp (Dict): additional inputs.

        Returns:
            _type_: _description_
        """
        if i == 0 or prop == "no_prop":
            cur_input = true_input_pdf

        if i == 0 or prop != "prop":  # or args.model_scope != 'pdf_mean_int':
            cur_moments, cur_intensity = (
                add_inp["input_moments"],
                add_inp["input_intensity_u"],
            )

        means, stds = mean_std_positions(cur_input, args.bin_strat)
        input_wet = get_water_equivalent_thickness(add_inp['mat_id'], add_inp['mat_density'], means[:, -1:, 0]).unsqueeze(0)
        input_wet+= cur_wet

        add_ret = {
            "mean": cur_moments[0, -1, 1, 0] / MAX_E,
            "intensity": cur_intensity.unsqueeze(1) / MAX_I,
            "depth": add_inp["depth"],
            "starting_e": add_inp["starting_e"],
            "moments_unnormed": cur_moments,
            "i_unnormed": cur_intensity,
            "primary_intensity_ratio": cur_intensity_ratio,
            "primary_intensity": primary_intensity,
            "cur_intensity_ratio": cur_intensity / primary_intensity,
            "ct_nums": add_inp["ct_num"].unsqueeze(0),
            "densities": add_inp["mat_density"].unsqueeze(0),
            "input_areas": add_inp["input_areas"],
            "output_areas": add_inp["output_areas"],
            "water_eq_thickness": input_wet,
            "abs_thickness": add_inp["abs_thickness"],
            "wet_step": add_inp["wet_step"],
        }

        if self.int_only or (args.scope == "surrogate_integrated" and args.debug and False):
            cur_input = true_input_pdf
            add_ret["output_pdf"] = true_output_pdf

        if args.model[0] == "h":
            return cur_input[:, -1:], add_ret
        return cur_input[:, -args.in_channels :], add_ret

    def _set_next_iteration(
        self,
        args: Namespace,
        pred: torch.Tensor,
        pred_moments: torch.Tensor,
        p_out_intensity: torch.Tensor,
        input_moments: torch.Tensor,
        input_intensity: torch.Tensor,
        input_pdf: torch.Tensor,
        cur_wet: torch.Tensor,
        output_pdf: torch.Tensor,
        sim: SimIterator,
        i: int,
    )-> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Set the inputs of the next iteration.

        Args:
            args (Namespace): object containing the run's arguments.
            pred (torch.Tensor): the predicted PDF at the current iteration.
            pred_moments (torch.Tensor): statistical moments of the predicted PDF.
            p_out_intensity (torch.Tensor): predicted intensity.
            input_moments (torch.Tensor): moments of the current input PDF.
            input_intensity (torch.Tensor): current input intensity.
            input_pdf (torch.Tensor): current input PDF.
            cur_wet (torch.Tensor): current accumulated water equivalent thickness.
            output_pdf (torch.Tensor): ground truth output PDF.
            sim (SimIterator): current simulation.
            i (int): current iteration.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]: the input, moments, intensity, water equivalent thickness and index for the next iteration.
        """
        i += pred.shape[1]
        next_wet = cur_wet
        if args.het_impl != "c_wet" or (i % self.model.wet_step == 0):
            cur_input, cur_moments, cur_intensity = pred, pred_moments, p_out_intensity
            next_wet = torch.tensor([[0]])
        else:
            cur_input, cur_moments, cur_intensity = (
                input_pdf,
                input_moments,
                input_intensity,
            )

        if input_pdf.shape[1] > output_pdf.shape[1]:
            diff = input_pdf.shape[1] - output_pdf.shape[1]
            cur_input = torch.cat((cur_input, input_pdf[:, 0:diff]), dim=1)
            # TODO also update the mean, intensity and possibly material properly

        sim.skip_positions(pred.shape[1])

        return cur_input, cur_moments, cur_intensity, next_wet, i

    def _eval(
        self,
        args: Namespace,
        sim: SimIterator,
        depths: np.ndarray,
        prop: str,
        ds: ParticleDataset3D,
    ) -> Tuple[pd.DataFrame, Dict]:
        (
            pdf_gts_abs_counts,
            pdf_preds_abs_counts,
            pdf_gts_nn,
            pdf_preds_nn,
            res_df,
            metrics_over_depth,
        ), out_sim = self.generate_sim(args, sim, depths, prop, ds)
        sim_eval = {}
        if self.quick_mode == False:
            res_df, sim_eval = self.eval_from_results(
                args,
                pdf_gts_abs_counts,
                pdf_preds_abs_counts,
                pdf_gts_nn,
                pdf_preds_nn,
                res_df,
                sim.name,
                metrics_over_depth,
                sim.sim_energy,
                sim,
            )

        return pdf_preds_abs_counts, res_df, sim_eval

    def do_evaluation(
        self,
        args: Namespace,
        sim: SimIterator,
        depths: np.ndarray,
        ds: ParticleDataset3D,
    ) -> Tuple[pd.DataFrame, Dict]:
        if args.start == "half":
            sim.cur = (len(sim.input_maps) // 2) - 1

        match args.mode:
            case "no_prop":
                logging.info(f"Testing without propagation error")
                return self._eval(args, sim, depths, "no_prop", ds)
            case "prop":
                logging.info(f"Testing with propagation error")
                return self._eval(args, sim, depths, "prop", ds)
            case "pdf_only":
                logging.info(f"Testing with propagation error of only pdfs")
                return self._eval(args, sim, depths, "pdf", ds)

    def _simulation_eval(
        self,
        args: Namespace,
        gt_layers: torch.Tensor,
        predicted_layers: torch.Tensor,
        gt_intensities: torch.Tensor,
        predicted_intensities: torch.Tensor,
        ct_nums: torch.Tensor,
        depths: torch.Tensor,
        out_f: str,
        sim: SimIterator,
    )-> Dict:
        """
        Main function performing evaluation after all PDFs have been computed.
        Performs range evaluation as well as gamma pass rates computations.
        Outputs plots for intermediate states.

        Args:
            args (Namespace): object containing the run's arguments.
            gt_layers (torch.Tensor): ground truth PDFs.
            predicted_layers (torch.Tensor): predicted PDFs.
            gt_intensities (torch.Tensor): ground truth intensities.
            predicted_intensities (torch.Tensor): predicted intensities.
            ct_nums (torch.Tensor): CT numbers.
            depths (torch.Tensor): unique depths.
            out_f (str): output file.
            sim (SimIterator): current simulation

        Returns:
            Dict: dictionary containing evaluation metrics.
        """
        range_metrics = get_range_metrics(
            args,
            gt_layers,
            predicted_layers,
            gt_intensities,
            predicted_intensities,
            depths,
            cts=ct_nums,
            out_f=out_f,
            sim=sim,
        )
        # log_pr = get_gamma_pass_rate(args, gt_layers, predicted_layers, gt_intensities, predicted_intensities, dims='logspatial')
        lin_pr = get_gamma_pass_rate(
            args,
            gt_layers,
            predicted_layers,
            gt_intensities,
            predicted_intensities,
            ct_nums,
            dims="linspatial",
            out_f=out_f,
        )

        # log_pr_i = get_gamma_pass_rate(args, gt_layers, predicted_layers, gt_intensities, predicted_intensities, dims='logspatial', with_int=True)
        lin_pr_i = get_gamma_pass_rate(
            args,
            gt_layers,
            predicted_layers,
            gt_intensities,
            predicted_intensities,
            ct_nums,
            dims="linspatial",
            with_int=True,
            out_f=out_f,
        )

        lin_pr_yz_i = get_gamma_pass_rate(
            args,
            gt_layers,
            predicted_layers,
            gt_intensities,
            predicted_intensities,
            ct_nums,
            dims="yz_linspatial",
            with_int=True,
            out_f=out_f,
        )        

        ret = {
            "lin_pr": lin_pr,
            "lin_pr_i": lin_pr_i,
            "lin_pr_yz_i": lin_pr_yz_i,
        }

        for rm in range_metrics.keys():
            ret[rm] = range_metrics[rm]

        return ret

    def _infer_sim( 
            self, 
            args: Namespace, 
            inputs: torch.Tensor, 
            additional_inputs: Dict[str, torch.Tensor], 
            fetch_next_input: Callable[[int, torch.Tensor, Dict[str, torch.Tensor], torch.Tensor], Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
            maxlen: int,
            per_sim_batch: bool = False
            ) -> Tuple[torch.Tensor, pd.DataFrame, torch.Tensor]:
        cur_wet = 0.0
        cur_inputs, cur_add_inps, cur_wet = fetch_next_input(args, 0, inputs, inputs, additional_inputs, inputs, cur_wet)
        ret_pdfs = []
        ret_moments = []
        times = []

        self.model.to(args.device)
        pdf_norm = PDFNorm()

        for i in range(1, maxlen):
            layer_start = time.time()
            preds, pred_moments, _ = self.model.predict(
                cur_inputs, cur_add_inps
            )
            cur_inputs, cur_add_inps, cur_wet = fetch_next_input(args, i, cur_inputs, preds, additional_inputs, inputs, cur_wet)

            ret_pdfs.append(pdf_norm(preds).to('cpu'))
            ret_moments.append(pred_moments.to('cpu'))
            layer_end = time.time()
            times.append(layer_end-layer_start)

        ret_pdfs = torch.stack(ret_pdfs, dim=1)
        ret_moments = torch.stack(ret_moments, dim=1)
        times = torch.tensor(times)
        self.model.to('cpu')
        return ret_pdfs, ret_moments, times

    def generate_sim(
        self,
        args: Namespace,
        sim: SimIterator,
        depths: np.ndarray,
        prop: str,
        ds: ParticleDataset3D,
        input_layers: torch.Tensor = None,
        min_l: int = 7,
    )-> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame, Dict, SimResult]:
        """
        Main function performing the generation of the simulation starting from its first input.
        Forwards each input through the model sequentially and collects generated PDFs.
        If the surrogate model is a regressor, builds the features PDFs and then perform prediction.
        Works with a single simulation at a time.

        Args:
            args (Namespace): object containing the run's arguments.
            sim (SimIterator): current simulation.
            depths (np.ndarray): unique depths within the simulation.
            prop (str): whether to simulate with compounding errors.
            ds (ParticleDataset3D): evaluation dataset.
            input_layers (torch.Tensor, optional): input layers. Deprecated.
            min_l (int, optional): minimum length of the simulation.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame, Dict]: simulation results. 
        """
        metrics_over_depth = {}
        min_metrics = {"depths": 10e30}
        max_metrics = {"depths": -10e30}
        std_metrics = {"depths": 0}
        avg_metrics = {"depths": 0}
        times = []

        depths = np.unique(sim.depths) * 10

        metrics_over_depth["depths"] = depths
        dims_id = ["r", "e", "t"]
        dims_norm = [
            R_EDGES[args.secondary_bin_strat][-1],
            E_EDGES[args.secondary_bin_strat][-1],
            T_EDGES[args.secondary_bin_strat][-1],
        ]

        for id in dims_id:
            metrics_over_depth[f"{id}_mean_mae"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_mean_output"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_mean_pred"] = np.zeros(len(depths))

            metrics_over_depth[f"{id}_std_mae"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_std_output"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_std_pred"] = np.zeros(len(depths))

            metrics_over_depth[f"{id}_mean_mae_n"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_mean_output_n"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_mean_pred_n"] = np.zeros(len(depths))

            metrics_over_depth[f"{id}_std_mae_n"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_std_output_n"] = np.zeros(len(depths))
            metrics_over_depth[f"{id}_std_pred_n"] = np.zeros(len(depths))

        metrics_over_depth["out_int"] = np.zeros(len(depths))
        metrics_over_depth["out_int_mae"] = np.zeros(len(depths))
        metrics_over_depth["out_int_pred"] = np.zeros(len(depths))

        metrics_over_depth["out_int_n"] = np.zeros(len(depths))
        metrics_over_depth["out_int_mae_n"] = np.zeros(len(depths))
        metrics_over_depth["out_int_pred_n"] = np.zeros(len(depths))

        res_df = get_dataframe(
            args, metrics_over_depth, self.model.get_latent_dim(), self.model.eval_loss
        )
        if self.quick_mode:
            res_df = res_df[
                [
                    "e_prob_loss_per_pdf",
                    "d_out_int_mae",
                    "d_e_mean_output",
                    "d_t_mean_output",
                    "ct_num",
                    "relative_pos",
                    "d_out_int",
                    "sim_energy",
                    "d_depths",
                    "d_e_std_output",
                    "d_t_std_output",
                    "sim_name",
                    "density",
                    "mat_id",
                ]
            ]

        pdf_norm = PDFNorm()
        rad_norm = (
            Identity()
        )

        start = time.time()
        additional_inputs = {}

        primary_intensity = sim.primary_intensity
        primary_intensity_ratio = 1

        gts = []
        preds = []
        gts_nn = []
        preds_nn = []
        cur_wet = torch.tensor([[0]])
        i = sim.cur + 1
        start_i = i
        if args.start == "start":
            cur_input, cur_moments, cur_intensity = (
                sim.input_maps[0:1],
                sim.input_moments[0:1],
                sim.input_intensities[0:1],
            )
        else:
            cur_input, cur_moments, cur_intensity = (
                sim.input_maps[i : i + 1],
                sim.input_moments[[i]],
                sim.input_intensities_u[[i]],
            )

        for input_pdf, output_pdf, range_met, add_inp in sim.get_iterator():
            if i == start_i:
                first_input = input_pdf.clone()
            layer_start = time.time()
            ds_inputs = ds.get_additional_inputs(add_inp["cur_index"])
            add_inp["ct_num"] = ds_inputs["ct_nums"].to(args.device)
            add_inp["input_areas"] = ds_inputs["input_areas"]
            add_inp["output_areas"] = ds_inputs["output_areas"]
            cur_input, additional_inputs = self._set_prop_inputs(
                args,
                i,
                prop,
                input_pdf,
                cur_input,
                cur_moments,
                cur_intensity,
                cur_wet,
                primary_intensity_ratio,
                primary_intensity,
                output_pdf,
                add_inp,
            )
            if i>self.model.wet_step and args.model[-1] != 'n' and args.mode =='prop' and 'int' not in args.model:
                if (cur_input-input_pdf).abs().sum() == 0:
                    raise Exception(f"CRITICAL EXCEPTION: model at prop evaluation is receiving the ground truth PDF as input. Either it's absolutely perfect, or there's something wrong.")
            cur_wet = additional_inputs['water_eq_thickness']

            cur_input = cur_input.to(args.device)

            pred, pred_moments, p_out_intensity = self.model.predict(
                cur_input, additional_inputs
            )

            forward_end = time.time()
            forward_time = forward_end - layer_start

            test_losses, additional_metrics = [], []

            for j in range(output_pdf.shape[1]):
                if j >= ds_inputs["lago_intensities"].shape[0]:
                    continue
                eval_inputs = {"ct_nums": add_inp["ct_num"][j]}
                test_loss, add_m = self.model.eval_loss(
                    rad_norm.backward(output_pdf[:, j : j + 1]),
                    rad_norm.backward(pred[:, j : j + 1]),
                    rad_norm.backward(input_pdf),
                    eval_inputs,
                )
                test_losses.append(test_loss)
                additional_metrics.append(add_m)
                if self.quick_mode:
                    res_df.loc[len(res_df)] = [
                        add_m["prob_loss_per_pdf"].item(),
                        (p_out_intensity[j] - ds_inputs["lago_intensities"][j])
                        .abs()
                        .item(),
                        pred_moments[:, j, 1, 0].item(),
                        pred_moments[:, j, 2, 0].item(),
                        additional_inputs["ct_nums"][:, j].item(),
                        i,
                        ds_inputs["lago_intensities"][j].item(),
                        sim.starting_e[0].item(),
                        additional_inputs["depth"].item(),
                        pred_moments[:, j, 1, 1].item(),
                        pred_moments[:, j, 2, 1].item(),
                        sim.name,
                        ds_inputs["densities"],
                        ds_inputs["mat_ids"][j].item(),
                    ]

            if self.quick_mode:
                cur_input, cur_moments, cur_intensity, cur_wet, i = self._set_next_iteration(
                    args,
                    pred,
                    pred_moments,
                    p_out_intensity,
                    cur_moments,
                    cur_intensity,
                    cur_input,
                    cur_wet,
                    output_pdf,
                    sim,
                    i,
                )
                if i - start_i >= 4 and args.debug:
                    break
                continue

            eval_end = time.time()
            eval_time = eval_end - layer_start

            pred_moments = pred_moments.to("cpu")
            p_out_intensity = p_out_intensity.to("cpu")

            for j in range(output_pdf.shape[1]):
                if i + j >= len(depths):
                    continue
                for m in additional_metrics[j].keys():
                    if m not in metrics_over_depth:
                        metrics_over_depth[m] = np.zeros(depths.shape)
                    metrics_over_depth[m][i + j] = additional_metrics[j][m]

                for k, dim in enumerate(dims_id):
                    metrics_over_depth[f"{dim}_mean_mae"][i + j] += (
                        pred_moments[0, j, k, 0] - ds_inputs["lago_moments"][0, j, k, 0]
                    ).abs()
                    metrics_over_depth[f"{dim}_mean_output"][i + j] = ds_inputs[
                        "lago_moments"
                    ][0, j, k, 0]
                    metrics_over_depth[f"{dim}_mean_pred"][i + j] = pred_moments[
                        0, j, k, 0
                    ]

                    metrics_over_depth[f"{dim}_mean_mae_n"][i + j] += (
                        pred_moments[0, j, k, 0] - ds_inputs["lago_moments"][0, j, k, 0]
                    ).abs() / dims_norm[k]
                    metrics_over_depth[f"{dim}_mean_output_n"][i + j] = (
                        ds_inputs["lago_moments"][0, j, k, 0] / dims_norm[k]
                    )
                    metrics_over_depth[f"{dim}_mean_pred_n"][i + j] = (
                        pred_moments[0, j, k, 0] / dims_norm[k]
                    )

                    metrics_over_depth[f"{dim}_std_mae"][i + j] += (
                        pred_moments[0, j, k, 1] - ds_inputs["lago_moments"][0, j, k, 1]
                    ).abs()
                    metrics_over_depth[f"{dim}_std_output"][i + j] = ds_inputs[
                        "lago_moments"
                    ][0, j, k, 1]
                    metrics_over_depth[f"{dim}_std_pred"][i + j] = pred_moments[
                        0, j, k, 1
                    ]

                metrics_over_depth["out_int_mae"][i + j] += (
                    p_out_intensity[j] - ds_inputs["lago_intensities"][j]
                ).abs()
                metrics_over_depth["out_int"][i + j] = ds_inputs["lago_intensities"][j]
                metrics_over_depth["out_int_pred"][i + j] = p_out_intensity[j]

                metrics_over_depth["out_int_mae_n"][i + j] += (
                    p_out_intensity[j] - ds_inputs["lago_intensities"][j]
                ).abs() / MAX_I
                metrics_over_depth["out_int_n"][i + j] = (
                    ds_inputs["lago_intensities"][j] / MAX_I
                )
                metrics_over_depth["out_int_pred_n"][i + j] = p_out_intensity[j] / MAX_I

                logging.info(f"Loss at layer {i}: {test_losses[j]}")

                res_df = update_dataframe(
                    res_df,
                    additional_metrics[j],
                    metrics_over_depth,
                    i,
                    j,
                    forward_time,
                    eval_time,
                    torch.tensor([sim.sim_energy]),
                    start_i,
                    ds_inputs["ct_nums"][j],
                    ds_inputs["densities"][j],
                    ds_inputs["mat_ids"][j],
                )

            if "n" in args.model:
                primary_intensity_ratio = add_inp["out_intensity"].to("cpu")
            else:
                primary_intensity_ratio = add_inp["out_intensity"].to("cpu")

            output_pdf = output_pdf.to("cpu")
            pred_cpu = pred.to("cpu")

            for j in range(output_pdf.shape[1]):
                if j >= ds_inputs["lago_intensities"].shape[0]:
                    continue
                gts.append(
                    rad_norm.backward(output_pdf[:, j : j + 1])
                    / rad_norm.backward(output_pdf[:, j : j + 1]).sum()
                    * primary_intensity_ratio
                )
                preds.append(
                    rad_norm.backward(pred_cpu[:, j : j + 1])
                    / rad_norm.backward(pred_cpu[:, j : j + 1]).sum()
                    * primary_intensity_ratio
                )
                gts_nn.append(rad_norm.backward(output_pdf[:, j : j + 1]))
                preds_nn.append(rad_norm.backward(pred_cpu[:, j : j + 1]))

            logging.info(
                f"Difference in normalization is: {rad_norm.backward(output_pdf).max()-rad_norm.backward(pred).max()}"
            )

            iter_end = time.time()
            iter_time = iter_end - layer_start
            logging.info(
                f"Forwarding time: {forward_time}. Eval time: {eval_time}. Iter time: {iter_time}"
            )

            cur_input, cur_moments, cur_intensity, cur_wet, i = self._set_next_iteration(
                args,
                pred,
                pred_moments,
                p_out_intensity,
                cur_moments,
                cur_intensity,
                cur_input,
                cur_wet,
                output_pdf,
                sim,
                i,
            )

            pred = pred.to(args.device)
            if (
                i - start_i >= args.n_debug_layers
                and args.debug
                and i - start_i >= min_l
            ):
                break

        end = time.time()
        length = end - start

        res_df = self.clean_input(
            args,
            sim,
            start_i,
            ds,
            res_df,
        )

        if "int" in args.model:
            gts, preds, gts_nn, preds_nn, res_df = self.predict_intensities(
                args, res_df, gts, preds, gts_nn, preds_nn
            )
        elif args.debug:
            res_df["d_out_int_pred"] = res_df["d_out_int"]
            res_df["d_out_int_mae"] = (
                res_df["d_out_int_pred"] - res_df["d_out_int"]
            ).abs()

        if self.quick_mode:
            return (
                torch.zeros([0]),
                torch.zeros([0]),
                torch.zeros([0]),
                torch.zeros([0]),
                res_df,
                {},
            ), SimResult(args, torch.zeros([0]), torch.zeros([0]), torch.zeros([0]), res_df, {})

        logging.info(f"Simulation took {length} seconds")

        for m in metrics_over_depth.keys():
            logging.info(f"Average {m}: {metrics_over_depth[m][:i].mean()}")
            avg_metrics[m] = metrics_over_depth[m][:i].mean()
            std_metrics[m] = metrics_over_depth[m][:i].std()
            min_metrics[m] = metrics_over_depth[m][:i].min()
            max_metrics[m] = metrics_over_depth[m][:i].max()


        metrics_over_depth["time"] = (
            np.zeros((len(metrics_over_depth["depths"]))) + length
        )
        avg_metrics["time"] = length
        std_metrics["time"] = length
        min_metrics["time"] = length
        max_metrics["time"] = length

        gts, preds, gts_nn, preds_nn = (
            torch.cat(gts).to("cpu")[: len(sim.ct_nums)],
            torch.cat(preds).to("cpu")[: len(sim.ct_nums)],
            torch.cat(gts_nn).to("cpu")[: len(sim.ct_nums)],
            torch.cat(preds_nn).to("cpu")[: len(sim.ct_nums)],
        )

        pdf_gts_abs_counts = self.model.invert_tensors_to_abs_counts(
            args, gts_nn, is_gt=True
        )
        pdf_preds_abs_counts = self.model.invert_tensors_to_abs_counts(args, preds_nn)

        pdf_gts_nn = pdf_norm(gts_nn).to("cpu")
        pdf_preds_nn = pdf_norm(preds_nn).to("cpu")
        
        ret = SimResult(args, pdf_preds_nn, pdf_gts_nn, pdf_norm(first_input).to('cpu'), res_df, metrics_over_depth)

        return (
            pdf_gts_abs_counts,
            pdf_preds_abs_counts,
            pdf_gts_nn,
            pdf_preds_nn,
            res_df,
            metrics_over_depth,
        ), ret

    def eval_from_results(
        self,
        args: Namespace,
        pdf_gts_abs_counts: torch.Tensor,
        pdf_preds_abs_counts: torch.Tensor,
        pdf_gts_nn: torch.Tensor,
        pdf_preds_nn: torch.Tensor,
        res_df: pd.DataFrame,
        sim_name: str,
        metrics_over_depth: Dict,
        sim_starting_e: float,
        sim: SimIterator,
    )-> pd.DataFrame:
        """
        Performs evaluation and extensive plots.

        Args:
            args (Namespace): object containing the run's arguments.
            pdf_gts_abs_counts (torch.Tensor): ground truth PDFs summing to 1.
            pdf_preds_abs_counts (torch.Tensor): predicted PDFs summing to 1.
            pdf_gts_nn (torch.Tensor): ground truths normalized to be usable within models.
            pdf_preds_nn (torch.Tensor): predictions as produced by the models.
            res_df (pd.DataFrame): dataframe containing results.
            sim_name (str): simulation name.
            metrics_over_depth (Dict): loss metrics computed over depth.
            sim_starting_e (float): starting energy.
            sim (SimIterator): current simulation.

        Returns:
            pd.DataFrame: dataframe with results.
        """
        start_i = 0
        out_int = torch.tensor(res_df["d_out_int"]).view(
            -1, *([1] * (pdf_gts_abs_counts.dim() - 1))
        )
        pred_int = torch.tensor(res_df["d_out_int_pred"]).view(
            -1, *([1] * (pdf_gts_abs_counts.dim() - 1))
        )
        out_e_mean = torch.tensor(res_df["d_e_mean_output"]).view(
            -1, *([1] * (pdf_gts_abs_counts.dim() - 1))
        )
        pred_e_mean = torch.tensor(res_df["d_e_mean_pred"]).view(
            -1, *([1] * (pdf_gts_abs_counts.dim() - 1))
        )

        base = os.path.join(args.output_folder, "imgs", "sims")
        if os.path.exists(base) == False:
            os.mkdir(base)
        out_f = os.path.join(base, sim_name)
        if os.path.exists(out_f) == False:
            os.mkdir(out_f)

        logging.info(f"Producing simulation-level evaluation on non-flux distros")
        sim_eval = self._simulation_eval(
            args,
            pdf_gts_abs_counts,
            pdf_preds_abs_counts,
            torch.tensor(res_df["d_out_int"]),
            torch.tensor(res_df["d_out_int_pred"]),
            torch.tensor(res_df["ct_num"]),
            torch.tensor(res_df["d_depths"]),
            out_f,
            sim,
        )

        if args.eval_pdfs == False:
            return

        max_plots = args.n_logs
        full_dim = args.n_logs > 100
        indexes = np.linspace(
            0, len(res_df) - 1, min(len(res_df), max_plots), dtype=int
        )

        match args.plot_order:
            case "random":
                np.random.shuffle(indexes)
            case "outliers":
                high_q = res_df["e_prob_loss_per_pdf"].quantile(0.95)
                outliers = res_df[res_df["e_prob_loss_per_pdf"] > high_q].sort_values(
                    "e_prob_loss_per_pdf", ascending=False
                )
                indexes = outliers["relative_pos"] - start_i
            case "linspaced":
                depth_sorted = res_df.sort_values(by="relative_pos", ascending=True)
                indexes = depth_sorted["relative_pos"][indexes] - start_i
            case _:
                logging.info(
                    "*******WARNING: you are not specifying the plot order for the 2d plots. Using linspaced indexes********"
                )
        diff = torch.abs(pdf_gts_abs_counts - pdf_preds_abs_counts)

        log_phantom_state_gif(
            args,
            res_df["ct_num"],
            res_df["d_depths"],
            out_f=out_f,
            metrics=[res_df["e_prob_loss_per_pdf"], res_df["e_emd_loss"]],
            dose=sim.dose_delivered
        )

        plot_per_dim_hist(
            args,
            pdf_gts_nn,
            pdf_preds_nn,
            sim.starting_e[0].item(),
            res_df,
            f"gt_per_dim",
            res_df["d_depths"],
            min(len(res_df), max_plots),
            indexes,
            out_f,
            force_flux=False
        )

        plot_3d_sim(
            args,
            pdf_gts_nn,
            sim.starting_e[0].item(),
            "3d_pdf_gt",
            res_df["d_depths"],
            res_df["ct_num"],
            min(len(res_df), max_plots),
            indexes,
            out_f,
            force_flux=False
        )
        plot_3d_sim(
            args,
            pdf_preds_nn,
            sim.starting_e[0].item(),
            "3d_pdf_pred",
            res_df["d_depths"],
            res_df["ct_num"],
            min(len(res_df), max_plots),
            indexes,
            out_f,
            force_flux=False
        )

        sim_eval["sim"] = sim.name
        return res_df, sim_eval

    def clean_input(
        self,
        args: Namespace,
        sim: SimIterator,
        start_i: int,
        ds: ParticleDataset3D,
        res_df: pd.DataFrame,
    ):
        first_input = sim.input_maps[start_i].unsqueeze(0)
        fi_mean, fi_stds = mean_std_positions(first_input, ds.secondary_bin_strat)
        if self.quick_mode:
            res_df["d_e_mean_pred"] = res_df["d_e_mean_output"]
            res_df["d_t_mean_pred"] = res_df["d_t_mean_output"]
            res_df["d_e_std_pred"] = res_df["d_e_std_output"]
            res_df["d_t_std_pred"] = res_df["d_t_std_output"]

        if args.model[-1] != "n":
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
        else:
            i_mean, i_std = mean_std_positions(sim.input_maps, ds.secondary_bin_strat)
            res_df["d_e_mean_input"] = i_mean[:, 0, 1]
            res_df["d_t_mean_input"] = i_mean[:, 0, 2]
            res_df["d_e_std_input"] = i_std[:, 0, 1]
            res_df["d_t_std_input"] = i_std[:, 0, 2]

        return res_df

    def predict_intensities(
        self,
        args: Namespace,
        res_df: pd.DataFrame,
        gts: torch.Tensor,
        preds: torch.Tensor,
        gts_nn: torch.Tensor,
        preds_nn: torch.Tensor,
    )-> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame]:
        """
        Predicts intensity when the surrogate model is a regressor.

        Args:
            args (Namespace): object containing the application's arguments.
            res_df (pd.DataFrame): dataframe with results.
            gts (torch.Tensor): ground truth PDFs.
            preds (torch.Tensor): predicted PDFs.
            gts_nn (torch.Tensor): ground truth normalized for the models.
            preds_nn (torch.Tensor): predictions as produced by the models.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, pd.DataFrame]: surrogate results.
        """
        self.model: BaseStatPredictor = self.model

        int_preds = self.model.predict_from_df(
            args,
            res_df,
            ["d_t_mean_input", "d_e_mean_input", "ct_num"],
            "relative_pos",
            args.primary_intensity,
        )
        if len(int_preds) < len(res_df):
            res_df = res_df.head(len(int_preds))
            gts, preds, gts_nn, preds_nn = (
                gts[: len(res_df)],
                preds[: len(res_df)],
                gts_nn[: len(res_df)],
                preds_nn[: len(res_df)],
            )
        res_df["d_out_int_pred"] = int_preds
        res_df["d_out_int_mae"] = (res_df["d_out_int_pred"] - res_df["d_out_int"]).abs()

        return gts, preds, gts_nn, preds_nn, res_df