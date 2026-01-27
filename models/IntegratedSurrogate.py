from models.surrogates import BaseSurrogate
from argparse import Namespace
import os
import copy
import logging
from utils.surrogate_utils import (
    evaluate_surrogate,
    fix_data_for_model_input,
    eval_from_df,
)
from data_classes.make_dataset import make_dataset
from data_classes.BaseSimDataset import BaseSimDataset, SimIterator
from data_classes.SimResult import SimResult, InferenceResult
import pandas as pd
from typing import Dict
import torch
from utils.tensor_ops import mean_std_positions
from utils.pandas_utils import get_df_from_inference
from utils.medical_utils import get_water_equivalent_thickness
from typing import List
import time

class IntegrationSurrogate:
    def __init__(self, args: Namespace):
        self.other_args = {
            "proton_pdf": copy.deepcopy(args),
            "proton_int": copy.deepcopy(args),
            "neutron_pdf": copy.deepcopy(args),
            "neutron_int": copy.deepcopy(args),
            "neutron_1E9_pdf": copy.deepcopy(args),
            "neutron_1E9_int": copy.deepcopy(args),
        }

        self.other_args["proton_int"].quick_mode == "y"
        self.other_args["neutron_int"].quick_mode == "y"

        # self.other_args['proton_int'].debug == 'y'
        # self.other_args['neutron_int'].debug == 'y'

        # self.other_args['proton_int'].n_sims_to_load == 1
        # elf.other_args['neutron_int'].n_sims_to_load == 1

        self.other_args[
            "neutron_1E9_pdf"
        ].secondary_test_folder = args.neutrons_1e9_folder
        self.other_args["neutron_1E9_pdf"].primary_intensity = 1e9

        self.other_args["proton_pdf"].output_folder = os.path.join(
            args.output_folder, "proton_pdf"
        )
        os.mkdir(self.other_args["proton_pdf"].output_folder)
        os.mkdir(os.path.join(self.other_args["proton_pdf"].output_folder, "imgs"))

        self.other_args["neutron_pdf"].output_folder = os.path.join(
            args.output_folder, "neutron_pdf"
        )
        os.mkdir(self.other_args["neutron_pdf"].output_folder)
        os.mkdir(os.path.join(self.other_args["neutron_pdf"].output_folder, "imgs"))

        self.other_args["neutron_1E9_pdf"].output_folder = os.path.join(
            args.output_folder, "neutron_1e9_pdf"
        )
        os.mkdir(self.other_args["neutron_1E9_pdf"].output_folder)
        os.mkdir(os.path.join(self.other_args["neutron_1E9_pdf"].output_folder, "imgs"))

        self.surrogates: Dict[str, BaseSurrogate] = {}
        self.datasets: Dict[str, BaseSimDataset] = {}
        
        for k in self.other_args.keys():
            if args.eval_neutronsE9 == False and k == 'neutron_1E9_pdf':
                continue

            if "1E9" not in k:
                self.other_args[k].model_folder = os.path.join(
                    args.integration_folder, k
                )
            else:
                kind = k.split("_")[-1]
                particle = k.split("_")[0]
                self.other_args[k].model_folder = os.path.join(
                    args.integration_folder, f"{particle}_{kind}"
                )

            self.surrogates[k] = BaseSurrogate(self.other_args[k])
            
            self.other_args[k].input_folder = args.input_folder
            self.other_args[k].neutron_input_folder = args.neutron_input_folder
            self.other_args[k].secondary_test_folder = args.secondary_test_folder
            if "1E9" in k:
                self.other_args[k].secondary_test_folder = args.ds_1e9

            skip_loading = "int" in k
            self.datasets[k] = make_dataset(
                self.other_args[k], "test", skip_loading=skip_loading
            )

            self.surrogates[k].set_model([], 1, self.other_args[k])

        self.other_args["neutron_1E9_pdf"].primary_intensity = 1e9
        self.other_args["neutron_1E9_int"].primary_intensity = 1e9

    def do_evaluation(self, args: Namespace):
        logging.info(f"Performing Proton Surrogate for PDF")
        proton_pdf_ds = self.datasets["proton_pdf"]

        (
            n_training_samples,
            img_size,
            n_channels,
            depths,
        ) = proton_pdf_ds.get_data_shape()
        secondary_data = {}

        logging.info(f"Making surrogate for proton task")
        # pred_pdfs, res_df, sim_eval = evaluate_surrogate(self.other_args['proton_pdf'], proton_pdf_ds, self.surrogates['proton_pdf'])

        # proton_intensity_ds = make_dataset(self.other_args['proton_int'], 'test')
        res_df = {"proton": None, "neutron": None, "neutron_1E9": None}
        sim_evals = {"proton": None, "neutron": None, "neutron_1E9": None}
        speed_df = {"proton": None, "neutron": None, "neutron_1E9": None}

        for sim in proton_pdf_ds.get_sims_iterator(args):
            first_input = sim.input_maps[0].unsqueeze(1)
            first_input = self.surrogates[
                "proton_pdf"
            ].model.invert_tensors_to_abs_counts(
                self.other_args["proton_pdf"], first_input, None
            )

            logging.info(f"Proton task for sim {sim.name}")
            self.surrogates["proton_pdf"].model.to(args.device)
            (
                gt_pdfs_abs,
                pred_pdfs_abs,
                pdf_gts_nn,
                pdf_preds_nn,
                cur_df,
                metrics_over_depth,
            ), sim_res = self.surrogates["proton_pdf"].generate_sim(
                self.other_args["proton_pdf"], sim, depths, "prop", proton_pdf_ds
            )
            self.surrogates["proton_pdf"].model.to("cpu")
            int_df, _ = fix_data_for_model_input(
                self.other_args["proton_int"],
                cur_df,
                gt_pdfs_abs,
                pred_pdfs_abs,
                first_input,
                pred_pdfs_abs,
                self.datasets["proton_int"].input_transforms,
                self.surrogates["proton_int"].model,
                sim_res
            )
            # cur_df['d_inp_int']
            gt_pdfs, pred_pdfs, gts_nn, preds_nn, int_df = self.surrogates[
                "proton_int"
            ].predict_intensities(
                self.other_args["proton_int"],
                int_df,
                gt_pdfs_abs,
                pred_pdfs_abs,
                pdf_gts_nn,
                pdf_preds_nn,
            )

            cur_df = cur_df.iloc[: len(int_df)]
            cur_df["d_out_int_pred"] = int_df["d_out_int_pred"]

            if args.eval_protons:
                cur_df, cur_sim_eval = self.surrogates["proton_pdf"].eval_from_results(
                    self.other_args["proton_pdf"],
                    gt_pdfs_abs,
                    pred_pdfs_abs,
                    pdf_gts_nn,
                    pdf_preds_nn,
                    cur_df,
                    sim.name,
                    metrics_over_depth,
                    sim.starting_e,
                    sim,
                )
            else:
                cur_sim_eval = {}

            if res_df["proton"] is None:
                res_df["proton"] = cur_df
                sim_evals["proton"] = pd.DataFrame([cur_sim_eval])
            else:
                res_df["proton"] = pd.concat((res_df["proton"], cur_df))
                sim_evals["proton"] = pd.concat(
                    (sim_evals["proton"], pd.DataFrame([cur_sim_eval]))
                )

            if args.eval_neutrons:
                self.do_secondary_task_for_sim(
                    args,
                    sim,
                    gt_pdfs_abs,
                    pred_pdfs_abs,
                    first_input,
                    "neutron",
                    cur_df,
                    res_df,
                    sim_evals,
                    sim_res,
                )
            if args.eval_neutronsE9:
                self.do_secondary_task_for_sim(
                    args,
                    sim,
                    gt_pdfs_abs,
                    pred_pdfs_abs,
                    first_input,
                    "neutron_1E9",
                    cur_df,
                    res_df,
                    sim_evals,
                    sim_res
                )

        if args.eval_protons:
            eval_from_df(
                self.other_args["proton_pdf"],
                self.surrogates["proton_pdf"],
                res_df["proton"],
                sim_evals["proton"],
                self.datasets["proton_pdf"],
                prefix="proton",
            )
        if args.eval_neutrons:
            eval_from_df(
                self.other_args["neutron_pdf"],
                self.surrogates["neutron_pdf"],
                res_df["neutron"],
                sim_evals["neutron"],
                self.datasets["neutron_pdf"],
                prefix="neutron",
            )
        if args.eval_neutronsE9:
            eval_from_df(
                self.other_args["neutron_1E9_pdf"],
                self.surrogates["neutron_1E9_pdf"],
                res_df["neutron_1E9"],
                sim_evals["neutron_1E9"],
                self.datasets["neutron_1E9_pdf"],
                prefix="neutron_1E9",
            )
    
    def do_secondary_task_for_sim(
        self,
        args: Namespace,
        sim: SimIterator,
        gt_pdfs_abs: torch.Tensor,
        pred_pdfs_abs: torch.Tensor,
        first_input: torch.Tensor,
        model_type: str,
        cur_df_protons: pd.DataFrame,
        all_dfs: Dict[str, pd.DataFrame],
        sim_evals: Dict[str, pd.DataFrame],
        sim_res: SimResult
    ):
        logging.info(f"Repeating task for sim {sim.name} but for model {model_type}")
        ds = self.datasets[f"{model_type}_pdf"]
        n_training_samples, img_size, n_channels, depths = ds.get_data_shape()

        _, neutron_pdf_inputs = fix_data_for_model_input(
            self.other_args[f"{model_type}_pdf"],
            cur_df_protons,
            gt_pdfs_abs,
            pred_pdfs_abs,
            first_input,
            pred_pdfs_abs,
            self.datasets[f"{model_type}_pdf"].input_transforms,
            self.surrogates[f"{model_type}_pdf"].model,
            sim_res,
            change_df=False,
        )

        cur_n_sim = next(
            self.datasets[f"{model_type}_pdf"].get_sims_iterator(
                self.other_args[f"{model_type}_pdf"], sim.name
            )
        )
        cur_n_sim.input_maps = neutron_pdf_inputs
        # cur_n_sim.input_intensities = all_dfs['proton']['d_inp_int']
        logging.info(
            f"Adjusting length of neutron simulation from {len(cur_n_sim.input_maps)} to {len(pred_pdfs_abs)}"
        )
        cur_n_sim.adjust_to_length(len(pred_pdfs_abs))
        depths = depths[: len(pred_pdfs_abs)]

        if cur_n_sim.depths.shape[0] < neutron_pdf_inputs.shape[0]:
            cur_n_sim.input_maps = cur_n_sim.input_maps[: cur_n_sim.depths.shape[0]]

        self.surrogates[f"{model_type}_pdf"].model.to(args.device)
        (
            n_gt_pdfs_abs,
            n_pred_pdfs_abs,
            n_pdf_gts_nn,
            n_pdf_preds_nn,
            cur_n_df,
            metrics_over_depth,
        ), out_sim = self.surrogates[f"{model_type}_pdf"].generate_sim(
            self.other_args[f"{model_type}_pdf"],
            cur_n_sim,
            depths,
            "no_prop",
            ds,
            min_l=len(pred_pdfs_abs),
        )
        self.surrogates[f"{model_type}_pdf"].model.to("cpu")

        int_df, _ = fix_data_for_model_input(
            self.other_args[f"{model_type}_int"],
            cur_n_df,
            n_gt_pdfs_abs,
            n_pred_pdfs_abs,
            first_input,
            pred_pdfs_abs[: cur_n_sim.depths.shape[0]],
            self.datasets[f"{model_type}_int"].input_transforms,
            self.surrogates[f"{model_type}_pdf"].model,
            sim_res,
        )
        (
            n_gt_pdfs_abs,
            n_pred_pdfs_abs,
            n_pdf_gts_nn,
            n_pdf_preds_nn,
            int_df,
        ) = self.surrogates[f"{model_type}_int"].predict_intensities(
            self.other_args[f"{model_type}_int"],
            int_df,
            n_gt_pdfs_abs,
            n_pred_pdfs_abs,
            n_pdf_gts_nn,
            n_pdf_preds_nn,
        )

        cur_n_df = cur_n_df.iloc[: len(all_dfs["proton"])]
        cur_n_df["d_out_int_pred"] = int_df["d_out_int_pred"]

        cur_df, cur_sim_eval = self.surrogates[f"{model_type}_pdf"].eval_from_results(
            self.other_args[f"{model_type}_pdf"],
            n_gt_pdfs_abs,
            n_pred_pdfs_abs,
            n_pdf_gts_nn,
            n_pdf_preds_nn,
            cur_n_df,
            sim.name,
            metrics_over_depth,
            sim.starting_e,
            cur_n_sim,
        )

        if all_dfs[model_type] is None:
            all_dfs[model_type] = cur_df
            sim_evals[model_type] = pd.DataFrame([cur_sim_eval])
        else:
            all_dfs[model_type] = pd.concat((all_dfs[model_type], cur_df))
            sim_evals[model_type] = pd.concat(
                (sim_evals[model_type], pd.DataFrame([cur_sim_eval]))
            )
    
    def infer_only_task(self, args: Namespace):
        logging.info(f"Performing inference-only surrogate for time profiling")
        logging.info(f"Performing Proton Surrogate for PDF")
        proton_pdf_ds = self.datasets["proton_pdf"]

        logging.info(f"Making surrogate for proton task")
        
        speed_df = {"proton": None, "neutron": None, "neutron_1E9": None}

        first_inputs = []
        cts = []
        mat_ids = []
        densities = []
        sim_ids = []
        starting_es = []

        n_sims = 0
        maxlen = 800
        for sim in proton_pdf_ds.get_sims_iterator(args):
            first_input = sim.input_maps[0].unsqueeze(1)

            first_inputs.append(first_input)

            padding = torch.zeros(maxlen - sim.ct_nums.size(0))
            cts.append(torch.cat([sim.ct_nums, padding]))
            mat_ids.append(torch.cat([sim.mat_ids, padding]))
            densities.append(torch.cat([sim.mat_densities, padding]))
            sim_ids.append(sim.starting_e[0])
            starting_es.append(sim.starting_e[0])
            n_sims+=1
        
        first_inputs = torch.concatenate(first_inputs)
        cts = torch.stack(cts)
        mat_ids = torch.stack(mat_ids)
        densities = torch.stack(densities)

        cur_performed = 0
        tot_result = None
        whole_start = time.time()
        batch_size = 1

        while cur_performed < n_sims:
            input_batch = first_inputs[cur_performed: min(cur_performed+batch_size, len(first_inputs))]
            additional_inputs = {
                'ct_nums' : cts[cur_performed: min(cur_performed+batch_size, len(first_inputs))].to(args.device),
                'mat_ids' : mat_ids[cur_performed: min(cur_performed+batch_size, len(first_inputs))].to(args.device),
                'mat_densities' : densities[cur_performed: min(cur_performed+batch_size, len(first_inputs))].to(args.device)
            }
            cur_ids = sim_ids[cur_performed: min(cur_performed+batch_size, len(first_inputs))]
            cur_es = starting_es[cur_performed: min(cur_performed+batch_size, len(first_inputs))]
            sim_result = self.generate_sim_infer_only(args, input_batch, additional_inputs, cur_ids, cur_es)
            if tot_result is None:
                tot_result = sim_result
            else:
                tot_result = tot_result + sim_result
            
            cur_performed+=batch_size
        gen_end = time.time()
        gen_time = gen_end-whole_start 
        logging.info(f'Generation in memory took {gen_time} seconds')
        tot_result.to_fs(args, self.other_args['proton_pdf'], self.other_args['neutron_pdf'])
        
        whole_end = time.time()
        logging.info(f'entire task took {whole_end-whole_start} seconds')
    
    def generate_sim_infer_only(
            self,
            args: Namespace,
            first_inputs: torch.Tensor,
            additional_inputs: Dict[str, torch.Tensor],
            sim_ids: List[str],
            sim_energies: List[str],
    )-> InferenceResult:
        """
        Simulates inference-time operation by generating a simulation without overhead from evaluation.
        Specific to proton task.
        Designed to work in batches of multiple simulations at once.
        Performs some basic time profiling.

        Args:
            args (Namespace): object containing the run's arguments.
            first_inputs (torch.Tensor): the inputs required for generating the simulations. Represents a single PDF
            additional_inputs: Dict[str, torch.Tensor]: additional inputs required for inference. These are CT numbers, material density and id of traversed material
            sim_ids: List[str]: identifiers of each run simulation.
            sim_energies: List[str]: starting energy of each run simulation.
            length (int): the maximum amount of layers to be simulated. Default is 800.

        Returns:
            SimResult: the results of the simulation. Mainly predicted PDFs.
        """
        def proton_fetch_next(args: Namespace, i: int, last_inputs: torch.Tensor, last_preds: torch.Tensor, add_inps: Dict[str, torch.Tensor], all_inputs: torch.Tensor, cur_wet: float):
            means, stds = mean_std_positions(last_preds, args.bin_strat)
            input_wet = get_water_equivalent_thickness(add_inps['mat_ids'][:, i], add_inps['mat_densities'][:,i], means[:, -1:, 0])
            abs_thickness = torch.zeros_like(input_wet)+0.5*(i%self.surrogates['proton_pdf'].model.wet_step+1)
            if i%self.surrogates['proton_pdf'].model.wet_step == 0:
                return last_preds.to(args.device), {'ct_nums': add_inps['ct_nums'][:, i:i+1], 'mat_ids': add_inps['mat_ids'][:, i:i+1], 'mat_ids': add_inps['mat_densities'][:, i:i+1],'water_eq_thickness': input_wet, 'abs_thickness': abs_thickness, 'wet_step': torch.tensor([self.surrogates['proton_pdf'].model.wet_step])}, input_wet
            
            return last_inputs.to(args.device), {'ct_nums': add_inps['ct_nums'][:, i:i+1], 'mat_ids': add_inps['mat_ids'][:, i:i+1], 'mat_ids': add_inps['mat_densities'][:, i:i+1],'water_eq_thickness': input_wet+cur_wet, 'abs_thickness': abs_thickness, 'wet_step': torch.tensor([self.surrogates['proton_pdf'].model.wet_step])}, input_wet+cur_wet 

        def neutron_fetch_next(args: Namespace, i: int, last_inputs: torch.Tensor, last_preds: torch.Tensor, add_inps: Dict[str, torch.Tensor], all_inputs: torch.Tensor, cur_wet: float):
            means, stds = mean_std_positions(all_inputs[:, i], args.bin_strat)
            input_wet = get_water_equivalent_thickness(add_inps['mat_ids'][:, i], add_inps['mat_densities'][:,i], means[:, -1:, 0])
            abs_thickness = torch.zeros_like(input_wet)+0.5
            return all_inputs[:, i].to(args.device), {'ct_nums': add_inps['ct_nums'][:, i:i+1], 'mat_ids': add_inps['mat_ids'][:, i:i+1], 'mat_ids': add_inps['mat_densities'][:, i:i+1],'water_eq_thickness': input_wet+cur_wet, 'abs_thickness': abs_thickness, 'wet_step': torch.tensor([self.surrogates['neutron_pdf'].model.wet_step])}, cur_wet

        proton_preds_pdfs, proton_pred_moments, proton_times = self.surrogates["proton_pdf"]._infer_sim(self.other_args['proton_pdf'], first_inputs, additional_inputs, proton_fetch_next, args.inference_maxlen)
        
        neutron_pdf_inputs = torch.cat([first_inputs.unsqueeze(1), proton_preds_pdfs], dim=1)
        neutron_pdf_inputs = self.surrogates["neutron_pdf"].model.transform_tensors_to_model_input(self.other_args['neutron_int'], neutron_pdf_inputs, self.datasets['neutron_pdf'].input_transforms)
        neutron_preds_pdfs, neutron_pred_moments, neutron_times = self.surrogates["neutron_pdf"]._infer_sim(self.other_args['neutron_pdf'], neutron_pdf_inputs, additional_inputs, neutron_fetch_next, args.inference_maxlen)
        res_df = get_df_from_inference(args, self.other_args['proton_int'], self.other_args['neutron_int'], first_inputs, proton_pred_moments, sim_energies, sim_ids, additional_inputs, args.inference_maxlen, proton_times,neutron_times, self.surrogates['proton_int'].model.predict_from_df, self.surrogates['neutron_int'].model.predict_from_df)

        return InferenceResult(proton_preds_pdfs, neutron_preds_pdfs, res_df, sim_ids, sim_energies, first_inputs)