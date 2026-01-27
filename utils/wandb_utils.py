from argparse import Namespace
import wandb
import torch
from typing import List, Dict, Callable, Any
import yaml
import os
import numpy as np
import io

from PIL import Image
import matplotlib.pyplot as plt
import logging
import pandas as pd
import pandas.api.types as ptypes
from consts.env_consts import IS_CLUSTER

def setup_experiment(args: Namespace):
    config = yaml.safe_load(open(args.api_key_path))
    wandb.login(key=config["key"])


def set_args_from_sweep_config(args: Namespace, sweep_config: Dict):
    logging.info(f"Loading config into program arguments")
    for k in sweep_config["parameters"]:
        val = (
            sweep_config["parameters"][k]["value"]
            if "value" in sweep_config["parameters"][k]
            else sweep_config["parameters"][k]["values"][0]
        )
        setattr(args, k, val)
    args.model_folder = os.path.join(args.model_folder, "model_folder")
    if args.model[-1] != "n":
        args.secondary_bin_strat = args.bin_strat

    to_join = args.data_path_local if IS_CLUSTER == False else args.data_path_cluster

    args.orig_input_folder = args.input_folder
    args.orig_neutron_input_folder = args.neutron_input_folder

    args.input_folder = os.path.normpath(os.path.join(to_join, args.input_folder))
    args.neutron_input_folder = os.path.normpath(
        os.path.join(to_join, args.neutron_input_folder)
    )
    args.neutrons_1e9_folder = os.path.normpath(
        os.path.join(to_join, args.neutrons_1e9_folder)
    )
    args.secondary_test_folder = os.path.normpath(
        os.path.join(to_join, args.secondary_test_folder)
    )

    args.ds_1e9 = os.path.normpath(
        os.path.join(to_join, args.ds_1e9)
    )



def set_args_from_config(args: Namespace):
    config = wandb.config
    for key in config.keys():
        setattr(args, key, config[key])
    args.model_folder = os.path.join(args.model_folder, "model_folder")
    if args.model[-1] != "n":
        args.secondary_bin_strat = args.bin_strat

    to_join = args.data_path_local if IS_CLUSTER == False else args.data_path_cluster

    args.orig_input_folder = args.input_folder
    args.orig_neutron_input_folder = args.neutron_input_folder

    args.input_folder = os.path.normpath(os.path.join(to_join, args.input_folder))
    args.neutron_input_folder = os.path.normpath(
        os.path.join(to_join, args.neutron_input_folder)
    )
    args.neutrons_1e9_folder = os.path.normpath(
        os.path.join(to_join, args.neutrons_1e9_folder)
    )
    args.secondary_test_folder = os.path.normpath(
        os.path.join(to_join, args.secondary_test_folder)
    )

    args.ds_1e9 = os.path.normpath(
        os.path.join(to_join, args.ds_1e9)
    )
    
def log_test_results(
    args: Namespace,
    test_loss: float,
    loss_by_depth: np.ndarray,
    depths: np.ndarray,
    additional_metrics: Dict,
):
    wandb.summary["test_loss"] = test_loss

    for am in additional_metrics.keys():
        wandb.summary[am] = additional_metrics[am]


def log_surrogate_results(metrics: Dict, prefix: str = "", postfix: str = ""):
    for m in metrics.keys():
        wandb.summary[f"surr_{prefix}_{m}_{postfix}"] = metrics[m]


def log_mean_std_metrics(metrics: pd.DataFrame, prefix: str = ""):
    for c in metrics.columns:
        if ptypes.is_numeric_dtype(metrics[c]) == False:
            continue
        wandb.summary[f"{prefix}{c}_mean"] = metrics[c].mean()
        wandb.summary[f"{prefix}{c}_std"] = metrics[c].std()
        wandb.summary[f"{prefix}{c}_p1q"] = metrics[c].quantile(0.1)
        wandb.summary[f"{prefix}{c}_p9q"] = metrics[c].quantile(0.9)
        wandb.summary[f"{prefix}{c}_max"] = metrics[c].max()
        wandb.summary[f"{prefix}{c}_max"] = metrics[c].min()

def wrapup_experiment(args: Namespace):
    wandb.log({"cur_sweep": args.cur_sweep_n})
    args.cur_sweep_n += 1
    wandb.finish()


def increment_logs(
    wdb_logs: Dict,
    inputs: torch.Tensor,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    layer_ids: List[str],
    simulation_ids: List[str],
    input_intensities: torch.Tensor,
    output_intensities: torch.Tensor,
    depths: torch.Tensor,
    step: int,
    loss: torch.Tensor,
) -> Dict:
    if len(wdb_logs) == 0:
        wdb_logs["inputs"] = inputs
        wdb_logs["predictions"] = predictions
        wdb_logs["labels"] = labels
        wdb_logs["layer_ids"] = layer_ids
        wdb_logs["simulation_ids"] = simulation_ids
        wdb_logs["input_intensities"] = input_intensities
        wdb_logs["output_intensities"] = output_intensities
        wdb_logs["depths"] = depths
        wdb_logs["step"] = [step]
        wdb_logs["loss"] = [loss.item()]
    else:
        wdb_logs["inputs"] = torch.cat((wdb_logs["inputs"], inputs), dim=0)
        wdb_logs["predictions"] = torch.cat(
            (wdb_logs["predictions"], predictions), dim=0
        )
        wdb_logs["labels"] = torch.cat((wdb_logs["labels"], labels), dim=0)
        wdb_logs["layer_ids"] += layer_ids
        wdb_logs["simulation_ids"] += simulation_ids
        wdb_logs["input_intensities"] = torch.cat(
            (wdb_logs["input_intensities"], input_intensities), dim=0
        )
        wdb_logs["output_intensities"] = torch.cat(
            (wdb_logs["output_intensities"], output_intensities), dim=0
        )
        wdb_logs["depths"] = torch.cat((wdb_logs["depths"], depths), dim=0)
        wdb_logs["step"].append(step)
        wdb_logs["loss"].append(loss.item())
    return wdb_logs

def log_image_table(
    images: torch.Tensor,
    predicted: torch.Tensor,
    labels: torch.Tensor,
    ids: List[str],
    sims: List[str],
    input_intensities: torch.Tensor,
    output_intensities: torch.Tensor,
    depths: torch.Tensor,
    split: str,
    step: int = 0,
    losses: List[float] | torch.Tensor = [],
):
    table = wandb.Table(
        columns=[
            "image",
            "pred",
            "target",
            "id",
            "sim",
            "input intensity",
            "output intesnity",
            "depth",
            "loss",
            "step",
        ]
    )
    if len(images.shape) != 4:
        images = fix_shape(images)
        predicted = fix_shape(predicted)
        labels = fix_shape(labels)
    if len(losses) == 0:
        losses = [0.0 for i in range(0, len(images))]
    for img, pred, targ, id, sim, i_i, o_i, d, l in zip(
        images.to("cpu"),
        predicted.to("cpu"),
        labels.to("cpu"),
        ids,
        sims,
        input_intensities,
        output_intensities,
        depths,
        losses,
    ):
        table.add_data(
            wandb.Image(img[0].numpy() * 255),
            wandb.Image(np.clip(pred[0], a_min=0.0, a_max=1.0).numpy() * 255),
            wandb.Image(targ[0].numpy() * 255),
            id,
            sim,
            i_i,
            o_i,
            d,
            l,
            step,
        )
    wandb.log({f"{split}_predictions_table": table}, commit=False)

def get_sweep_config(args: Namespace) -> Dict:
    f = open(args.sweep_config)
    cf = yaml.safe_load(f)
    cf["name"] = args.exp_name
    f.close()
    return cf


def log_plt_as_image(title: str):
    try:
        buf = io.BytesIO()
        plt.savefig(buf, format="png")
        buf.seek(0)
        wandb.log(({title: wandb.Image(Image.open(buf))}))
    except Exception as e:
        logging.info(f"Could not log the plt as an image!")
        logging.info(f"Exception:\n{e}")


def run_sweep(args: Namespace, function: Callable, sweep_config: Dict):
    f = open(os.path.join(".", "api", "api_key.yaml"))
    config = yaml.safe_load(f)

    project_name = config["project_name"]
    sweep_id = wandb.sweep(sweep_config, project=project_name)
    wandb.agent(sweep_id, function, count=args.sweep_count)


def fix_shape(array: torch.Tensor) -> torch.Tensor:
    if len(array.shape) == 5:
        return array.sum(axis=2)


def save_surr_config(args: Namespace):
    default_surr_config = args.default_surr_config

    config = yaml.safe_load(open(default_surr_config))

    config["parameters"]["model_folder"]["values"][0] = args.output_folder
    with open(os.path.join(args.output_folder, "surr_config.yaml"), "w") as f:
        yaml.dump(config, f)


def save_sweep_config(args: Namespace, sweep_config: Dict):
    with open(os.path.join(args.output_folder, "used_sweep_config.yaml"), "w") as f:
        yaml.dump(sweep_config, f)
