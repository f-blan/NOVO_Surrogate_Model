import argparse
from typing import List, Dict
import os
import datetime
import shutil
import yaml
import torch

now = datetime.datetime.now()

"""
    ARGUMENT PARSER.

    In this file are all the argument of the application. See the help argument for a description of each of them.
"""

def set_args_from_dict(args: argparse.Namespace, dict: Dict):
    for k in dict.keys():
        if k != "secondary_test_folder":
            setattr(args, k, dict[k])

def parse_args(args_list: List[str], is_test: bool = False) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="", formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )

    parser.add_argument(
        "--debug",
        choices=["y", "n"],
        default="n",
        help="run code in debug mode (fewer data, faster models)",
    )

    parser.add_argument(
        "--n_debug_layers",
        type=int,
        default=4,
        help="how many layers to simulate when in debug mode",
    )

    parser.add_argument(
        "--n_sims_to_load",
        default=10e9,
        type=int,
        help="choose how many simulations to load per dataset (default: all)",
    )

    parser.add_argument(
        "--sims_e_sorting",
        default=0.0,
        type=float,
        help="sort simulations based on the closest to provided energy before loading",
    )

    parser.add_argument(
        "--args_from_config",
        default="y",
        help="load arguments from config file stored in argument conf_path",
    )

    parser.add_argument(
        "--conf_path",
        default=os.path.join(".", "config", "default_args.yaml"),
        help="load arguments from config file stored in argument conf_path",
    )

    parser.add_argument(
        "--input_folder",
        default=os.path.join(".", "ds"),
        help="specify the folder containing the data. Deprecated, as it is reset by the config path",
    )

    parser.add_argument(
        "--exp_name",
        default=now.strftime("%Y-%m-%d-%H-%M-%S"),
        help="specify the name of the experiment. If empty, this is turned into the current date up to current minute.",
    )

    parser.add_argument(
        "--output_folder",
        default="",
        help="specify the folder containing the data, by default this is ./logs/<exp_name>",
    )

    parser.add_argument(
        "--seed",
        default=0,
        type=int,
        help="specify the folder containing the data, by default this is ./logs/<exp_name>",
    )

    parser.add_argument(
        "--sweep_config",
        default=os.path.join(".", "config", "default_config.yaml"),
        help="specify where the sweep dictionary for hyperparameter tracking and optimization can be found",
    )

    parser.add_argument(
        "--api_key_path",
        default=os.path.join(".", "api", "api_key.yaml"),
        help="specify where the api key to login to wandb can be found",
    )

    parser.add_argument(
        "--use_wandb", default="n", help="specify whether to use wandb or not"
    )

    args = parser.parse_args(args_list)

    if args.args_from_config == "y":
        f = open(args.conf_path)
        config = yaml.safe_load(f)
        for key in config:
            setattr(args, key, config[key])
        f.close()

    if args.output_folder == "":
        args.output_folder = os.path.join(".", "logs", args.exp_name)

    if os.path.exists(args.output_folder):
        shutil.rmtree(args.output_folder)

    if os.path.exists(os.path.join('.', 'logs')) == False:
        os.mkdir(os.path.join('.', 'logs'))

    if is_test == False:
        os.mkdir(args.output_folder)
        os.mkdir(os.path.join(args.output_folder, "imgs"))

    args.debug = args.debug == "y"

    if args.debug:
        args.n_sims_to_load = 1

    args.device = "cuda" if torch.cuda.is_available() else "cpu"
    args.best_model_path = os.path.join(args.output_folder, "best_model.pt")
    args.use_wandb = args.use_wandb == "y"

    return args
