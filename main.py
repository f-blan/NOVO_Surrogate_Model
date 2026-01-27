"""
main.py

Main script interacting with most tasks developed within this project
"""

import logging
import sys
from argparse import Namespace

from consts.exceptions import InvalidArgumentException
from infrastructure.argument_parser import parse_args
from utils.commons import set_logging
from infrastructure.train_model import train_model
from infrastructure.test_model import test_model
from infrastructure.test_surrogate import test_surrogate, test_surrogate_integrated
import numpy as np
import torch
from models.BaseModels import BaseModel
import wandb
from utils.wandb_utils import (
    setup_experiment,
    set_args_from_config,
    wrapup_experiment,
    run_sweep,
    get_sweep_config,
    set_args_from_sweep_config,
    save_surr_config,
    save_sweep_config,
)
import pprint
import matplotlib.pyplot as plt


def run_func(args: Namespace):
    """
    Runs main functions for train/testing models, surrogate evaluation, and integration evaluation.

    Args:
        args (Namespace): object containing the run's arguments.
    """
    logging.info(f"Setting torch seed to 0 for reproucibility")
    torch.manual_seed(0)
    np.random.seed(args.seed)

    logging.info(f"Performing task with scope {args.model_scope}")
    match args.scope:
        case "model":
            train_test_model(args)
        case "surrogate":
            test_surrogate(args)
        case "surrogate_integrated":
            test_surrogate_integrated(args, False)
        case "surrogate_integrated_inference":
            test_surrogate_integrated(args, True)


def train_test_model(args: Namespace):
    """
    Main function for training and testing a model defined in the args.

    Args:
        args (Namespace): object containing the run's arguments.
    """
    logging.info(f"Training the model")
    model = train_model(args)

    logging.info(f"Testing the model")
    test_model(model, args)


def wandb_run(config: dict = None):
    """
    Wandb wrapper for run_func

    Args:
        config (dict, optional): Configuration dictionary defining the current run within the sweep. Defaults to None.
    """
    with wandb.init(config=config) as run:
        torch.manual_seed(0)
        logging.info(
            f"Starting sweep with config:\n{pprint.pformat(wandb.config, indent=4)}"
        )

        logging.info(f"Setting args with respect to config")
        set_args_from_config(args)

        sweep_name = f"{args.exp_type}_{args.bin_strat}{args.model}"
        logging.info(f"Renaming run as {args.exp_name}-{sweep_name}")
        run.name = f"{sweep_name}"

        logging.info(f"Running sweep function")
        run_func(args)

        logging.info(f"Closing sweep")
        wrapup_experiment(args)


if __name__ == "__main__":
    """
    Start of the application

    Raises:
        InvalidArgumentException: Invalid usage of args object.
    """
    torch.manual_seed(0)
    args = parse_args(sys.argv[1:])
    set_logging(args)
    logging.info(f">>>>>>>RUNNING ANALYSIS<<<<<<<")
    logging.info(f"Arguments: {args}")

    logging.info(f"Experiment type is {args.exp_type}")
    sweep_config = get_sweep_config(args)
    args.cur_sweep_n = 0
    if args.use_wandb:
        logging.info(f"Using wandb for tracking")
        setup_experiment(args)
        func = lambda x: run_sweep(x, wandb_run, sweep_config)

        logging.info(f"Disabling matplotlib GUI")
        plt.switch_backend("agg")
    else:
        logging.info(f"Running single experiment without wandb tracking")
        set_args_from_sweep_config(args, sweep_config)
        func = lambda x: run_func(x)

    match args.exp_type:
        case "pdf_only":
            logging.info(f"Performing pdf task exclusively")
            args.cur_exp = "pdf"
            func(args)
        case "intensity_only":
            logging.info(f"Performing intensity task exclusively")
            args.cur_exp = "intensity"
            func(args)
        case "pdf_reconstruct":
            logging.info(f"Performing pdf reduction/reconstruction task")
            args.cur_exp = "pdf_reconstruct"
            func(args)
        case "test_surrogate":
            logging.info(f"Testing Surrogate models")
        case _:
            raise InvalidArgumentException(
                f"Trying to run an experiment of type {args.exp_type}, which is not defined"
            )

    logging.info(
        f"Saving the surrogate configuration to run the best model for ease of use"
    )
    save_surr_config(args)
    save_sweep_config(args, sweep_config)

    logging.info(f">>>>>>>END<<<<<<<")