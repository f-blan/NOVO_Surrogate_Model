from argparse import Namespace
from models.surrogates import BaseSurrogate
import logging
from data_classes.make_dataset import make_dataset
import os
from models.IntegratedSurrogate import IntegrationSurrogate
from utils.surrogate_utils import evaluate_surrogate


def _test_surrogate(args: Namespace):
    """
    Private function for performing surrogate-level evaluation. Does a single evaluation with given starting points and propagation settings.

    Args:
        args (Namespace): _description_
    """
    surrogate = BaseSurrogate(args)

    logging.info(f"Loading test dataset")

    test_ds = make_dataset(args, "test")
    n_training_samples, img_size, n_channels, depths = test_ds.get_data_shape()
    depth_counts = test_ds.get_depth_counts()
    surrogate.set_model(img_size, n_channels, args)

    evaluate_surrogate(args, test_ds, surrogate)

    if args.mode == "prop" and args.start == "start" or args.model[-1] == "n":
        cur_f = args.output_folder
        args.output_folder = os.path.join(cur_f, "val")
        os.mkdir(args.output_folder)
        os.mkdir(os.path.join(args.output_folder, "imgs"))
        val_ds = make_dataset(args, "val")
        evaluate_surrogate(args, val_ds, surrogate)
        args.output_folder = cur_f


def test_surrogate(args: Namespace):
    """
    Public function for performing surrogate-level evaluation. Considers several starting points and propagation settings.

    Args:
        args (Namespace): object containing the run's arguments.
    """
    out_f = args.output_folder
    logging.info(f"Setting main parameters by loading the surrogate")
    surrogate = BaseSurrogate(args)
    if args.surr_all:
        if args.model[-1] != "n":
            args.mode = "prop"
            args.start = "start"
            args.output_folder = os.path.join(out_f, "prop_start")
            os.mkdir(args.output_folder)
            os.mkdir(os.path.join(args.output_folder, "imgs"))
            _test_surrogate(
                args
            )

        args.mode = "no_prop"
        args.start = "start"
        args.output_folder = os.path.join(out_f, "no_prop")
        os.mkdir(args.output_folder)
        os.mkdir(os.path.join(args.output_folder, "imgs"))
        _test_surrogate(args)
    else:
        args.output_folder = os.path.join(out_f, args.mode)
        os.mkdir(args.output_folder)
        os.mkdir(os.path.join(args.output_folder, "imgs"))
        _test_surrogate(args)


def test_surrogate_integrated(args: Namespace, inference_only: bool = False):
    """
    Public function for performing evaluation for an integrated surrogate. Groups different models together and takes stacking errors into account.

    Args:
        args (Namespace): object containing the run's arguments.
    """
    out_f = args.output_folder
    logging.info(
        f"Beginning integration surrogate testing starting from folder {args.integration_folder}"
    )

    logging.info(f"Creating the surrogate model and its datasets")

    surr = IntegrationSurrogate(args)

    if inference_only == False:
        surr.do_evaluation(args)
    else:
        surr.infer_only_task(args)
