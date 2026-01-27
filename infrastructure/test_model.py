from argparse import Namespace
import logging
from torch.utils.data.dataloader import DataLoader

from models.BaseModels import BaseModel
from data_classes.make_dataset import make_dataset
from utils.wandb_utils import log_test_results


def test_model(model: BaseModel, args: Namespace):
    """
    Test a model that has already been trained. Performs both shallow testing and surrogate-level evaluation.

    Args:
        model (BaseModel): the trained model.
        args (Namespace): object containing the run's arguments.
    """
    logging.info(f"Loading test dataset")

    test_ds = make_dataset(args, "test")
    n_training_samples, img_size, n_channels, depths = test_ds.get_data_shape()

    logging.info(f"Computing test loss")
    test_loss, loss_by_depth, additional_metrics = model.do_evaluation(
        test_ds, depths, args
    )

    logging.info(f"Average test loss: {test_loss}")
    for am in additional_metrics.keys():
        logging.info(f"Additional metric {am}: {additional_metrics[am]}")

    if args.use_wandb:
        log_test_results(args, test_loss, loss_by_depth, depths, additional_metrics)