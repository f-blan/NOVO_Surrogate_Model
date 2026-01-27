from argparse import Namespace
import logging
import torch.nn as nn
from data_classes.make_dataset import make_dataset
from models.make_model import make_model


def train_model(args: Namespace) -> nn.Module:
    """
    Generic function for training a model. Instantiates datasets and model object and exploits the model's functions for training.

    Args:
        args (Namespace): object containing the run's arguments.

    Returns:
        nn.Module: the trained model.
    """
    logging.info(f"Loading dataset from folder {args.input_folder}")

    train_ds = make_dataset(args, "train")
    val_ds = make_dataset(args, "val")

    n_training_samples, img_size, n_channels, depths = train_ds.get_data_shape()

    logging.info(f"Creating model {args.model}")
    model = make_model(img_size, n_channels, args, tweak_channels=args.cur_sweep_n == 0)

    logging.info(
        f"Model has {model.get_n_params()} trainable parameters, instantiated to {args.device}"
    )
    logging.info(f"Printing model summary:")
    logging.info(f"{model}")

    val_loss = model.do_training(train_ds, val_ds, args)

    logging.info(
        f"Training procedure terminated, saving the model to file system based on the best pdf_loss found in the val set"
    )
    model.save(args, val_loss)

    return model
