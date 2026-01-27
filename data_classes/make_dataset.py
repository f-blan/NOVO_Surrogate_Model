from argparse import Namespace

from data_classes.BaseSimDataset import BaseSimDataset
from data_classes.ProtonsDataset3D import ProtonsDataset3D
from data_classes.NeutronsDataset3D import NeutronsDataset3D
from consts.exceptions import InvalidArgumentException


def make_dataset(
    args: Namespace, split: str, skip_loading: bool = False
) -> BaseSimDataset:
    """
    Function managing the creation of the dataset based on the arguments.

    Args:
        args (Namespace): object containing the run's arguments.
        split (str): whether the train, val or test split.
        skip_loading (bool, optional): whether to skip loading of the PDFs. Meant for regressor datasets and less memory constraints when testing integrated surrogate.

    Raises:
        InvalidArgumentException: when args.cur_exp is invalid. Values different from "pdf_reconstruct" are mostly deprecated. 

    Returns:
        BaseSimDataset: object containing the read dataset.
    """
    match args.cur_exp:
        case "pdf_reconstruct":
            ds = (
                ProtonsDataset3D(split, args, skip_loading)
                if args.model[-1] != "n"
                else NeutronsDataset3D(split, args, skip_loading)
            )
        case _:
            raise InvalidArgumentException("Selected experiment mode is invalid!")
    return ds
