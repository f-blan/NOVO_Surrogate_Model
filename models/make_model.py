from argparse import Namespace
from models.FNONet import FNONet, FNO3DStepper
from models.BaseModels import BaseModel
from typing import Tuple
from consts.exceptions import InvalidArgumentException
from models.stats_predictors import HetIntensityRegressor, MultiStepHetRegressor
from models.stats_predictors import (
    WETMSRegressor,
    WETMSSecondaryRegressor,
)

def make_model(
    img_size: Tuple[int, int],
    n_channels: int,
    args: Namespace,
    tweak_channels: bool = True,
) -> BaseModel:

    het_model = args.model[0] == "h"
    matcher = args.model if het_model == False else args.model[1:]

    fno_class = FNO3DStepper

    if tweak_channels:
        match args.het_impl:
            case "c_ct":
                args.in_channels = args.in_channels + (1) * args.out_channels
            case "c_ctd":
                args.in_channels = args.in_channels + (2) * args.out_channels
            case "":
                args.in_channels = 1
            case "c_wet":
                args.in_channels = 3
            case _:
                raise InvalidArgumentException(
                    f"chose a not supported het_impl {args.het_impl}"
                )

    match matcher:
        case "ts_3dfno":
            model = fno_class(
                args,
                n_modes=(args.f_modes_r, args.f_modes_e, args.f_modes_t),
                transport_model=True,
                het_model=het_model,
                in_channels=args.in_channels,
                out_channels=args.out_channels,
            )
        case "ts_3dfnon":
            model = fno_class(
                args,
                n_modes=(args.f_modes_r, args.f_modes_e, args.f_modes_t),
                transport_model=False,
                het_model=het_model,
                in_channels=args.in_channels,
                out_channels=args.out_channels,
            )
        case "prd_int":
            if args.multi_mode == "wet":
                model = WETMSRegressor(args)
            else:
                model = (
                    HetIntensityRegressor(args)
                    if args.step_size == 0
                    else MultiStepHetRegressor(args)
                )
        case "prd_intn":
            if args.multi_mode == "wet":
                model = WETMSSecondaryRegressor(args)
            else:
                model = (
                    HetIntensityRegressor(args)
                    if args.step_size == 0
                    else MultiStepHetRegressor(args)
                )
        case _:
            raise InvalidArgumentException(
                f"Selected model {args.model} is invalid or not suitable for DL training"
            )

    return model
