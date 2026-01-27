import torch
import pymedphys
from consts.exceptions import FunctionNotImplementedException
from argparse import Namespace
from consts.misc import R_EDGES, Z_EDGES
from consts.proton_therapy import (
    GAMMA_PASS_PERC,
    GAMMA_PASS_MM,
    GAMMA_PASS_PERC_CUTOFF,
    STOPPING_POWERS,
    PHITS_MATS,
)
import numpy as np
from typing import Tuple
from utils.tensor_ops import (
    distribute_1D_prob_mass,
    radial_to_xy_from_flux,
)
from utils.general_utils import round_up_to_current_power
from typing import Dict
from utils.beam_plots import plot_slices, plot_yz_projection, plot_with_residuals

LIN_EXTENT = 20
LIN_POINTS = 41

DEBUG = False


def get_gamma_pass_rate(
    args: Namespace,
    gt_layers: torch.Tensor,
    predicted_layers: torch.Tensor,
    gt_intensities: torch.Tensor,
    predicted_intensities: torch.Tensor,
    ct_nums: torch.Tensor,
    dims: str = "logspatial",
    with_int: bool = False,
    primary_intensity: int = 10e8,
    out_f: str = "",
):
    if with_int:
        gt_layers *= gt_intensities.numpy()[:, None, None, None, None]
        predicted_layers *= predicted_intensities.numpy()[:, None, None, None, None]
    else:
        gt_layers *= gt_intensities.numpy()[:, None, None, None, None]
        predicted_layers *= gt_intensities.numpy()[:, None, None, None, None]

    match dims:
        case "logspatial":
            grid, spatial_gt, spatial_pred = _get_logspatial_grid(
                args, gt_layers, predicted_layers, gt_intensities, predicted_intensities
            )
            raise FunctionNotImplementedException(
                f"There seems to be a bug with log-spaced grids with pymedphys. Cannot compute gamma pass rate"
            )
        case "linspatial":
            grid, spatial_gt, spatial_pred = _get_linspatial_grid(
                args, gt_layers, predicted_layers, gt_intensities, predicted_intensities
            )
        case "3d_linspatial":
            grid, spatial_gt, spatial_pred = _get_3dlinspatial_grid(
                args,
                gt_layers,
                predicted_layers,
                gt_intensities,
                predicted_intensities,
                with_int,
            )
        case "yz_linspatial":
            grid, spatial_gt, spatial_pred = _get_yzlinspatial_grid(
                args,
                gt_layers,
                predicted_layers,
                gt_intensities,
                predicted_intensities,
                with_int,
            )
        case _:
            raise FunctionNotImplementedException(
                f"trying to run gamma pass rates with dimensionality {dims}, but this is not implemented"
            )

    spatial_gt = np.array(spatial_gt, dtype=np.float64)
    spatial_pred = np.array(spatial_pred, dtype=np.float64)

    if DEBUG or args.debug == "y":
        gamma = torch.rand_like(torch.tensor(spatial_gt))
    else:
        gamma = pymedphys.gamma(
            grid,
            spatial_gt,
            grid,
            spatial_pred,
            GAMMA_PASS_PERC,
            GAMMA_PASS_MM,
            lower_percent_dose_cutoff=GAMMA_PASS_PERC_CUTOFF,
        )

    valid_gamma = gamma[~np.isnan(gamma)]
    pr = (len(valid_gamma[valid_gamma <= 1]) / len(valid_gamma)) * 100

    particle = "Proton" if args.model[-1] != "n" else "Neutron"

    if "3d" in dims:
        plot_slices(
            args,
            spatial_gt,
            grid[1],
            grid[2],
            grid[0],
            "Absolute Counts",
            f"{particle} spot profile (MC GT)",
            f"{dims}_{with_int}_{particle}_gt_spot_profile",
            vmin=0,
            vmax=None,
            cmap="jet",
            out_f=out_f,
        )
        plot_slices(
            args,
            spatial_pred,
            grid[1],
            grid[2],
            grid[0],
            "Absolute Counts",
            f"{particle} spot profile (Prediction)",
            f"{dims}_{with_int}_{particle}_pred_spot_profile",
            vmin=0,
            vmax=None,
            cmap="jet",
            out_f=out_f,
        )
        plot_slices(
            args,
            spatial_pred - spatial_gt,
            grid[1],
            grid[2],
            grid[0],
            "Difference (Prediction - GT)",
            f"{particle} spot profile (Difference)",
            f"{dims}_{with_int}_{particle}_diff_spot_profile",
            vmin=None,
            vmax=None,
            cmap="RdBu",
            out_f=out_f,
        )

        plot_slices(
            args,
            gamma,
            grid[1],
            grid[2],
            grid[0],
            rf"$\gamma_{{id}}^{{2\%/2mm}}$",
            rf"Gamma Pass Rate $\gamma_{{PR}}^{{2\%/2mm}}: {pr:.2f}$",
            f"{dims}_{with_int}_{particle}_gamma_index",
            vmin=0,
            vmax=2,
            cmap="PuOr",
            out_f=out_f,
        )
    else:
        profile = "Y-Z" if "yz" in dims else "Radial"
        ylabel = "Y (mm)" if "yz" in dims else "Radius (mm)"
        plot_yz_projection(
            args,
            spatial_gt.T,
            grid[1],
            grid[0],
            "Absolute Counts",
            ct_nums,
            f"{particle} {profile} profile (MC GT)",
            f"{dims}_{with_int}_{particle}_gt_{profile}_profile",
            ylabel,
            vmin=0,
            vmax=None,
            cmap="jet",
            out_f=out_f,
        )
        plot_yz_projection(
            args,
            spatial_pred.T,
            grid[1],
            grid[0],
            "Absolute Counts",
            ct_nums,
            f"{particle} {profile} profile (Prediction)",
            f"{dims}_{with_int}_{particle}_pred_{profile}_profile",
            ylabel,
            vmin=0,
            vmax=None,
            cmap="jet",
            out_f=out_f,
        )
        # plot_yz_projection(args, (spatial_pred-spatial_gt).T, grid[1], grid[0], 'Difference (Prediction - GT)', ct_nums, f'{particle} {profile} profile (Difference)', f"{dims}_{with_int}_{particle}_diff_{profile}_profile",ylabel, vmin=None, vmax=None, cmap='RdBu', out_f=out_f)

        plot_yz_projection(
            args,
            gamma.T,
            grid[1],
            grid[0],
            rf"$\gamma_{{id}}$ (2%/2mm)",
            ct_nums,
            rf"Gamma Pass Rate $\gamma_{{PR}}^{{2\%/2mm}}$ : {pr:.2f}",
            f"{dims}_{with_int}_{particle}_gamma_index",
            ylabel,
            vmin=0,
            vmax=2,
            cmap="PuOr",
            show_ct=False,
            out_f=out_f,
        )
    return (len(valid_gamma[valid_gamma <= 1]) / len(valid_gamma)) * 100

def _get_logspatial_grid(
    args: Namespace,
    gt_layers: torch.Tensor,
    predicted_layers: torch.Tensor,
    gt_intensities: torch.Tensor,
    predicted_intensities: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    spatial_gt = gt_layers.squeeze().flatten(2).sum(2)
    spatial_pred = predicted_layers.squeeze().flatten(2).sum(2)

    return _get_grid(args, gt_layers), spatial_gt, spatial_pred

def _get_linspatial_grid(
    args: Namespace,
    gt_layers: torch.Tensor,
    predicted_layers: torch.Tensor,
    gt_intensities: torch.Tensor,
    predicted_intensities: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if args.debug == "y" or DEBUG:
        grid_points = 4
    else:
        grid_points = LIN_POINTS
    spatial_gt = gt_layers.squeeze().flatten(2).sum(2)
    spatial_pred = predicted_layers.squeeze().flatten(2).sum(2)

    edges = R_EDGES[args.secondary_bin_strat]
    areas = np.array(
        [np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) for i in range(len(edges) - 1)]
    )

    new_r_grid = np.array(
        torch.linspace(0, round_up_to_current_power(LIN_EXTENT), grid_points),
        dtype=np.float64,
    )
    new_r_means = (new_r_grid[:-1] + new_r_grid[1:]) / 2

    spatial_gt = distribute_1D_prob_mass(
        spatial_gt.T, R_EDGES[args.secondary_bin_strat], new_r_grid, True, False
    ).T
    spatial_pred = distribute_1D_prob_mass(
        spatial_pred.T, R_EDGES[args.secondary_bin_strat], new_r_grid, True, False
    ).T

    log_grid = _get_grid(args, gt_layers)

    return (log_grid[0], new_r_means), spatial_gt, spatial_pred

def _get_3dlinspatial_grid(
    args: Namespace,
    gt_layers: torch.Tensor,
    predicted_layers: torch.Tensor,
    gt_intensities: torch.Tensor,
    predicted_intensities: torch.Tensor,
    with_int: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if args.debug == "y" or DEBUG:
        grid_points = 4
    else:
        grid_points = LIN_POINTS
    edges = R_EDGES[args.secondary_bin_strat]
    areas = np.array(
        [np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) for i in range(len(edges) - 1)]
    )
    new_r_grid = np.array(torch.linspace(0, LIN_EXTENT, grid_points))
    lin_areas = np.array(
        [
            np.pi * (new_r_grid[i + 1] ** 2 - new_r_grid[i] ** 2)
            for i in range(len(new_r_grid) - 1)
        ]
    )

    grid, spatial_gt_lin, spatial_pred_lin = _get_linspatial_grid(
        args, gt_layers, predicted_layers, gt_intensities, predicted_intensities
    )
    gt_lin_flux = spatial_gt_lin / lin_areas[None, :]
    pred_lin_flux = spatial_pred_lin / lin_areas[None, :]

    spatial_gt, xy_grid = radial_to_xy_from_flux(
        new_r_grid, gt_lin_flux, np.array(gt_layers.flatten(1).sum(1))
    )
    spatial_pred, _ = radial_to_xy_from_flux(
        new_r_grid, pred_lin_flux, np.array(predicted_layers.flatten(1).sum(1))
    )

    spatial_gt = spatial_gt * np.array(gt_intensities)[:, None, None]
    if with_int:
        spatial_pred = spatial_pred * np.array(predicted_intensities)[:, None, None]
    else:
        spatial_pred = spatial_pred * np.array(gt_intensities)[:, None, None]

    grid = (grid[0], xy_grid, xy_grid)

    return grid, spatial_gt, spatial_pred

def _get_yzlinspatial_grid(
    args: Namespace,
    gt_layers: torch.Tensor,
    predicted_layers: torch.Tensor,
    gt_intensities: torch.Tensor,
    predicted_intensities: torch.Tensor,
    with_int: int,
):
    grid, spatial_gt, spatial_pred = _get_3dlinspatial_grid(
        args,
        gt_layers,
        predicted_layers,
        gt_intensities,
        predicted_intensities,
        with_int,
    )

    grid = (grid[0], grid[1])
    spatial_gt = spatial_gt.sum(2)
    spatial_pred = spatial_pred.sum(2)

    return grid, spatial_gt, spatial_pred

def _get_grid(args: Namespace, gt_layers: torch.Tensor):
    gz = np.array(Z_EDGES[: gt_layers.shape[0] + 1])
    gz = (gz[:-1] + gz[1:]) / 2

    gr = np.array(R_EDGES[args.secondary_bin_strat])
    gr = (gr[:-1] + gr[1:]) / 2

    grid = (gz, gr)
    return grid

def get_range_metrics(
    args: Namespace,
    gt_layers: torch.Tensor,
    predicted_layers: torch.Tensor,
    gt_intensities: torch.Tensor,
    predicted_intensities: torch.Tensor,
    depths: torch.Tensor,
    cts: torch.Tensor,
    out_f: str,
    sim,
) -> Dict:
    normed_gt, normed_pred = (
        gt_intensities / gt_intensities.sum(),
        predicted_intensities / predicted_intensities.sum(),
    )
    gt_rl = (normed_gt * depths).sum() / normed_gt.sum()
    predicted_rl = (normed_pred * depths).sum() / normed_gt.sum()

    particle_name = "Protons" if args.model[-1] != "n" else "Neutrons"

    plot_with_residuals(
        args,
        gt_intensities,
        predicted_intensities,
        depths,
        f"{sim.name}",
        f"rl_fig_{particle_name}",
        f"Number of {particle_name}",
        "MC GT",
        "Prediction",
        gt_rl,
        predicted_rl,
        cts,
        out_f,
    )

    rl_ae = abs(gt_rl - predicted_rl).item()

    return {"rl_ae": rl_ae}

def get_water_equivalent_thickness(
    mat_ids: torch.Tensor,
    mat_densities: torch.Tensor,
    mean_energies: torch.Tensor,
    step_thickness: float = 0.5,
) -> torch.Tensor:
    mat_ids[mat_ids<5001] = 5100
    mat_names = PHITS_MATS.loc[mat_ids.to('cpu') - 5001]["name"].to_numpy()
    result = []
    result_w = []

    for cat, val in zip(mat_names, mean_energies):
        val = val.to('cpu')
        # Filter df for matching category
        sub_df = STOPPING_POWERS[STOPPING_POWERS["key"] == cat]
        sub_dfw = STOPPING_POWERS[STOPPING_POWERS["key"] == "Water"]

        if not sub_df.empty:
            # Find row with closest float value
            idx = (sub_df["Kinetic Energy (MeV)"] - val.item()).abs().idxmin()
            result.append(STOPPING_POWERS.loc[idx, "Total Stp. Pow. (MeV cm2/g)"])

            idx = (sub_dfw["Kinetic Energy (MeV)"] - val.item()).abs().idxmin()
            result_w.append(STOPPING_POWERS.loc[idx, "Total Stp. Pow. (MeV cm2/g)"])
        else:
            # Optionally handle no match case
            result.append(None)

    stopping_powers = torch.tensor(result)
    stopping_powers_w = torch.tensor(result_w)
    water_density = 1  # g/cm3

    # from Zhang and Newhauser (2009)
    wet = 0.5 * (mat_densities.to('cpu') / water_density) * (stopping_powers / stopping_powers_w)

    return wet

def e_spread_function(energy: float) -> float:
    c0 = 29.57677  # c0
    c1 = 17.24703  # c1
    c2 = 3.38620   # c2
    c3 = 0.32159   # c3
    c4 = 0.02542   # c4
    x = np.asarray(energy/1000, dtype=float)
    return (((c4*x + c3)*x + c2)*x + c1)*x + c0