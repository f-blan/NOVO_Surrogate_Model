from consts.misc import FRAME_DURATION, PLT_EXTENSION
from consts.proton_therapy import CT_MAX, CT_MIN, EPSILON
from consts.env_consts import FRAME_OFF, TEXT_SIZE, PIX_ADD
from argparse import Namespace
import numpy as np
import matplotlib.pyplot as plt
import torch
import os
from matplotlib.colors import LogNorm
from PIL import Image
from matplotlib.colors import Normalize
from matplotlib import cm
from utils.general_utils import (
    closest_lower_power_of_10,
    generate_ticks_rec,
    is_power_of_10,
    do_rasterization_for_file,
)
from consts.misc import R_EDGES, E_EDGES, T_EDGES
import pandas as pd
from pdf2image import convert_from_path
from matplotlib.patches import Patch
from matplotlib.offsetbox import AnchoredText
from io import BytesIO
import warnings
import shutil
from typing import Tuple
from utils.tensor_ops import max_projection_vector
from scipy.stats import wasserstein_distance
from data_classes.transforms import RadialNorm3D, PDFNorm
from matplotlib.colors import Normalize

with warnings.catch_warnings():
    warnings.simplefilter("ignore", UserWarning)

import logging

logging.getLogger("matplotlib").setLevel(logging.ERROR)

def plot_slices(
    args: Namespace,
    slices: np.ndarray,
    x_axes: np.ndarray,
    y_axes: np.ndarray,
    z_axes: np.ndarray,
    colorbar_title: str,
    fig_title: str,
    figname: str,
    n_plots: int = 6,
    vmin: float = 0,
    vmax: float = 10e9,
    cmap: str = "seismic",
    out_f: str = "",
):
    if out_f == "":
        out_f = args.output_folder
    if vmin == 0:
        vmin = None

    if n_plots == 1:
        plot_ids = np.array([0])
    else:
        plot_ids = np.linspace(0, len(slices) - 1, n_plots, dtype=np.int16)
        plot_ids[-1] -= 1
    fig, axes = plt.subplots(
        figsize=(15, 10), nrows=2, ncols=3, sharex=True, sharey=True
    )
    ax = axes.ravel().tolist()
    ax[0].invert_yaxis()  # invert just once as y axes are shared

    z_diff = (z_axes[1] - z_axes[0]) / 2

    for i, dose_diff_slice in enumerate(slices[plot_ids]):
        if vmin is not None and vmin < 0 or True:
            # ax[i].contourf(x_axes, y_axes, dose_diff_slice, 100, cmap=plt.get_cmap(cmap), vmin=vmin, vmax=vmax)
            im = ax[i].imshow(
                dose_diff_slice,
                cmap=plt.get_cmap(cmap),
                vmin=vmin,
                vmax=vmax,
                aspect="equal",
                extent=[x_axes.min(), x_axes.max(), x_axes.min(), x_axes.max()],
            )
        else:
            im = ax[i].contourf(
                x_axes,
                y_axes,
                dose_diff_slice,
                100,
                cmap=plt.get_cmap(cmap),
                norm=LogNorm(vmin=vmin, vmax=vmax),
            )
        ax[i].set_title(f"Depth: {(z_axes[plot_ids[i]]-z_diff):.2f} (mm)")

        if i >= 3:
            ax[i].set_xlabel("x (mm)")

        if i % 3 == 0:
            ax[i].set_ylabel("y (mm)")
        ax[i].grid(visible=False)
    # fig.tight_layout()
    cbar = fig.colorbar(im, ax=ax, label=colorbar_title, aspect=40)
    cbar.formatter.set_powerlimits((0, 0))
    fig.suptitle(fig_title)

    plt.savefig(os.path.join(out_f, f"{figname}{PLT_EXTENSION}"))
    plt.close()


def plot_yz_projection(
    args: Namespace,
    layers: np.ndarray,
    y_axes: np.ndarray,
    z_axes: np.ndarray,
    colorbar_title: str,
    cts: torch.Tensor,
    fig_title: str,
    figname: str,
    ylabel: str,
    vmin: float = 0,
    vmax: float = 10e9,
    cmap: str = "seismic",
    show_ct: bool = True,
    out_f: str = "",
):
    if out_f == "":
        out_f = args.output_folder
    if vmin == 0:
        vmin = None
    cts = np.asarray(cts)
    ct_2d = cts[np.newaxis, :]
    ct_2d = np.zeros_like(layers) + ct_2d[None, :]
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(14, 4))

    if show_ct:
        im_ct = ax.imshow(
            ct_2d[0],
            cmap="binary_r",
            vmin=CT_MIN,
            vmax=CT_MAX,
            extent=[0, z_axes.max(), y_axes.max(), y_axes.min()],
            aspect="auto",
        )
        if show_ct:
            cbar_ct = fig.colorbar(im_ct, ax=ax, fraction=0.046, pad=0.04)
            cbar_ct.set_label("CT Number (H. U.)")
        ax.grid(visible=False)

        # ax_layers = ax.twinx()  # Share x-axis
        # x_layers.get_yaxis().set_visible(False)
        if vmin is not None and vmin < 0:
            im_layers = ax.imshow(
                layers,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                alpha=0.15,
                extent=[0, z_axes.max(), y_axes.max(), y_axes.min()],
                aspect="auto",
            )
        else:
            layers = np.clip(layers, a_max=None, a_min=EPSILON)
            im_layers = ax.imshow(
                layers,
                norm=LogNorm(vmin=vmin, vmax=vmax),
                cmap=cmap,
                alpha=0.15,
                extent=[0, z_axes.max(), y_axes.max(), y_axes.min()],
                aspect="auto",
            )
    else:
        ax_layers = ax
        if "Gamma Pass" in fig_title:
            im_layers = ax.imshow(
                layers,
                vmin=0,
                vmax=2,
                cmap=cmap,
                extent=[0, z_axes.max(), y_axes.max(), y_axes.min()],
                aspect="auto",
            )
        elif vmin is not None and vmin < 0:
            im_layers = ax.imshow(
                layers,
                vmin=vmin,
                vmax=vmax,
                cmap=cmap,
                extent=[0, z_axes.max(), y_axes.max(), y_axes.min()],
                aspect="auto",
            )
        else:
            layers = np.clip(layers, a_max=None, a_min=EPSILON)
            im_layers = ax.imshow(
                layers,
                norm=LogNorm(vmin=vmin, vmax=vmax),
                cmap=cmap,
                extent=[0, z_axes.max(), y_axes.max(), y_axes.min()],
                aspect="auto",
            )
        # ax_layers = ax.twinx()  # Share x-axis
        # ax_layers.get_yaxis().set_visible(False)

    cbar_layers = fig.colorbar(im_layers, ax=ax, fraction=0.046, pad=0.10)
    cbar_layers.set_label(colorbar_title)
    # ax_layers.grid(visible=False)

    ax.set_title(fig_title)
    ax.set_xlabel(f"Depth (mm)")
    ax.set_ylabel(f"{ylabel}")
    plt.savefig(os.path.join(out_f, f"{figname}{PLT_EXTENSION}"))
    plt.close()


def plot_with_residuals(
    args: Namespace,
    gt: np.ndarray,
    pred: np.ndarray,
    depths: np.ndarray,
    fig_title: str,
    figname: str,
    ylabel: str,
    gt_label: str,
    pred_label: str,
    gt_rl: int = None,
    pred_rl: int = None,
    cts: np.ndarray = None,
    out_f: str = "",
):
    # Compute relative error and signed residuals
    relative_error = ((pred - gt) / gt).abs()
    signed_residuals = pred - gt
    mean_rel_error = relative_error.abs().mean()

    # Create figure with two sets of axes: main plot and residuals below
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.3)

    # Main axes for value curves and relative error
    ax_main = fig.add_subplot(gs[0])
    ax_resid = fig.add_subplot(gs[1], sharex=ax_main)

    # Plot ground truth and predicted values
    if cts is not None:
        ct_2d = np.tile(np.array(cts), (10, 1))
        ax_main.imshow(
            ct_2d,
            aspect="auto",
            extent=[depths.min(), depths.max(), 0, gt.max() * 1.2],
            origin="lower",
            cmap="binary_r",
            zorder=1,
            alpha=0.5,
        )
        # ax_main.imshow(ct_2d, cmap='binary_r', vmin=CT_MIN, vmax=CT_MAX, )# extent = [depths.min(), depths.max(), 0, gt.max()*1.2])
    (line_truth,) = ax_main.plot(depths, gt, label=gt_label, color="teal")
    (line_pred,) = ax_main.plot(
        depths, pred, label=pred_label, linestyle="--", color="blue"
    )
    ax_main.set_ylabel(ylabel)
    # ax_main.legend()
    ax_main.grid(visible=False)

    # Add vertical line at depth = 62 and annotate on the side
    if gt_rl is not None:
        ax_main.axvline(gt_rl, color="teal", linestyle="dashdot")
        # Place '62' label at mid-height beside the line
        ax_main.text(
            gt_rl + PIX_ADD,
            0.9,
            f"GT RL: {gt_rl:.2f}",
            transform=ax_main.get_xaxis_transform(),
            ha="left",
            va="top",
            color="teal",
            fontsize=TEXT_SIZE
        )
    if pred_rl is not None:
        ax_main.axvline(pred_rl, color="blue", linestyle="dashdot")
        # Place '62' label at mid-height beside the line
        ax_main.text(
            pred_rl + PIX_ADD,
            0.1,
            f"Predicted RL: {pred_rl:.2f}",
            transform=ax_main.get_xaxis_transform(),
            ha="left",
            va="bottom",
            color="blue",
            fontsize=TEXT_SIZE
        )

    # Create a secondary y-axis for relative error
    ax_rel = ax_main.twinx()
    (rel_line,) = ax_rel.plot(
        depths,
        relative_error.abs(),
        color="tab:red",
        label="Relative Error",
        visible=False,
    )
    ax_rel.scatter(depths, relative_error, color="tab:red", label="Relative Error", s=1)
    ax_rel.set_ylabel("Relative Absolute Error (%)")
    #ax_rel.set_ylim(0.0, 0.10)  # -5% to +5%
    ax_rel.set_xlabel("Depth (mm)")
    # ax_rel.axhline(0, color='gray', linewidth=0.5, linestyle=':')
    ax_rel.grid(visible=False)
    # Annotate mean relative error on the relative error line at the leftmost point
    ax_rel.text(
        depths[0],
        relative_error[0],
        f"Mean: {mean_rel_error:.3f}",
        color="tab:red",
        ha="left",
        va="bottom",
        fontsize=TEXT_SIZE
    )

    # Color the relative error axis in light green
    ax_rel.spines["right"].set_color("tab:red")
    ax_rel.yaxis.label.set_color("tab:red")
    ax_rel.tick_params(axis="y", colors="tab:red")

    # Legend for relative error
    lines_main, labels_main = ax_main.get_legend_handles_labels()
    lines_rel, labels_rel = [rel_line], ["Relative Error"]
    # ax_main.legend(lines_main + lines_rel, labels_main + labels_rel, loc='upper right')

    # Residuals axes: scatter plot of signed residuals
    ax_resid.scatter(depths, signed_residuals, color="tab:red", s=10)
    ax_resid.set_ylabel("Residuals")
    ax_resid.set_xlabel("Depth")
    ax_resid.axhline(0, color="tab:red", linewidth=0.5, linestyle=":")
    lines = [line_truth, line_pred, rel_line]
    labels = ["Ground Truth", "Predicted", "Relative Absolute Error (%)"]
    ax_main.legend(
        lines, labels, loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=3
    )

    # fig.suptitle(fig_title)

    plt.savefig(os.path.join(out_f, f"{figname}_{cts is not None}_{PLT_EXTENSION}"))
    plt.close()


def plot_per_dim_hist(
    args: Namespace,
    gts: torch.Tensor,
    preds: torch.Tensor,
    starting_energy: float,
    res_df: pd.DataFrame,
    figname: str,
    depths: torch.Tensor,
    max_n: int,
    indexes: torch.Tensor,
    out_f: str,
    force_flux: bool = False,
):
    if force_flux and 'rb' not in args.preproc_str:
        edges = R_EDGES[args.secondary_bin_strat]
        areas = np.array(
            [np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) for i in range(len(edges) - 1)]
        )
        rad_norm = RadialNorm3D(areas)
        pdf_norm = PDFNorm()
        gts = pdf_norm.forward(rad_norm.forward(gts))
        preds = pdf_norm.forward(rad_norm.forward(preds))
    pils = []
    frames_path = os.path.join(out_f, f"{figname}_frames")
    os.mkdir(frames_path)
    ranges = max_projection_vector(gts, preds)*1.1

    for i, l in enumerate(indexes[:max_n]):
        cur_gt = gts[l]
        cur_pred = preds[l]
        gt_list = [
            cur_gt.squeeze().sum(dim=(1, 2)),
            cur_gt.squeeze().sum(dim=(0, 2)),
            cur_gt.squeeze().sum(dim=(0, 1)),
        ]
        pred_list = [
            cur_pred.squeeze().sum(dim=(1, 2)),
            cur_pred.squeeze().sum(dim=(0, 2)),
            cur_pred.squeeze().sum(dim=(0, 1)),
        ]
        row = res_df.iloc[i]
        edms = [row["e_emd_r_loss"], row["e_emd_e_loss"], row["e_emd_t_loss"]]
        path = _plot_per_dim_hist_at_depth(
            args,
            gt_list,
            pred_list,
            edms,
            f"Depth: {depths[l]} (mm)",
            f"d_{depths[l]}",
            frames_path,
            ranges=ranges
        )
        match PLT_EXTENSION:
            case ".pdf":
                pils.append(convert_from_path(path, dpi=200)[0])
            case ".svg":
                import cairosvg

                with open(path, "rb") as f:
                    svg_data = f.read()
                    png_data = cairosvg.svg2png(bytestring=svg_data)

                image = Image.open(BytesIO(png_data))
                pils.append(image)
            case _:
                pils.append(Image.open(path))

    gif_path = os.path.join(out_f, f"{figname}")
    pils[0].save(
        f"{gif_path}.gif",
        format="GIF",
        append_images=pils[1:],
        save_all=True,
        duration=FRAME_DURATION,
        loop=0,
    )

    if force_flux and 'rb' not in args.preproc_str:
        gts = pdf_norm.forward(rad_norm.backward(gts))
        preds = pdf_norm.forward(rad_norm.backward(preds))

def _plot_per_dim_hist_at_depth(
    args: Namespace,
    y_true_list: list[list[torch.Tensor]],
    y_pred_list: list[torch.Tensor],
    edm_errors: list[float],
    title: str,
    figname: str,
    out_f: str,
    dim_labels: list[str] = ["R", "E", "Theta"],
    ranges: Tuple[int, int, int] = None
):
    if ranges is None:
        ranges = (0.1, 1.0, 0.5) if args.model[-1] !='n' else (0.6, 0.6, 0.2)
    # Example data (replace these with your actual data arrays)
    x_list = [
        np.linspace(0, len(y_true_list[i]), len(y_true_list[i]) + 1)
        for i in range(len(y_true_list))
    ]

    alphas = [1.0, 0.6, 0.3]

    # Create figure with three scatter subplots
    fig, axes = plt.subplots(1, 3, figsize=(21, 12))

    for i, ax in enumerate(axes):
        x = x_list[i]
        x = (x[:-1] + x[1:]) / 2
        y_true = y_true_list[i]
        y_pred = y_pred_list[i]
        abs_err = (y_true - y_pred).abs()
        mae = abs_err.sum()/2

        ax.step(x, y_true, where="mid", label="Ground Truth", color="blue")
        ax.step(x, y_pred, where="mid", label="Prediction", color="orange")
        ax.step(x, abs_err, where="mid", label="Absolute Error", color="red")

        # ax.set_title(f'Total AE = {mae:.3f} (%), Wass. dist. (% * u): {edm_errors[i]:.2f}'
        emd = wasserstein_distance(x,x,y_pred,y_true)
        at = AnchoredText(
            f"Total AE: {mae:.3f} (%)\nWass. dist. (% * u): {emd:.2f}",
            loc="upper right",  # you can also use 1,2,3,4 for corners
            prop=dict(size=10),  # font size etc.
            frameon=True,
        )
        if FRAME_OFF == False:
            ax.add_artist(at)

        ax.set_xlabel(f"{dim_labels[i]} (u)")
        if i == 0:
            ax.set_ylabel("Probability Mass (%)")
        # ax.legend()
        ax.set_ylim([0, ranges[i]])
        if i ==0:
            handles, labels = axes[i].get_legend_handles_labels()

    axes[1].legend(
        handles,
        labels,
        loc="upper center",
        ncol=3,  # three entries side-by-side
        bbox_to_anchor=(0.5, 1.12),  # center-bottom just outside the axes
        frameon=True,
    )

    fig.suptitle(title)
    path = os.path.join(out_f, f"{figname}{PLT_EXTENSION}")
    # plt.tight_layout()
    plt.savefig(os.path.join(out_f, f"{figname}{PLT_EXTENSION}"))
    plt.close()
    return path


def plot_3d_sim(
    args: Namespace,
    layers: torch.Tensor,
    starting_energy: float,
    figname: str,
    depths: torch.Tensor,
    cts: torch.Tensor,
    max_n: int,
    indexes: torch.Tensor,
    out_f: str,
    cmap: str = "jet",
    force_flux: bool = False,
):
    if force_flux and 'rb' not in args.preproc_str:
        edges = R_EDGES[args.secondary_bin_strat]
        areas = np.array(
            [np.pi * (edges[i + 1] ** 2 - edges[i] ** 2) for i in range(len(edges) - 1)]
        )
        rad_norm = RadialNorm3D(areas)
        pdf_norm = PDFNorm()
        layers = pdf_norm.forward(rad_norm.forward(layers))
    pils = []
    frames_path = os.path.join(out_f, f"{figname}_frames")
    os.mkdir(frames_path)
    for i, l in enumerate(indexes[:max_n]):
        cur_l = layers[l]
        if args.frames_surfaces:
            path = _plot_3d_sim_at_depth_surfaces(
                args,
                cur_l.squeeze(),
                f"Depth: {depths[l]} (mm)",
                f"d_{depths[l]}",
                frames_path,
                cmap=cmap,
            )
            match PLT_EXTENSION:
                case ".pdf":
                    pils.append(convert_from_path(path, dpi=200)[0])
                case ".svg":
                    import cairosvg

                    tmp_path = os.path.join(args.output_folder, "tmp.svg")
                    do_rasterization_for_file(path, tmp_path)
                    os.remove(path)
                    shutil.move(tmp_path, path)
                    with open(path, "rb") as f:
                        svg_data = f.read()
                        png_data = cairosvg.svg2png(bytestring=svg_data)

                    image = Image.open(BytesIO(png_data))
                    pils.append(image)
                case _:
                    pils.append(Image.open(path))
        else:
            path = _plot_3d_sim_at_depth_alpha(
                args,
                cur_l.squeeze(),
                f"Depth: {depths[l]} (mm)",
                f"d_{depths[l]}",
                frames_path,
                cmap=cmap,
            )
            pils.append(Image.open(path))
    gif_path = os.path.join(out_f, f"{figname}")
    pils[0].save(
        f"{gif_path}.gif",
        format="GIF",
        append_images=pils[1:],
        save_all=True,
        duration=FRAME_DURATION,
        loop=0,
    )
    if force_flux and 'rb' not in args.preproc_str:
        layers = pdf_norm.forward(rad_norm.backward(layers))

def _plot_3d_sim_at_depth_surfaces(
    args: Namespace,
    layer: torch.Tensor,
    title: str,
    figname: str,
    out_f: str,
    cmap: str = "jet",
):
    x_bins = np.arange(layer.shape[0] + 1)
    y_bins = np.arange(layer.shape[1] + 1)
    z_bins = np.arange(layer.shape[2] + 1)

    matrix_xy = layer.sum(2).T
    matrix_xz = layer.sum(1).T
    matrix_yz = layer.sum(0).T

    # ----------------------------------------
    # Normalize edges to [0, 1]
    # ----------------------------------------
    x_edges_norm = (x_bins - x_bins[0]) / (x_bins[-1] - x_bins[0])  # length 6
    y_edges_norm = (y_bins - y_bins[0]) / (y_bins[-1] - y_bins[0])  # length 8
    z_edges_norm = (z_bins - z_bins[0]) / (z_bins[-1] - z_bins[0])  # length 11

    # ----------------------------------------
    # Pad each projection so plot_surface covers full face
    # ----------------------------------------
    Ny, Nx = matrix_xy.shape  # (7, 5)
    Nz = matrix_xz.shape[0]  # 10

    # Pad XY face to (8, 6)
    matrix_xy_pad = np.zeros((Ny + 1, Nx + 1))
    matrix_xy_pad[:Ny, :Nx] = matrix_xy
    matrix_xy_pad[Ny, :Nx] = matrix_xy[-1, :]
    matrix_xy_pad[:Ny, Nx] = matrix_xy[:, -1]
    matrix_xy_pad[Ny, Nx] = matrix_xy[-1, -1]

    # Pad XZ face to (11, 6)
    matrix_xz_pad = np.zeros((Nz + 1, Nx + 1))
    matrix_xz_pad[:Nz, :Nx] = matrix_xz
    matrix_xz_pad[Nz, :Nx] = matrix_xz[-1, :]
    matrix_xz_pad[:Nz, Nx] = matrix_xz[:, -1]
    matrix_xz_pad[Nz, Nx] = matrix_xz[-1, -1]

    # Pad YZ face to (11, 8)
    matrix_yz_pad = np.zeros((Nz + 1, Ny + 1))
    matrix_yz_pad[:Nz, :Ny] = matrix_yz
    matrix_yz_pad[Nz, :Ny] = matrix_yz[-1, :]
    matrix_yz_pad[:Nz, Ny] = matrix_yz[:, -1]
    matrix_yz_pad[Nz, Ny] = matrix_yz[-1, -1]

    # ----------------------------------------
    # Small offset so that cube edges remain visible
    # ----------------------------------------
    eps = 1e-3

    # ----------------------------------------
    # Plot setup
    # ----------------------------------------
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    cmap = cm.get_cmap(cmap)

    # ----------------------------------------
    # 1) XY face at z = 1 - eps (top face inside cube)
    # ----------------------------------------
    X_xy, Y_xy = np.meshgrid(x_edges_norm, y_edges_norm)
    Z_xy = np.ones_like(X_xy) * (1 - eps)

    norm_xy = Normalize(vmin=np.nanmin(matrix_xy_pad), vmax=np.nanmax(matrix_xy_pad))
    facecolors_xy = cmap(norm_xy(matrix_xy_pad))

    ax.plot_surface(
        X_xy,
        Y_xy,
        Z_xy,
        rstride=1,
        cstride=1,
        facecolors=facecolors_xy,
        shade=False,
        edgecolor="none",
        zorder=1,
    )

    # ----------------------------------------
    # 2) XZ face at y = eps (front face inside cube)
    # ----------------------------------------
    X_xz, Z_xz = np.meshgrid(x_edges_norm, z_edges_norm)  # shape (11, 6)
    Y_xz = np.zeros_like(X_xz) + eps

    norm_xz = Normalize(vmin=np.nanmin(matrix_xz_pad), vmax=np.nanmax(matrix_xz_pad))
    facecolors_xz = cmap(norm_xz(matrix_xz_pad))

    ax.plot_surface(
        X_xz,
        Y_xz,
        Z_xz,
        rstride=1,
        cstride=1,
        facecolors=facecolors_xz,
        shade=False,
        edgecolor="none",
        zorder=1,
    )

    # ----------------------------------------
    # 3) YZ face at x = 1 - eps (right face inside cube)
    # ----------------------------------------
    Y_yz, Z_yz = np.meshgrid(y_edges_norm, z_edges_norm)  # shape (11, 8)
    X_yz = np.ones_like(Y_yz) * (1 - eps)

    norm_yz = Normalize(vmin=np.nanmin(matrix_yz_pad), vmax=np.nanmax(matrix_yz_pad))
    facecolors_yz = cmap(norm_yz(matrix_yz_pad))

    ax.plot_surface(
        X_yz,
        Y_yz,
        Z_yz,
        rstride=1,
        cstride=1,
        facecolors=facecolors_yz,
        shade=False,
        edgecolor="none",
        zorder=1,
    )

    # ----------------------------------------
    # Draw red edges of the unit cube (no offset)
    # ----------------------------------------
    corners = np.array(
        [
            [0, 0, 0],
            [1, 0, 0],
            [1, 1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 1, 1],
            [0, 1, 1],
        ]
    )
    edges = [
        (0, 1),
        (1, 2),
        # (2, 3),
        # (3, 0),  # bottom square (z = 0)
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),  # top square (z = 1)
        (0, 4),
        (1, 5),
        (2, 6),
        # (3, 7)   # vertical edges
    ]
    for start, end in edges:
        xs = [corners[start][0], corners[end][0]]
        ys = [corners[start][1], corners[end][1]]
        zs = [corners[start][2], corners[end][2]]
        ax.plot(xs, ys, zs, color="red", linewidth=3, zorder=10)

    # ----------------------------------------
    # Equal aspect ratio (unit cube)
    # ----------------------------------------
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_zlim(0, 1)
    ax.set_box_aspect((1, 1, 1))

    # ----------------------------------------
    # Labels
    # ----------------------------------------
    ax.set_xlabel("R (mm)")
    ax.set_ylabel("E (MeV)")
    ax.set_zlabel("Theta (degrees)")

    bins = [
        R_EDGES[args.secondary_bin_strat],
        E_EDGES[args.secondary_bin_strat],
        T_EDGES[args.secondary_bin_strat],
    ]
    methods = [ax.set_xticks, ax.set_yticks, ax.set_zticks]
    i = 0

    for b, m in zip(bins, methods):
        if bins[i][1] - bins[i][0] != bins[i][-1] - bins[i][-2]:
            # logbins
            centers = (b[:-1] + b[1:]) / 2
            min_step = closest_lower_power_of_10(b[1])
            tick_positions = generate_ticks_rec(b[-1], min_step)
            bin_positions = np.linspace(0, b[-1], len(centers))
            float_positions = np.interp(tick_positions, centers, bin_positions)
            float_positions = float_positions / float_positions.max()

            m(
                float_positions,
                [
                    val if is_power_of_10(val) else ""
                    for i, val in enumerate(tick_positions)
                ],
            )
        else:
            # linbins
            ticks = np.array(bins[i][np.linspace(0, len(bins[i]) - 1, 5, dtype=int)])
            m(ticks / bins[i][-1], ticks)
        i += 1

    plt.tight_layout()
    path = os.path.join(out_f, f"{figname}{PLT_EXTENSION}")
    ax.view_init(elev=40, azim=-45)
    ax.set_title(title)

    if FRAME_OFF:
        ax.set_title("")
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])

    plt.savefig(os.path.join(out_f, f"{figname}{PLT_EXTENSION}"))
    plt.close()
    return path

def _plot_3d_sim_at_depth(
    args,
    layer: torch.Tensor,
    title: str,
    figname: str,
    out_f: str,
    cmap: str = "jet",
    threshold: float = 0.001,
):
    """
    Plot the 3D simulation at a given depth with transparent faces below a threshold
    and scatter the 3D volume itself.

    args: Namespace containing R_EDGES, E_EDGES, T_EDGES and secondary_bin_strat
    layer: torch.Tensor of shape [R, E, T]
    threshold: values below this will be transparent on the face projections and scatter
    """
    # bin indices
    x_bins = np.arange(layer.shape[0] + 1)
    y_bins = np.arange(layer.shape[1] + 1)
    z_bins = np.arange(layer.shape[2] + 1)

    # projections
    matrix_xy = layer.sum(2).T
    matrix_xz = layer.sum(1).T
    matrix_yz = layer.sum(0).T

    # normalize edges
    x_edges_norm = (x_bins - x_bins[0]) / (x_bins[-1] - x_bins[0])
    y_edges_norm = (y_bins - y_bins[0]) / (y_bins[-1] - y_bins[0])
    z_edges_norm = (z_bins - z_bins[0]) / (z_bins[-1] - z_bins[0])

    # pad projections for full faces
    Ny, Nx = matrix_xy.shape
    Nz = matrix_xz.shape[0]
    matrix_xy_pad = np.zeros((Ny + 1, Nx + 1))
    matrix_xy_pad[:Ny, :Nx] = matrix_xy
    matrix_xy_pad[Ny, :Nx] = matrix_xy[-1, :]
    matrix_xy_pad[:Ny, Nx] = matrix_xy[:, -1]
    matrix_xy_pad[Ny, Nx] = matrix_xy[-1, -1]

    matrix_xz_pad = np.zeros((Nz + 1, Nx + 1))
    matrix_xz_pad[:Nz, :Nx] = matrix_xz
    matrix_xz_pad[Nz, :Nx] = matrix_xz[-1, :]
    matrix_xz_pad[:Nz, Nx] = matrix_xz[:, -1]
    matrix_xz_pad[Nz, Nx] = matrix_xz[-1, -1]

    matrix_yz_pad = np.zeros((Nz + 1, Ny + 1))
    matrix_yz_pad[:Nz, :Ny] = matrix_yz
    matrix_yz_pad[Nz, :Ny] = matrix_yz[-1, :]
    matrix_yz_pad[:Nz, Ny] = matrix_yz[:, -1]
    matrix_yz_pad[Nz, Ny] = matrix_yz[-1, -1]

    # offset so cube edges visible
    eps = 1e-3

    # setup
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    cmap = cm.get_cmap(cmap)

    # function to apply threshold transparency
    def apply_alpha(facecolors, values_pad):
        alpha = np.ones_like(values_pad)
        alpha[values_pad < threshold] = 0.0
        facecolors[..., 3] = alpha
        return facecolors

    # 1) XY face at z = 1 - eps
    X_xy, Y_xy = np.meshgrid(x_edges_norm, y_edges_norm)
    Z_xy = np.ones_like(X_xy) * (1 - eps)
    norm_xy = Normalize(vmin=np.nanmin(matrix_xy_pad), vmax=np.nanmax(matrix_xy_pad))
    face_xy = cmap(norm_xy(matrix_xy_pad))
    face_xy = apply_alpha(face_xy, matrix_xy_pad)
    ax.plot_surface(
        X_xy, Y_xy, Z_xy,
        rstride=1, cstride=1,
        facecolors=face_xy, shade=False, edgecolor="none", zorder=1
    )

    # 2) XZ face at y = eps
    X_xz, Z_xz = np.meshgrid(x_edges_norm, z_edges_norm)
    Y_xz = np.zeros_like(X_xz) + eps
    norm_xz = Normalize(vmin=np.nanmin(matrix_xz_pad), vmax=np.nanmax(matrix_xz_pad))
    face_xz = cmap(norm_xz(matrix_xz_pad))
    face_xz = apply_alpha(face_xz, matrix_xz_pad)
    ax.plot_surface(
        X_xz, Y_xz, Z_xz,
        rstride=1, cstride=1,
        facecolors=face_xz, shade=False, edgecolor="none", zorder=1
    )

    # 3) YZ face at x = 1 - eps
    Y_yz, Z_yz = np.meshgrid(y_edges_norm, z_edges_norm)
    X_yz = np.ones_like(Y_yz) * (1 - eps)
    norm_yz = Normalize(vmin=np.nanmin(matrix_yz_pad), vmax=np.nanmax(matrix_yz_pad))
    face_yz = cmap(norm_yz(matrix_yz_pad))
    face_yz = apply_alpha(face_yz, matrix_yz_pad)
    ax.plot_surface(
        X_yz, Y_yz, Z_yz,
        rstride=1, cstride=1,
        facecolors=face_yz, shade=False, edgecolor="none", zorder=1
    )

    # red cube edges
    corners = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1]
    ])
    edges = [(0,1),(1,2),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6)]
    for start, end in edges:
        xs, ys, zs = corners[[start,end]].T
        ax.plot(xs, ys, zs, color='red', linewidth=3, zorder=10)

    # scatter the 3D layer itself
    # compute bin centers
    x_centers = (x_edges_norm[:-1] + x_edges_norm[1:]) / 2
    y_centers = (y_edges_norm[:-1] + y_edges_norm[1:]) / 2
    z_centers = (z_edges_norm[:-1] + z_edges_norm[1:]) / 2
    Xc, Yc, Zc = np.meshgrid(x_centers, y_centers, z_centers, indexing='ij')
    vals = layer.cpu().numpy().flatten()
    norm_vals = Normalize(vmin=vals.min(), vmax=vals.max())
    colors = cmap(norm_vals(vals))
    # transparency for scatter
    colors[vals < threshold*0.1, 3] = 0.0
    ax.scatter(
        Xc.flatten(), Yc.flatten(), Zc.flatten(),
        c=colors, marker='o', s=20, depthshade=True, zorder=5
    )

    # set aspect and labels
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_zlim(0,1)
    ax.set_box_aspect((1,1,1))
    ax.set_xlabel(r"$R (mm)$"); ax.set_ylabel(r"$E (MeV)$"); ax.set_zlabel(r"$\theta (°)$")

    # tick formatting
    bins = [
        R_EDGES[args.secondary_bin_strat],
        E_EDGES[args.secondary_bin_strat],
        T_EDGES[args.secondary_bin_strat]
    ]
    methods = [ax.set_xticks, ax.set_yticks, ax.set_zticks]
    for i, (b, setter) in enumerate(zip(bins, methods)):
        if b[1] - b[0] != b[-1] - b[-2]:
            centers = (b[:-1] + b[1:]) / 2
            min_step = closest_lower_power_of_10(b[1])
            tick_positions = generate_ticks_rec(b[-1], min_step)
            bin_positions = np.linspace(0, b[-1], len(centers))
            float_positions = np.interp(tick_positions, centers, bin_positions)
            float_positions /= float_positions.max()
            labels = [val if is_power_of_10(val) else "" for val in tick_positions]
            setter(float_positions, labels)
        else:
            ticks = np.array(b[np.linspace(0, len(b)-1, 5, dtype=int)])
            setter(ticks / b[-1], ticks)

    plt.tight_layout()
    ax.view_init(elev=40, azim=-45)
    ax.set_title(title)

    # save
    path = os.path.join(out_f, f"{figname}.png")

    if FRAME_OFF:
        ax.set_title("")
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("")

    plt.savefig(path)
    plt.close()
    return path



def _plot_3d_sim_at_depth_alpha(
    args,
    layer: torch.Tensor,
    title: str,
    figname: str,
    out_f: str,
    cmap: str = "jet",
    threshold: float = 0.001,
):
    """
    Plot the 3D simulation at a given depth with transparent faces below a threshold
    and scatter the 3D volume itself.

    args: Namespace containing R_EDGES, E_EDGES, T_EDGES and secondary_bin_strat
    layer: torch.Tensor of shape [R, E, T]
    threshold: values below this will be transparent on the face projections and scatter
    """
    # bin indices
    x_bins = np.arange(layer.shape[0] + 1)
    y_bins = np.arange(layer.shape[1] + 1)
    z_bins = np.arange(layer.shape[2] + 1)

    # projections
    matrix_xy = layer.sum(2).T
    matrix_xz = layer.sum(1).T
    matrix_yz = layer.sum(0).T

    # normalize edges
    x_edges_norm = (x_bins - x_bins[0]) / (x_bins[-1] - x_bins[0])
    y_edges_norm = (y_bins - y_bins[0]) / (y_bins[-1] - y_bins[0])
    z_edges_norm = (z_bins - z_bins[0]) / (z_bins[-1] - z_bins[0])

    # pad projections for full faces
    Ny, Nx = matrix_xy.shape
    Nz = matrix_xz.shape[0]
    matrix_xy_pad = np.zeros((Ny + 1, Nx + 1))
    matrix_xy_pad[:Ny, :Nx] = matrix_xy
    matrix_xy_pad[Ny, :Nx] = matrix_xy[-1, :]
    matrix_xy_pad[:Ny, Nx] = matrix_xy[:, -1]
    matrix_xy_pad[Ny, Nx] = matrix_xy[-1, -1]

    matrix_xz_pad = np.zeros((Nz + 1, Nx + 1))
    matrix_xz_pad[:Nz, :Nx] = matrix_xz
    matrix_xz_pad[Nz, :Nx] = matrix_xz[-1, :]
    matrix_xz_pad[:Nz, Nx] = matrix_xz[:, -1]
    matrix_xz_pad[Nz, Nx] = matrix_xz[-1, -1]

    matrix_yz_pad = np.zeros((Nz + 1, Ny + 1))
    matrix_yz_pad[:Nz, :Ny] = matrix_yz
    matrix_yz_pad[Nz, :Ny] = matrix_yz[-1, :]
    matrix_yz_pad[:Nz, Ny] = matrix_yz[:, -1]
    matrix_yz_pad[Nz, Ny] = matrix_yz[-1, -1]

    # offset so cube edges visible
    eps = 1e-3

    # setup
    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(111, projection="3d")
    cmap = cm.get_cmap(cmap)

    # function to apply threshold transparency
    def apply_alpha(facecolors, values_pad):
        alpha = np.ones_like(values_pad)
        alpha[values_pad < threshold] = 0.0
        facecolors[..., 3] = alpha
        return facecolors

    # 1) XY face at z = 1 - eps
    X_xy, Y_xy = np.meshgrid(x_edges_norm, y_edges_norm)
    Z_xy = np.ones_like(X_xy) * (1 - eps)
    norm_xy = Normalize(vmin=np.nanmin(matrix_xy_pad), vmax=np.nanmax(matrix_xy_pad))
    face_xy = cmap(norm_xy(matrix_xy_pad))
    face_xy = apply_alpha(face_xy, matrix_xy_pad)
    ax.plot_surface(
        X_xy, Y_xy, Z_xy,
        rstride=1, cstride=1,
        facecolors=face_xy, shade=False, edgecolor="none", zorder=1
    )

    # 2) XZ face at y = eps
    X_xz, Z_xz = np.meshgrid(x_edges_norm, z_edges_norm)
    Y_xz = np.zeros_like(X_xz) + eps
    norm_xz = Normalize(vmin=np.nanmin(matrix_xz_pad), vmax=np.nanmax(matrix_xz_pad))
    face_xz = cmap(norm_xz(matrix_xz_pad))
    face_xz = apply_alpha(face_xz, matrix_xz_pad)
    ax.plot_surface(
        X_xz, Y_xz, Z_xz,
        rstride=1, cstride=1,
        facecolors=face_xz, shade=False, edgecolor="none", zorder=1
    )

    # 3) YZ face at x = 1 - eps
    Y_yz, Z_yz = np.meshgrid(y_edges_norm, z_edges_norm)
    X_yz = np.ones_like(Y_yz) * (1 - eps)
    norm_yz = Normalize(vmin=np.nanmin(matrix_yz_pad), vmax=np.nanmax(matrix_yz_pad))
    face_yz = cmap(norm_yz(matrix_yz_pad))
    face_yz = apply_alpha(face_yz, matrix_yz_pad)
    ax.plot_surface(
        X_yz, Y_yz, Z_yz,
        rstride=1, cstride=1,
        facecolors=face_yz, shade=False, edgecolor="none", zorder=1
    )

    # red cube edges
    corners = np.array([
        [0,0,0],[1,0,0],[1,1,0],[0,1,0],
        [0,0,1],[1,0,1],[1,1,1],[0,1,1]
    ])
    edges = [(0,1),(1,2),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6)]
    for start, end in edges:
        xs, ys, zs = corners[[start,end]].T
        ax.plot(xs, ys, zs, color='red', linewidth=3, zorder=10)

    # scatter the 3D layer itself
    # compute bin centers
    x_centers = (x_edges_norm[:-1] + x_edges_norm[1:]) / 2
    y_centers = (y_edges_norm[:-1] + y_edges_norm[1:]) / 2
    z_centers = (z_edges_norm[:-1] + z_edges_norm[1:]) / 2
    Xc, Yc, Zc = np.meshgrid(x_centers, y_centers, z_centers, indexing='ij')

    vals3d = layer.detach().cpu().numpy()
    vmin, vmax = float(np.nanmin(vals3d)), float(np.nanmax(vals3d))

    # Colors from colormap
    norm_vals = Normalize(vmin=vmin, vmax=vmax)
    colors = cmap(norm_vals(vals3d))

    # Alpha proportional to value in [0.1, 0.7], hide below threshold
    if vmax > vmin:
        norm01 = (vals3d - vmin) / (vmax - vmin)
        alpha = 0.2 + 0.8 * norm01
    else:
        # constant field: use max alpha for visible points
        alpha = np.full_like(vals3d, 1,0, dtype=float)

    # Apply threshold: fully transparent below threshold
    alpha = np.where(vals3d < threshold*0.1, 0.0, alpha)

    colors[..., 3] = alpha

    ax.scatter(
        Xc.flatten(), Yc.flatten(), Zc.flatten(),
        c=colors.reshape(-1, 4), marker='o', s=20, depthshade=True, zorder=5
    )

    # set aspect and labels
    ax.set_xlim(0,1); ax.set_ylim(0,1); ax.set_zlim(0,1)
    ax.set_box_aspect((1,1,1))
    ax.set_xlabel("R (mm)"); ax.set_ylabel("E (MeV)"); ax.set_zlabel("Theta (°)")

    # tick formatting
    bins = [
        R_EDGES[args.secondary_bin_strat],
        E_EDGES[args.secondary_bin_strat],
        T_EDGES[args.secondary_bin_strat]
    ]
    methods = [ax.set_xticks, ax.set_yticks, ax.set_zticks]
    for i, (b, setter) in enumerate(zip(bins, methods)):
        if b[1] - b[0] != b[-1] - b[-2]:
            centers = (b[:-1] + b[1:]) / 2
            min_step = closest_lower_power_of_10(b[1])
            tick_positions = generate_ticks_rec(b[-1], min_step)
            bin_positions = np.linspace(0, b[-1], len(centers))
            float_positions = np.interp(tick_positions, centers, bin_positions)
            float_positions /= float_positions.max()
            labels = [val if is_power_of_10(val) else "" for val in tick_positions]
            setter(float_positions, labels)
        else:
            ticks = np.array(b[np.linspace(0, len(b)-1, 5, dtype=int)])
            setter(ticks / b[-1], ticks)

    plt.tight_layout()
    ax.view_init(elev=40, azim=-45)
    ax.set_title(title)

    # save
    path = os.path.join(out_f, f"{figname}.png")

    if FRAME_OFF:
        ax.set_title("")
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        ax.set_zticklabels([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_zlabel("")

    plt.savefig(path)
    plt.close()
    return path

def error_plots(
    res_df: pd.DataFrame,
    error_cols: list[str],
    cols_labels: list[str],
    tags: list[str],
    args: Namespace,
):
    # Sample DataFrame – replace with your own DataFrame

    tag_col = "sim_energy"  # Replace with your tag column name
    # error_cols = [col for col in df.columns if col != tag_col]
    # tags = sorted(df[tag_col].unique())

    # Use tab10 colormap for up to 10 distinct tag colors
    cmap = plt.cm.get_cmap("tab10", len(tags))
    tag_colors = {tag: cmap(i) for i, tag in enumerate(tags)}

    # Plot setup: adjust grid size to fit error_cols
    nrows, ncols = 2, 4
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows))
    axes_flat = axes.flatten()

    for idx, err in enumerate(error_cols):
        ax = axes_flat[idx]
        data = [res_df[res_df[tag_col] == tag][err] for tag in tags]
        bp = ax.boxplot(data, patch_artist=True)
        for box, tag in zip(bp["boxes"], tags):
            box.set_facecolor(tag_colors[tag])
        ax.set_xticks(range(1, len(tags) + 1))
        ax.set_xticklabels(cols_labels, rotation=45, ha="right")
        # ax.set_xlabel(tag_col)
        ax.set_ylabel(err)
        # ax.set_title(err)

    # Hide any unused subplots
    for ax in axes_flat[len(error_cols) :]:
        ax.axis("off")

    # Legend for tags
    legend_handles = [Patch(facecolor=tag_colors[tag], label=tag) for tag in tags]
    fig.legend(
        handles=legend_handles, title="Starting Energy (MeV)", loc="upper right", ncol=1
    )

    plt.tight_layout(rect=[0, 0, 0.92, 1])  # adjust for legend space
    plt.savefig(os.path.join(args.output_folder, f"error_box_plots{PLT_EXTENSION}"))
    plt.close()