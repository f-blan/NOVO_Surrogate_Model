import matplotlib.pyplot as plt
import torch
from argparse import Namespace
import os
import numpy as np
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
from typing import List

from consts.misc import PLT_EXTENSION
from consts.proton_therapy import CT_MIN, CT_MAX
import matplotlib.animation as animation
from consts.misc import FRAME_DURATION, PLT_EXTENSION

def log_phantom_state_gif(
    args: Namespace,
    vector: torch.Tensor,
    states: torch.Tensor,
    out_f: str = None,
    metrics: List[torch.Tensor] = None,
    title: str = ["material_state_with_error"],
    ylabel: str = "PDF-MAE",
    save_frames: bool = True,
    dose: torch.Tensor = None
):
    """
    Creates an animated GIF showing the evolution of state over time on a 1D vector image.

    Parameters:
        vector (array-like): 1D array of values to be shown as a colored image.
        states (array-like): Array of state positions (floats) for each frame.
        filename (str): Filename for the saved gif.
        interval (int): Delay between frames in milliseconds.
    """
    if out_f is None:
        out_f = os.path.join(args.output_folder, "imgs")

    # Ensure the vector is a numpy array and reshape it to a 2D array for imshow
    vector = np.asarray(vector)
    vector_2d = vector[np.newaxis, :]

    # Create figure and axis
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)

    # Display the vector as a colored image
    cax = ax.imshow(
        vector_2d,
        aspect="auto",
        cmap="binary_r",
        vmin=CT_MIN,
        vmax=CT_MAX,
        extent=[0, states.max(), 0, 1],
    )

    ax.set_xlabel("Depth (mm)")
    ax.set_title("Phantom Composition")

    if dose is not None:
        dose_per_depth = dose.sum((1,2))[:len(states)]
        dose_per_depth= 0.8*dose_per_depth/dose_per_depth.max()
        ax.plot(states[: len(dose_per_depth)], dose_per_depth, linewidth=1.5, linestyle='--', color='lime')

    if metrics is not None and len(metrics) == 2:
        used_color_mae = "tab:cyan"
        m = metrics[0]
        ax.plot(states[: len(m)], m, linewidth=1, color=used_color_mae)
        ax.set_ylabel("PDF-MAE (%)")
        ax.grid(visible=False)
        ax.spines["left"].set_color(used_color_mae)
        ax.yaxis.label.set_color(used_color_mae)
        ax.tick_params(axis="y", colors=used_color_mae)

        # Create a secondary y-axis for relative error
        used_color_wass = "tab:orange"
        m = metrics[1]
        ax_ws = ax.twinx()
        (wss_line,) = ax_ws.plot(states[: len(m)], m, color=used_color_wass, linewidth=1)
        ax_ws.set_ylabel("Wass. Dist. (% * u)")

        ax_ws.grid(visible=False)
        ax_ws.spines["right"].set_color(used_color_wass)
        ax_ws.yaxis.label.set_color(used_color_wass)
        ax_ws.tick_params(axis="y", colors=used_color_wass)

        # divider = make_axes_locatable(ax_ws)
        # div = divider.append_axes("right", size="10%", pad=0.3)

        # Add a colorbar to indicate the mapping of values to colors
        cbar = fig.colorbar(cax, ax=ax)
        cbar.set_label("CT Number (H.U.)")

        plt.savefig(os.path.join(out_f, f"{title}{PLT_EXTENSION}"))
    elif metrics is not None:
        for m in metrics:
            ax.plot(states[: len(m)], m, linewidth=1)
        ax.set_ylabel(ylabel)
        
        # Add a colorbar to indicate the mapping of values to colors
        cbar = fig.colorbar(cax, ax=ax)
        cbar.set_label("CT Number (H.U.)")
        plt.savefig(os.path.join(out_f, f"{title}{PLT_EXTENSION}"))

    else:
        # Add a colorbar to indicate the mapping of values to colors
        cbar = fig.colorbar(cax, ax=ax)
        cbar.set_label("CT Number (H.U.)")
        ax.set_yticks([])

    ax.grid(visible=False)
    # Plot the initial state line
    line = ax.axvline(x=states[0], color="blue", linewidth=3)

    if save_frames:
        frame_path = os.path.join(out_f, 'material_frames')
        if os.path.exists(frame_path) == False:
            os.mkdir(frame_path) 

    # Define update function for animation
    def update(frame):
        line.set_xdata([1 * states[frame], 1 * states[frame]])
        if save_frames:
            plt.savefig(os.path.join(frame_path, f'material_{frame}.{PLT_EXTENSION}'))
        return (line,)

    # Create the animation using FuncAnimation
    ani = animation.FuncAnimation(
        fig, update, frames=len(states), interval=FRAME_DURATION, blit=True
    )

    # Save the animation as a GIF using the Pillow writer
    ani.save(os.path.join(out_f, "material_state.gif"), writer="pillow")
    plt.close(fig)
