import math
from typing import List
import torch
import matplotlib.pyplot as plt
from typing import List
import numpy as np
import re, base64
from copy import deepcopy
from lxml import etree

def closest_lower_power_of_10(x):
    if x <= 0:
        raise ValueError("x must be positive")
    exponent = math.floor(math.log10(x))
    return 10**exponent

def generate_ticks(x: float):
    if x == 0:
        return [0]
    # Determine the current power of 10 for x
    power = 10 ** math.floor(math.log10(abs(x)))
    # Round x up to the nearest multiple of the power of 10
    rounded = math.ceil(x / power) * power
    # Define the step as one-tenth of the power
    step = power / 10
    # Generate ticks from 0 to rounded, inclusive
    ticks = np.arange(0, rounded + step / 2, step)
    return ticks

def round_up_to_current_power(x: float):
    if x == 0:
        return 0  # Edge case for zero
    # Determine the current power of 10 for the absolute value of x
    power = 10 ** math.floor(math.log10(abs(x)))
    # Round up x to the next integer of its magnitude
    return math.ceil(x / power) * power

def is_power_of_10(x: float):
    if x == 0:
        return False
    # Only positive numbers can be powers of 10
    x = abs(x)
    # Calculate logarithm base 10
    exponent = math.log10(x)
    # Check if the exponent is effectively an integer
    return math.isclose(exponent, round(exponent))

def generate_ticks_rec(x: float, min_tick: float):
    """
    Generate tick marks from 0 up to a value >= x, starting with a given minimal tick step
    (which should be a power of 10) and increasing the step size by a factor of 10 after
    reaching each decade.

    Parameters:
      x (float): The target value; ticks will be generated up to at least this value.
      min_tick (float): The minimal tick step (e.g., 0.1).

    Returns:
      list: A list of tick values.
    """
    if x < 0:
        raise ValueError("x must be non-negative")

    ticks = []
    current = 0
    step = min_tick
    # The threshold at which we upgrade the tick step:
    threshold = step * 10

    # Continue until we've covered x
    while current < x:
        # If x exceeds the current threshold, then set segment_end to the threshold.
        # Otherwise, round x up to the nearest multiple of the current step.
        if x >= threshold:
            segment_end = threshold
        else:
            segment_end = math.ceil(x / step) * step

        # Generate ticks for the current segment from current to segment_end (inclusive)
        # We use np.arange and a small tolerance to avoid floating point issues.
        seg_ticks = np.arange(current, segment_end + step * 0.5, step)

        # If ticks already exist, avoid repeating the boundary tick
        if ticks and math.isclose(ticks[-1], seg_ticks[0]):
            seg_ticks = seg_ticks[1:]
        ticks.extend(seg_ticks.tolist())

        # Update current position to the segment end, and upgrade the step and threshold
        current = segment_end
        step *= 10
        threshold *= 10

    return ticks

def set_log_axes(
    edges: List[torch.Tensor],
    axes: str = "xy",
    simneg: bool = False,
    version: str = "v1",
    data: torch.Tensor = None,
):
    index = 0
    ax = plt.gca()
    if version == "v1":
        if "x" in axes:
            e = edges[index]
            min_step = closest_lower_power_of_10(e[1])
            ticks = torch.tensor(generate_ticks_rec(e[-1], min_step))
            if simneg:
                ticks = torch.cat(
                    (
                        -torch.flip(
                            ticks,
                            dims=[
                                0,
                            ],
                        ),
                        ticks[1:],
                    )
                )
            labels = [
                "" if is_power_of_10(t) == False else f"10^{math.log10(abs(t))}"
                for t in ticks
            ]
            plt.xticks(ticks, labels)
            plt.xticks(ticks, labels)
            plt.xscale("log")
            plt.xlim([0, e[-1].item()])
            index += 1
        if "y" in axes:
            e = edges[index]
            min_step = closest_lower_power_of_10(e[1])
            ticks = torch.tensor(generate_ticks_rec(e[-1], min_step))
            if simneg:
                ticks = torch.cat(
                    (
                        -torch.flip(
                            ticks,
                            dims=[
                                0,
                            ],
                        ),
                        ticks[1:],
                    )
                )
            labels = [
                "" if is_power_of_10(t) == False else f"10^{math.log10(abs(t))}"
                for t in ticks
            ]
            plt.yticks(ticks, labels)
            plt.yscale("log")
            plt.ylim([0, e[-1].item()])
    elif version == "v2":
        if "x" in axes:
            e = edges[index]
            xcenters = (e[:-1] + e[1:]) / 2
            min_step = closest_lower_power_of_10(e[1])
            xtick_positions = generate_ticks_rec(e[-1], min_step)
            bin_positions = np.linspace(0, e[-1], len(xcenters))
            float_positions = np.interp(xtick_positions, xcenters, bin_positions)

            plt.xticks(
                float_positions,
                [
                    val if is_power_of_10(val) else ""
                    for i, val in enumerate(xtick_positions)
                ],
            )

            index += 1
        if "y" in axes:
            e = edges[index]
            ycenters = (e[:-1] + e[1:]) / 2
            min_step = closest_lower_power_of_10(e[1])
            ytick_positions = generate_ticks_rec(e[-1], min_step)
            bin_positions = np.linspace(0, e[-1], len(ycenters))
            float_positions = np.interp(ytick_positions, ycenters, bin_positions)

            plt.yticks(
                float_positions,
                [
                    "{:.2f}".format(val) if is_power_of_10(val) else ""
                    for i, val in enumerate(ytick_positions)
                ],
            )

def fix_ticks(ticks: torch.Tensor):
    for i, t in enumerate(ticks):
        ticks[i] = round_up_to_current_power(t)
    return ticks

def to_px(length_str):
    return length_str.strip("pt")

def get_canvas_size(root):
    # 1) Try width/height attrs
    w = root.get("width")
    h = root.get("height")
    if w and h:
        return int(to_px(w)), int(to_px(h))
    # 2) Fallback to viewBox
    vb = root.get("viewBox")
    if vb:
        _, _, W, H = map(float, vb.strip().split())
        return int(W), int(H)
    raise ValueError("SVG has no width/height or viewBox")

def make_temp_svg_for_group(orig_root, group):
    """
    Build a minimal <svg> containing only the target <g> (and defs),
    with the same width/height/viewBox so it rasterizes in place.
    """
    tmp = etree.Element(f"{{{SVG_NS}}}svg", nsmap=orig_root.nsmap)
    # copy key root attrs
    for attr in ("width", "height", "viewBox", "version"):
        if orig_root.get(attr):
            tmp.set(attr, orig_root.get(attr))
    # copy over <defs> if present (for styles/fonts)
    defs = orig_root.find(f"{{{SVG_NS}}}defs")
    if defs is not None:
        tmp.append(deepcopy(defs))
    # append only the one group
    tmp.append(deepcopy(group))
    return tmp

def rasterize_group_to_image(tmp_svg, canvas_w, canvas_h):
    """
    Take a standalone SVG Element, output PNG bytes of size canvas_w×canvas_h.
    """
    import cairosvg

    raw = etree.tostring(tmp_svg)
    png = cairosvg.svg2png(
        bytestring=raw, output_width=canvas_w, output_height=canvas_h
    )
    uri = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
    return uri

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
NSMAP = {None: SVG_NS, "xlink": XLINK_NS}

def do_rasterization_for_file(infile, outfile):
    parser = etree.XMLParser(remove_comments=False)
    tree = etree.parse(infile, parser)
    root = tree.getroot()

    # overall canvas size
    canvas_w, canvas_h = get_canvas_size(root)

    # regex for Poly3DCollection_#
    pat = re.compile(r"^Poly3DCollection_\d+$")

    # find all matching <g> elements
    groups = root.findall(f".//{{{SVG_NS}}}g")
    for g in groups:
        gid = g.get("id", "")
        if pat.match(gid):
            # 1) build tiny SVG with just this group
            tmp_svg = make_temp_svg_for_group(root, g)
            # 2) rasterize → data URI
            img_uri = rasterize_group_to_image(tmp_svg, canvas_w, canvas_h)
            # 3) build an <image> to replace it
            img = etree.Element(f"{{{SVG_NS}}}image", nsmap=root.nsmap)
            img.set("x", "0")
            img.set("y", "0")
            img.set("width", str(canvas_w))
            img.set("height", str(canvas_h))
            img.set(f"{{{XLINK_NS}}}href", img_uri)
            # 4) swap it in
            parent = g.getparent()
            parent.replace(g, img)

    # write out
    tree.write(outfile, pretty_print=True, xml_declaration=True, encoding="utf-8")

class ColumnExtractor(object):
    def __init__(self, support: np.ndarray):
        self.support = support

    def transform(self, X):
        return X[:, self.support]

    def fit(self, X, y=None):
        return self