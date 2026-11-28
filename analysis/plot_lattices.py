"""Plot square and triangular lattices."""

from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.figure import Figure


def create_figure() -> Figure:
    """Plot square and triangular street networks.

    Returns
    -------
    matplotlib.figure.Figure
        Square and triangular lattice panels with streets clipped at the edges.
    """
    # use reference image coordinates for both panel layout and node positions
    width, height = 1774, 887
    top, bottom = 127, 722
    panel_bounds = [(131, 757), (995, 1625)]
    node_origins = [(165, 170), (1027, 168.5)]
    node_spacings = [(139.25, 126.25), (142, 126)]
    fig, axes = plt.subplots(1, 2, figsize=(width / 100, height / 100), dpi=100, facecolor="w")

    for i, ax in enumerate(axes):
        left, right = panel_bounds[i]
        x_origin, y_origin = node_origins[i]
        x_spacing, y_spacing = node_spacings[i]

        # extend the graphs beyond the crop to show that streets continue
        if i == 0:
            G = nx.grid_2d_graph(9, 9)
            pos = {node: node for node in G}
            row_height = 1
        else:
            G = nx.triangular_lattice_graph(8, 16)
            pos = nx.get_node_attributes(G, "pos")
            row_height = sqrt(3) / 2
        # map lattice coordinates to image coordinates with two extra rows
        # and columns above and left of the first visible node
        pos = {
            node: (x_origin + (x - 2) * x_spacing, y_origin + (y / row_height - 2) * y_spacing)
            for node, (x, y) in pos.items()
        }

        # position the panels to retain the margins and gap
        ax.set_position(
            (
                left / width,
                (height - bottom) / height,
                (right - left) / width,
                (bottom - top) / height,
            )
        )
        ax.set_xlim(left, right)
        # reverse y to measure down from the top of the image
        ax.set_ylim(bottom, top)
        ax.set_axis_off()

        # clip streets at the panel edges without drawing a border
        for u, v in G.edges:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ax.plot(
                [x1, x2], [y1, y2], color="black", linewidth=3.4, solid_capstyle="butt", zorder=1
            )

        # mark intersections without adding nodes at the crop boundary
        for x, y in pos.values():
            if left < x < right and top < y < bottom:
                ax.plot(
                    x, y, marker="o", markersize=17.3, markeredgewidth=0, color="black", zorder=2
                )

    return fig


if __name__ == "__main__":
    fig_dir = Path(__file__).resolve().parents[1] / "paper" / "latex"
    fig = create_figure()
    fig.savefig(fig_dir / "fig_lattices.pdf", facecolor="w", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
