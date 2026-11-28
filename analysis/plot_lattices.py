"""Plot square and triangular lattices."""

from math import sqrt
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from matplotlib.figure import Figure


def create_figure() -> Figure:
    """Plot square and triangular street networks without distortion.

    Returns
    -------
    matplotlib.figure.Figure
        Two lattice panels with equal axis scales and square crop boundaries.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), facecolor="w")
    graphs = [nx.grid_2d_graph(9, 9), nx.triangular_lattice_graph(8, 16)]

    for i, (ax, G) in enumerate(zip(axes, graphs, strict=True)):
        if i == 0:
            pos = {node: node for node in G}
            center_y = 4
            padding = 0.25
        else:
            pos = nx.get_node_attributes(G, "pos")
            center_y = 2 * sqrt(3)
            padding = 0.2

        # show five node columns with short streets extending to the crop
        left, right = 2 - padding, 6 + padding
        half_width = (right - left) / 2
        bottom, top = center_y - half_width, center_y + half_width
        ax.set_xlim(left, right)
        ax.set_ylim(bottom, top)
        ax.set_aspect("equal")
        ax.set_axis_off()

        # draw larger graphs and let the axes clip all streets at the boundary
        for u, v in G.edges:
            x1, y1 = pos[u]
            x2, y2 = pos[v]
            ax.plot(
                [x1, x2],
                [y1, y2],
                color="black",
                linewidth=2,
                solid_capstyle="butt",
                zorder=1,
            )

        # draw dots only at intersections inside the crop
        for x, y in pos.values():
            if left < x < right and bottom < y < top:
                ax.plot(
                    x,
                    y,
                    marker="o",
                    markersize=10,
                    markeredgewidth=0,
                    color="black",
                    zorder=2,
                )

    fig.tight_layout(pad=0, w_pad=3)
    return fig


if __name__ == "__main__":
    fig_dir = Path("../paper/latex/")
    fig = create_figure()
    fig.savefig(fig_dir / "fig_lattices.pdf", facecolor="w", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
