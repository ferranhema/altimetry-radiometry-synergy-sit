#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Validation figures of the paper from the points tables written by validation.py:
    Fig. 11  SMOSice 2014 (HEM, SEM, ALS): product against in situ thickness
    Fig. 12  SIMS 2025: one panel per product
    Fig. 13  BGEP moorings A, B, D: (a) time series, (b) differences in situ minus product

Usage:
    python figures.py <folder with points_smosice.csv, points_sims.csv, points_bgep.csv> [output folder]
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
STYLE = "seaborn-v0_8-whitegrid"
COLORS = {"AWI/ESA": "blue", "RF-standard": "orange", "CS3SMOS": "purple", "RF-synergy": "green"}


def products(points):
    return [p for p in COLORS if p in points]


def fig11(points, out):
    plt.style.use(STYLE)
    fig, axs = plt.subplots(1, 3, figsize=(7, 5))
    for ax, (inst, ylim) in zip(axs, (("HEM", 1.75), ("SEM", 1.3), ("ALS", 1.75))):
        h = points[points.group == f"SMOSice {inst}"]
        for p in products(points):
            ax.plot(h.sit_insitu, h[p], ".", c=COLORS[p], markersize=3, alpha=0.7, label=p)
        lo, hi = min(0, h.sit_insitu.min()), h.sit_insitu.max()
        ax.plot([lo, hi], [lo, hi], "k-", lw=1, zorder=3)
        ax.set_ylim(0, ylim)
        ax.set_xlabel(f"{inst} total thickness (m)" if inst in ("HEM", "SEM") else f"{inst} Sea Ice Thickness (m)")
        ax.set_ylabel("Estimated Sea Ice Thickness (m)")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False, markerscale=3,
               bbox_to_anchor=(0.5, 1.0))
    fig.savefig(os.path.join(out, "fig11_val_smosice.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig12(points, out):
    plt.style.use(STYLE)
    prods = products(points)
    plt.figure(figsize=(7 * len(prods) / 3, 5))
    for i, p in enumerate(prods):
        plt.subplot(1, len(prods), i + 1)
        plt.plot(points.sit_insitu, points[p], ".", color=COLORS[p], markersize=4)
        plt.plot(points.sit_insitu, points.sit_insitu, "k-")
        plt.ylim(0, 1.25)
        plt.xlim(0, 2)
        plt.xlabel("SIMS total thickness (m)")
        plt.ylabel(f"{p} Sea Ice Thickness (m)")
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig12_val_sims.png"), dpi=300, bbox_inches="tight")
    plt.close()


def fig13(points, out):
    plt.style.use(STYLE)
    prods = products(points)
    for kind in ("abs", "diff"):
        plt.figure(figsize=(18, 10 if kind == "abs" else 12))
        for i, m in enumerate(("a", "b", "d")):
            h = points[points.mooring == m].reset_index(drop=True)
            starts = list(h.groupby("year", sort=False).head(1).index)
            years = list(h.year.iloc[starts].astype(str))
            plt.subplot(3, 1, i + 1)
            y = h.sit_insitu.values
            if kind == "abs":
                plt.plot(y, c="grey", lw=2, label=f"BGEP-{m.upper()}")
                for p in prods:
                    plt.plot(h[p].values, c=COLORS[p], lw=1, label=p)
                plt.ylim(0, 1.5)
                plt.ylabel("Sea Ice Thickness (m)", fontsize=15)
                if i == 0:
                    plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.25), ncol=5, fontsize=20)
            else:
                for p in prods:
                    plt.plot(y - h[p].values, c=COLORS[p], lw=1, label=p)
                plt.hlines(0, xmin=0, xmax=len(y), colors="k", lw=2)
                plt.ylim(-1.5, 1)
                plt.ylabel("Sea Ice Thickness difference (m)", fontsize=15)
                if i == 0:
                    plt.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=5, fontsize=20)
            plt.xticks(starts + [len(h)], years + [str(int(years[-1]) + 1)], rotation=90, fontsize=15)
            plt.yticks(fontsize=15)
            if i == 2:
                plt.xlabel("Time", fontsize=15)
        plt.tight_layout()
        name = "fig13a_temp_evo_bgep.png" if kind == "abs" else "fig13b_temp_evo_diffs_bgep.png"
        plt.savefig(os.path.join(out, name), dpi=300, bbox_inches="tight")
        plt.close()


if __name__ == "__main__":
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else src
    os.makedirs(out, exist_ok=True)
    for name, fn in (("smosice", fig11), ("sims", fig12), ("bgep", fig13)):
        f = os.path.join(src, f"points_{name}.csv")
        if os.path.exists(f):
            fn(pd.read_csv(f, dtype={"year": str}), out)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
