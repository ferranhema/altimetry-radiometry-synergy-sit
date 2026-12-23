#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Scatter plots of RF-synergy against the in situ thickness, coloured by its inputs and permittivity (Figs 15 and 16).

Reads points_smosice.csv and points_sims.csv written by validation.py, which hold the RF-synergy covariates at the
match-ups (eps', eps'', scaled backscatter, T in degC, S; SMOSice interpolated linearly to the in situ cells as the
thickness, SIMS at the in situ pixels without filtering).
Colour ranges: the published ranges where at least 90 % of the values fall inside, otherwise the 2nd-98th percentiles
(Fig. 16: automatic except S); the ranges used are written to scatterplots_log.txt.

Usage (from the repository root):
    python discussion/scatterplots.py <folder with points_*.csv> [output folder]
Writes fig15_scatterplots_smosice.png, fig16_scatterplots_sims.png and scatterplots_log.txt.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
VARS = [("eps_real", "Real part - Permittivity", (3.5, 3.8)), ("eps_imag", "Imaginary part - Permittivity", (0, 0.35)),
        ("z", "CS2 Backscatter - scaled (dB)", (0, 3)), ("tice", "Sea Ice Temperature (°C)", (-13, -3)),
        ("sice", "Sea Ice Salinity", (6, 15))]
FIG16_RANGES = {"eps_real": None, "eps_imag": None, "z": None, "tice": None, "sice": (4, 15)}   # None: automatic
INSIDE_MIN = 0.9
LOG = []
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def crange(values, pub, name):
    """Published range if at least 90 % of the values fall inside it, else the 2nd-98th percentiles."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    inside = np.mean((v >= pub[0]) & (v <= pub[1]))
    if inside >= INSIDE_MIN:
        LOG.append(f"{name}: published range {pub} kept ({100 * inside:.0f} % inside)")
        return pub
    lo, hi = np.percentile(v, [2, 98])
    LOG.append(f"{name}: published range {pub} has {100 * inside:.0f} % inside; using p2-p98 {lo:.3g}-{hi:.3g}")
    return float(lo), float(hi)


def fig15(points, path):
    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 15))
    for r, (v, label, pub) in enumerate(VARS):
        lo, hi = crange(points[v], pub, f"Fig. 15 {v}")
        for c, inst in enumerate(("HEM", "SEM", "ALS")):
            h = points[points.group == f"SMOSice {inst}"]
            plt.subplot(5, 3, 3 * r + c + 1)
            plt.scatter(h.sit_insitu, h["RF-synergy"], c=h[v], cmap="viridis", s=15, vmin=lo, vmax=hi)
            plt.plot(h.sit_insitu, h.sit_insitu, "k-")
            if c == 2:
                cb = plt.colorbar()
                cb.set_label(label=label, size=12)
                cb.ax.tick_params(labelsize=10)
            plt.xlabel(f"{inst} total thickness (m)" if inst in ("HEM", "SEM") else f"{inst} Sea Ice Thickness (m)", size=12)
            plt.ylabel("RF-synergy Sea Ice Thickness (m)", size=12)
            plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def fig16(points, path):
    sns.set_style("whitegrid")
    plt.figure(figsize=(15, 6))
    for i, (v, label, _) in enumerate(VARS):
        plt.subplot(1, 5, i + 1)
        kw = {}
        if FIG16_RANGES[v] is not None:
            lo, hi = crange(points[v], FIG16_RANGES[v], f"Fig. 16 {v}")
            kw = dict(vmin=lo, vmax=hi)
        plt.scatter(points.sit_insitu, points["RF-synergy"], marker=".", c=points[v], cmap="viridis", **kw)
        plt.plot(points.sit_insitu, points.sit_insitu, "k-")
        cb = plt.colorbar()
        cb.set_label(label.replace("part", "Part") if v.startswith("eps") else label, size=12)
        plt.ylim(0, 1.25)
        plt.xlim(0, 2.5)
        plt.xlabel("SIMS total thickness (m)", size=12)
        plt.ylabel("RF-synergy Sea Ice Thickness (m)", size=12)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def main(points_dir, out_dir=None):
    out_dir = out_dir or points_dir
    os.makedirs(out_dir, exist_ok=True)
    smosice = pd.read_csv(os.path.join(points_dir, "points_smosice.csv"))
    sims = pd.read_csv(os.path.join(points_dir, "points_sims.csv"))
    fig15(smosice, os.path.join(out_dir, "fig15_scatterplots_smosice.png"))
    fig16(sims, os.path.join(out_dir, "fig16_scatterplots_sims.png"))
    for name, p in (("SMOSice", smosice), ("SIMS", sims)):
        LOG.append(f"{name} eps'' at the match-ups: median {np.nanmedian(p.eps_imag):.3f}, "
                   f"p5-p95 {np.nanpercentile(p.eps_imag, 5):.3f}-{np.nanpercentile(p.eps_imag, 95):.3f}")
    with open(os.path.join(out_dir, "scatterplots_log.txt"), "w") as fh:
        fh.write("\n".join(LOG) + "\n")
    print("\n".join(LOG))


if __name__ == "__main__":
    main(*sys.argv[1:3])
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
