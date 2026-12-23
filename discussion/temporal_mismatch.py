#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Synthetic temporal-mismatch test (Sect. 6.5, Fig. 19 of the paper).

Gaussian noise (SD 0.5) is added to the standardized CS2 backscatter of a sample of pixels, the perturbed and the
original backscatter go through RF-eps and RF-sit, and the absolute change of the thickness is shown by thickness
regime (thickness of the RF-sit input maps).
    Sample: daily CS2 maps (L2 records of each day, linear interpolation onto the SMOS grid, gaps = 0, no filter) paired
    by date with the RF-sit input maps of map_generation.py (channels: thickness, TB, T in degC, salinity, snow flag,
    eps', eps''); pixels with TB != -999 and CS2 backscatter != 0; random 0.5 % (seed 42), duplicates of
    (TB, T, salinity) removed; backscatter standardized over the sample.

Usage (from the repository root):
    python discussion/temporal_mismatch.py config.yaml

Configuration (the file of validation.py, plus a section 'temporal_mismatch'):
    temporal_mismatch:
      cs2_roots:       folders with one subfolder per CS2 window of L2 files (the day of each file is read from its name);
                       a missing folder is skipped with a message
      input_maps:      folders with the RF-sit input maps (input_YYYYMMDD.npy)
      grid_file:       a SMOS L3 file (latitude, longitude of the grid)
      perturbation_sd: 0.5
      rf_eps_tice_unit: K (default; RF-eps is given T in K as trained, as in retrieval.py) or degC (the units of the
                       submitted version of the figure)
Writes to output_dir: fig19_temporal_mismatch.png, temporal_mismatch_by_regime.csv.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import os
import re
import sys

import joblib
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from sklearn.preprocessing import StandardScaler

from common import load_config
from retrieval import RF_EPS_FEATURES, RF_SIT_FEATURES  # type: ignore
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
BINS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
LABELS = ["0.0-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.0", "1.0-1.25", ">1.25"]
SAMPLE_FRACTION, SEED = 0.005, 42
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def daily_cs2_maps(roots, lat_g, lon_g):
    """Daily CS2 backscatter maps {YYYYMMDD: map}: linear interpolation of the records of each day, gaps set to 0."""
    days = {}
    for root in roots:
        if not os.path.isdir(root):
            print(f"{root} not found, skipped", flush=True)
            continue
        for window in sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))):
            for f in sorted(os.listdir(os.path.join(root, window))):
                if not f.endswith(".nc"):
                    continue
                day = f.split("__")[2].split("T")[0]
                with nc.Dataset(os.path.join(root, window, f)) as ds:
                    lat, lon, sig0 = (np.array(ds[v]) for v in ("lat_poca_20_ku", "lon_poca_20_ku", "sig0_1_20_ku"))
                ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(sig0)
                if ok.any():
                    days.setdefault(day, []).append((lat[ok], lon[ok], sig0[ok]))
    maps = {}
    for day in sorted(days):
        lat, lon, sig0 = (np.concatenate(v) for v in zip(*days[day]))
        maps[day] = np.nan_to_num(griddata((lat, lon), sig0, (lat_g, lon_g), method="linear"), nan=0.0)
    print(f"{len(maps)} daily CS2 maps", flush=True)
    return maps


def sample(map_folders, cs2):
    """Pixels of the input maps paired by date with the daily CS2 maps (TB != -999, CS2 != 0), random 0.5 % sample."""
    cols = ["thickness", "intensity", "tice", "sice", "snow presence", "epsilon real", "epsilon imaginary"]
    parts = []
    for folder in map_folders:
        for f in sorted(os.listdir(folder)):
            m = re.search(r"\d{8}", f)
            if not (f.endswith(".npy") and m and m.group() in cs2):
                continue
            x = np.load(os.path.join(folder, f)).reshape(7, -1)
            s = cs2[m.group()].ravel()
            ok = (x[1] != -999) & (s != 0.0)
            parts.append(np.vstack([x[:, ok], s[ok][None, :]]))
    a = np.hstack(parts)
    df = pd.DataFrame(a.T, columns=cols + ["backscatter"])
    df = df.sample(frac=SAMPLE_FRACTION, random_state=SEED).reset_index(drop=True)
    return df.drop_duplicates(subset=["intensity", "tice", "sice"])


def predict_sit(rf_eps, rf_sit, df, backscatter, tice_unit):
    tice = df["tice"].values + (273.15 if tice_unit == "K" else 0.0)
    eps = rf_eps.predict(pd.DataFrame({"backscatter": backscatter, "tice": tice, "sice": df["sice"].values})[RF_EPS_FEATURES])
    x = pd.DataFrame(np.column_stack([df["intensity"], df["tice"], df["sice"], df["snow presence"], eps[:, 0], eps[:, 1]]),
                     columns=RF_SIT_FEATURES)
    return rf_sit.predict(x)


def main(config_file):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    cfg = load_config(config_file)
    tc, out = cfg["temporal_mismatch"], cfg.get("output_dir", ".")
    with nc.Dataset(tc["grid_file"]) as ds:
        lat_g, lon_g = np.array(ds["latitude"][:]), np.array(ds["longitude"][:])
    df = sample(tc["input_maps"], daily_cs2_maps(tc["cs2_roots"], lat_g, lon_g))
    df["backscatter"] = StandardScaler().fit_transform(df[["backscatter"]])
    rf_eps, rf_sit = joblib.load(cfg["rf_eps"]), joblib.load(cfg["rf_sit"])
    unit = tc.get("rf_eps_tice_unit", "K")
    base = predict_sit(rf_eps, rf_sit, df, df["backscatter"].values, unit)
    np.random.seed(SEED)
    noise = np.random.normal(0, tc.get("perturbation_sd", 0.5), size=len(df))
    stale = predict_sit(rf_eps, rf_sit, df, df["backscatter"].values + noise, unit)
    df["delta_sit"] = np.abs(stale - base)
    df["sit_bin"] = pd.cut(df["thickness"], bins=BINS, labels=LABELS, include_lowest=True)
    df = df.dropna(subset=["sit_bin"])
    tab = df.groupby("sit_bin", observed=False)["delta_sit"].agg(["size", "mean", "median"])
    tab.to_csv(os.path.join(out, "temporal_mismatch_by_regime.csv"))
    print(f"sample {len(df)} pixels (RF-eps T in {unit})\n" + tab.round(4).to_string(), flush=True)

    plt.figure(figsize=(10, 6), dpi=300)
    sns.set_style("whitegrid")
    sns.boxplot(x="sit_bin", y="delta_sit", data=df, palette="Blues", showfliers=False, width=0.6)
    plt.plot(range(len(LABELS)), tab["mean"].values, color="red", marker="o", linestyle="dashed", linewidth=2, markersize=8,
             label="Mean absolute deviation")
    plt.xlabel("Sea ice thickness regimes (m)", fontsize=13)
    plt.ylabel(r"$\Delta$SIT due to CS2 temporal mismatch (m)", fontsize=13)
    plt.legend(loc="upper left", fontsize=12)
    plt.tick_params(labelsize=11)
    plt.tight_layout()
    plt.savefig(os.path.join(out, "fig19_temporal_mismatch.png"), dpi=300)


if __name__ == "__main__":
    main(sys.argv[1])
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
