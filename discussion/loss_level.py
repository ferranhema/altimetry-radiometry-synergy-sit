#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Effective loss from CryoSat-2 against the loss that minimizes the thickness error (Sect. 6.2 of the paper: Table 4,
Fig. loss_level_all, and the empirical fit of the loss against the scaled backscatter).

For each validation dataset (SIMS, SMOSice HEM, SEM and ALS, and each BGEP autumn), on the match-ups of validation.py:
    1. RF-sit is run with a fixed permittivity (eps' = 3.9, eps'' = 0.05 to 1.0 in steps of 0.025) and the result is
       taken to the in situ points exactly as the RF-synergy thickness (SMOSice: linear interpolation from the domain
       pixels; SIMS: 3 x 3 median filter of the map; BGEP: barycentric weights of the 3 surrounding pixels, 0 outside
       the domain). The optimal eps'' is the one with the lowest MAE; its 5-95 % range comes from a cluster bootstrap
       (1000 resamples; clusters: SMOSice in situ file, SIMS day, BGEP mooring x 16-day CS2 window).
    2. Two estimates of eps'' that need no in situ data, as the median over the match-ups: the RF-eps eps'' from the
       CS2 backscatter (T in K, as RF-synergy) and the Vant et al. (1978) eps'' from the same T and S. At each in situ
       point they are averaged with the weights of step 1, over the domain pixels only.
    3. Cost of an estimate = MAE of RF-sit at that eps'' (linear between grid values) minus the minimum MAE.
At BGEP only the first 78 days from 15 October are used, with in situ thickness below 1 m (the match-ups of Table 3).

Empirical fit: eps'' = exp(a + b z) is fitted directly to the in situ thickness through the curves of step 1, with z
the standardized backscatter averaged to each in situ point (each dataset weighted equally; Nelder-Mead). It does not
use the simulations or RF-eps. Fitted on all datasets, and leaving out one group at a time (SIMS; SMOSice HEM, SEM and
ALS together; each BGEP autumn): the sign of b in every fold.

Usage (from the repository root):
    python discussion/loss_level.py config.yaml            computes the match-up arrays, then the table and figure
    python discussion/loss_level.py config.yaml --reuse    reads the match-up arrays saved by a previous run
The config is the one of validation.py (keys rf_eps, rf_sit, index_dir, output_dir and the sections smosice, sims and
bgep; rf_standard and cs3smos_dir are not used). No new keys. Each section is optional; Table 4 of the paper uses all
three with the ten BGEP autumns of Table 3.
Writes to <output_dir>/loss_level/: matchups.npz, curves.csv, table4.csv, sign_fit.csv, summary.txt,
loss_level_all.png and loss_level_all.pdf.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import joblib  # noqa: E402
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import netCDF4 as nc  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.ndimage import median_filter  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial import Delaunay  # noqa: E402

from retrieval import (RF_EPS_FEATURES, RF_SIT_FEATURES, grid_sigma0, read_cs2_sigma0, read_smos, read_topaz,  # noqa: E402
                       read_tsurf, regrid_linear, regrid_nearest, scene_inputs)
from permittivity_models import epsilon_vant_ice  # noqa: E402
from validation import (CS2_WINDOW_DAYS, SIT_MAX_BGEP, bgep_insitu, date_in_name, record_index, sims_grids,  # noqa: E402
                        smosice_cells, vertex_weights)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
GRID = np.round(np.arange(0.05, 1.0001, 0.025), 3)      # fixed eps'' values
EPS_REAL = 3.9                                          # fixed eps'
BGEP_DAYS = 78                                          # BGEP: days from 15 October
N_BOOT = 1000
# The bootstrap ranges of the paper come from two runs, each seeded with 0: the first ten datasets, then the four BGEP
# autumns added in the revision. The two random streams are kept so that Table 4 is reproduced.
BOOT_STREAMS = (["SIMS", "SMOSice HEM", "SMOSice SEM", "SMOSice ALS"] + [f"BGEP {y}" for y in range(2015, 2021)],
                ["BGEP 2010", "BGEP 2011", "BGEP 2012", "BGEP 2014"])
ORDER = ["SIMS", "SMOSice HEM", "SMOSice ALS", "SMOSice SEM"] + [f"BGEP {y}" for y in (2010, 2011, 2012, *range(2014, 2021))]
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Pixel quantities
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
vant_loss = np.vectorize(lambda s, t: epsilon_vant_ice(s, t)[1], otypes=[float])


def pixel_quantities(rf_eps, rf_sit, z, tice, sice, tb, snow_flag):
    """
    At a set of domain pixels: RF-synergy thickness, RF-sit thickness for every fixed eps'' of GRID (n x len(GRID)),
    RF-eps eps'' (T in K), Vant eps'' and z.
    """
    z, tice, sice = (np.asarray(v, dtype=float) for v in (z, tice, sice))
    n = len(z)
    if n == 0:
        return {"sit": np.zeros(0), "curves": np.zeros((0, len(GRID))), "eps_im": np.zeros(0), "vant": np.zeros(0), "z": z}
    eps = rf_eps.predict(pd.DataFrame({"backscatter": z, "tice": tice + 273.15, "sice": sice})[RF_EPS_FEATURES])
    base = np.column_stack([tb, tice, sice, snow_flag])

    def sit(e_re, e_im):
        x = np.column_stack([base, np.broadcast_to(e_re, n), np.broadcast_to(e_im, n)])
        return rf_sit.predict(pd.DataFrame(x, columns=RF_SIT_FEATURES))
    return {"sit": sit(eps[:, 0], eps[:, 1]), "curves": np.column_stack([sit(EPS_REAL, e2) for e2 in GRID]),
            "eps_im": eps[:, 1], "vant": vant_loss(sice, tice), "z": z}
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Match-up arrays of each dataset: y, cluster, curves, cs2 and vant eps'', z, sit (RF-synergy, for the check)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def smosice_datasets(cfg, rf_eps, rf_sit):
    """SMOSice HEM, SEM and ALS (inputs as validation.validate_smosice); clusters are the in situ files."""
    lat, lon, tb, sit_smos = read_smos(cfg["smos_file"])
    _, _, sss, sit_t, snow = read_topaz(cfg["topaz_file"])
    tsurf = read_tsurf(cfg["tsurf_file"])[2]
    idx = cfg["index_dir"]
    sss, sit_t, snow = (regrid_nearest(f, os.path.join(idx, "indexs_topaz.csv"), "topaz") for f in (sss, sit_t, snow))
    tsurf = regrid_nearest(tsurf, os.path.join(idx, "indexs_tsurf.csv"), "tsurf")
    inp = scene_inputs(tb, sit_smos, lat, lon, sss, sit_t, snow, tsurf, grid_sigma0(*read_cs2_sigma0(cfg["cs2_folder"]), lat, lon))
    m = inp["mask"]
    tri = Delaunay(np.column_stack((lat[m], lon[m])))
    cells = {}
    for inst, c in smosice_cells(cfg["gridded_dir"], lat, lon).items():
        q = np.column_stack((c.lat, c.lon))
        sx = tri.find_simplex(q)
        c, q, sx = c[sx >= 0].reset_index(drop=True), q[sx >= 0], sx[sx >= 0]
        T = tri.transform[sx]
        b = np.einsum("ijk,ik->ij", T[:, :2, :], q - T[:, 2, :])
        cells[inst] = (c, np.column_stack((b, 1 - b.sum(axis=1))), tri.simplices[sx])
    need = np.unique(np.concatenate([v[2].ravel() for v in cells.values()]))
    px = pixel_quantities(rf_eps, rf_sit, *(inp[k][need] for k in ("z", "tice", "sice", "tb", "snow_flag")))
    out = {}
    for inst, (c, w, verts) in cells.items():
        pos = np.searchsorted(need, verts)
        interp = lambda v: np.einsum("ij,ij...->i...", w, v[pos])      # noqa: E731
        out[f"SMOSice {inst}"] = {"y": c.sit_insitu.values, "cluster": c.file.values, "curves": interp(px["curves"]),
                                  "cs2": interp(px["eps_im"]), "vant": interp(px["vant"]), "z": interp(px["z"]),
                                  "sit": interp(px["sit"])}
    return out


def sims_dataset(cfg, rf_eps, rf_sit):
    """SIMS (inputs and pairing by date as validation.validate_sims); clusters are the days."""
    daily = {k: {date_in_name(f): os.path.join(cfg[k], f) for f in os.listdir(cfg[k]) if f.endswith(".nc")}
             for k in ("smos_dir", "topaz_dir", "tsurf_dir")}
    lat, lon = read_smos(next(iter(daily["smos_dir"].values())))[:2]
    sig0 = grid_sigma0(*read_cs2_sigma0(cfg["cs2_folder"]), lat, lon)
    acc = {k: [] for k in ("y", "cluster", "curves", "cs2", "vant", "z", "sit")}
    for day, grid in sims_grids(cfg["simsval_csv"], cfg["polaris_csv"], lat, lon).items():
        if day not in daily["smos_dir"]:
            continue
        lat, lon, tb, sit_smos = read_smos(daily["smos_dir"][day])
        lat_t, lon_t, sss, sit_t, snow = read_topaz(daily["topaz_dir"][day])
        lat_s, lon_s, tsurf = read_tsurf(daily["tsurf_dir"][day])
        sss, sit_t, snow = (regrid_linear(lat_t, lon_t, f, lat, lon) for f in (sss, sit_t, snow))
        tsurf = regrid_linear(lat_s, lon_s, tsurf, lat, lon)
        inp = scene_inputs(tb, sit_smos, lat, lon, sss, sit_t, snow, tsurf, sig0)
        r, c = np.nonzero(~np.isnan(grid))
        keep = sit_smos[r, c] != -999
        r, c = r[keep], c[keep]
        if len(r) == 0:
            continue
        m = inp["mask"]
        nb = np.zeros(m.shape, dtype=bool)                       # domain pixels in the 3 x 3 window of a match-up
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                rr, cc = r + i, c + j
                ok = (rr >= 0) & (rr < m.shape[0]) & (cc >= 0) & (cc < m.shape[1])
                nb[rr[ok], cc[ok]] = True
        nb &= m
        sel = nb[m]
        px = pixel_quantities(rf_eps, rf_sit, *(inp[k][sel] for k in ("z", "tice", "sice", "tb", "snow_flag")))

        def med3(v):                                             # thickness: 3 x 3 median of the map, 0 outside the domain
            a = np.zeros(m.shape)
            a[nb] = v
            return median_filter(a, size=3)[r, c]

        def pick(v):                                             # eps'' and z: the match-up pixel, if in the domain
            a = np.full(m.shape, np.nan)
            a[nb] = v
            return a[r, c]
        acc["y"].append(grid[r, c])
        acc["cluster"].append(np.full(len(r), day.isoformat()))
        acc["curves"].append(np.column_stack([med3(px["curves"][:, j]) for j in range(len(GRID))]))
        acc["sit"].append(med3(px["sit"]))
        for k in ("cs2", "vant", "z"):
            acc[k].append(pick(px["eps_im" if k == "cs2" else k]))
    return {"SIMS": {k: (np.vstack(v) if k == "curves" else np.concatenate(v)) for k, v in acc.items()}}


def bgep_dataset(cfg, year, rf_eps, rf_sit):
    """One BGEP autumn (inputs paired with the SMOS day by date, as validation.validate_bgep_autumn)."""
    y = cfg["years"][str(year)]
    oct15 = dt.date(int(year), 10, 15)
    idx = cfg["index_dir"]
    smos = {date_in_name(f): os.path.join(y["smos_dir"], f) for f in os.listdir(y["smos_dir"]) if f.endswith(".nc")}
    sic_files = {date_in_name(f): os.path.join(y["sic_dir"], f) for f in os.listdir(y["sic_dir"]) if f.endswith(".nc")}
    lat, lon = read_smos(next(iter(smos.values())))[:2]
    vert = {m: vertex_weights(lat, lon, *pos) for m, pos in y["moorings"].items()}
    insitu = {m: bgep_insitu(f) for m, f in y["dailyn"].items()}
    sig0 = {}
    ds_topaz, ds_tsurf = nc.Dataset(y["topaz_file"]), nc.Dataset(y["tsurf_file"])
    rec, feats, targets = [], [], []
    for day in sorted(d for d in smos if oct15 <= d <= dt.date(int(year), 12, 31) and (d - oct15).days < BGEP_DAYS):
        k = (day - oct15).days
        w = min(k // CS2_WINDOW_DAYS, 4)
        if w not in sig0:
            sig0[w] = grid_sigma0(*read_cs2_sigma0(y["cs2_folders"][w]), lat, lon)
        _, _, tb, sit_smos = read_smos(smos[day])
        with nc.Dataset(sic_files[day]) as ds:
            sic = regrid_nearest(np.array(ds["ice_conc"][0]), os.path.join(idx, "indexs_sic.csv"), "sic")
        t = record_index(ds_topaz["time"], day)
        sss, sit_t, snow = (regrid_nearest(np.array(v), os.path.join(idx, "indexs_topaz.csv"), "topaz")
                            for v in (ds_topaz["so"][t, 0], ds_topaz["sithick"][t], ds_topaz["sisnthick"][t]))
        tsurf = regrid_nearest(np.array(ds_tsurf["analysed_st"][record_index(ds_tsurf["time"], day)]),
                               os.path.join(idx, "indexs_tsurf.csv"), "tsurf")
        inp = scene_inputs(tb, sit_smos, lat, lon, sss, sit_t, snow, tsurf, sig0[w], sic)
        flat = np.flatnonzero(inp["mask"].ravel())
        for m in sorted(vert):
            pix, wts = vert[m]
            pos = np.searchsorted(flat, pix)
            inside = (pos < len(flat)) & (flat[np.minimum(pos, len(flat) - 1)] == pix)
            for p_, w_ in zip(pos[inside], wts[inside]):
                rec.append((m, k, w_))
                feats.append([inp[f][p_] for f in ("z", "tice", "sice", "tb", "snow_flag")])
            s = insitu[m][k] if k < len(insitu[m]) else np.nan
            if s < SIT_MAX_BGEP:
                targets.append((m, k, s))
    ds_topaz.close()
    ds_tsurf.close()
    f = np.array(feats, dtype=float).reshape(-1, 5)
    px = pixel_quantities(rf_eps, rf_sit, f[:, 0], f[:, 1], f[:, 2], f[:, 3], f[:, 4])
    v = pd.DataFrame(rec, columns=["mooring", "k", "w"])
    g = pd.DataFrame(targets, columns=["mooring", "k", "y"]).sort_values(["mooring", "k"]).reset_index(drop=True)
    key = pd.MultiIndex.from_frame(v[["k", "mooring"]])
    target = pd.MultiIndex.from_frame(g[["k", "mooring"]])

    def agg(vals, normalise=False):          # thickness: weighted sum (0 outside the domain); eps'' and z: weighted mean
        vals = np.asarray(vals, dtype=float)
        vals = vals.reshape(len(v), -1)
        s = pd.DataFrame(v.w.values[:, None] * vals, index=key).groupby(level=[0, 1]).sum().reindex(target)
        if normalise:
            wsum = pd.Series(v.w.values, index=key).groupby(level=[0, 1]).sum().reindex(target)
            out = s.values / wsum.values[:, None]
        else:
            out = s.fillna(0).values
        return out[:, 0] if out.shape[1] == 1 else out
    win = np.minimum(g.k.values // CS2_WINDOW_DAYS, 4)
    return {"y": g.y.values, "cluster": (g.mooring + pd.Series(win).astype(str)).values, "curves": agg(px["curves"]),
            "cs2": agg(px["eps_im"], True), "vant": agg(px["vant"], True), "z": agg(px["z"], True), "sit": agg(px["sit"])}
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Table 4
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def mae_curve(y, curves):
    return np.mean(np.abs(curves - y[:, None]), axis=0)


def bootstrap_optimum(d, rng):
    cls = np.unique(d["cluster"])
    members = {c: np.nonzero(d["cluster"] == c)[0] for c in cls}
    best = []
    for _ in range(N_BOOT):
        ii = np.concatenate([members[c] for c in rng.choice(cls, len(cls), replace=True)])
        best.append(GRID[np.argmin(mae_curve(d["y"][ii], d["curves"][ii]))])
    return np.percentile(best, [5, 95])


def loss_level_table(data):
    boot = {}
    names = [n for s in BOOT_STREAMS for n in s] + [n for n in data if n not in sum(BOOT_STREAMS, [])]
    streams = list(BOOT_STREAMS) + [[n for n in data if n not in sum(BOOT_STREAMS, [])]]
    for stream in streams:
        rng = np.random.default_rng(0)
        for n in stream:
            if n in data:
                boot[n] = bootstrap_optimum(data[n], rng)
    rows, curves = [], []
    for n in [n for n in ORDER if n in data] + [n for n in names if n in data and n not in ORDER]:
        d = data[n]
        mae = mae_curve(d["y"], d["curves"])
        row = {"dataset": n, "n": len(d["y"]), "best": GRID[np.argmin(mae)], "best_p05": boot[n][0], "best_p95": boot[n][1],
               "mae_best": mae.min(), "cs2": np.nanmedian(d["cs2"]), "vant": np.nanmedian(d["vant"])}
        for lev in ("cs2", "vant"):
            row[f"cost_{lev}"] = np.interp(row[lev], GRID, mae) - mae.min()
        rows.append(row)
        curves += [{"dataset": n, "eps_imag": e, "mae": v} for e, v in zip(GRID, mae)]
    return pd.DataFrame(rows), pd.DataFrame(curves)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Empirical fit eps'' = exp(a + b z)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def eps_of(theta, model, d):
    z = np.nan_to_num(d["z"], nan=0.0)
    lin = theta[0] + (theta[1] * z if model == "Z" else np.zeros(len(z)))
    return np.clip(np.exp(lin), GRID[0], GRID[-1])


def thickness_at(d, e):
    """RF-sit thickness at a per-match-up eps'', linear between the fixed-eps'' curves."""
    i = np.clip(np.searchsorted(GRID, e) - 1, 0, len(GRID) - 2)
    w = (e - GRID[i]) / (GRID[i + 1] - GRID[i])
    r = np.arange(len(e))
    return (1 - w) * d["curves"][r, i] + w * d["curves"][r, i + 1]


def fit_mae(theta, model, ds):
    return np.mean([np.mean(np.abs(thickness_at(d, eps_of(theta, model, d)) - d["y"])) for d in ds])


def fit(model, ds):
    """C: eps'' = exp(a); Z: eps'' = exp(a + b z). Minimum of the mean MAE over the datasets (Nelder-Mead, several starts)."""
    best = None
    starts = [[np.log(0.3)]] if model == "C" else [[np.log(0.3), b] for b in (-0.5, -0.2, 0.0, 0.2, 0.5)]
    for x0 in starts:
        r = minimize(fit_mae, x0, args=(model, ds), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def sign_fit(data):
    """Fit on all datasets and leave-one-group-out (SIMS; SMOSice HEM, SEM and ALS; each BGEP autumn)."""
    groups = {}
    for n in data:
        groups.setdefault("SMOSice" if n.startswith("SMOSice") else n, []).append(n)
    rows = []
    a, b = fit("Z", list(data.values()))
    rows.append({"held_out": "-", "model": "Z", "a": a, "b": b, "mae": np.nan})
    for held, members in groups.items():
        train = [data[n] for g, ms in groups.items() if g != held for n in ms]
        for model in ("C", "Z"):
            th = fit(model, train)
            mae = np.mean([np.mean(np.abs(thickness_at(data[n], eps_of(th, model, data[n])) - data[n]["y"])) for n in members])
            rows.append({"held_out": held, "model": model, "a": th[0], "b": th[1] if model == "Z" else np.nan, "mae": mae})
    return pd.DataFrame(rows)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Figure
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
SURF, INK, INK2, GRIDC = "#fcfcfb", "#0b0b0b", "#52514e", "#dcdbd5"
COL = {"cs2": "#2a78d6", "vant": "#eb6834"}
MK = {"cs2": "o", "vant": "^"}
LAB = {"cs2": "CS2-derived (RF-eps)", "vant": "Vant et al. (1978), from T and S"}
POINT_LABELS = {"SIMS": ("SIMS", (-30, -3)), "SMOSice HEM": ("HEM, ALS", (6, -10)), "SMOSice SEM": ("SEM", (-8, -14)),
                "BGEP 2010": ("BGEP 10", (7, -3)), "BGEP 2011": ("BGEP 11", (-20, 7)), "BGEP 2012": ("BGEP 12", (-20, 7)),
                "BGEP 2014": ("BGEP 14", (7, -3)), "BGEP 2015": ("BGEP 15", (-40, 2)), "BGEP 2016": ("BGEP 16", (-4, 7)),
                "BGEP 2017": ("BGEP 17", (6, -14)), "BGEP 2018": ("BGEP 18", (7, 0)), "BGEP 2019": ("BGEP 19", (-44, 2)),
                "BGEP 2020": ("BGEP 20", (4, -15))}


def figure(lv, out_base):
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.facecolor": SURF, "figure.facecolor": SURF, "savefig.facecolor": SURF,
                         "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 4.3), gridspec_kw={"width_ratios": [1, 1.05]})
    x = lv.best.values
    a.plot([0, 0.8], [0, 0.8], ls="--", lw=1, color=INK2, zorder=1)
    a.text(0.70, 0.74, "1:1", color=INK2, fontsize=7)
    a.vlines(x, lv.vant.values, lv.cs2.values, colors=INK2, linestyles=":", lw=0.8, zorder=1)
    a.errorbar(x, lv.cs2, xerr=np.vstack([x - lv.best_p05, lv.best_p95 - x]), fmt="none", ecolor=GRIDC, elinewidth=2.2, zorder=2)
    for k in ("vant", "cs2"):
        a.plot(x, lv[k], MK[k], color=COL[k], ms=7, mec=SURF, mew=1.2, zorder=3, label=LAB[k])
    for n, xb, yc in zip(lv.dataset, lv.best, lv.cs2):
        if n in POINT_LABELS:
            t, off = POINT_LABELS[n]
            a.annotate(t, (xb, yc), xytext=off, textcoords="offset points", fontsize=6.5, color=INK)
    a.set_xlim(0, 0.8); a.set_ylim(0, 0.8); a.set_aspect("equal")
    a.set_xlabel("optimal $\\epsilon''$ of the dataset")
    a.set_ylabel("$\\epsilon''$ obtained without in situ data")
    a.grid(color=GRIDC, lw=0.5, alpha=0.7)
    a.legend(loc="upper left", fontsize=7)
    a.set_title("(a)", fontsize=9, color=INK, loc="left")

    order = [n for n in ORDER if n in set(lv.dataset)]
    g = lv.set_index("dataset").loc[order]
    yy = np.arange(len(order))[::-1]
    for k, o in (("cs2", 0.15), ("vant", -0.15)):
        v = g[f"cost_{k}"].values
        b.hlines(yy + o, 0, v, color=COL[k], lw=1.2, alpha=0.5)
        b.plot(v, yy + o, MK[k], color=COL[k], ms=6, mec=INK2, mew=0.6, label=f"{LAB[k]}: mean {v.mean():.3f} m")
    b.set_yticks(yy); b.set_yticklabels(order, fontsize=7)
    n_spring = sum(not n.startswith("BGEP") for n in order)
    if 0 < n_spring < len(order):
        b.axhline(yy[n_spring - 1] - 0.5, color=GRIDC, lw=0.8)
    b.set_xlim(0, 0.56)
    b.set_xlabel("thickness MAE above the minimum (m)")
    b.grid(axis="x", color=GRIDC, lw=0.5)
    b.legend(loc="upper center", bbox_to_anchor=(0.4, -0.13), fontsize=6.5)
    b.set_title("(b)", fontsize=9, color=INK, loc="left")
    fig.tight_layout()
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        fig.savefig(f"{out_base}.{ext}", bbox_inches="tight", pad_inches=0.05, **kw)
    plt.close(fig)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def build(cfg):
    rf_eps, rf_sit = joblib.load(cfg["rf_eps"]), joblib.load(cfg["rf_sit"])
    data = {}
    if "sims" in cfg:
        data.update(sims_dataset(cfg["sims"], rf_eps, rf_sit))
        print("SIMS done", flush=True)
    if "smosice" in cfg:
        data.update(smosice_datasets({**cfg["smosice"], "index_dir": cfg["smosice"].get("index_dir", cfg.get("index_dir"))},
                                     rf_eps, rf_sit))
        print("SMOSice done", flush=True)
    if "bgep" in cfg:
        sub = {**cfg["bgep"], "index_dir": cfg["bgep"].get("index_dir", cfg.get("index_dir"))}
        for year in cfg["bgep"]["years"]:
            data[f"BGEP {year}"] = bgep_dataset(sub, year, rf_eps, rf_sit)
            print(f"BGEP {year} done", flush=True)
    return data


def main(config_file, reuse=False):
    import yaml
    with open(config_file) as fh:
        cfg = yaml.safe_load(fh)
    out = os.path.join(cfg.get("output_dir", "."), "loss_level")
    os.makedirs(out, exist_ok=True)
    npz = os.path.join(out, "matchups.npz")
    if reuse:
        z = np.load(npz, allow_pickle=True)
        data = z["data"].item()
    else:
        data = build(cfg)
        np.savez(npz, data=np.array(data, dtype=object))

    lv, cv = loss_level_table(data)
    lv.to_csv(os.path.join(out, "table4.csv"), index=False)
    cv.to_csv(os.path.join(out, "curves.csv"), index=False)
    sf = sign_fit(data)
    sf.to_csv(os.path.join(out, "sign_fit.csv"), index=False)
    figure(lv, os.path.join(out, "loss_level_all"))

    win = lv.cost_cs2 < lv.cost_vant
    autumn = lv[lv.dataset.str.startswith("BGEP")]
    a, b = sf.iloc[0][["a", "b"]]
    bz = sf[(sf.model == "Z") & (sf.held_out != "-")].b
    L = ["Table 4 (eps' = 3.9; cost = MAE above the minimum, m)",
         lv[["dataset", "n", "best", "best_p05", "best_p95", "cs2", "vant", "cost_cs2", "cost_vant"]].round(3).to_string(index=False), "",
         f"mean cost: CS2 {lv.cost_cs2.mean():.3f} m, Vant {lv.cost_vant.mean():.3f} m ({len(lv)} datasets)",
         f"CS2 cost lower than Vant at {win.sum()} of {len(lv)} (not: {', '.join(lv.dataset[~win]) or '-'}); "
         f"CS2 cost <= 0.025 m at {(lv.cost_cs2 <= 0.025).sum()} of {len(lv)}"]
    if len(autumn):
        r = autumn.vant / autumn.best
        L.append(f"autumn (BGEP): Vant eps'' = {100 * r.min():.0f}-{100 * r.max():.0f} % of the optimal eps''")
    L += ["", f"empirical fit on all datasets: eps'' = exp({a:+.2f} {b:+.2f} z)",
          f"leave one group out: slope b from {bz.min():+.3f} to {bz.max():+.3f}, negative in {(bz < 0).sum()} of {len(bz)} folds"]
    text = "\n".join(L) + "\n"
    with open(os.path.join(out, "summary.txt"), "w") as fh:
        fh.write(text)
    print(text)


if __name__ == "__main__":
    main(sys.argv[1], reuse="--reuse" in sys.argv[2:])
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
