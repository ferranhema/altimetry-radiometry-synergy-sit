#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Validation of RF-synergy and the reference products against in situ thickness (Tables 1-3, Figs 11-13 of the paper).

Datasets:
    SMOSice 2014  ESA SMOSice campaign, gridded validation data on the SMOS grid (HEM, SEM, ALS), 22 March 2014
    SIMS 2025     shipborne SIMS (SIMSVAL and POLARIS tracks), spring 2025, West Greenland (data available on request)
    BGEP          Beaufort Gyre moorings A, B and D, autumns 2010-2020 except 2013, 15 October to 31 December

Products: AWI/ESA (SMOS L3 thickness), RF-standard (optional, if its model is given), CS3SMOS (AWI CS2SMOS v3.00,
weekly) and RF-synergy (retrieval.py). Metrics: Pearson r, MAE and bias, each product on its own match-ups.

Usage:
    python validation.py config.yaml        (sections smosice, sims, bgep; see config.example.yaml)
Writes points_<dataset>.csv (one row per match-up) and table_<dataset>.csv (metrics) to the output folder. For SMOSice
and SIMS the points also hold the RF-synergy covariates at the match-ups (COVARIATES: eps', eps'', scaled backscatter,
T in degC, S), used by the scatter plots of Figs 15-16 (discussion/scatterplots.py).
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import datetime as dt
import os
import re
import sys

import joblib
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.spatial import Delaunay

from retrieval import (SMOS_SHAPE, grid_sigma0, read_cs2_sigma0, read_smos, read_topaz, read_tsurf, regrid_linear,  # type: ignore
                       regrid_nearest, rf_standard, rf_synergy, scene_inputs, to_map)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
PRODUCTS = ["AWI/ESA", "RF-standard", "CS3SMOS", "RF-synergy"]
COVARIATES = ["eps_real", "eps_imag", "z", "tice", "sice"]     # RF-synergy inputs and permittivity at the match-ups
DRAFT_TO_THICKNESS = 1.136      # BGEP ice draft to thickness
SIT_MAX_BGEP = 1.0              # BGEP: growth period, in situ thickness below 1 m
CS2_WINDOW_DAYS = 16            # BGEP: the CS2 composite changes every 16 days from 15 October (5 windows)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Metrics
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def metrics(y, p):
    """Pearson r, MAE and bias (p - y) on the pairs where both values are finite."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    return {"r": np.corrcoef(y, p)[0, 1], "mae": np.mean(np.abs(p - y)), "bias": np.mean(p - y), "n": int(ok.sum())}


def table(points, group="group"):
    """Metrics of every product present in the points table, per group, each product on its own match-ups."""
    rows = []
    for g, d in points.groupby(group, sort=False):
        for prod in PRODUCTS:
            if prod in d:
                rows.append({"group": g, "product": prod, **metrics(d.sit_insitu, d[prod])})
    return pd.DataFrame(rows)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# CS3SMOS (AWI CS2SMOS v3.00, weekly, 12.5 km EASE2 grid)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def ease2_north(lat, lon):
    """EASE-Grid 2.0 North (EPSG:6931) x, y in km: polar Lambert azimuthal equal-area on WGS84."""
    a, e2 = 6378.137, 0.0066943799901413165
    e = np.sqrt(e2)

    def q(phi):
        s = np.sin(phi)
        return (1 - e2) * (s / (1 - e2 * s * s) - np.log((1 - e * s) / (1 + e * s)) / (2 * e))

    phi, lam = np.radians(lat), np.radians(lon)
    rho = a * np.sqrt(np.clip(q(np.pi / 2) - q(phi), 0, None))
    return rho * np.sin(lam), -rho * np.cos(lam)


def weekly_files(folder):
    """CS3SMOS files of a folder with the start date of each 7-day window (from the file name)."""
    out = []
    for f in sorted(os.listdir(folder)):
        m = re.search(r"_(\d{8})_(\d{8})_", f)
        if f.endswith(".nc") and m:
            out.append((dt.datetime.strptime(m.group(1), "%Y%m%d").date(), os.path.join(folder, f)))
    return out


def pick_weekly_file(files, target_start, max_offset=3):
    """File whose window start is nearest to target_start (at most max_offset days away; ties to the later file)."""
    best = None
    for start, path in files:
        off = (start - target_start).days
        if abs(off) <= max_offset and (best is None or (abs(off), -off) < (abs(best[0]), -best[0])):
            best = (off, path)
    return None if best is None else best[1]


def cs3smos_at(path, lat, lon, no_sea_ice_zero=False):
    """
    CS3SMOS thickness at points: bilinear in EASE2 x, y, nearest valid cell where a bilinear neighbour is missing.
    With no_sea_ice_zero, points whose nearest cell is flagged no_sea_ice (quality_flag 4) get 0 m.
    """
    with nc.Dataset(path) as ds:
        scale = 1e-3 if ds["xc"].units.strip().lower() in ("m", "meters", "metres") else 1.0
        xc, yc = np.array(ds["xc"][:], float) * scale, np.array(ds["yc"][:], float) * scale
        f = np.ma.filled(ds["sea_ice_thickness"][0].astype(float), np.nan)
        flag = np.ma.filled(ds["quality_flag"][0], -1) if no_sea_ice_zero else None
    if yc[0] > yc[-1]:
        yc, f = yc[::-1], f[::-1]
        flag = flag[::-1] if flag is not None else None
    x, y = ease2_north(np.asarray(lat, float), np.asarray(lon, float))
    p = np.column_stack((y, x))
    v = RegularGridInterpolator((yc, xc), f, method="linear", bounds_error=False, fill_value=np.nan)(p)
    v = np.where(np.isfinite(v), v, RegularGridInterpolator((yc, xc), f, method="nearest", bounds_error=False,
                                                            fill_value=np.nan)(p))
    if flag is not None:
        i = np.clip(np.searchsorted(yc, y), 1, len(yc) - 1)
        i = np.where(np.abs(yc[i - 1] - y) <= np.abs(yc[i] - y), i - 1, i)
        j = np.clip(np.searchsorted(xc, x), 1, len(xc) - 1)
        j = np.where(np.abs(xc[j - 1] - x) <= np.abs(xc[j] - x), j - 1, j)
        v = np.where(flag[i, j] == 4, 0.0, v)
    return v


def add_cs3smos(points, folder, target_start_of_row, no_sea_ice_zero=False):
    """Adds the CS3SMOS column: for each row, the weekly file chosen for target_start_of_row(row)."""
    files = weekly_files(folder)
    starts = points.apply(target_start_of_row, axis=1)
    vals = np.full(len(points), np.nan)
    for start, idx in points.groupby(starts).groups.items():
        path = pick_weekly_file(files, start)
        if path is not None:
            ii = points.index.get_indexer(idx)
            vals[ii] = cs3smos_at(path, points.lat.values[ii], points.lon.values[ii], no_sea_ice_zero)
    points["CS3SMOS"] = vals
    return points
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# SMOSice 2014
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def smosice_cells(gridded_dir, lat, lon):
    """Non-empty cells of every top-level gridded file (sea_ice_thickness) in the HEM, SEM and ALS folders, with the
    name of their file."""
    out = {}
    for inst in ("HEM", "SEM", "ALS"):
        rows = []
        for f in sorted(os.listdir(os.path.join(gridded_dir, inst))):
            p = os.path.join(gridded_dir, inst, f)
            if not (f.endswith(".nc") and os.path.isfile(p)):
                continue
            with nc.Dataset(p) as ds:
                s = np.array(ds["sea_ice_thickness"][0])
            r, c = np.where(~np.isnan(s))
            rows.append(pd.DataFrame({"file": f, "row": r, "col": c, "sit_insitu": s[r, c], "lat": lat[r, c], "lon": lon[r, c]}))
        out[inst] = pd.concat(rows, ignore_index=True)
    return out


def validate_smosice(cfg, rf_eps, rf_sit, rf_std=None):
    """
    Table 1. cfg keys: gridded_dir, smos_file, topaz_file, tsurf_file, index_dir, cs2_folder, day (YYYY-MM-DD),
    cs3smos_dir (optional). The products are interpolated linearly from the domain pixels to the in situ cells.
    """
    lat, lon, tb, sit_smos = read_smos(cfg["smos_file"])
    _, _, sss, sit_t, snow = read_topaz(cfg["topaz_file"])
    tsurf = read_tsurf(cfg["tsurf_file"])[2]
    idx = cfg["index_dir"]
    sss, sit_t, snow = (regrid_nearest(f, os.path.join(idx, "indexs_topaz.csv"), "topaz") for f in (sss, sit_t, snow))
    tsurf = regrid_nearest(tsurf, os.path.join(idx, "indexs_tsurf.csv"), "tsurf")
    inp = scene_inputs(tb, sit_smos, lat, lon, sss, sit_t, snow, tsurf, grid_sigma0(*read_cs2_sigma0(cfg["cs2_folder"]), lat, lon))
    m = inp["mask"]
    syn, eps_re, eps_im = rf_synergy(rf_eps, rf_sit, inp["z"], inp["tice"], inp["sice"], inp["tb"], inp["snow_flag"])
    prods = {"AWI/ESA": sit_smos[m], "RF-synergy": syn}
    if rf_std is not None:
        prods["RF-standard"] = rf_standard(rf_std, inp["tb"], inp["tice"], inp["sice"], inp["snow_flag"])
    covs = dict(zip(COVARIATES, (eps_re, eps_im, inp["z"], inp["tice"], inp["sice"])))
    pts = np.column_stack((lat[m], lon[m]))
    frames = []
    for inst, c in smosice_cells(cfg["gridded_dir"], lat, lon).items():
        q = np.column_stack((c.lat, c.lon))
        d = pd.DataFrame({"group": f"SMOSice {inst}", "day": cfg["day"], "lat": c.lat, "lon": c.lon, "sit_insitu": c.sit_insitu})
        for name, v in {**prods, **covs}.items():
            d[name] = griddata(pts, v, q, method="linear")
        frames.append(d)
    points = pd.concat(frames, ignore_index=True)
    if cfg.get("cs3smos_dir"):
        day = dt.date.fromisoformat(cfg["day"])
        points = add_cs3smos(points, cfg["cs3smos_dir"], lambda r: day - dt.timedelta(days=3))
    return points
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# SIMS 2025
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def sims_grids(simsval_csv, polaris_csv, lat, lon):
    """SIMS thickness gridded per track and day onto the SMOS grid (linear interpolation in longitude/latitude);
    days with fewer than 3 points are skipped. Returns {date: grid}."""
    sv = pd.read_csv(simsval_csv)
    po = pd.read_csv(polaris_csv)

    def parse_date(s):
        for fmt in ("%m/%d/%Y", "%d/%m/%Y", "%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%d.%m.%Y"):
            try:
                return dt.datetime.strptime(s.strip(), fmt).date()
            except ValueError:
                continue
        return None

    sit_sv = np.where(sv["IceThickness"].values == "#", np.nan, sv["IceThickness"].values).astype(float)
    sit_po = np.where(po["IceThickness"].values == " ", np.nan, po["IceThickness"].values).astype(float)
    tracks = (pd.DataFrame({"lat": sv["Latitude_decimal"].values, "lon": sv["Longitude_decimal"].values, "sit": sit_sv,
                            "day": [parse_date(s[:10]) for s in sv["Time"].astype(str)]}).dropna(),
              pd.DataFrame({"lat": po["Latitude_decimal"].values, "lon": po["Longitude_decimal"].values, "sit": sit_po,
                            "day": [parse_date(str(s)) for s in po["Date"].astype(str)]}).dropna())
    grids = {}
    for df in tracks:
        for day, d in df.groupby("day"):
            if len(d) >= 3:
                grids[day] = griddata(np.column_stack((d["lon"], d["lat"])), d["sit"], (lon, lat), method="linear")
    return dict(sorted(grids.items()))


def date_in_name(f):
    m = re.search(r"(\d{8})", os.path.basename(f))
    return dt.datetime.strptime(m.group(1), "%Y%m%d").date()


def validate_sims(cfg, rf_eps, rf_sit, rf_std=None):
    """
    Table 2. cfg keys: simsval_csv, polaris_csv, smos_dir, topaz_dir, tsurf_dir (daily files), cs2_folder,
    cs3smos_dir (optional). One CS2 composite for the campaign; TOPAZ and T_surf regridded linearly; RF-synergy map
    3 x 3 median filtered, as in the paper; AWI/ESA and RF-standard at the cells without filtering.
    """
    daily = {k: {date_in_name(f): os.path.join(cfg[k], f) for f in os.listdir(cfg[k]) if f.endswith(".nc")}
             for k in ("smos_dir", "topaz_dir", "tsurf_dir")}
    lat, lon = read_smos(next(iter(daily["smos_dir"].values())))[:2]
    sig0 = grid_sigma0(*read_cs2_sigma0(cfg["cs2_folder"]), lat, lon)
    frames = []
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
        syn, eps_re, eps_im = rf_synergy(rf_eps, rf_sit, inp["z"], inp["tice"], inp["sice"], inp["tb"], inp["snow_flag"])
        d = pd.DataFrame({"group": "SIMS", "day": day.isoformat(), "lat": lat[r, c], "lon": lon[r, c], "sit_insitu": grid[r, c],
                          "AWI/ESA": sit_smos[r, c], "RF-synergy": to_map(inp["mask"], syn, median=True)[r, c]})
        for name, v in zip(COVARIATES, (eps_re, eps_im, inp["z"], inp["tice"], inp["sice"])):      # unfiltered, at the cells
            g = np.full(SMOS_SHAPE, np.nan)
            g[inp["mask"]] = v
            d[name] = g[r, c]
        if rf_std is not None:
            std = rf_standard(rf_std, inp["tb"], inp["tice"], inp["sice"], inp["snow_flag"])
            d["RF-standard"] = to_map(inp["mask"], std)[r, c]
        frames.append(d)
    points = pd.concat(frames, ignore_index=True)
    if cfg.get("cs3smos_dir"):
        points = add_cs3smos(points, cfg["cs3smos_dir"], lambda row: dt.date.fromisoformat(row["day"]) - dt.timedelta(days=3))
    return points
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# BGEP moorings
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def bgep_insitu(dailyn_file):
    """Daily ice thickness (m) from a BGEP daily draft file (second column: daily mean draft), 1.136 x draft.
    The file is expected to start on 15 October (row 0)."""
    with open(dailyn_file) as fh:
        draft = np.array([line.split(",")[1] for line in fh if line.strip()], dtype=float)
    return draft * DRAFT_TO_THICKNESS


def vertex_weights(lat_grid, lon_grid, lat, lon):
    """The 3 SMOS pixels around a point (Delaunay triangulation in longitude/latitude) and its barycentric weights."""
    tri = Delaunay(np.column_stack((np.ravel(lon_grid), np.ravel(lat_grid))))
    p = np.array([lon, lat])
    s = int(tri.find_simplex(p[None, :])[0])
    b = tri.transform[s, :2] @ (p - tri.transform[s, 2])
    return tri.simplices[s], np.append(b, 1 - b.sum())


def record_index(times, day):
    """Index of the record of a given date on a netCDF time axis."""
    dates = [dt.date(t.year, t.month, t.day) for t in nc.num2date(times[:], times.units)]
    return dates.index(day)


def validate_bgep_autumn(cfg, year, rf_eps, rf_sit, rf_std=None):
    """
    One autumn of Table 3. cfg keys (per year in cfg['years'][year]): smos_dir, sic_dir, topaz_file, tsurf_file,
    cs2_folders (5 folders: 15-31 Oct, 1-15 Nov, 16-30 Nov, 1-15 Dec, 16-31 Dec), dailyn ({mooring: file}),
    moorings ({mooring: [lat, lon]}); and cfg['index_dir']. Every input is paired with the SMOS day by date.
    The value at a mooring is the barycentric combination of the 3 surrounding SMOS pixels (0 outside the domain).
    """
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
    rows = []
    for day in sorted(d for d in smos if oct15 <= d <= dt.date(int(year), 12, 31)):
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
        for m, (pix, wts) in vert.items():
            pos = np.searchsorted(flat, pix)
            inside = (pos < len(flat)) & (flat[np.minimum(pos, len(flat) - 1)] == pix)
            sel = pos[inside]
            args = (inp["tice"][sel], inp["sice"][sel], inp["tb"][sel], inp["snow_flag"][sel])
            syn = np.zeros(3)
            syn[inside] = rf_synergy(rf_eps, rf_sit, inp["z"][sel], *args)[0] if sel.size else []
            row = {"year": str(year), "mooring": m, "date": day.isoformat(), "lat": y["moorings"][m][0], "lon": y["moorings"][m][1],
                   "sit_insitu": insitu[m][k] if k < len(insitu[m]) else np.nan,
                   "AWI/ESA": float(wts @ sit_smos.ravel()[pix]), "RF-synergy": float(wts @ syn)}
            if rf_std is not None:
                std = np.zeros(3)
                std[inside] = rf_standard(rf_std, args[2], args[0], args[1], args[3]) if sel.size else []
                row["RF-standard"] = float(wts @ std)
            rows.append(row)
    ds_topaz.close()
    ds_tsurf.close()
    points = pd.DataFrame(rows)
    points = points[points.sit_insitu < SIT_MAX_BGEP].reset_index(drop=True)
    points["group"] = "BGEP-" + points.mooring.str.upper()
    if cfg.get("cs3smos_dir"):
        def week_start(row):
            d = dt.date.fromisoformat(row["date"])
            return oct15 + dt.timedelta(days=7 * ((d - oct15).days // 7))
        points = add_cs3smos(points, cfg["cs3smos_dir"], week_start, no_sea_ice_zero=True)
    return points


def validate_bgep(cfg, rf_eps, rf_sit, rf_std=None):
    """Table 3: all autumns of cfg['years'], pooled per mooring."""
    pts = [validate_bgep_autumn(cfg, year, rf_eps, rf_sit, rf_std) for year in cfg["years"]]
    return pd.concat(pts, ignore_index=True).sort_values(["mooring", "year", "date"], kind="stable").reset_index(drop=True)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def main(config_file):
    import yaml
    with open(config_file) as fh:
        cfg = yaml.safe_load(fh)
    out = cfg.get("output_dir", ".")
    os.makedirs(out, exist_ok=True)
    rf_eps, rf_sit = joblib.load(cfg["rf_eps"]), joblib.load(cfg["rf_sit"])
    rf_std = joblib.load(cfg["rf_standard"]) if cfg.get("rf_standard") else None
    for name, fn in (("smosice", validate_smosice), ("sims", validate_sims), ("bgep", validate_bgep)):
        if name not in cfg:
            continue
        sub = {**cfg[name], "cs3smos_dir": cfg[name].get("cs3smos_dir", cfg.get("cs3smos_dir")),
               "index_dir": cfg[name].get("index_dir", cfg.get("index_dir"))}
        points = fn(sub, rf_eps, rf_sit, rf_std)
        points.to_csv(os.path.join(out, f"points_{name}.csv"), index=False)
        t = table(points)
        t.to_csv(os.path.join(out, f"table_{name}.csv"), index=False)
        print(f"\n{name}\n" + t.round(2).to_string(index=False), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
