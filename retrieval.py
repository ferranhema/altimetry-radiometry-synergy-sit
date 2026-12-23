#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
RF-synergy retrieval of thin sea ice thickness for one SMOS day.

Chain (Sects 2.2 and 4 of the paper):
    1. CryoSat-2 L2 backscatter (sig0_1_20_ku at the POCA location) over the chosen window.
    2. Linear (Delaunay) interpolation in latitude/longitude onto the SMOS EASE grid, gaps set to 0,
       2-D bilateral filter (diameter 9 pixels, sigmaColor 10, sigmaSpace 10), negative values set to 0.
    3. TOPAZ salinity, thickness and snow depth and DMI surface temperature on the SMOS grid
       (nearest-pixel indices from indexs_regrid.py), with the fill values of the paper.
    4. Retrieval domain: SMOS TB >= 0, SMOS SIT >= 0, outside Hudson Bay (optionally SIC > 0).
    5. Ice temperature T = ((T_surf - 273.15) - 1.8) / 2 in degC, ice salinity from sice_empirical.py.
    6. Backscatter standardized over the retrieval domain of the scene (zero mean, unit SD).
    7. RF-eps (backscatter, T in K, salinity) -> eps', eps''.
       RF-sit (TB, T in degC, salinity, snow flag, eps', eps'') -> thickness.

RF-eps was trained with the ice temperature in K (rf-eps_training.py) and RF-sit with the ice
temperature in degC (map_generation.py); rf_synergy() passes each model its own unit.

Usage:
    from retrieval import retrieve_day
    out = retrieve_day(cs2_folder, smos_file, topaz_file, tsurf_file, index_dir, "rf_ep_sig.joblib", "rf_ep_367m.joblib")
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import os

import cv2
import joblib
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator, griddata
from scipy.ndimage import median_filter
from sklearn.preprocessing import StandardScaler

from sice_empirical import sice_empirical  # type: ignore
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
SMOS_SHAPE = (896, 608)
RF_EPS_FEATURES = ["backscatter", "tice", "sice"]
RF_SIT_FEATURES = ["intensity", "temperature", "salinity", "snow presence", "epsilon real", "epsilon imaginary"]
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def read_cs2_sigma0(folder, drop_fill=False):
    """
    Reads every CryoSat-2 L2 netCDF file in a folder and returns the records with finite
    POCA latitude, longitude and backscatter.

    Args:
        folder: folder with the L2 files
        drop_fill: if True, values flagged by the _FillValue of the file (sig0 -32768) are removed. The default keeps
                   them, as the processing of the paper's tables did; the maps of 7 December 2019 (Figs 10 and 21)
                   were made with drop_fill=True.
    Returns:
        lat, lon, sig0 (1-D arrays, sig0 in dB)
    """
    read = (lambda v: np.ma.filled(v[:].astype(float), np.nan)) if drop_fill else np.array
    lats, lons, sig0s = [], [], []
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".nc"):
            continue
        with nc.Dataset(os.path.join(folder, f)) as ds:
            lat = read(ds["lat_poca_20_ku"])
            lon = read(ds["lon_poca_20_ku"])
            sig0 = read(ds["sig0_1_20_ku"])
        ok = np.isfinite(lat) & np.isfinite(lon) & np.isfinite(sig0)
        lats.append(lat[ok])
        lons.append(lon[ok])
        sig0s.append(sig0[ok])
    return np.concatenate(lats), np.concatenate(lons), np.concatenate(sig0s)


def grid_sigma0(lat, lon, sig0, lat_grid, lon_grid):
    """
    Interpolates CS2 backscatter onto a 2-D grid: linear (Delaunay) interpolation in latitude/longitude,
    gaps set to 0, 2-D bilateral filter (d=9, sigmaColor=10, sigmaSpace=10), negative values set to 0.
    """
    g = griddata(np.column_stack((lat, lon)), sig0, (lat_grid, lon_grid), method="linear")
    g = cv2.bilateralFilter(np.nan_to_num(g, nan=0).astype(np.float32), d=9, sigmaColor=10, sigmaSpace=10)
    return np.where(g < 0, 0, g)


def regrid_nearest(field, index_csv, key):
    """
    Puts a field on the SMOS grid with the nearest-pixel indices written by indexs_regrid.py.
    key is 'topaz', 'tsurf' or 'sic' (column 'myid_<key>' of the index file).
    """
    df_index = pd.read_csv(index_csv, index_col=0)
    df_index["value"] = np.reshape(field, -1)
    df_smos = pd.DataFrame({f"myid_{key}": np.arange(SMOS_SHAPE[0] * SMOS_SHAPE[1])})
    df = pd.merge_asof(df_smos, df_index.sort_values(f"myid_{key}"), on=[f"myid_{key}"])
    return df["value"].to_numpy().reshape(SMOS_SHAPE)


def fill_auxiliary(sss, sit_topaz, snow, tsurf):
    """Fill values of the paper: where TOPAZ thickness is missing or negative, salinity 33 and
    thickness 0.1 m; missing or negative snow depth 0; surface temperature missing or < 200 K, 250 K.
    The input precision is kept (float32 for the netCDF products), as in the processing of the paper."""
    sss, sit_topaz, snow, tsurf = (np.array(a, copy=True) for a in (sss, sit_topaz, snow, tsurf))
    bad = (sit_topaz < 0) | np.isnan(sit_topaz)
    sss[bad] = 33
    sit_topaz[bad] = 0.1
    snow[(snow < 0) | np.isnan(snow)] = 0
    tsurf[(tsurf < 200) | np.isnan(tsurf)] = 250
    return sss, sit_topaz, snow, tsurf


def domain_mask(tb, sit_smos, lat, lon, sic=None):
    """Retrieval domain: SMOS TB >= 0 and SMOS SIT >= 0, excluding Hudson Bay (latitude <= 58 N between
    100 W and 70 W); optionally SIC > 0."""
    m = (tb >= 0) & (sit_smos >= 0) & ((lat > 58) | ((lon < -100) | (lon > -70)))
    if sic is not None:
        m &= sic > 0
    return m


def ice_temperature(tsurf):
    """Ice temperature (degC) from the surface temperature (K): mean of the surface and the freezing point (-1.8 degC)."""
    return ((tsurf - 273.15) - 1.8) / 2


def standardize_sigma0(sig0_domain):
    """Standardizes the backscatter over the retrieval domain of one scene (zero mean, unit SD)."""
    return StandardScaler().fit_transform(np.asarray(sig0_domain, dtype=float).reshape(-1, 1))[:, 0]


def rf_synergy(rf_eps, rf_sit, z, tice, sice, tb, snow_flag):
    """
    RF-eps then RF-sit for a set of pixels.

    Args:
        z: standardized backscatter
        tice: ice temperature in degC (passed to RF-eps in K)
        sice: ice salinity
        tb: SMOS brightness temperature (K)
        snow_flag: 1 where snow depth > 0, else 0
    Returns:
        sit (m), eps_real, eps_imag
    """
    x_eps = pd.DataFrame({"backscatter": z, "tice": np.asarray(tice) + 273.15, "sice": sice})[RF_EPS_FEATURES]
    eps = rf_eps.predict(x_eps)
    x_sit = pd.DataFrame(np.column_stack([tb, tice, sice, snow_flag, eps[:, 0], eps[:, 1]]), columns=RF_SIT_FEATURES)
    return rf_sit.predict(x_sit), eps[:, 0], eps[:, 1]


def regrid_linear(lat_src, lon_src, field, lat_smos, lon_smos):
    """
    Puts a field on the SMOS grid by linear interpolation: on the regular latitude/longitude axes when lat_src and
    lon_src are 1-D, otherwise by Delaunay interpolation in longitude/latitude (used for SIMS and the maps).
    """
    if np.ndim(lat_src) == 1 and np.ndim(lon_src) == 1:
        f = RegularGridInterpolator((lat_src, lon_src), field, bounds_error=False, fill_value=np.nan)
        return f(np.column_stack((lat_smos.ravel(), lon_smos.ravel()))).reshape(lat_smos.shape)
    pts = np.column_stack((np.ravel(lon_src), np.ravel(lat_src)))
    return griddata(pts, np.ravel(field), (lon_smos, lat_smos), method="linear")


def read_smos(smos_file):
    """SMOS L3 file: latitude, longitude, TB and sea_ice_thickness (-999 where not retrieved)."""
    with nc.Dataset(smos_file) as ds:
        return (np.array(ds["latitude"][:]), np.array(ds["longitude"][:]),
                np.array(ds["TB"][0]), np.array(ds["sea_ice_thickness"][0]))


def read_topaz(topaz_file, time_index=0):
    """TOPAZ salinity (top level), thickness and snow depth at one time index, with the file coordinates."""
    with nc.Dataset(topaz_file) as ds:
        return (np.array(ds["latitude"][:]), np.array(ds["longitude"][:]), np.array(ds["so"][time_index, 0]),
                np.array(ds["sithick"][time_index]), np.array(ds["sisnthick"][time_index]))


def read_tsurf(tsurf_file, time_index=0):
    """DMI OI surface temperature (K) at one time index, with the file coordinates."""
    with nc.Dataset(tsurf_file) as ds:
        lat = np.array(ds["lat"][:]) if "lat" in ds.variables else np.array(ds["latitude"][:])
        lon = np.array(ds["lon"][:]) if "lon" in ds.variables else np.array(ds["longitude"][:])
        return lat, lon, np.array(ds["analysed_st"][time_index])


def scene_inputs(tb, sit_smos, lat, lon, sss, sit_topaz, snow, tsurf, sig0_grid, sic=None):
    """
    Inputs of the two forests at the domain pixels of one scene (all arrays on the SMOS grid).

    Returns:
        dict: mask (2-D), and at the domain pixels z (standardized backscatter), tice (degC), sice, tb, snow_flag
    """
    sss, sit_topaz, snow, tsurf = fill_auxiliary(sss, sit_topaz, snow, tsurf)
    m = domain_mask(tb, sit_smos, lat, lon, sic)
    return {"mask": m, "z": standardize_sigma0(sig0_grid[m]), "tice": ice_temperature(tsurf[m]),
            "sice": sice_empirical(sss[m], sit_topaz[m]), "tb": tb[m], "snow_flag": np.where(snow[m] > 0, 1, 0)}


def rf_standard(rf_std, tb, tice, sice, snow_flag):
    """RF-standard (SMOS-only reference forest: TB, T in degC, salinity, snow flag)."""
    return rf_std.predict(np.column_stack([tb, tice, sice, snow_flag]))


def to_map(mask, values, median=False):
    """Domain values on the SMOS grid (0 outside the domain), optionally 3 x 3 median filtered."""
    a = np.zeros(mask.shape)
    a[mask] = values
    return median_filter(a, size=3) if median else a


def retrieve_scene(inputs, rf_eps, rf_sit, median=False):
    """RF-synergy maps for one scene from the output of scene_inputs(): sit, eps_real, eps_imag (0 outside the domain)."""
    sit, eps_re, eps_im = rf_synergy(rf_eps, rf_sit, inputs["z"], inputs["tice"], inputs["sice"], inputs["tb"],
                                     inputs["snow_flag"])
    return {name: to_map(inputs["mask"], v, median) for name, v in (("sit", sit), ("eps_real", eps_re), ("eps_imag", eps_im))}


def retrieve_day(cs2_folder, smos_file, topaz_file, tsurf_file, index_dir, rf_eps, rf_sit,
                 topaz_time=0, tsurf_time=0, sic=None, median=False, regrid="nearest"):
    """
    RF-synergy thickness map for one SMOS day.

    Args:
        cs2_folder: folder with the CS2 L2 files of the window used for this day
        smos_file: SMOS L3 file (variables TB, sea_ice_thickness, latitude, longitude)
        topaz_file: TOPAZ file (so, sithick, sisnthick); topaz_time is its time index
        tsurf_file: DMI OI surface temperature file (analysed_st); tsurf_time is its time index
        index_dir: folder with indexs_topaz.csv and indexs_tsurf.csv (indexs_regrid.py); used if regrid='nearest'
        rf_eps, rf_sit: fitted models or paths to their joblib files
        sic: optional SIC map on the SMOS grid; if given, the domain also requires SIC > 0
        median: apply a 3 x 3 median filter to the output maps (as for the maps in the paper)
        regrid: 'nearest' (index files, SMOSice and BGEP in the paper) or 'linear' (SIMS and maps)
    Returns:
        dict of 2-D arrays: sit, eps_real, eps_imag (0 outside the domain), mask, lat, lon
    """
    rf_eps = joblib.load(rf_eps) if isinstance(rf_eps, (str, os.PathLike)) else rf_eps
    rf_sit = joblib.load(rf_sit) if isinstance(rf_sit, (str, os.PathLike)) else rf_sit
    lat, lon, tb, sit_smos = read_smos(smos_file)
    lat_t, lon_t, sss, sit_topaz, snow = read_topaz(topaz_file, topaz_time)
    lat_s, lon_s, tsurf = read_tsurf(tsurf_file, tsurf_time)
    if regrid == "nearest":
        idx_topaz = os.path.join(index_dir, "indexs_topaz.csv")
        sss, sit_topaz, snow = (regrid_nearest(f, idx_topaz, "topaz") for f in (sss, sit_topaz, snow))
        tsurf = regrid_nearest(tsurf, os.path.join(index_dir, "indexs_tsurf.csv"), "tsurf")
    else:
        sss, sit_topaz, snow = (regrid_linear(lat_t, lon_t, f, lat, lon) for f in (sss, sit_topaz, snow))
        tsurf = regrid_linear(lat_s, lon_s, tsurf, lat, lon)
    sig0 = grid_sigma0(*read_cs2_sigma0(cs2_folder), lat, lon)
    inputs = scene_inputs(tb, sit_smos, lat, lon, sss, sit_topaz, snow, tsurf, sig0, sic)
    out = retrieve_scene(inputs, rf_eps, rf_sit, median)
    out.update(mask=inputs["mask"], lat=lat, lon=lon)
    return out
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
