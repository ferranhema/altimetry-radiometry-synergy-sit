#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Helpers shared by the Discussion scripts: configuration, CryoSat-2 L2 records with extra fields, and the map style and
multiyear-ice hatching of map_style.py (EUMETSAT OSI SAF OSI-403-c ice type) with the ice type file found by date.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import os
import sys

import netCDF4 as nc
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

import map_style  # noqa: E402
from map_style import HATCH_LINEWIDTH, icetype_file, map_axes, map_crs, myi_hatch, myi_patch  # noqa: E402,F401
from validation import record_index as _record_index  # noqa: E402
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def load_config(config_file):
    import yaml
    with open(config_file) as fh:
        cfg = yaml.safe_load(fh)
    os.makedirs(cfg.get("output_dir", "."), exist_ok=True)
    return cfg


def record_index(ds, day):
    """Index of the record of a given date on the time axis of an open netCDF dataset."""
    return _record_index(ds["time"], day)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# CryoSat-2 L2 records
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def read_cs2_records(folder, mask_fill=False, time=False):
    """
    CryoSat-2 L2 records of a folder (sorted file names) with finite POCA latitude, longitude and backscatter, the
    ESA L2 lead flag (height_sea_ice_lead_20_ku filled) and optionally the record time (s since 2000-01-01).

    mask_fill=False reads the variables as the retrieval chain does (values as stored, so records whose backscatter is a
    fill value are kept, as in retrieval.read_cs2_sigma0); mask_fill=True sets masked values to NaN and drops them.
    """
    cols = {k: [] for k in ("lat", "lon", "sig0", "lead", "t")}
    for f in sorted(os.listdir(folder)):
        if not f.endswith(".nc"):
            continue
        with nc.Dataset(os.path.join(folder, f)) as ds:
            if mask_fill:
                la, lo, s = (np.ma.filled(ds[v][:].astype(float), np.nan) for v in ("lat_poca_20_ku", "lon_poca_20_ku", "sig0_1_20_ku"))
            else:
                la, lo, s = (np.array(ds[v]) for v in ("lat_poca_20_ku", "lon_poca_20_ku", "sig0_1_20_ku"))
            h = ds["height_sea_ice_lead_20_ku"][:]
            lead = ~np.ma.getmaskarray(h) & np.isfinite(np.ma.filled(h.astype(float), np.nan))
            t = np.ma.filled(ds["time_20_ku"][:].astype(float), np.nan) if time else None
        ok = np.isfinite(la) & np.isfinite(lo) & np.isfinite(s)
        for k, v in (("lat", la), ("lon", lo), ("sig0", s), ("lead", lead), ("t", t)):
            if v is not None:
                cols[k].append(v[ok])
    rec = {k: np.concatenate(v) for k, v in cols.items() if v}
    rec["lead"] = rec["lead"].astype(bool)
    return rec
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Multiyear ice of a day
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def myi_on_grid(icetype_dir, day, lat, lon):
    """Multiyear-ice flag on a grid from the OSI-403 file of a day (see map_style.myi_on_grid)."""
    return map_style.myi_on_grid(icetype_file(icetype_dir, day), lat, lon)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
