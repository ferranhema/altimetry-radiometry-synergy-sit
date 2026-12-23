#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Map style of the paper figures and the multiyear-ice hatching (EUMETSAT OSI SAF OSI-403-c ice type), shared by maps.py
and the Discussion scripts (discussion/leads.py, discussion/drift.py).

Set matplotlib.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH before drawing, as for the figures of the paper.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import os

import netCDF4 as nc
import numpy as np

HATCH_LINEWIDTH = 0.4           # matplotlib hatch line width of the multiyear-ice hatching in the paper figures
OSI_PROJ = "+proj=stere +a=6378273 +b=6356889.44891 +lat_0=90 +lat_ts=70 +lon_0=-45"   # OSI SAF 10 km polar grid
MYI_MAX_KM = 10.0               # nearest OSI-403 cell within one grid spacing
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def map_crs():
    import cartopy.crs as ccrs
    return ccrs.NorthPolarStereo(central_longitude=0), ccrs.PlateCarree()


def map_axes(fig, pos):
    """North polar stereographic axes (central meridian 0), 60-90 N, grey land, 50 m coastline."""
    import cartopy.feature as cfeature
    crs, pc = map_crs()
    ax = fig.add_subplot(*pos, projection=crs)
    ax.set_extent([-180, 180, 60, 90], crs=pc)
    ax.add_feature(cfeature.LAND, facecolor="lightgray", edgecolor="black", zorder=2, linewidth=0.3)
    ax.add_feature(cfeature.OCEAN, facecolor="#ffffff", zorder=0)
    ax.coastlines(resolution="50m", linewidth=0.5, color="black", zorder=3)
    ax.gridlines(draw_labels=False, linewidth=0.3, color="gray", alpha=0.4, linestyle="--", zorder=4)
    return ax
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Multiyear ice
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def icetype_file(icetype_dir, day):
    """OSI-403 ice type file of a day (ice_type_nh_polstere-100_multi_YYYYMMDD1200.nc), in icetype_dir or icetype_dir/YYYY."""
    name = f"ice_type_nh_polstere-100_multi_{day:%Y%m%d}1200.nc"
    for p in (os.path.join(icetype_dir, name), os.path.join(icetype_dir, f"{day:%Y}", name)):
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"{name} not found in {icetype_dir}")


def myi_on_grid(path, lat, lon):
    """Multiyear-ice flag (OSI-403 ice_type == 3) on a grid: nearest OSI-403 cell (its own projection) within 10 km."""
    import pyproj
    from scipy.spatial import cKDTree
    with nc.Dataset(path) as ds:
        xc, yc = np.asarray(ds["xc"][:], float), np.asarray(ds["yc"][:], float)
        it = np.ma.filled(ds["ice_type"][0], -9)
    X, Y = np.meshgrid(xc, yc)
    x, y = pyproj.Proj(OSI_PROJ)(lon, lat)
    d, j = cKDTree(np.column_stack((X.ravel(), Y.ravel()))).query(np.column_stack((np.ravel(x) / 1000, np.ravel(y) / 1000)))
    return ((it.ravel()[j] == 3) & (d < MYI_MAX_KM)).reshape(np.shape(lat))


def myi_hatch(ax, myi, lat, lon, valid):
    """Hatches multiyear ice where the panel shows data (drawn in map coordinates to avoid dateline artefacts)."""
    crs, pc = map_crs()
    p = crs.transform_points(pc, np.asarray(lon, float), np.asarray(lat, float))
    field = (myi & valid).astype(float)
    ax.contourf(p[..., 0], p[..., 1], field, levels=[0.5, 1.5], hatches=["////"], colors="none", transform=crs, zorder=1.5)
    ax.contour(p[..., 0], p[..., 1], field, levels=[0.5], colors="k", linewidths=0.3, transform=crs, zorder=1.6)


def myi_patch():
    """Legend entry of the multiyear-ice hatching."""
    from matplotlib.patches import Patch
    return Patch(facecolor="none", edgecolor="k", hatch="////", label="Multiyear ice (OSI-403)")


def hatch_legend(fig, fontsize=13, anchor=(0.5, -0.02), **kw):
    """Figure legend with the multiyear-ice entry, centred below the panels."""
    fig.legend(handles=[myi_patch()], loc="lower center", ncol=1, fontsize=fontsize, frameon=False, bbox_to_anchor=anchor, **kw)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
