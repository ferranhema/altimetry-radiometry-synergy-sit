#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Maps of 7 December 2019 (Figs 10, 14 and 22 of the paper).

The scene is built with the validation chain (retrieval.py): CS2 composite of 1-15 December 2019, auxiliary inputs
paired with the SMOS day by date and regridded with the index files, domain TB >= 0, SMOS SIT >= 0, SIC > 0 and the
latitude-longitude limits, no median filter. RF-synergy and RF-standard are the deterministic predictions; their
uncertainties come from the Monte Carlo of uncertainty.py (K = 100 draws, scene covariance, both stages for RF-synergy).
CS3SMOS (weekly, 4-10 December 2019) is put on the SMOS grid by nearest neighbour (at most 12.5 km); its uncertainty is
the product's sea_ice_thickness_uncertainty. Multiyear ice (OSI-403, ice_type 3) is hatched on the maps.

    Fig. 10  2 x 5: AWI/ESA, RF-standard, CS3SMOS and RF-synergy SIT, SMOS TB; scaled CS2 backscatter, eps', eps'', T, S
    Fig. 14  OSI-403 ice type and OSI-401 ice concentration (linear interpolation), where the SMOS SIT is above 0
    Fig. 22  4 x 2: SIT and uncertainty of AWI/ESA, RF-standard, CS3SMOS and RF-synergy

Usage:
    python maps.py config.yaml          (top-level keys rf_eps, rf_sit, rf_standard, index_dir, output_dir; section maps)

Section maps: day (2019-12-07), smos_file, sic_file, topaz_file, tsurf_file (files that contain the day), cs2_folder
(L2 files of 1-15 December 2019), cs3smos_file, icetype_file (OSI-403), iceconc_file (OSI-401), n_draws (100), seed,
cs2_drop_fill (default true: CS2 records with fill values removed, as for the maps of the paper; see read_cs2_sigma0).
Writes fig10_vars_maps.png, fig14_ice_type_conc_maps.png, fig22_uncertainty.png and maps_summary.txt.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import datetime as dt
import os
import sys

import joblib
import netCDF4 as nc
import numpy as np

from map_style import HATCH_LINEWIDTH, hatch_legend, map_axes, myi_hatch, myi_on_grid  # type: ignore
from retrieval import (grid_sigma0, read_cs2_sigma0, read_smos, regrid_linear, regrid_nearest, rf_standard,  # type: ignore
                       rf_synergy, scene_inputs)
from uncertainty import monte_carlo_rf_standard, monte_carlo_rf_synergy  # type: ignore
from validation import record_index  # type: ignore
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
R_EARTH_KM = 6371.0
CS3SMOS_MAX_KM = 12.5           # nearest CS3SMOS cell within one grid spacing
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Scene
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def scene(cfg, index_dir):
    """Inputs of the day on the SMOS grid and the domain mask (validation chain, as for BGEP)."""
    day = dt.date.fromisoformat(str(cfg["day"]))
    lat, lon, tb, sit_smos = read_smos(cfg["smos_file"])
    with nc.Dataset(cfg["smos_file"]) as ds:
        unc_smos = np.array(ds["ice_thickness_uncertainty"][0])
    with nc.Dataset(cfg["sic_file"]) as ds:
        sic = regrid_nearest(np.array(ds["ice_conc"][0]), os.path.join(index_dir, "indexs_sic.csv"), "sic")
    with nc.Dataset(cfg["topaz_file"]) as ds:
        t = record_index(ds["time"], day)
        sss, sit_t, snow = (regrid_nearest(np.array(v), os.path.join(index_dir, "indexs_topaz.csv"), "topaz")
                            for v in (ds["so"][t, 0], ds["sithick"][t], ds["sisnthick"][t]))
    with nc.Dataset(cfg["tsurf_file"]) as ds:
        tsurf = regrid_nearest(np.array(ds["analysed_st"][record_index(ds["time"], day)]),
                               os.path.join(index_dir, "indexs_tsurf.csv"), "tsurf")
    sig0 = grid_sigma0(*read_cs2_sigma0(cfg["cs2_folder"], drop_fill=bool(cfg.get("cs2_drop_fill", True))), lat, lon)
    inp = scene_inputs(tb, sit_smos, lat, lon, sss, sit_t, snow, tsurf, sig0, sic)
    inp.update(lat=lat, lon=lon, sit_smos=sit_smos, unc_smos=unc_smos)
    return inp


def on_grid(mask, values):
    a = np.full(mask.shape, np.nan)
    a[mask] = values
    return a


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]


def cs3smos_on_grid(path, lat, lon):
    """CS3SMOS thickness and uncertainty at the nearest valid cell (great-circle chord, at most 12.5 km), NaN beyond."""
    from scipy.spatial import cKDTree
    with nc.Dataset(path) as ds:
        slat, slon = np.array(ds["lat"][:]), np.array(ds["lon"][:])
        sit = np.ma.filled(ds["sea_ice_thickness"][0].astype(float), np.nan)
        unc = np.ma.filled(ds["sea_ice_thickness_uncertainty"][0].astype(float), np.nan)
    ok = np.isfinite(sit)
    dist, j = cKDTree(xyz(slat[ok], slon[ok])).query(xyz(lat.ravel(), lon.ravel()))
    far = dist * R_EARTH_KM > CS3SMOS_MAX_KM
    s, u = sit[ok][j], unc[ok][j]
    s[far], u[far] = np.nan, np.nan
    return s.reshape(lat.shape), u.reshape(lat.shape)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Figures
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def fig10(path, lat, lon, sit, var, myi):
    """sit: {product: 2-D SIT, masked}; var: {name: 2-D field, masked}."""
    import cmocean as cmo
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    import cartopy.crs as ccrs
    r = lambda a, b, d: list(np.round(np.arange(a, b + d / 2, d), 2))
    panels = [(sit["AWI/ESA"], cmo.cm.ice, 0, 1, r(0, 1, 0.2), "AWI/ESA SIT (m)"),
              (sit["RF-standard"], cmo.cm.ice, 0, 1, r(0, 1, 0.2), "RF-standard SIT (m)"),
              (sit["CS3SMOS"], cmo.cm.ice, 0, 1, r(0, 1, 0.2), "CS3SMOS SIT (m)"),
              (sit["RF-synergy"], cmo.cm.ice, 0, 1, r(0, 1, 0.2), "RF-synergy SIT (m)"),
              (var["tb"], cmo.cm.thermal, 200, 280, r(200, 280, 10), "SMOS TB (K)"),
              (var["z"], "viridis", -1, 3.4, r(-1, 3, 0.5), "Scaled CS2 backscatter $\\sigma^0$"),
              (var["eps_real"], cmo.cm.thermal, 3.5, 5.0, r(3.6, 5.0, 0.2), "Permittivity, real part $\\epsilon'$"),
              (var["eps_imag"], cmo.cm.thermal, 0, 1, r(0, 1, 0.2), "Permittivity, imaginary part $\\epsilon''$"),
              (var["tice"], "coolwarm", -20, -2, r(-20, -2, 2), "Sea ice temperature (°C)"),
              (var["sice"], cmo.cm.haline, 3, 15, r(3, 15, 2), "Sea ice salinity")]
    W, CELL, S, GAP, BOT = 35.0, 7.0, 5.1, 0.3, 0.9          # layout in inches: map S x S, colourbar to its right
    H = BOT + 2 * S + GAP + 0.1
    fig = plt.figure(figsize=(W, H), dpi=300)
    for i, (field, cmap, lo, hi, ticks, label) in enumerate(panels):
        row, col = divmod(i, 5)
        x0, y0 = col * CELL + 0.1, BOT + (1 - row) * (S + GAP)
        ax = map_axes(fig, (2, 5, i + 1))
        ax.set_position([x0 / W, y0 / H, S / W, S / H])
        m = ax.pcolormesh(lon, lat, field, transform=ccrs.PlateCarree(), cmap=cmap, vmin=lo, vmax=hi, shading="auto", zorder=1)
        myi_hatch(ax, myi, lat, lon, ~np.ma.getmaskarray(field))
        cax = fig.add_axes([(x0 + S + 0.15) / W, y0 / H, 0.28 / W, S / H])
        cb = fig.colorbar(m, cax=cax, ticks=ticks, format=FuncFormatter(lambda t, _: f"{t:g}".replace("-", "−")))
        cb.ax.tick_params(labelsize=22, length=8, width=1.5)
        cb.set_label(label, fontsize=24, labelpad=8)
    hatch_legend(fig, fontsize=24, anchor=(0.5, 0.0), handlelength=2.5, handleheight=1.2)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig14(path, lat, lon, ice_type, ice_conc, mask):
    """Ice type and concentration maps as published, with the product names of the text (OSI-403-c, OSI-401-b)."""
    import cmocean as cmo
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    fig = plt.figure(figsize=(12, 5))
    axes = []
    for k in (1, 2):
        ax = plt.subplot(1, 2, k, projection=ccrs.NorthPolarStereo(central_longitude=0))
        ax.set_extent([-180, 180, 60, 90], crs=ccrs.PlateCarree())
        ax.coastlines(resolution="50m", linewidth=0.5, color="black")
        ax.gridlines(draw_labels=False, linewidth=0.3, color="gray", alpha=0.4, linestyle="--")
        ax.add_feature(cfeature.LAND, facecolor="lightgray", edgecolor="black", linewidth=0.3)
        axes.append(ax)
    it = np.ma.masked_where((ice_type == 0) | (ice_type < 0) | ~mask, ice_type)
    im1 = axes[0].pcolormesh(lon, lat, it, transform=ccrs.PlateCarree(), shading="auto", vmin=0.5, vmax=4.5,
                             cmap=ListedColormap(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]))
    cb1 = plt.colorbar(im1, ax=axes[0])
    cb1.set_ticks([1, 2, 3, 4])
    cb1.set_ticklabels(["No Ice/Very Open Ice", "First Year Ice", "Multi-Year Ice", "Ambiguous"])
    cb1.ax.tick_params(labelsize=10)
    cb1.set_label("OSI-403-c: Sea Ice Type", fontsize=14)
    ic = np.ma.masked_where((ice_conc == 0) | (ice_conc < 0) | ~mask, ice_conc)
    im2 = axes[1].pcolormesh(lon, lat, ic, transform=ccrs.PlateCarree(), cmap=cmo.cm.ice, vmin=0, vmax=100, shading="auto")
    cb2 = plt.colorbar(im2, ax=axes[1])
    cb2.ax.tick_params(labelsize=14)
    cb2.set_label("OSI-401-b: Sea Ice Concentration (%)", fontsize=14)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig22(path, lat, lon, rows, myi):
    """rows: list of (product, SIT, uncertainty, how the uncertainty is obtained), all masked."""
    import cmocean as cmo
    import matplotlib.pyplot as plt
    import cartopy.crs as ccrs
    fig = plt.figure(figsize=(14, 21), dpi=300)
    for r, (name, sit, sig, how) in enumerate(rows):
        for c, (field, cmap, label) in enumerate(((sit, cmo.cm.ice, f"{name} SIT (m)"),
                                                  (sig, cmo.cm.thermal, f"{name} uncertainty (m)\n({how})"))):
            ax = map_axes(fig, (4, 2, 2 * r + c + 1))
            m = ax.pcolormesh(lon, lat, field, transform=ccrs.PlateCarree(), cmap=cmap, vmin=0, vmax=1, shading="auto", zorder=1)
            myi_hatch(ax, myi, lat, lon, ~np.ma.getmaskarray(field))
            fig.colorbar(m, ax=ax, fraction=0.046, pad=0.04).set_label(label, fontsize=12)
    hatch_legend(fig)
    fig.tight_layout(w_pad=4)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
# Main
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def main(config_file):
    import matplotlib
    import yaml
    matplotlib.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH
    with open(config_file) as fh:
        cfg = yaml.safe_load(fh)
    c = cfg["maps"]
    out = cfg.get("output_dir", ".")
    os.makedirs(out, exist_ok=True)
    rf_eps, rf_sit, rf_std = (joblib.load(cfg[k]) for k in ("rf_eps", "rf_sit", "rf_standard"))
    n_draws, seed = int(c.get("n_draws", 100)), c.get("seed", 20191207)

    inp = scene(c, c.get("index_dir", cfg.get("index_dir")))
    lat, lon, mask = inp["lat"], inp["lon"], inp["mask"]
    x = (inp["tice"], inp["sice"], inp["tb"], inp["snow_flag"])
    syn, eps_re, eps_im = rf_synergy(rf_eps, rf_sit, inp["z"], *x)
    std = rf_standard(rf_std, inp["tb"], inp["tice"], inp["sice"], inp["snow_flag"])
    _, sig_syn = monte_carlo_rf_synergy(rf_eps, rf_sit, inp["z"], *x, n_draws=n_draws, seed=seed)
    _, sig_std = monte_carlo_rf_standard(rf_std, inp["tb"], inp["tice"], inp["sice"], inp["snow_flag"], n_draws=n_draws, seed=seed)
    sit_cs3, unc_cs3 = cs3smos_on_grid(c["cs3smos_file"], lat, lon)
    myi = myi_on_grid(c["icetype_file"], lat, lon)

    sit_awi = inp["sit_smos"].astype(float)
    ocean = (sit_awi <= 0.001) | np.isnan(sit_awi) | ~mask                      # outside the domain or open water
    msk = lambda a: np.ma.masked_where(ocean | ~np.isfinite(a) | (a <= 0), a)
    msk_u = lambda a, s: np.ma.masked_where(np.ma.getmaskarray(msk(s)) | ~np.isfinite(a), a)
    var = {k: np.ma.masked_where(ocean | ~np.isfinite(v), v) for k, v in
           (("tb", on_grid(mask, inp["tb"])), ("z", on_grid(mask, inp["z"])), ("eps_real", on_grid(mask, eps_re)),
            ("eps_imag", on_grid(mask, eps_im)), ("tice", on_grid(mask, inp["tice"])), ("sice", on_grid(mask, inp["sice"])))}
    g_syn, g_std = on_grid(mask, syn), on_grid(mask, std)
    g_sig_syn, g_sig_std = on_grid(mask, sig_syn), on_grid(mask, sig_std)
    unc_awi = inp["unc_smos"].astype(float)
    sit = {"AWI/ESA": msk(sit_awi), "RF-standard": msk(g_std), "CS3SMOS": msk(sit_cs3), "RF-synergy": msk(g_syn)}

    fig10(os.path.join(out, "fig10_vars_maps.png"), lat, lon, sit, var, myi)
    fig22(os.path.join(out, "fig22_uncertainty.png"), lat, lon,
          [("AWI/ESA", sit["AWI/ESA"], msk_u(unc_awi, sit_awi), "product uncertainty"),
           ("RF-standard", sit["RF-standard"], msk(g_sig_std), "Monte Carlo"),
           ("CS3SMOS", sit["CS3SMOS"], msk_u(unc_cs3, sit_cs3), "product uncertainty"),
           ("RF-synergy", sit["RF-synergy"], msk(g_sig_syn), "Monte Carlo, both stages")], myi)
    with nc.Dataset(c["icetype_file"]) as a, nc.Dataset(c["iceconc_file"]) as b:
        ice_type = regrid_linear(np.array(a["lat"][:]), np.array(a["lon"][:]), np.array(a["ice_type"][0]), lat, lon)
        ice_conc = regrid_linear(np.array(b["lat"][:]), np.array(b["lon"][:]), np.array(b["ice_conc"][0]), lat, lon)
    fig14(os.path.join(out, "fig14_ice_type_conc_maps.png"), lat, lon, ice_type, ice_conc, inp["sit_smos"] > 0)

    ice = mask & (sit_awi > 0.001)
    lines = [f"{c['day']}: {mask.sum()} domain pixels, {ice.sum()} with SMOS SIT > 0.001 m; Monte Carlo {n_draws} draws, seed {seed}"]
    for name, s in (("RF-standard", g_sig_std), ("RF-synergy", g_sig_syn)):
        p5, p50, p95 = np.percentile(s[ice], [5, 50, 95])
        lines.append(f"{name:12s} sigma median {p50:.3f} m (5-95 %: {p5:.3f}-{p95:.3f})")
    with open(os.path.join(out, "maps_summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1])
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
