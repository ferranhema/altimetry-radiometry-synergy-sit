#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Temporal mismatch under observed ice drift (Sect. 6.5, Figs 20 and 21 of the paper).

Target: 15 December 2019 12:00 UTC, the last day of the 1-15 December CS2 window. Each CS2 record of the window is
moved from its acquisition time (time_20_ku) to the target along the daily EUMETSAT OSI SAF OSI-405-c drift fields:
the velocity on calendar day D is the 48 h displacement of the file starting on D-1 12:00 (centred on D 12:00) divided
by 2 days, interpolated linearly in the polar stereographic grid of the product; records after the target move
backwards. Where the product has no vector the record does not move on that day (counted in the summary).
Both composites (records as acquired and records advected) go through retrieval.py (gridding, filter, per-scene
standardization over the domain, RF-eps, RF-sit) with the SMOS, SIC, TOPAZ and DMI inputs of the target day
(domain with SIC > 0). Delta SIT = uncorrected - drift-corrected.

Usage (from the repository root):
    python discussion/drift.py config.yaml [advect] [chain] [figures]       (default: all three)

Configuration (the file of validation.py, plus a section 'drift'):
    drift:
      cs2_folder:   CS2 L2 files of 1-15 December 2019
      day:          "2019-12-15" (target day; the target time is 12:00 UTC)
      window_start: "2019-12-01" (first day of the CS2 window; Fig. 20 averages the drift files starting on
                    window_start ... day)
      smos_file, sic_file, topaz_file, tsurf_file:   inputs of the target day (TOPAZ and DMI record selected by date)
      drift_dir:    OSI-405-c files (ice_drift_nh_polstere-625_multi-oi_<start>-<end>.nc), at least from the day
                    before window_start to the day before the target
      icetype_dir:  OSI-403 ice type files (multiyear-ice hatching)
Writes to output_dir: drift_records.npz, drift_sit_maps.npz, drift_dsit_by_regime.csv, drift_summary.txt,
fig20_drift.png, fig21_drift_maps.png.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import datetime as dt
import os
import sys

import joblib
import netCDF4 as nc
import numpy as np
import pandas as pd

from common import HATCH_LINEWIDTH, load_config, map_axes, myi_hatch, myi_on_grid, myi_patch, read_cs2_records, record_index
import retrieval as R  # type: ignore
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
EPOCH = dt.datetime(2000, 1, 1)                 # CS2 L2 time_20_ku: seconds since 2000-01-01
OSI_PROJ = "+proj=stere +a=6378273 +b=6356889.44891 +lat_0=90 +lat_ts=70 +lon_0=-45"
BINS = [0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
LABELS = ["0.0-0.25", "0.25-0.50", "0.50-0.75", "0.75-1.0", "1.0-1.25", ">1.25"]
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def drift_files(drift_dir):
    """OSI-405 files of a folder keyed by their start date."""
    out = {}
    for f in sorted(os.listdir(drift_dir)):
        if f.endswith(".nc"):
            start = dt.datetime.strptime(f.split("_")[-1].split("-")[0], "%Y%m%d%H%M")
            out[start.date()] = os.path.join(drift_dir, f)
    return out


def velocity_field(path):
    """Linear interpolators of the daily velocity (km/day) of one 48 h file; NaN where the product has no vector."""
    from scipy.interpolate import RegularGridInterpolator
    with nc.Dataset(path) as ds:
        xc, yc = np.asarray(ds["xc"][:], float), np.asarray(ds["yc"][:], float)
        dx, dy = (np.ma.filled(ds[v][0].astype(float), np.nan) for v in ("dX", "dY"))
    bad = ~((np.abs(dx) < 1e9) & (np.abs(dy) < 1e9))
    dx[bad], dy[bad] = np.nan, np.nan
    if yc[0] > yc[-1]:
        yc, dx, dy = yc[::-1], dx[::-1], dy[::-1]
    return tuple(RegularGridInterpolator((yc, xc), a / 2.0, bounds_error=False, fill_value=np.nan) for a in (dx, dy))


def advect(x, y, t_days, files, target):
    """
    Moves points (x, y in km, OSI-405 grid) from their time t (days relative to the target, negative before it) to the
    target, one calendar day at a time. Returns x, y, moved (moved on at least one day) and no_drift (no vector on some day).
    """
    x, y = x.copy(), y.copy()
    moved, no_drift = np.zeros(x.size, bool), np.zeros(x.size, bool)
    cache = {}
    day = (target + dt.timedelta(days=float(np.min(t_days)))).date()
    while dt.datetime.combine(day, dt.time()) < target + dt.timedelta(days=1):
        a = (dt.datetime.combine(day, dt.time()) - target).total_seconds() / 86400
        b = a + 1
        fwd = np.clip(np.minimum(b, 0) - np.maximum(a, t_days), 0, None)        # time spent in [a, b) moving forward
        bwd = np.clip(np.minimum(b, t_days) - np.maximum(a, 0), 0, None)        # and moving backward
        dtv = fwd - bwd
        sel = dtv != 0
        if sel.any():
            key = day - dt.timedelta(days=1)                                    # file centred on `day` 12:00
            if key not in files:
                raise FileNotFoundError(f"OSI-405 file starting on {key} 12:00 is missing")
            if key not in cache:
                cache[key] = velocity_field(files[key])
            fx, fy = cache[key]
            p = np.column_stack((y[sel], x[sel]))
            u, v = fx(p), fy(p)
            ok = np.isfinite(u) & np.isfinite(v)
            idx = np.flatnonzero(sel)
            x[idx[ok]] += u[ok] * dtv[sel][ok]
            y[idx[ok]] += v[ok] * dtv[sel][ok]
            no_drift[idx[~ok]] = True
            moved[idx[ok]] = True
        day += dt.timedelta(days=1)
    return x, y, moved, no_drift


def target_time(dc):
    return dt.datetime.combine(dt.date.fromisoformat(dc["day"]), dt.time(12))


def step_advect(cfg):
    import pyproj
    dc, out = cfg["drift"], cfg.get("output_dir", ".")
    target = target_time(dc)
    rec = read_cs2_records(dc["cs2_folder"], time=True)
    t_days = (rec["t"] - (target - EPOCH).total_seconds()) / 86400
    proj = pyproj.Proj(OSI_PROJ)
    x, y = proj(rec["lon"], rec["lat"])
    xa, ya, moved, no_drift = advect(x / 1000.0, y / 1000.0, t_days, drift_files(dc["drift_dir"]), target)
    lon_a, lat_a = proj(xa * 1000.0, ya * 1000.0, inverse=True)
    disp = np.hypot(xa - x / 1000.0, ya - y / 1000.0)
    np.savez_compressed(os.path.join(out, "drift_records.npz"), lat=rec["lat"], lon=rec["lon"], sig0=rec["sig0"], t_days=t_days,
                        lat_adv=lat_a, lon_adv=lon_a, disp_km=disp, moved=moved, no_drift_any=no_drift)
    print(f"{rec['sig0'].size} records; moved {moved.mean():.3f}, without a drift value on some day {no_drift.mean():.3f}; "
          f"displacement of the moved records: median {np.median(disp[moved]):.1f} km, 95th pct {np.percentile(disp[moved], 95):.1f} km",
          flush=True)


def step_chain(cfg):
    dc, out = cfg["drift"], cfg.get("output_dir", ".")
    day = dt.date.fromisoformat(dc["day"])
    r = np.load(os.path.join(out, "drift_records.npz"))
    lat, lon, tb, sit_smos = R.read_smos(dc["smos_file"])
    idx = cfg["index_dir"]
    with nc.Dataset(dc["sic_file"]) as ds:
        sic = R.regrid_nearest(np.array(ds["ice_conc"][0]), os.path.join(idx, "indexs_sic.csv"), "sic")
    with nc.Dataset(dc["topaz_file"]) as dt_, nc.Dataset(dc["tsurf_file"]) as ds_:
        kt, ks = record_index(dt_, day), record_index(ds_, day)
        sss, sit_t, snow = (R.regrid_nearest(np.array(v), os.path.join(idx, "indexs_topaz.csv"), "topaz")
                            for v in (dt_["so"][kt, 0], dt_["sithick"][kt], dt_["sisnthick"][kt]))
        tsurf = R.regrid_nearest(np.array(ds_["analysed_st"][ks]), os.path.join(idx, "indexs_tsurf.csv"), "tsurf")
    rf_eps, rf_sit = joblib.load(cfg["rf_eps"]), joblib.load(cfg["rf_sit"])
    sit, sig = {}, {}
    for name, (la, lo) in (("naive", (r["lat"], r["lon"])), ("corrected", (r["lat_adv"], r["lon_adv"]))):
        grid = R.grid_sigma0(la, lo, r["sig0"], lat, lon)
        inp = R.scene_inputs(tb, sit_smos, lat, lon, sss, sit_t, snow, tsurf, grid, sic)
        sit[name] = R.rf_synergy(rf_eps, rf_sit, inp["z"], inp["tice"], inp["sice"], inp["tb"], inp["snow_flag"])[0]
        sig[name] = grid[inp["mask"]]
        mask = inp["mask"]
    np.savez_compressed(os.path.join(out, "drift_sit_maps.npz"), idx=np.flatnonzero(mask), shape=np.array(mask.shape),
                        sit_naive=sit["naive"], sit_corrected=sit["corrected"], sig_naive=sig["naive"], sig_corrected=sig["corrected"])
    dsit, ds0 = sit["naive"] - sit["corrected"], sig["naive"] - sig["corrected"]
    df = pd.DataFrame({"sit_corrected": sit["corrected"], "dsit": dsit, "dsig0_dB": ds0})
    df["bin"] = pd.cut(df.sit_corrected, bins=BINS, labels=LABELS, include_lowest=True)
    tab = df.groupby("bin", observed=False).agg(n=("dsit", "size"), mean_abs_dsit=("dsit", lambda v: np.mean(np.abs(v))),
                                                median_abs_dsit=("dsit", lambda v: np.median(np.abs(v))),
                                                p75_abs_dsit=("dsit", lambda v: np.percentile(np.abs(v), 75) if len(v) else np.nan),
                                                mean_dsit=("dsit", "mean"), mean_abs_dsig0_dB=("dsig0_dB", lambda v: np.mean(np.abs(v))))
    tab.to_csv(os.path.join(out, "drift_dsit_by_regime.csv"))
    moved = r["moved"]
    lines = [f"Drift test, target {dc['day']} 12:00 UTC", "",
             f"records: {r['sig0'].size}", f"records_moved_fraction: {moved.mean():.4f}",
             f"records_without_drift_on_some_day_fraction: {r['no_drift_any'].mean():.4f}",
             f"displacement_km_median_moved: {np.median(r['disp_km'][moved]):.2f}",
             f"displacement_km_p95_moved: {np.percentile(r['disp_km'][moved], 95):.2f}", f"domain_pixels: {mask.sum()}", "",
             "Delta SIT = uncorrected - drift-corrected, domain pixels:",
             f"  mean_abs_dsit: {np.mean(np.abs(dsit)):.4f}", f"  mean_dsit: {np.mean(dsit):.4f}",
             f"  p95_abs_dsit: {np.percentile(np.abs(dsit), 95):.4f}", f"  max_abs_dsit: {np.abs(dsit).max():.4f}",
             f"  frac_abs_dsit_gt_0p05: {np.mean(np.abs(dsit) > 0.05):.4f}", f"  mean_abs_dsig0_dB: {np.mean(np.abs(ds0)):.4f}",
             f"  p95_abs_dsig0_dB: {np.percentile(np.abs(ds0), 95):.4f}", "", "By regime (drift-corrected SIT):", tab.round(4).to_string()]
    with open(os.path.join(out, "drift_summary.txt"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def step_figures(cfg):
    """Fig. 20 (mean drift of the window and |Delta SIT| by regime) and Fig. 21 (maps of the target day)."""
    import cartopy.crs as ccrs
    import cmocean as cmo
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH
    dc, out = cfg["drift"], cfg.get("output_dir", ".")
    day, start = dt.date.fromisoformat(dc["day"]), dt.date.fromisoformat(dc["window_start"])
    lat, lon = R.read_smos(dc["smos_file"])[:2]
    sm = np.load(os.path.join(out, "drift_sit_maps.npz"))

    def to_map(v):
        m = np.full(lat.size, np.nan)
        m[sm["idx"]] = v
        return m.reshape(lat.shape)

    a, b = to_map(sm["sit_naive"]), to_map(sm["sit_corrected"])
    myi = myi_on_grid(dc["icetype_dir"], day, lat, lon)
    osi_crs = ccrs.Stereographic(central_latitude=90.0, central_longitude=-45.0, true_scale_latitude=70.0,
                                 globe=ccrs.Globe(semimajor_axis=6378273.0, semiminor_axis=6356889.44891))
    pc = ccrs.PlateCarree()

    # Fig. 20: Eulerian mean of the daily drift over the window (48 h files / 2) and |Delta SIT| by regime
    dxs, dys = [], []
    for k, f in sorted(drift_files(dc["drift_dir"]).items()):
        if start <= k <= day:
            with nc.Dataset(f) as ds:
                xc, yc = np.asarray(ds["xc"][:], float), np.asarray(ds["yc"][:], float)
                dxs.append(np.ma.filled(ds["dX"][0].astype(float), np.nan) / 2)
                dys.append(np.ma.filled(ds["dY"][0].astype(float), np.nan) / 2)
    u, v = np.nanmean(dxs, 0), np.nanmean(dys, 0)
    fig = plt.figure(figsize=(16, 7), dpi=300)
    ax = map_axes(fig, (1, 2, 1))
    XC, YC = np.meshgrid(xc * 1000, yc * 1000)
    m = ax.pcolormesh(XC, YC, np.hypot(u, v), transform=osi_crs, cmap="viridis", vmin=0, vmax=10, zorder=1)
    myi_hatch(ax, myi, lat, lon, np.isfinite(a))
    s = 6
    ax.quiver(XC[::s, ::s], YC[::s, ::s], u[::s, ::s], v[::s, ::s], transform=osi_crs, color="white", scale=200, width=0.003,
              alpha=0.9, zorder=4)
    cb = fig.colorbar(m, ax=ax, shrink=0.7, pad=0.05)
    cb.set_label(f"Mean drift velocity, {start:%-d}-{day:%-d %b %Y} (km/day)", fontsize=12)
    df = pd.DataFrame({"sit": sm["sit_corrected"], "d": np.abs(sm["sit_naive"] - sm["sit_corrected"])})
    df["bin"] = pd.cut(df.sit, BINS, labels=LABELS, include_lowest=True)
    ax2 = fig.add_subplot(1, 2, 2)
    data = [df.d[df.bin == lab].values for lab in LABELS]
    ax2.boxplot(data, showfliers=False, widths=0.6, patch_artist=True, boxprops=dict(facecolor="#9ecae1"), medianprops=dict(color="k"))
    ax2.plot(range(1, len(data) + 1), [np.mean(x) for x in data], "o--", color="red", lw=2, ms=7, label="Mean absolute deviation")
    ax2.set_xticks(range(1, len(data) + 1), [f"{lab}\n(n={len(x)})" for lab, x in zip(LABELS, data)], fontsize=10)
    ax2.set_xlabel("Sea ice thickness regimes (m), drift-corrected retrieval", fontsize=13)
    ax2.set_ylabel(r"$|\Delta$SIT$|$ from uncorrected drift (m)", fontsize=13)
    ax2.grid(alpha=0.3, linestyle="--")
    ax2.legend(loc="upper left", fontsize=12)
    fig.tight_layout()
    fig.legend(handles=[myi_patch()], loc="upper center", fontsize=13, frameon=False, bbox_to_anchor=(0.2, 0.02))
    fig.savefig(os.path.join(out, "fig20_drift.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Fig. 21: uncorrected, drift-corrected and difference
    a[a <= 0.001] = np.nan
    b[b <= 0.001] = np.nan
    fig = plt.figure(figsize=(20, 7), dpi=300)
    axes = []
    for k, (field, title) in enumerate(((a, "a) Uncorrected (15-day composite)"), (b, "b) Drift-corrected"))):
        ax = map_axes(fig, (1, 3, k + 1))
        m = ax.pcolormesh(lon, lat, field, transform=pc, cmap=cmo.cm.ice, vmin=0, vmax=1, shading="auto", zorder=1)
        myi_hatch(ax, myi, lat, lon, np.isfinite(field))
        ax.set_title(title, fontsize=14, pad=10)
        axes.append(ax)
    cb = fig.colorbar(m, ax=axes, shrink=0.8, pad=0.05, orientation="horizontal")
    cb.set_label(f"RF-synergy sea ice thickness, {day:%-d %b %Y} (m)", fontsize=14)
    ax = map_axes(fig, (1, 3, 3))
    d = a - b
    m = ax.pcolormesh(lon, lat, d, transform=pc, cmap="RdBu_r", vmin=-0.3, vmax=0.3, shading="auto", zorder=1)
    myi_hatch(ax, myi, lat, lon, np.isfinite(d))
    ax.set_title("c) Difference (uncorrected - corrected)", fontsize=14, pad=10)
    cb = fig.colorbar(m, ax=ax, shrink=0.8, pad=0.05, orientation="horizontal", extend="both")
    cb.set_label(r"$\Delta$SIT (m)", fontsize=14)
    fig.legend(handles=[myi_patch()], loc="lower center", ncol=1, fontsize=13, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.savefig(os.path.join(out, "fig21_drift_maps.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
if __name__ == "__main__":
    cfg = load_config(sys.argv[1])
    for step in sys.argv[2:] or ["advect", "chain", "figures"]:
        {"advect": step_advect, "chain": step_chain, "figures": step_figures}[step](cfg)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
