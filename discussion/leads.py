#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Influence of non-filtered leads (Sect. 6.4 and Fig. 18 of the paper).

Lead records: the ESA CryoSat-2 L2 surface classification (height_sea_ice_lead_20_ku is filled for lead records).
Three parts:
    dec2019  CS2 window 1-15 December 2019 (the window of the map of 7 December 2019):
             (1) record statistics and, per 25 km EASE2 cell (records within 18 km of the cell centre; SIC > 15 % and at
                 least 5 records), the lead fraction and the mean backscatter of all records and of floe records only;
             (2) the retrieval of 7 December 2019 with two composites, all records and floe records only, gridded,
                 filtered and standardized as in retrieval.py; each SMOS pixel gets the lead fraction of the nearest
                 25 km cell. Records whose backscatter is a fill value are dropped in this part (record-level analysis).
    insitu   the validation of validation.py (SMOSice, SIMS and the BGEP autumns given) repeated with the lead records
             removed from every CS2 composite; RF-synergy metrics with all records and with floe records only.
    figure   Fig. 18 from the dec2019 output.

Usage (from the repository root):
    python discussion/leads.py config.yaml [dec2019] [insitu] [figure]       (default: all three)

Configuration (the file of validation.py, plus a section 'leads'):
    leads:
      cs2_folder:   CS2 L2 files of 1-15 December 2019
      day:          "2019-12-07"
      smos_file, sic_file, topaz_file, tsurf_file:   SMOS L3 file of the day, OSI SAF SIC file of the day, TOPAZ and
                    DMI OI files containing the day (the record of the day is selected by date)
      ease25_file:  AWI CS2SMOS v2.06 25 km file of the week (EASE2 grid, sea_ice_concentration, sea_ice_type)
      icetype_dir:  OSI-403 ice type files (multiyear-ice hatching)
      bgep_years:   BGEP autumns of the insitu part (the paper: 2015-2020); the sections smosice, sims and bgep of the
                    validation configuration are used as they are
Writes to output_dir: leads_dec2019.npz, leads_dec2019_summary.txt, leads_insitu_metrics.csv, fig18_leads.png,
fig18_leads_numbers.txt.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import datetime as dt
import os
import sys

import joblib
import netCDF4 as nc
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from common import HATCH_LINEWIDTH, load_config, map_axes, map_crs, myi_hatch, myi_on_grid, myi_patch, read_cs2_records, record_index
import retrieval as R  # type: ignore
import validation as V  # type: ignore
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
CELL_RADIUS_KM = 18.0
EDGES = [0, 0.02, 0.05, 0.1, 0.2, 0.4, 1.01]
LABELS = ["0–2", "2–5", "5–10", "10–20", "20–40", "≥40"]
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def xyz(lat, lon):
    lat, lon = np.radians(lat), np.radians(lon)
    return np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))) * 6371.0


def cell_statistics(rec, ease25_file):
    """Per 25 km EASE2 cell: number of records, lead fraction, mean backscatter of all and of floe records."""
    with nc.Dataset(ease25_file) as ds:
        lat_e, lon_e = np.array(ds["lat"][:]), np.array(ds["lon"][:])
        sic = np.ma.filled(ds["sea_ice_concentration"][0].astype(float), np.nan).ravel()
        typ = np.ma.filled(ds["sea_ice_type"][0].astype(float), np.nan).ravel()
    tree = cKDTree(xyz(lat_e.ravel(), lon_e.ravel()))
    dist, cell = tree.query(xyz(rec["lat"], rec["lon"]))
    near = dist <= CELL_RADIUS_KM
    m, lead = lat_e.size, rec["lead"]
    n_all = np.bincount(cell[near], minlength=m)
    n_lead = np.bincount(cell[near & lead], minlength=m)
    s_all = np.bincount(cell[near], weights=rec["sig0"][near], minlength=m)
    s_floe = np.bincount(cell[near & ~lead], weights=rec["sig0"][near & ~lead], minlength=m)
    with np.errstate(invalid="ignore", divide="ignore"):
        c = {"n_all": n_all, "lead_frac": n_lead / n_all, "mean_all": s_all / n_all, "mean_floe": s_floe / (n_all - n_lead)}
    c.update(ice=(sic > 15) & (n_all >= 5), sic=sic, type=typ, lat=lat_e, lon=lon_e)
    return c, tree


def dec2019(cfg):
    """Record and 25 km cell statistics of the window, and the retrieval of the day with all records and floe records only."""
    lc, out = cfg["leads"], cfg.get("output_dir", ".")
    day = dt.date.fromisoformat(lc["day"])
    rec = read_cs2_records(lc["cs2_folder"], mask_fill=True)
    c, tree = cell_statistics(rec, lc["ease25_file"])
    lat, lon, tb, sit_smos = R.read_smos(lc["smos_file"])
    idx = cfg["index_dir"]
    with nc.Dataset(lc["sic_file"]) as ds:
        sic = R.regrid_nearest(np.array(ds["ice_conc"][0]), os.path.join(idx, "indexs_sic.csv"), "sic")
    with nc.Dataset(lc["topaz_file"]) as dt_, nc.Dataset(lc["tsurf_file"]) as ds_:
        kt, ks = record_index(dt_, day), record_index(ds_, day)
        sss, sit_t, snow = (R.regrid_nearest(np.array(v), os.path.join(idx, "indexs_topaz.csv"), "topaz")
                            for v in (dt_["so"][kt, 0], dt_["sithick"][kt], dt_["sisnthick"][kt]))
        tsurf = R.regrid_nearest(np.array(ds_["analysed_st"][ks]), os.path.join(idx, "indexs_tsurf.csv"), "tsurf")
    rf_eps, rf_sit = joblib.load(cfg["rf_eps"]), joblib.load(cfg["rf_sit"])
    px = {}
    for name, sel in (("all", np.ones(rec["lat"].size, bool)), ("floe", ~rec["lead"])):
        grid = R.grid_sigma0(rec["lat"][sel], rec["lon"][sel], rec["sig0"][sel], lat, lon)
        inp = R.scene_inputs(tb, sit_smos, lat, lon, sss, sit_t, snow, tsurf, grid, sic)
        sit, _, eps_im = R.rf_synergy(rf_eps, rf_sit, inp["z"], inp["tice"], inp["sice"], inp["tb"], inp["snow_flag"])
        px.update({f"sig0_{name}": grid[inp["mask"]], f"z_{name}": inp["z"], f"eps_im_{name}": eps_im, f"sit_{name}": sit})
        mask = inp["mask"]
    d2, c2 = tree.query(xyz(lat[mask], lon[mask]))
    px["lead_frac25"] = np.where(d2 <= CELL_RADIUS_KM, c["lead_frac"][c2], np.nan)
    px["type"] = np.where(d2 <= CELL_RADIUS_KM, c["type"][c2], np.nan)
    np.savez_compressed(os.path.join(out, "leads_dec2019.npz"), idx=np.flatnonzero(mask),
                        **{f"cell_{k}": v for k, v in c.items()}, **px)
    text = dec2019_summary(rec, c, px)
    with open(os.path.join(out, "leads_dec2019_summary.txt"), "w") as fh:
        fh.write(text + "\n")
    print(text, flush=True)


def dec2019_summary(rec, c, px):
    lead, ice, lf = rec["lead"], c["ice"], c["lead_frac"]
    sp = lambda a, b: pd.Series(a).corr(pd.Series(b), method="spearman")
    L = [f"window: {rec['lat'].size} records, {lead.sum()} leads ({lead.mean():.3f}); median sigma0 lead "
         f"{np.median(rec['sig0'][lead]):.1f} dB, floe {np.median(rec['sig0'][~lead]):.1f} dB",
         f"25 km ice cells (SIC > 15 %, >= 5 records): {ice.sum()}; Spearman(lead fraction, mean sigma0 all) "
         f"{sp(lf[ice], c['mean_all'][ice]):.2f}, (lead fraction, mean sigma0 floe only) {sp(lf[ice], c['mean_floe'][ice]):.2f}",
         "by lead fraction (25 km cells): n | mean sigma0 all | floe only | floe - all (dB)"]
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        s = ice & (lf >= lo) & (lf < hi)
        L.append(f"  [{lo:.2f}, {hi:.2f}) {s.sum():6d} | {np.nanmean(c['mean_all'][s]):6.2f} | {np.nanmean(c['mean_floe'][s]):6.2f} | "
                 f"{np.nanmean(c['mean_floe'][s] - c['mean_all'][s]):+6.2f}")
    df = pd.DataFrame(px)
    df["d_sit"] = df.sit_floe - df.sit_all
    gap = (df.sig0_all < 1) | (df.sig0_floe < 1)
    g = df[~gap]
    L += [f"\nretrieval of the day, {len(df)} domain pixels ({gap.sum()} CS2 gaps in either composite, excluded below)",
          f"  mean sigma0 all {g.sig0_all.mean():.2f} dB, floe {g.sig0_floe.mean():.2f} dB; scaler mean/std all "
          f"{df.sig0_all.mean():.2f}/{df.sig0_all.std():.2f}, floe {df.sig0_floe.mean():.2f}/{df.sig0_floe.std():.2f}",
          f"  SIT floe - all: mean {g.d_sit.mean():+.3f} m, mean |d| {g.d_sit.abs().mean():.3f} m, 5-95 % "
          f"{g.d_sit.quantile(0.05):+.3f}..{g.d_sit.quantile(0.95):+.3f} m",
          "  by 25 km lead fraction: n | d sigma0 (dB) | d z | d eps'' | d SIT mean / mean|d| (m)"]
    for lo, hi in ((0, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 1.01)):
        h = g[(g.lead_frac25 >= lo) & (g.lead_frac25 < hi)]
        L.append(f"    [{lo:.2f}, {hi:.2f}) {len(h):6d} | {np.mean(h.sig0_floe - h.sig0_all):+6.2f} | {np.mean(h.z_floe - h.z_all):+6.2f} | "
                 f"{np.mean(h.eps_im_floe - h.eps_im_all):+6.3f} | {h.d_sit.mean():+.3f} / {h.d_sit.abs().mean():.3f}")
    return "\n".join(L)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def floe_reader(folder):
    """retrieval.read_cs2_sigma0 without the lead records."""
    rec = read_cs2_records(folder)
    return rec["lat"][~rec["lead"]], rec["lon"][~rec["lead"]], rec["sig0"][~rec["lead"]]


def insitu(cfg):
    """RF-synergy at the in situ match-ups with all CS2 records and with floe records only."""
    rf_eps, rf_sit = joblib.load(cfg["rf_eps"]), joblib.load(cfg["rf_sit"])
    years = [str(y) for y in cfg["leads"].get("bgep_years", cfg.get("bgep", {}).get("years", []))]
    runs = {}
    for which in ("all", "floe"):
        V.read_cs2_sigma0 = R.read_cs2_sigma0 if which == "all" else floe_reader
        parts = []
        for name, fn in (("smosice", V.validate_smosice), ("sims", V.validate_sims), ("bgep", V.validate_bgep)):
            if name not in cfg:
                continue
            sub = {**cfg[name], "cs3smos_dir": None, "index_dir": cfg[name].get("index_dir", cfg.get("index_dir"))}
            if name == "bgep":
                sub["years"] = {y: cfg[name]["years"][y] for y in years}
                p = fn(sub, rf_eps, rf_sit)
                p["group"] = "BGEP " + p.year.astype(str)
            else:
                p = fn(sub, rf_eps, rf_sit)
            parts.append(p)
            print(f"{which}: {name} done", flush=True)
        runs[which] = pd.concat(parts, ignore_index=True)
    V.read_cs2_sigma0 = R.read_cs2_sigma0
    a, f = runs["all"], runs["floe"]
    rows = []
    for g in a.group.unique():
        ya, pa, pf = a.sit_insitu[a.group == g].values, a["RF-synergy"][a.group == g].values, f["RF-synergy"][f.group == g].values
        ok = np.isfinite(ya) & np.isfinite(pa) & np.isfinite(pf)
        for which, p in (("all", pa), ("floe", pf)):
            rows.append({"dataset": g, "composite": which, **V.metrics(ya[ok], p[ok])})
        rows[-1].update(mean_abs_change=np.mean(np.abs(pf[ok] - pa[ok])), mean_change=np.mean(pf[ok] - pa[ok]))
    m = pd.DataFrame(rows)
    m.to_csv(os.path.join(cfg.get("output_dir", "."), "leads_insitu_metrics.csv"), index=False)
    print(m.round(3).to_string(index=False), flush=True)
    d = m.pivot(index="dataset", columns="composite", values="mae")
    print(f"largest change of the RF-synergy MAE (floe - all): {np.max(np.abs(d['floe'] - d['all'])):.3f} m", flush=True)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def figure(cfg):
    """Fig. 18: (a) lead fraction per 25 km cell, (b) mean backscatter by lead-fraction class, (c) thickness change."""
    import cmocean as cmo
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["hatch.linewidth"] = HATCH_LINEWIDTH
    out = cfg.get("output_dir", ".")
    z = np.load(os.path.join(out, "leads_dec2019.npz"))
    c = {k[5:]: z[k] for k in z.files if k.startswith("cell_")}
    lat, lon = c["lat"], c["lon"]
    lf = np.where(c["ice"], c["lead_frac"], np.nan).reshape(lat.shape)
    c_all, c_floe, ink, grid = "#2a78d6", "#eb6834", "#52514e", "#dcdbd5"
    classes = lambda v: np.digitize(v, EDGES[1:-1])
    x = np.arange(len(LABELS))

    fig = plt.figure(figsize=(18, 5.8), dpi=300)
    crs, pc = map_crs()
    ax = map_axes(fig, (1, 3, 1))
    xy = crs.transform_points(pc, lon.astype(float), lat.astype(float))
    m = ax.pcolormesh(xy[..., 0], xy[..., 1], np.ma.masked_invalid(lf), transform=crs, cmap=cmo.cm.dense, vmin=0, vmax=0.6,
                      shading="auto", zorder=1)
    myi_hatch(ax, myi_on_grid(cfg["leads"]["icetype_dir"], dt.date.fromisoformat(cfg["leads"]["day"]), lat, lon), lat, lon, np.isfinite(lf))
    cb = fig.colorbar(m, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("CS2 lead fraction, 1–15 Dec 2019", fontsize=12)
    ax.set_title("(a)", loc="left", fontsize=13)

    ice, k = c["ice"], classes(c["lead_frac"])
    m_all = [np.nanmean(c["mean_all"][ice & (k == i)]) for i in x]
    m_floe = [np.nanmean(c["mean_floe"][ice & (k == i)]) for i in x]
    L = ["(b) 25 km cells: class | n | mean sigma0 all | floe only (dB)"]
    L += [f"  {LABELS[i]:>6} | {np.sum(ice & (k == i)):5d} | {m_all[i]:.2f} | {m_floe[i]:.2f}" for i in x]
    b = fig.add_subplot(1, 3, 2)
    b.plot(x, m_all, "-o", color=c_all, lw=2, ms=8, label="all records")
    b.plot(x, m_floe, "-s", color=c_floe, lw=2, ms=8, label="floe records only")
    b.set_xticks(x)
    b.set_xticklabels(LABELS)
    b.set_xlabel("CS2 lead fraction of the 25 km cell (%)", fontsize=12)
    b.set_ylabel("mean $\\sigma^0$ of the cell (dB)", fontsize=12)
    b.grid(color=grid, lw=0.6)
    b.legend(frameon=False, fontsize=11)
    b.set_title("(b)", loc="left", fontsize=13)

    d = z["sit_floe"] - z["sit_all"]
    ok = (z["sig0_all"] >= 1) & (z["sig0_floe"] >= 1) & np.isfinite(z["lead_frac25"])
    kp = classes(z["lead_frac25"])
    data = [d[ok & (kp == i)] for i in x]
    L.append("(c) pixels of the day, SIT floe - all (m): class | n | mean | mean |d| | p5 | p95")
    L += [f"  {LABELS[i]:>6} | {v.size:5d} | {v.mean():+.3f} | {np.abs(v).mean():.3f} | {np.percentile(v, 5):+.3f} | "
          f"{np.percentile(v, 95):+.3f}" for i, v in enumerate(data)]
    L.append(f"  all {ok.sum()} pixels: mean {d[ok].mean():+.3f}, mean |d| {np.abs(d[ok]).mean():.3f}, "
             f"5-95 % {np.percentile(d[ok], 5):+.3f}..{np.percentile(d[ok], 95):+.3f}")
    cc = fig.add_subplot(1, 3, 3)
    cc.boxplot(data, positions=x, whis=(5, 95), showfliers=False, widths=0.55, patch_artist=True,
               boxprops=dict(facecolor="#d6e4f5", edgecolor=ink), medianprops=dict(color=c_all, lw=2),
               whiskerprops=dict(color=ink), capprops=dict(color=ink))
    cc.axhline(0, color=ink, lw=0.8, ls="--")
    cc.set_xticks(x)
    cc.set_xticklabels(LABELS)
    cc.set_xlabel("CS2 lead fraction of the 25 km cell (%)", fontsize=12)
    cc.set_ylabel("SIT without leads − SIT published chain (m)", fontsize=12)
    cc.grid(axis="y", color=grid, lw=0.6)
    cc.set_title("(c)", loc="left", fontsize=13)
    fig.tight_layout(w_pad=3)
    ax.legend(handles=[myi_patch()], loc="upper center", bbox_to_anchor=(0.5, -0.02), frameon=False, fontsize=11)
    fig.savefig(os.path.join(out, "fig18_leads.png"), dpi=300, bbox_inches="tight")
    with open(os.path.join(out, "fig18_leads_numbers.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L), flush=True)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
if __name__ == "__main__":
    cfg = load_config(sys.argv[1])
    for part in sys.argv[2:] or ["dec2019", "insitu", "figure"]:
        {"dec2019": dec2019, "insitu": insitu, "figure": figure}[part](cfg)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
