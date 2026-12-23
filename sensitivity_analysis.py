#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
"""
Sensitivity of the simulated CryoSat-2 training feature to the interface and large-scale roughness (Figs 4-6) and the
RF-eps training dataset (Fig. 7).

The feature is the one used to train RF-eps (rf-eps_training.py): the ratio, in dB, of the waveform maximum of a run
with flat interfaces (volume scattering only) to that of a run with rough interfaces. Same SMRT set-up as the training
(upstream SMRT, see requirements.txt): CryoSat-2 LRM sensor, IBA with the Polder-van Santen mixing formula modified for
ellipsoidal brine inclusions, spherical depolarization factors in the scattering, 0.1 m snow on 1 m first-year ice.
Sensitivity cases at T = 263 K and S = 5 over the axis ratio of the brine inclusions:

    Fig. 4  geometrical-optics rough air-snow and snow-ice interfaces, mean square slope 0.01-1 (both interfaces)
    Fig. 5  decoupled mean square slopes of the air-snow and snow-ice interfaces
    Fig. 6  large-scale roughness: RMS height of the surface topography 0-4 m (rough run), MSS 0.03
    Fig. 7  training dataset (feature standardized over the dataset) against the L-band permittivity

Usage:
    $ python sensitivity_analysis.py [--out DIR] [--figs 4 5 6 7] [--training-csv FILE]

Fig. 7 reads the training dataset from --training-csv (columns backscatter, tice, sice, epre, epim). Without it the
dataset is generated with rf_eps_training_dataset_generation() of rf-eps_training.py (93,240 SMRT runs, about 1-2 h)
and written to <out>/train_ep_sig.csv. The feature curves of Figs 4-6 are written to <out>/sensitivity_curves.csv.
"""
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
import argparse
import copy
import importlib.util
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402
import cmocean  # noqa: E402,F401  (registers the cmo.* colormaps)
from sklearn.preprocessing import StandardScaler  # noqa: E402

from smrt import make_snowpack, make_ice_column, make_model, make_interface, PSU  # type: ignore  # noqa: E402
from smrt.core.terrain import TerrainInfo  # type: ignore  # noqa: E402
from smrt.emmodel.iba import derived_IBA  # type: ignore  # noqa: E402
from smrt_local_mods import polder_van_santen_mod  # noqa: E402

# Training set-up shared with rf-eps_training.py (file name with a hyphen, so it is loaded by path)
_spec = importlib.util.spec_from_file_location(
    "rf_eps_training", os.path.join(os.path.dirname(os.path.abspath(__file__)), "rf-eps_training.py"))
rf_eps_training = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rf_eps_training)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
TICE = 263.0          # ice and snow temperature of the sensitivity cases (K)
SICE = 5.0            # ice salinity of the sensitivity cases
XLABEL = 'Axis ratio (z/x): disc <-- oblate <-- spherical --> prolate --> needle'


def axis_ratios(step_large=5):
    """Axis ratios of the sensitivity cases (0.001-995; step 1 above 10 for Fig. 5, step 5 otherwise)."""
    return np.concatenate((np.arange(0.001, 0.01, 0.001), np.arange(0.01, 0.1, 0.01), np.arange(0.1, 1, 0.01),
                           np.arange(1, 10, 0.1), np.arange(10, 1000, step_large)))


def go_interface(mss):
    """Geometrical-optics rough interface; roughness_rms = 3/k removes the coherent term of upstream SMRT."""
    return make_interface("geometrical_optics_backscatter", mean_square_slope=mss,
                          roughness_rms=rf_eps_training.ROUGHNESS_RMS)


def feature_curve(length_ratios, mss_air_snow, mss_snow_ice, sigma_surface=0.0):
    """
    Training feature (dB) over the axis ratio for one roughness case.

    Args:
        length_ratios: axis ratios (z/x) of the brine inclusions.
        mss_air_snow, mss_snow_ice: mean square slopes of the rough run.
        sigma_surface: RMS height (m) of the large-scale surface topography of the rough run.

    Returns:
        np.ndarray: 10 log10(pc / pr) for each axis ratio, pc and pr being the waveform maxima of the flat and rough runs.
    """
    sensor = rf_eps_training.cryosat2_sensor()
    altimodel = make_model(derived_IBA(polder_van_santen_mod), "nadir_lrm_altimetry")
    snow = make_snowpack(thickness=[0.1], microstructure_model='exponential', length_ratio=1, density=[300],
                         corr_length=0.5e-4, temperature=TICE, salinity=[0])
    out = []
    for lr in length_ratios:
        ice = make_ice_column(ice_type='firstyear', thickness=[1], temperature=TICE,
                              microstructure_model='independent_sphere', radius=1e-3, length_ratio=[lr],
                              density=900, salinity=SICE * PSU, add_water_substrate=True)
        ice.layers[0].depolarization_factors = rf_eps_training.SPHERES

        # flat reference: all interfaces flat, no large-scale roughness
        medium = copy.deepcopy(snow) + ice
        medium.interfaces[:] = [rf_eps_training.flat_interface() for _ in medium.interfaces]
        if getattr(medium.substrate, "roughness_rms", None) is None:
            medium.substrate.roughness_rms = rf_eps_training.ROUGHNESS_RMS
        medium.terrain_info = TerrainInfo(sigma_surface=0.0)
        medium_cal = copy.deepcopy(medium)

        # rough run
        medium.interfaces[0] = go_interface(mss_air_snow)
        medium.interfaces[-1] = go_interface(mss_snow_ice)
        medium.sigma_surface = sigma_surface

        pc = np.nanmax(np.asarray(altimodel.run(sensor, medium_cal, parallel_computation=False).sigma()))
        pr = np.nanmax(np.asarray(altimodel.run(sensor, medium, parallel_computation=False).sigma()))
        out.append(10 * np.log10(pc / pr))
    return np.array(out)
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def fig4(out_dir, curves):
    """Fig. 4: mean square slope of both interfaces."""
    roughs = [0.01, 0.03, 0.05, 0.1, 0.5, 1]
    lrs = axis_ratios()
    colors = sns.color_palette("viridis", len(roughs))
    sns.set_style("whitegrid")
    plt.figure()
    for i, rough in enumerate(roughs):
        y = feature_curve(lrs, rough, rough)
        curves.append(pd.DataFrame({"figure": 4, "case": f"MSS {rough}", "axis_ratio": lrs, "feature_dB": y}))
        plt.plot(lrs, y, ls='-', c=colors[i], lw=4, label=str(rough))
    plt.ylabel('Backscatter coefficient (dB)', size=12)
    plt.xlabel(XLABEL, size=12)
    plt.xscale('log')
    plt.legend(title='Mean Square Slope')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'sensitivity_analysis_mss.png'), dpi=300)
    plt.close()


def fig5(out_dir, curves):
    """Fig. 5: decoupled mean square slopes of the air-snow and snow-ice interfaces."""
    scenarios = [("Baseline (both = 0.03)", 0.03, 0.03),
                 ("Smooth snow (0.01) / rough ice (0.05)", 0.01, 0.05),
                 ("Rough snow (0.05) / smooth ice (0.01)", 0.05, 0.01)]
    lrs = axis_ratios(step_large=1)
    colors = sns.color_palette("Set1", len(scenarios))
    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 6))
    for i, (name, mss_air_snow, mss_snow_ice) in enumerate(scenarios):
        y = feature_curve(lrs, mss_air_snow, mss_snow_ice)
        curves.append(pd.DataFrame({"figure": 5, "case": name, "axis_ratio": lrs, "feature_dB": y}))
        plt.plot(lrs, y, ls='-', c=colors[i], lw=3, label=name)
    plt.ylabel('Backscatter coefficient (dB)', size=12)
    plt.xlabel(XLABEL, size=12)
    plt.xscale('log')
    plt.legend(title='Interface MSS scenarios')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'sensitivity_analysis_mss_decoupled.png'), dpi=300)
    plt.close()


def fig6(out_dir, curves):
    """Fig. 6: large-scale roughness (RMS height of the surface topography of the rough run), MSS 0.03."""
    sigma_surfaces = [0, 0.5, 1, 1.5, 2, 2.5, 3, 3.5, 4]
    lrs = axis_ratios()
    colors = sns.color_palette("viridis", len(sigma_surfaces))
    sns.set_style("whitegrid")
    plt.figure()
    for i, sigma in enumerate(sigma_surfaces):
        y = feature_curve(lrs, 0.03, 0.03, sigma_surface=sigma)
        curves.append(pd.DataFrame({"figure": 6, "case": f"sigma_surface {sigma} m", "axis_ratio": lrs,
                                    "feature_dB": y}))
        plt.plot(lrs, y, ls='-', c=colors[i], lw=2, label=f'$\\sigma$ = {sigma} m')
    plt.ylabel('Backscatter coefficient (dB)', size=12)
    plt.xlabel(XLABEL, size=12)
    plt.xscale('log')
    plt.legend(title='Large-scale roughness')
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'sensitivity_analysis_large_scale.png'), dpi=300)
    plt.close()


def fig7(out_dir, training_csv=None):
    """Fig. 7: training feature (standardized over the dataset) against the real and imaginary permittivity."""
    if training_csv:
        train = pd.read_csv(training_csv)
    else:
        train = rf_eps_training.rf_eps_training_dataset_generation()
        train.to_csv(os.path.join(out_dir, 'train_ep_sig.csv'), index=False)
    train = train.copy()
    train['backscatter'] = StandardScaler().fit_transform(train[['backscatter']])[:, 0]

    sns.set_style("whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [(0, 0, 'epre', 'tice'), (0, 1, 'epre', 'sice'), (1, 0, 'epim', 'tice'), (1, 1, 'epim', 'sice')]
    for r, c, x, colour in panels:
        sc = axes[r, c].scatter(train[x], train['backscatter'], c=train[colour], s=15,
                                cmap='cmo.thermal' if colour == 'tice' else 'cmo.haline')
        axes[r, c].set_xlabel('Real part - Permittivity' if x == 'epre' else 'Imaginary part - Permittivity',
                              fontsize=12)
        axes[r, c].set_ylabel('Backscatter [scaled] (dB)', fontsize=12)
        axes[r, c].set_xlim((3.25, 5) if x == 'epre' else (0, 3))
        cbar = plt.colorbar(sc, ax=axes[r, c])
        cbar.set_label('Temperature (K)' if colour == 'tice' else 'Salinity', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'simulated_sig0_ep_heatmaps.png'), dpi=300)
    plt.close()
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
def main():
    parser = argparse.ArgumentParser(description="Figs 4-7: SMRT sensitivity of the training feature and training set.")
    parser.add_argument("--out", default=".", help="output folder")
    parser.add_argument("--figs", nargs="+", type=int, default=[4, 5, 6, 7], choices=[4, 5, 6, 7])
    parser.add_argument("--training-csv", default=None, help="training dataset for Fig. 7 (generated if omitted)")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    curves = []
    for n, f in ((4, fig4), (5, fig5), (6, fig6)):
        if n in args.figs:
            f(args.out, curves)
    if curves:
        pd.concat(curves, ignore_index=True).to_csv(os.path.join(args.out, 'sensitivity_curves.csv'), index=False)
    if 7 in args.figs:
        fig7(args.out, args.training_csv)


if __name__ == "__main__":
    main()
#---------------------------------------------------------------------------------------------------------------------------------------------------------------#
