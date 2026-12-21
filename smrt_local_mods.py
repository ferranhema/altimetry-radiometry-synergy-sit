"""Mixing formulas used for the RF-eps training simulations, for use with upstream SMRT.

These functions were added to a local SMRT checkout (base commit 48ab032, v1.1.0-30) for the simulations of the
paper; they are not part of upstream SMRT. The function bodies are unchanged. Only the imports come from upstream
SMRT, so the functions can be passed to derived_IBA() without editing SMRT:

    from smrt.emmodel.iba import derived_IBA
    from smrt_local_mods import polder_van_santen_mod
    model = make_model(derived_IBA(polder_van_santen_mod), "nadir_lrm_altimetry")

polder_van_santen_mod computes the effective permittivity of the ice for brine inclusions of a given axis ratio
(length_ratio). In the training simulations, the IBA scattering coefficient uses the depolarization factors of
spheres for every axis ratio, so the inclusion shape enters the simulated backscatter through the effective
permittivity (see rf-eps_training.py).
"""

import numpy as np

from smrt.core.layer import layer_properties


def depolarization_factors_mod(length_ratio):
    Na = ((1) / (1 + 1.6*(length_ratio) + 0.4*(length_ratio)**2))
    Nb = 0.5 * (1 - Na)
    Nc = Nb
    #print('Depolarization factors: ', Na, Nb, Nc)
    return np.array([Na, Nb, Nc])


def e_eff_ps(vi, e0, e1, e_eff, Na, Nb, Nc):
    va = 1 - Na
    vb = 1 - Nb
    vc = 1 - Nc
    e_eff_a1 = (vi * (e1 - e0) * (e0 + va*(e_eff - e0))) / (3 * (e0 + va*(e_eff - e0) + Na*(e1 - e0)))
    e_eff_a2 = (vi * Na*(e1 - e0)) / (3 * (e0 + va*(e_eff - e0) + Na*(e1 - e0)))
    e_eff_b1 = (vi * (e1 - e0) * (e0 + vb*(e_eff - e0))) / (3 * (e0 + vb*(e_eff - e0) + Nb*(e1 - e0)))
    e_eff_b2 = (vi * Nb*(e1 - e0)) / (3 * (e0 + vb*(e_eff - e0) + Nb*(e1 - e0)))
    e_eff_c1 = (vi * (e1 - e0) * (e0 + vc*(e_eff - e0))) / (3 * (e0 + vc*(e_eff - e0) + Nc*(e1 - e0)))
    e_eff_c2 = (vi * Nc*(e1 - e0)) / (3 * (e0 + vc*(e_eff - e0) + Nc*(e1 - e0)))
    return e_eff_a1, e_eff_a2, e_eff_b1, e_eff_b2, e_eff_c1, e_eff_c2

@layer_properties('frac_volume', 'length_ratio')
def polder_van_santen_mod(frac_volume, e0, eps, length_ratio):
    """
    :param frac_volume: Fractional volume of inclusions
    :param e0: Permittivity of background (default is 1)
    :param eps: Permittivity of scattering material (default is 3.185 to compare with MEMLS)
    :param length_ratio: Length_ratio. Used to estimate depolarization factors when they are not given.
    :returns: Effective permittivity
    """
    Na, Nb, Nc = depolarization_factors_mod(length_ratio)
    m=0
    measureA=1.2
    measureB=1.2
    vi = frac_volume
    e_eff0 = e0
    while (measureA > 0.001 or measureB > 0.001):
        e_eff_a1, e_eff_a2, e_eff_b1, e_eff_b2, e_eff_c1, e_eff_c2 = e_eff_ps(vi, e0, eps, e_eff0, Na, Nb, Nc)
        est = e0 + ((e_eff_a1 + e_eff_b1 + e_eff_c1) * (1 - (e_eff_a2 + e_eff_b2 + e_eff_c2))**-1)
        measureA=np.abs(np.real(e_eff0)-np.real(est))
        measureB=np.abs(np.imag(e_eff0)-np.imag(est))
        e_eff0=est
        m=m+1
        #if vi<0.1:
        #    break
        if m>30:
            break
    return e_eff0

def e_eff_i(e_eff, e0, eps, Ni, frac_volume):
    e0 = e0
    e1 = eps
    vi = frac_volume
    v = 0 #Maxwell-Garnett
    e_eff_i1 = (vi * (e1 - e0) * (e0 + v*(e_eff - e0))) / (3 * (e0 + v*(e_eff - e0) + Ni*(e1 - e0)))
    e_eff_i2 = (vi * Ni*(e1 - e0)) / (3 * (e0 + v*(e_eff - e0) + Ni*(e1 - e0)))
    return e_eff_i1, e_eff_i2

@layer_properties('frac_volume', 'length_ratio')
def maxwell_garnett_mod(frac_volume, e0, eps, length_ratio):

    # If a length ratio is not specified, assumes spherical isotropy
    #if length_ratio is None:
    #    print(length_ratio)
    #    return e0

    #print(length_ratio)

    Na, Nb, Nc = depolarization_factors_mod(length_ratio)
    m=0
    measureA=1.2
    measureB=1.2
    e_eff0 = e0
    while (measureA > 0.001 or measureB > 0.001):
        e_eff_a1, e_eff_a2 = e_eff_i(e_eff0, e0, eps, Na, frac_volume)
        e_eff_b1, e_eff_b2 = e_eff_i(e_eff0, e0, eps, Nb, frac_volume)
        e_eff_c1, e_eff_c2 = e_eff_i(e_eff0, e0, eps, Nc, frac_volume)
        est = e0 + ((e_eff_a1 + e_eff_b1 + e_eff_c1) * (1 - (e_eff_a2 + e_eff_b2 + e_eff_c2))**-1)
        measureA=np.abs(np.real(e_eff0)-np.real(est))
        measureB=np.abs(np.imag(e_eff0)-np.imag(est))
        e_eff0=est
        m=m+1
        #if vi<0.1:
        #    break
        if m>30:
            break
    #print(e_eff0)
    return e_eff0
