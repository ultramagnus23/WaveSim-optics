"""
simulations/diffraction.py
==========================
Double slit, single slit, and multi-slit diffraction simulations.
"""

from __future__ import annotations
import numpy as np
from core.wave import WaveField
from core.apertures import single_slit, double_slit, multi_slit, circular_aperture
from core.propagation import fresnel_propagate, fraunhofer, fresnel_number
from utils.constants import WAVELENGTH_DEFAULT, PIXEL_SIZE_DEFAULT, GRID_SIZE_DEFAULT


def simulate_double_slit(
    wavelength: float = WAVELENGTH_DEFAULT,
    slit_width: float = 50e-6,
    slit_separation: float = 200e-6,
    propagation_distance: float = 0.5,
    dx: float = PIXEL_SIZE_DEFAULT,
    N: int = GRID_SIZE_DEFAULT,
) -> dict:
    """
    Full double-slit simulation: plane wave → aperture → propagation → pattern.

    Returns dict with all intermediate fields for visualization.
    """
    # 1. Incident plane wave
    incident = WaveField.plane_wave(N, N, amplitude=1.0, dx=dx, wavelength=wavelength)

    # 2. Double-slit aperture mask
    mask = double_slit(N, N, slit_width, slit_separation, dx)

    # 3. Field just after aperture
    after_aperture = WaveField(incident.field * mask, dx, dx, wavelength)

    # 4. Propagate
    NF = fresnel_number(slit_separation / 2, propagation_distance, wavelength)
    if NF < 0.1:
        propagated, x_obs, y_obs = fraunhofer(after_aperture, propagation_distance)
    else:
        propagated = fresnel_propagate(after_aperture, propagation_distance)
        x_obs = (np.arange(N) - N // 2) * dx
        y_obs = x_obs.copy()

    # 5. Analytical prediction for comparison
    x_obs_1d = x_obs if hasattr(x_obs, '__len__') else (np.arange(N) - N // 2) * dx
    theta = np.arctan(x_obs_1d / propagation_distance)
    alpha = np.pi * slit_width * np.sin(theta) / wavelength
    delta = np.pi * slit_separation * np.sin(theta) / wavelength
    sinc_term = np.sinc(alpha / np.pi)  # numpy sinc = sin(πx)/(πx)
    I_analytical = (np.cos(delta) * sinc_term) ** 2

    return {
        "incident": incident,
        "mask": mask,
        "after_aperture": after_aperture,
        "propagated": propagated,
        "x_obs": x_obs_1d,
        "I_analytical": I_analytical,
        "fresnel_number": NF,
        "params": {
            "wavelength": wavelength,
            "slit_width": slit_width,
            "slit_separation": slit_separation,
            "z": propagation_distance,
        }
    }


def simulate_single_slit(
    wavelength: float = WAVELENGTH_DEFAULT,
    slit_width: float = 80e-6,
    propagation_distance: float = 0.3,
    dx: float = PIXEL_SIZE_DEFAULT,
    N: int = GRID_SIZE_DEFAULT,
) -> dict:
    """Single slit diffraction — sinc² envelope."""
    incident = WaveField.plane_wave(N, N, amplitude=1.0, dx=dx, wavelength=wavelength)
    mask = single_slit(N, N, slit_width, dx)
    after_aperture = WaveField(incident.field * mask, dx, dx, wavelength)
    propagated = fresnel_propagate(after_aperture, propagation_distance)

    x_obs = (np.arange(N) - N // 2) * dx
    theta = np.arctan(x_obs / propagation_distance)
    alpha = np.pi * slit_width * np.sin(theta) / wavelength
    I_analytical = np.sinc(alpha / np.pi) ** 2

    return {
        "incident": incident, "mask": mask,
        "after_aperture": after_aperture, "propagated": propagated,
        "x_obs": x_obs, "I_analytical": I_analytical,
        "params": {"wavelength": wavelength, "slit_width": slit_width, "z": propagation_distance}
    }
