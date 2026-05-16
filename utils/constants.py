"""
utils/constants.py
==================
Physical constants and default optical parameters used throughout the simulator.

All values are in SI units unless explicitly stated otherwise.
We work in meters for distances and radians for phases.
"""

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Fundamental physical constants
# ─────────────────────────────────────────────────────────────────────────────
SPEED_OF_LIGHT = 2.998e8          # c  [m/s]  — speed of light in vacuum
PLANCK_CONSTANT = 6.626e-34        # h  [J·s]  — Planck's constant

# ─────────────────────────────────────────────────────────────────────────────
# Default optical simulation parameters
# These can all be overridden when constructing Wave or Simulation objects.
# ─────────────────────────────────────────────────────────────────────────────
WAVELENGTH_DEFAULT   = 532e-9      # λ  [m]   — green laser (532 nm, HeNe-like)
PIXEL_SIZE_DEFAULT   = 2e-6        # Δx [m]   — sensor/grid pixel pitch
GRID_SIZE_DEFAULT    = 1024        # N        — number of pixels per side

# ─────────────────────────────────────────────────────────────────────────────
# Derived helpers
# ─────────────────────────────────────────────────────────────────────────────
def wavenumber(wavelength: float = WAVELENGTH_DEFAULT) -> float:
    """
    k = 2π / λ   [rad/m]

    The wavenumber encodes how fast the phase accumulates with distance.
    A wave travels one full 2π cycle over one wavelength λ.
    """
    return 2.0 * np.pi / wavelength


def frequency(wavelength: float = WAVELENGTH_DEFAULT) -> float:
    """
    ν = c / λ   [Hz]
    """
    return SPEED_OF_LIGHT / wavelength


def angular_frequency(wavelength: float = WAVELENGTH_DEFAULT) -> float:
    """
    ω = 2π · ν   [rad/s]
    """
    return 2.0 * np.pi * frequency(wavelength)


# ─────────────────────────────────────────────────────────────────────────────
# Colour map suggestions (for consistent plotting style)
# ─────────────────────────────────────────────────────────────────────────────
CMAP_INTENSITY  = "inferno"        # heat-like; suits intensity / irradiance
CMAP_PHASE      = "hsv"            # cyclic; wraps correctly for phase [-π, π]
CMAP_FIELD_REAL = "RdBu_r"        # diverging; suits signed real component
CMAP_HOLOGRAM   = "gray"           # photographic look for recorded holograms
CMAP_SPECTRUM   = "plasma"         # Fourier spectrum / power spectral density
