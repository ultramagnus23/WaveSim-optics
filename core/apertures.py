"""
core/apertures.py
=================
Aperture functions and transmission masks.

Physical context
----------------
An aperture is a spatial constraint on the wave field — it transmits light
only where its transmission function t(x,y) ≠ 0.  The field immediately
after the aperture plane is:

    u_after(x,y) = u_before(x,y) · t(x,y)

Diffraction is the wave-optical consequence of this truncation: after
propagation, energy spreads beyond the geometric shadow (Huygens' principle).

The spatial Fourier transform of t(x,y) gives the far-field diffraction pattern
(Fraunhofer regime).  Key transforms to know:

    Rectangular slit  ↔  sinc function
    Circular aperture ↔  jinc / Airy disk
    Two delta spikes  ↔  cosine fringes   (Young's double slit!)
    Gaussian aperture ↔  Gaussian         (Fourier self-similar)
    Comb of slits     ↔  comb of sinc's   (diffraction grating)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from core.wave import WaveField
from utils.constants import PIXEL_SIZE_DEFAULT, GRID_SIZE_DEFAULT


def _make_grid(Ny, Nx, dx):
    x = (np.arange(Nx) - Nx // 2) * dx
    y = (np.arange(Ny) - Ny // 2) * dx
    return np.meshgrid(x, y)


# ─────────────────────────────────────────────────────────────────────────────
# Single slit
# ─────────────────────────────────────────────────────────────────────────────

def single_slit(
    Ny: int = GRID_SIZE_DEFAULT,
    Nx: int = GRID_SIZE_DEFAULT,
    slit_width: float = 50e-6,
    dx: float = PIXEL_SIZE_DEFAULT,
    orientation: str = "vertical",
) -> NDArray:
    """
    1-D rectangular slit aperture:

        t(x,y) = rect(x / w)   (vertical slit, transmitting in x-direction)

    where rect(u) = 1 if |u| ≤ 1/2, else 0.

    Far-field pattern (Fraunhofer):
        I(θ) ∝ sinc²(w·sin(θ)/λ)   where sinc(u) = sin(πu)/(πu)

    The sinc² pattern has:
        - central maximum half-width: Δθ = λ/w
        - first zeros at:             sin(θ) = ±λ/w
    Narrower slit → wider diffraction (Heisenberg's uncertainty principle analog).
    """
    X, Y = _make_grid(Ny, Nx, dx)
    if orientation == "vertical":
        mask = (np.abs(X) <= slit_width / 2).astype(float)
    else:
        mask = (np.abs(Y) <= slit_width / 2).astype(float)
    return mask


def double_slit(
    Ny: int = GRID_SIZE_DEFAULT,
    Nx: int = GRID_SIZE_DEFAULT,
    slit_width: float = 50e-6,
    slit_separation: float = 200e-6,
    dx: float = PIXEL_SIZE_DEFAULT,
    orientation: str = "vertical",
) -> NDArray:
    """
    Double-slit aperture (Young's experiment):

        t(x) = rect((x - d/2)/w) + rect((x + d/2)/w)

    Far-field intensity pattern (interference × diffraction envelope):

        I(θ) ∝ cos²(π·d·sin(θ)/λ) · sinc²(w·sin(θ)/λ)
                ↑ interference fringes   ↑ single-slit envelope

    The cosine² term creates the equally-spaced INTERFERENCE FRINGES.
    The sinc² term is the DIFFRACTION ENVELOPE that modulates the fringe
    visibility and can suppress certain fringe orders (missing orders when
    d/w is an integer).

    Fringe spacing:  Δθ = λ/d  (smaller slit separation → coarser fringes)
    Envelope null:   sin(θ) = λ/w
    """
    X, Y = _make_grid(Ny, Nx, dx)
    coord = X if orientation == "vertical" else Y
    half_d = slit_separation / 2
    mask = (
        (np.abs(coord - half_d) <= slit_width / 2) |
        (np.abs(coord + half_d) <= slit_width / 2)
    ).astype(float)
    return mask


def multi_slit(
    Ny: int = GRID_SIZE_DEFAULT,
    Nx: int = GRID_SIZE_DEFAULT,
    slit_width: float = 30e-6,
    slit_separation: float = 150e-6,
    n_slits: int = 5,
    dx: float = PIXEL_SIZE_DEFAULT,
) -> NDArray:
    """
    N-slit diffraction grating:

    Far-field intensity:

        I(θ) ∝ sinc²(w·sinθ/λ) · [sin(N·π·d·sinθ/λ) / sin(π·d·sinθ/λ)]²
                ↑ single-slit envelope   ↑ N-slit interference term

    As N increases:
    - Principal maxima become sharper (resolution improves)
    - Angular positions stay fixed at sin(θ) = m·λ/d  (m = 0, ±1, ±2, ...)
    - Between each pair of principal maxima there are N-2 secondary maxima
    This is the operating principle of DIFFRACTION GRATINGS in spectroscopy.
    """
    X, Y = _make_grid(Ny, Nx, dx)
    mask = np.zeros((Ny, Nx))
    for n in range(n_slits):
        centre = (n - (n_slits - 1) / 2) * slit_separation
        mask += (np.abs(X - centre) <= slit_width / 2).astype(float)
    return np.clip(mask, 0, 1)


def circular_aperture(
    Ny: int = GRID_SIZE_DEFAULT,
    Nx: int = GRID_SIZE_DEFAULT,
    radius: float = 200e-6,
    dx: float = PIXEL_SIZE_DEFAULT,
) -> NDArray:
    """
    Circular pupil function — models a circular lens aperture.

    Far-field (Fraunhofer) pattern:

        I(r) ∝ [2 J₁(πD·r/(λz)) / (πD·r/(λz))]²  — Airy pattern

    where J₁ is the first-order Bessel function and D=2R is the diameter.
    The Airy disk radius (to first zero): r_Airy = 1.22 λz/D.

    This formula is the basis of the RAYLEIGH CRITERION for optical resolution:
        θ_min = 1.22 λ/D  (smallest resolvable angle, e.g. for a telescope).
    """
    X, Y = _make_grid(Ny, Nx, dx)
    return (np.sqrt(X**2 + Y**2) <= radius).astype(float)


def annular_aperture(
    Ny: int = GRID_SIZE_DEFAULT,
    Nx: int = GRID_SIZE_DEFAULT,
    inner_radius: float = 100e-6,
    outer_radius: float = 250e-6,
    dx: float = PIXEL_SIZE_DEFAULT,
) -> NDArray:
    """
    Annular (ring) aperture — used in phase-contrast microscopy and some
    telescopes to suppress the central diffraction lobe.

    Fourier transform of an annulus is a difference of Airy disks:
    ℱ{annulus} ∝ J₁(outer) - J₁(inner) (scaled)
    """
    X, Y = _make_grid(Ny, Nx, dx)
    r = np.sqrt(X**2 + Y**2)
    return ((r >= inner_radius) & (r <= outer_radius)).astype(float)


def gaussian_aperture(
    Ny: int = GRID_SIZE_DEFAULT,
    Nx: int = GRID_SIZE_DEFAULT,
    sigma: float = 150e-6,
    dx: float = PIXEL_SIZE_DEFAULT,
) -> NDArray:
    """
    Gaussian soft aperture — no hard edge, so no sidelobes in far field.

        t(x,y) = exp(-(x²+y²)/(2σ²))

    Fourier transform:  rect → sinc (hard), Gauss → Gauss (soft).
    Used in beam shaping optics to produce clean far-field spots.
    """
    X, Y = _make_grid(Ny, Nx, dx)
    return np.exp(-(X**2 + Y**2) / (2 * sigma**2))


def zone_plate(
    Ny: int = GRID_SIZE_DEFAULT,
    Nx: int = GRID_SIZE_DEFAULT,
    focal_length: float = 0.1,
    dx: float = PIXEL_SIZE_DEFAULT,
    wavelength: float = 532e-9,
) -> NDArray:
    """
    Binary Fresnel zone plate — acts as a diffractive lens.

    Zone plate rings alternate between transparent and opaque.
    Zone radii:  r_m = √(m·λ·f)   (m = 1,2,3,...)

    The zone plate focuses light at distance f by constructive interference:
    waves from alternate transparent zones arrive at the focus in phase.

    Phase version (kinoform) concentrates more energy into the +1 order.
    This is related to holographic lenses and digital holography.
    """
    X, Y = _make_grid(Ny, Nx, dx)
    r2 = X**2 + Y**2
    # Zone index: m(r) = r² / (λ·f)
    m = r2 / (wavelength * focal_length)
    # Binary zone plate: transparent where m is in [0,1), [2,3), ...
    return (np.floor(m) % 2 == 0).astype(float)


def apply_aperture_to_wave(wave: WaveField, mask: NDArray) -> WaveField:
    """Apply a transmission mask to a wave field."""
    from core.wave import WaveField as WF
    return WF(wave.field * mask, wave.dx, wave.dy, wave.wavelength)
