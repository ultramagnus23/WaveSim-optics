"""
core/propagation.py
===================
Wave propagation engines — carry a field from z=0 to z=d.

THEORY OVERVIEW
---------------
Starting from the Huygens-Fresnel integral, we have three progressively
simpler approximations:

1. ANGULAR SPECTRUM  (exact within scalar theory, any distance)
   Decomposes the field into plane waves, propagates each independently.

2. FRESNEL (near-field, paraxial)
   Applies the paraxial approximation  √(1-u²) ≈ 1 - u²/2
   Result: a convolution with a quadratic-phase kernel (chirp).

3. FRAUNHOFER (far-field)
   Applies Fresnel + additional approximation that the field is observed
   far enough that the quadratic phase in the source plane is negligible.
   Result: the field is proportional to the Fourier transform of the aperture.

   Condition: z >> π(x_max)² / λ    (Fraunhofer number N_F << 1)

ALL THREE support FFT-based computation — O(N² log N) instead of O(N⁴).

─────────────────────────────────────────────────────────────────────────────
FRESNEL PROPAGATION (Transfer-Function / FFT form)
─────────────────────────────────────────────────────────────────────────────
The Fresnel diffraction integral in 2-D:

    U(x,y,z) = (e^{ikz} / iλz) ∬ u(x',y',0) · exp[iπ/λz · ((x-x')²+(y-y')²)] dx'dy'

This is a convolution:  U = u ⊛ h_Fresnel

Taking the Fourier transform turns convolution into multiplication:

    Ũ(fx,fy,z) = ũ(fx,fy) · H(fx,fy,z)

The Fresnel transfer function is:

    H(fx,fy,z) = exp(ikz) · exp(-iπλz(fx²+fy²))

This is a CHIRP in the frequency domain — a quadratic phase ramp.
The FFT approach:
    1. FFT the input field
    2. Multiply by H(fx,fy,z)
    3. IFFT back to get the propagated field

─────────────────────────────────────────────────────────────────────────────
ANGULAR SPECTRUM PROPAGATION
─────────────────────────────────────────────────────────────────────────────
Every field can be written as a superposition of plane waves:

    u(x,y,0) = ∬ A(fx,fy) · exp[i2π(fx·x + fy·y)] dfx dfy

Each plane wave exp[i2π(fx·x+fy·y)] travelling in direction (fx,fy,fz) where

    fz = √(1/λ² - fx² - fy²)     [real → propagating]
       = i√(fx²+fy²-1/λ²)        [imaginary → evanescent, decaying]

After propagating distance z, each plane-wave component picks up phase:

    A(fx,fy,z) = A(fx,fy,0) · exp(i2π·fz·z)

So the transfer function is:

    H_AS(fx,fy,z) = exp(i·2π·z · √(1/λ² - fx² - fy²))

This is EXACT within scalar theory (no paraxial approximation).
Evanescent components (fx²+fy²>1/λ²) are filtered out (they decay
exponentially and carry no energy to the far field).

─────────────────────────────────────────────────────────────────────────────
FRAUNHOFER / FAR-FIELD
─────────────────────────────────────────────────────────────────────────────
At large z the Fresnel result simplifies to:

    U(x,y,z) ∝ ℱ{ u(x',y',0) }|_{fx=x/(λz), fy=y/(λz)}

i.e. the field at (x,y,z) equals the spatial Fourier transform of the aperture
evaluated at spatial frequency (x/λz, y/λz).

This is the foundation of:
  • Single/double slit diffraction patterns
  • Airy disk from a circular aperture
  • Lens-based Fourier processing (4-f systems)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from core.wave import WaveField


# ─────────────────────────────────────────────────────────────────────────────
# Helper: frequency coordinate arrays
# ─────────────────────────────────────────────────────────────────────────────

def _freq_coords(Ny: int, Nx: int, dx: float, dy: float):
    """
    Generate spatial frequency coordinate grids [cycles/m] for an N-point
    grid with pixel pitch dx.

    The frequency spacing is Δf = 1/(N·Δx) and the range is [-1/(2Δx), +1/(2Δx))
    — the Nyquist limit.  numpy.fft.fftfreq handles the correct ordering.
    """
    fx = np.fft.fftfreq(Nx, d=dx)   # [cycles/m]
    fy = np.fft.fftfreq(Ny, d=dy)
    Fx, Fy = np.meshgrid(fx, fy)
    return Fx, Fy


# ─────────────────────────────────────────────────────────────────────────────
# 1. Angular Spectrum Propagation  (exact, any z)
# ─────────────────────────────────────────────────────────────────────────────

def angular_spectrum(wave: WaveField, z: float, band_limit: bool = True) -> WaveField:
    """
    Propagate a WaveField by distance z using the Angular Spectrum method.

    H(fx,fy) = exp[ i·2π·z · √(1/λ² - fx² - fy²) ]   propagating components
             = 0                                         evanescent components

    Parameters
    ----------
    wave       : input WaveField at z=0
    z          : propagation distance [m]
    band_limit : if True, zero-out evanescent components (fx²+fy²>1/λ²)

    Returns
    -------
    Propagated WaveField at plane z.

    Notes
    -----
    The FFT is applied without fftshift — the transfer function is computed in
    the "unshifted" FFT ordering (DC at corner) for efficiency.  The physical
    output is correctly centred because IFFT restores the spatial layout.
    """
    Ny, Nx = wave.shape
    lam = wave.wavelength
    Fx, Fy = _freq_coords(Ny, Nx, wave.dx, wave.dy)

    # Squared spatial frequency magnitude
    f_sq = Fx ** 2 + Fy ** 2
    f_max_sq = (1.0 / lam) ** 2

    # Transfer function: real argument for propagating, imaginary for evanescent
    under_root = f_max_sq - f_sq
    propagating = under_root >= 0

    fz = np.where(propagating, np.sqrt(np.maximum(under_root, 0.0)), 0.0)
    H = np.exp(1j * 2.0 * np.pi * z * fz)

    if band_limit:
        H[~propagating] = 0.0          # kill evanescent components

    # Angular spectrum propagation: FFT → multiply H → IFFT
    A = np.fft.fft2(wave.field)
    A_prop = A * H
    field_prop = np.fft.ifft2(A_prop)

    return WaveField(field_prop, wave.dx, wave.dy, wave.wavelength)


# ─────────────────────────────────────────────────────────────────────────────
# 2. Fresnel Propagation  (paraxial, near-to-mid field)
# ─────────────────────────────────────────────────────────────────────────────

def fresnel_propagate(wave: WaveField, z: float) -> WaveField:
    """
    Fresnel propagation via transfer-function (TF) method.

    Transfer function:
        H(fx,fy) = exp(ikz) · exp(-iπλz(fx²+fy²))

    Valid when:  z >> (N·Δx)² / (λ)   — field doesn't alias during propagation.
    Equivalently, the Fresnel number  NF = a²/(λz) should not be too large.

    Parameters
    ----------
    wave  : input WaveField
    z     : propagation distance [m]

    Returns
    -------
    Propagated WaveField.

    Physical meaning of the transfer function:
    - exp(ikz)           : global phase shift from travelling z metres
    - exp(-iπλz·f²)      : frequency-dependent phase; high spatial frequencies
                           diffract more (larger angles → faster phase winding).
                           This is what causes a sharp aperture to spread out.
    """
    Ny, Nx = wave.shape
    lam = wave.wavelength
    k = wave.k

    Fx, Fy = _freq_coords(Ny, Nx, wave.dx, wave.dy)

    # Fresnel transfer function — a chirp in spatial-frequency space
    H = np.exp(1j * k * z) * np.exp(-1j * np.pi * lam * z * (Fx**2 + Fy**2))

    # Apply: FFT → H → IFFT
    U = np.fft.ifft2(np.fft.fft2(wave.field) * H)
    return WaveField(U, wave.dx, wave.dy, wave.wavelength)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Fraunhofer / Far-field Diffraction
# ─────────────────────────────────────────────────────────────────────────────

def fraunhofer(wave: WaveField, z: float) -> tuple[WaveField, NDArray, NDArray]:
    """
    Far-field diffraction pattern — proportional to the spatial Fourier transform
    of the aperture field.

        U(x,y,z) = (e^{ikz}·e^{ik(x²+y²)/(2z)}) / (iλz) · ℱ{u}|_{fx=x/(λz)}

    Parameters
    ----------
    wave : input aperture field
    z    : observation distance [m]  (should satisfy Fraunhofer condition)

    Returns
    -------
    field_far : WaveField at the far-field plane
    x_obs     : x coordinate array at observation plane [m]
    y_obs     : y coordinate array at observation plane [m]

    Notes
    -----
    The observation plane coordinates map as:
        x = fx · λ · z,  so  Δx_obs = λz / (N · Δx_src)

    The prefactor  1/(iλz) sets the absolute field amplitude; for visualisation
    we usually care only about the intensity |U|², so the phase of the prefactor
    is irrelevant.
    """
    Ny, Nx = wave.shape
    lam = wave.wavelength
    k = wave.k

    # FFT of the aperture (unshifted then shifted to put DC at centre)
    U_fft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(wave.field)))

    # Observation plane pixel size follows from uncertainty principle:
    #   Δf = 1/(N·Δx)  →  Δx_obs = λ·z · Δf = λ·z/(N·Δx)
    dx_obs = lam * z / (Nx * wave.dx)
    dy_obs = lam * z / (Ny * wave.dy)

    # Observation coordinates
    x_obs = (np.arange(Nx) - Nx // 2) * dx_obs
    y_obs = (np.arange(Ny) - Ny // 2) * dy_obs
    X_obs, Y_obs = np.meshgrid(x_obs, y_obs)

    # Phase prefactor (spherical phase at observation plane)
    prefactor = (np.exp(1j * k * z) / (1j * lam * z)) * wave.dx * wave.dy
    quadratic_phase = np.exp(1j * k / (2 * z) * (X_obs**2 + Y_obs**2))
    U_far = prefactor * quadratic_phase * U_fft

    return WaveField(U_far, dx_obs, dy_obs, lam), x_obs, y_obs


# ─────────────────────────────────────────────────────────────────────────────
# 4. Multi-step Fresnel  (for large z — avoids aliasing)
# ─────────────────────────────────────────────────────────────────────────────

def fresnel_multistep(wave: WaveField, z_total: float, n_steps: int = 4) -> WaveField:
    """
    Propagate distance z_total in n_steps equal steps.

    Useful when z_total is so large that the transfer function oscillates
    faster than the grid can resolve (aliasing).  Breaking into steps keeps
    each step within the validity regime.

    Validity per step:  Δz < (N·Δx)² / λ  / (some safety factor)
    """
    dz = z_total / n_steps
    result = wave
    for _ in range(n_steps):
        result = fresnel_propagate(result, dz)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 5. Fresnel number calculator
# ─────────────────────────────────────────────────────────────────────────────

def fresnel_number(a: float, z: float, wavelength: float) -> float:
    """
    Fresnel number:  NF = a² / (λ·z)

    Characterises the diffraction regime:
        NF >> 1  →  geometric optics / near field  (Fresnel regime)
        NF ~  1  →  Fresnel diffraction
        NF << 1  →  Fraunhofer (far field / Fourier optics)

    Parameters
    ----------
    a  : aperture half-width [m]
    z  : propagation distance [m]
    """
    return a**2 / (wavelength * z)
