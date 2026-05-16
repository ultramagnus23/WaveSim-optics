"""
core/wave.py
============
Complex wave field representation — the mathematical heart of the simulator.

THEORY
------
In scalar diffraction theory (paraxial regime) a monochromatic coherent wave
is fully described by its complex amplitude:

    E(x, y) = A(x, y) · exp[ i φ(x, y) ]

where
    A(x, y) ∈ ℝ≥0   — amplitude  (related to brightness / field strength)
    φ(x, y) ∈ ℝ     — phase      (spatial position in the oscillation cycle)
    i               — imaginary unit

The full time-varying field is:

    Ẽ(x, y, t) = Re{ E(x, y) · exp(-i ω t) }

but since detectors (cameras, eyes) integrate over many oscillation cycles
they are only sensitive to the time-averaged intensity:

    I(x, y) = |E(x, y)|²  =  A(x, y)²

This is why we can drop the temporal factor and work entirely with the
complex envelope E(x, y) — a phasor field.

HOLOGRAPHIC RELEVANCE
---------------------
Phase φ(x, y) is invisible to ordinary detectors, but it encodes depth and
3-D information.  Holography's trick is to make phase visible by interfering
the unknown "object" wave with a known "reference" wave R:

    I_recorded = |E_object + R|²
               = |E_obj|² + |R|² + E_obj·R* + E_obj*·R
                 ↑ DC bias             ↑ holographic terms

The cross-terms carry E_obj (amplitude AND phase). Illuminating the hologram
with R again recovers E_obj — reconstruction.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from utils.constants import wavenumber, WAVELENGTH_DEFAULT, PIXEL_SIZE_DEFAULT, GRID_SIZE_DEFAULT


class WaveField:
    """
    A 2-D complex scalar wave field on a uniform rectangular grid.

    Parameters
    ----------
    field   : complex NDArray (N, M)
              The complex amplitude E(x, y).  Can be initialised to zeros and
              built up with the helper factory methods below.
    dx      : float  — pixel pitch in x  [m]
    dy      : float  — pixel pitch in y  [m]  (defaults to dx)
    wavelength : float  — optical wavelength [m]

    Attributes
    ----------
    amplitude  : |E|         — non-negative real array
    intensity  : |E|²        — proportional to irradiance [W/m²] up to const.
    phase      : arg(E)      — wrapped to [-π, π] (principal argument)
    real       : Re(E)       — in-phase component
    imaginary  : Im(E)       — quadrature component
    """

    def __init__(
        self,
        field: NDArray[np.complexfloating],
        dx: float = PIXEL_SIZE_DEFAULT,
        dy: float | None = None,
        wavelength: float = WAVELENGTH_DEFAULT,
    ):
        self._field = np.asarray(field, dtype=np.complex128)
        self.dx = dx
        self.dy = dy if dy is not None else dx
        self.wavelength = wavelength
        self.k = wavenumber(wavelength)

    # ── convenience properties ────────────────────────────────────────────────

    @property
    def field(self) -> NDArray[np.complexfloating]:
        return self._field

    @field.setter
    def field(self, val: NDArray):
        self._field = np.asarray(val, dtype=np.complex128)

    @property
    def shape(self):
        return self._field.shape

    @property
    def amplitude(self) -> NDArray[np.floating]:
        """A(x,y) = |E(x,y)|"""
        return np.abs(self._field)

    @property
    def intensity(self) -> NDArray[np.floating]:
        """I(x,y) = |E(x,y)|²  — detected irradiance (up to physical prefactor)"""
        return np.abs(self._field) ** 2

    @property
    def phase(self) -> NDArray[np.floating]:
        """φ(x,y) = arg(E(x,y)) ∈ [-π, π]"""
        return np.angle(self._field)

    @property
    def real(self) -> NDArray[np.floating]:
        return self._field.real

    @property
    def imaginary(self) -> NDArray[np.floating]:
        return self._field.imag

    # ── physical coordinate grids ─────────────────────────────────────────────

    def coords(self):
        """
        Return (x, y) coordinate arrays [m] matching the field grid.
        Origin is at the array centre (optical axis).
        """
        Ny, Nx = self._field.shape
        x = (np.arange(Nx) - Nx // 2) * self.dx
        y = (np.arange(Ny) - Ny // 2) * self.dy
        return np.meshgrid(x, y)

    # ── superposition ─────────────────────────────────────────────────────────

    def __add__(self, other: WaveField) -> WaveField:
        """
        Superposition principle:  E_total = E_1 + E_2
        Valid because Maxwell's equations are linear for the EM field.
        Interference arises from |E_1 + E_2|².
        """
        return WaveField(self._field + other._field, self.dx, self.dy, self.wavelength)

    def __mul__(self, other) -> WaveField:
        """Element-wise multiplication — useful for applying aperture masks."""
        if isinstance(other, WaveField):
            return WaveField(self._field * other._field, self.dx, self.dy, self.wavelength)
        return WaveField(self._field * other, self.dx, self.dy, self.wavelength)

    # ── factory constructors ──────────────────────────────────────────────────

    @classmethod
    def plane_wave(
        cls,
        Ny: int = GRID_SIZE_DEFAULT,
        Nx: int = GRID_SIZE_DEFAULT,
        amplitude: float = 1.0,
        theta_x: float = 0.0,
        theta_y: float = 0.0,
        dx: float = PIXEL_SIZE_DEFAULT,
        wavelength: float = WAVELENGTH_DEFAULT,
    ) -> WaveField:
        """
        Construct a tilted plane wave:

            E(x,y) = A · exp[ i k (x sin θx + y sin θy) ]

        A plane wave has uniform amplitude and linearly varying phase.
        This models a coherent laser beam after spatial filtering — the
        canonical reference beam R in holographic setups.

        Parameters
        ----------
        theta_x, theta_y : tilt angles [radians] w.r.t. the z-axis
        """
        k = wavenumber(wavelength)
        x = (np.arange(Nx) - Nx // 2) * dx
        y = (np.arange(Ny) - Ny // 2) * dx
        X, Y = np.meshgrid(x, y)
        phase = k * (X * np.sin(theta_x) + Y * np.sin(theta_y))
        field = amplitude * np.exp(1j * phase)
        return cls(field, dx, dx, wavelength)

    @classmethod
    def point_source(
        cls,
        Ny: int = GRID_SIZE_DEFAULT,
        Nx: int = GRID_SIZE_DEFAULT,
        x0: float = 0.0,
        y0: float = 0.0,
        z0: float = 0.1,
        amplitude: float = 1.0,
        dx: float = PIXEL_SIZE_DEFAULT,
        wavelength: float = WAVELENGTH_DEFAULT,
    ) -> WaveField:
        """
        Spherical wave from a point source at (x0, y0, z0):

            E(x,y) ≈ (A / r) · exp[ i k r ]

        where  r = sqrt( (x-x0)² + (y-y0)² + z0² )

        In the paraxial approximation (r ≈ z0 for small transverse offsets):

            r ≈ z0 + (x-x0)²/(2z0) + (y-y0)²/(2z0)

        This is the origin of the quadratic phase in Fresnel diffraction.
        """
        k = wavenumber(wavelength)
        x = (np.arange(Nx) - Nx // 2) * dx
        y = (np.arange(Ny) - Ny // 2) * dx
        X, Y = np.meshgrid(x, y)
        r = np.sqrt((X - x0) ** 2 + (Y - y0) ** 2 + z0 ** 2)
        field = (amplitude / r) * np.exp(1j * k * r)
        return cls(field, dx, dx, wavelength)

    @classmethod
    def gaussian_beam(
        cls,
        Ny: int = GRID_SIZE_DEFAULT,
        Nx: int = GRID_SIZE_DEFAULT,
        w0: float = 500e-6,
        z: float = 0.0,
        x0: float = 0.0,
        y0: float = 0.0,
        amplitude: float = 1.0,
        dx: float = PIXEL_SIZE_DEFAULT,
        wavelength: float = WAVELENGTH_DEFAULT,
    ) -> WaveField:
        """
        Gaussian TEM₀₀ beam — the fundamental laser mode.

        The complex field at axial position z:

            E(x,y,z) = (w0/w(z)) · exp[-(r²/w(z)²)] · exp[i(kz - η(z) + kr²/(2R(z)))]

        Key beam parameters:
            z_R  = π w0² / λ          — Rayleigh range (depth of focus)
            w(z) = w0 √(1 + (z/z_R)²) — beam radius at z
            R(z) = z (1 + (z_R/z)²)   — wavefront radius of curvature
            η(z) = arctan(z/z_R)       — Gouy phase (extra π shift through focus)

        Physical meaning:
            w0 is the beam waist (minimum radius).  At z = ±z_R, the beam area
            doubles and peak intensity halves.  Gaussian beams stay Gaussian
            under paraxial propagation — they are eigenmodes of the paraxial wave
            equation (PWE).
        """
        k = wavenumber(wavelength)
        z_R = np.pi * w0 ** 2 / wavelength          # Rayleigh range

        # Beam radius and wavefront curvature at z
        w_z = w0 * np.sqrt(1 + (z / z_R) ** 2)
        R_z = z * (1 + (z_R / z) ** 2) if z != 0.0 else np.inf
        eta_z = np.arctan(z / z_R)                  # Gouy phase

        x = (np.arange(Nx) - Nx // 2) * dx
        y = (np.arange(Ny) - Ny // 2) * dx
        X, Y = np.meshgrid(x, y)
        r2 = (X - x0) ** 2 + (Y - y0) ** 2

        # Amplitude envelope (Gaussian profile)
        envelope = amplitude * (w0 / w_z) * np.exp(-r2 / w_z ** 2)

        # Phase: propagation + wavefront curvature + Gouy phase
        if R_z == np.inf:
            curv_phase = np.zeros_like(r2)
        else:
            curv_phase = k * r2 / (2 * R_z)

        phase = k * z - eta_z + curv_phase
        field = envelope * np.exp(1j * phase)
        return cls(field, dx, dx, wavelength)

    @classmethod
    def random_object(
        cls,
        Ny: int = GRID_SIZE_DEFAULT,
        Nx: int = GRID_SIZE_DEFAULT,
        amplitude_scale: float = 1.0,
        dx: float = PIXEL_SIZE_DEFAULT,
        wavelength: float = WAVELENGTH_DEFAULT,
        seed: int = 42,
    ) -> WaveField:
        """
        Simulated complex object field with random amplitude and phase.
        Useful for testing holographic pipeline end-to-end.
        """
        rng = np.random.default_rng(seed)
        amplitude = amplitude_scale * rng.uniform(0.5, 1.0, (Ny, Nx))
        phase = rng.uniform(-np.pi, np.pi, (Ny, Nx))
        field = amplitude * np.exp(1j * phase)
        return cls(field, dx, dx, wavelength)

    # ── utilities ─────────────────────────────────────────────────────────────

    def apply_circular_aperture(self, radius: float) -> WaveField:
        """
        Hard-edged circular aperture (pupil function P):

            P(x,y) = 1  if  sqrt(x²+y²) ≤ radius,  else 0

        Apertures are the source of diffraction — any finite aperture creates
        a diffracted field whose angular spectrum is the Fourier transform of P.
        """
        X, Y = self.coords()
        mask = (np.sqrt(X ** 2 + Y ** 2) <= radius).astype(float)
        return WaveField(self._field * mask, self.dx, self.dy, self.wavelength)

    def apply_phase_mask(self, phase_map: NDArray) -> WaveField:
        """
        Modulate the field with a phase-only mask exp(i·φ_mask).
        Models spatial light modulators (SLMs) used in holographic displays.
        """
        return WaveField(self._field * np.exp(1j * phase_map), self.dx, self.dy, self.wavelength)

    def normalize(self) -> WaveField:
        """Normalize field so max amplitude = 1."""
        mx = np.max(np.abs(self._field))
        return WaveField(self._field / mx, self.dx, self.dy, self.wavelength)

    def __repr__(self):
        Ny, Nx = self._field.shape
        return (f"WaveField(shape=({Ny},{Nx}), λ={self.wavelength*1e9:.1f}nm, "
                f"dx={self.dx*1e6:.2f}μm, peak_I={self.intensity.max():.3g})")
