"""
simulations/hologram.py
=======================
Digital holography: recording, reconstruction, and phase retrieval.

HOLOGRAPHY IN A NUTSHELL
-------------------------
Dennis Gabor (Nobel 1971) realised that a photographic film records only
intensity |E|² — the PHASE is lost.  His insight:

    Add a REFERENCE wave R to the object wave O before recording.
    The recorded intensity:

        I_H = |O + R|²
             = |O|² + |R|² + O·R* + O*·R
               ──┬──   ──┬──   ──┬──  ──┬──
              DC bias  DC bias  twin    signal
                                image

    When we illuminate this hologram (transparency) with R:

        R · I_H = R·|O|² + R·|R|² + |R|²·O + R²·O*
                  ──┬──────  ──┬────  ──┬────  ──┬────
                 scattered   DC       ↑          twin (conjugate) image
                 terms              Original wave O is RECONSTRUCTED!

DIGITAL HOLOGRAPHY
------------------
1. Replace photographic film with a CCD / CMOS sensor.
2. Record I_H numerically.
3. Reconstruct O computationally by simulating the illumination step:
   - Multiply I_H by the (complex) reference field R
   - Propagate the product back to the object plane using Fresnel / AS
4. Extract amplitude and phase of the reconstructed O.

This enables:
  • Quantitative phase microscopy
  • 3-D particle tracking
  • Wavefront sensing
  • Holographic displays (spatial light modulators)

OFF-AXIS HOLOGRAPHY
-------------------
In in-line (Gabor) holography the signal term |R|²·O overlaps the twin image
O* in the reconstruction.  Off-axis geometry separates them:

    R = exp[i·k·x·sin(θ)]    (tilted reference beam)

The hologram fringes now have a carrier frequency sin(θ)/λ.  In the Fourier
spectrum the +1 order (signal) shifts away from DC and can be filtered out
cleanly.  This is the dominant technique in modern digital holography.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from core.wave import WaveField
from core.propagation import angular_spectrum, fresnel_propagate
from utils.constants import WAVELENGTH_DEFAULT, PIXEL_SIZE_DEFAULT, GRID_SIZE_DEFAULT


class DigitalHologram:
    """
    Records and reconstructs a single-wavelength digital hologram.

    Parameters
    ----------
    object_wave    : WaveField — complex object field at the sensor plane
    reference_wave : WaveField — complex reference field (plane or spherical)

    The sensor records only the REAL-VALUED intensity.
    """

    def __init__(self, object_wave: WaveField, reference_wave: WaveField):
        self.object_wave = object_wave
        self.reference_wave = reference_wave
        self.hologram: NDArray | None = None
        self._record()

    def _record(self):
        """
        Simulate sensor recording:

            I_H(x,y) = |O(x,y) + R(x,y)|²

        This is what a real camera captures — purely real, non-negative.
        """
        total_field = self.object_wave.field + self.reference_wave.field
        self.hologram = np.abs(total_field) ** 2

    @property
    def snr_estimate(self) -> float:
        """
        Rough SNR: ratio of signal power to DC background.
        A good hologram has object amplitude << reference amplitude.
        """
        O_mean = np.mean(np.abs(self.object_wave.field))
        R_mean = np.mean(np.abs(self.reference_wave.field))
        return R_mean / (O_mean + 1e-12)

    def add_noise(self, photon_count: float = 1e4, read_noise_sigma: float = 10.0):
        """
        Add realistic sensor noise:
        - Poisson noise: shot noise from photon statistics (var = signal)
        - Gaussian noise: electronic read noise

        At high light levels Poisson → Gaussian approximation holds.
        """
        rng = np.random.default_rng()
        # Scale hologram to photon counts
        scale = photon_count / self.hologram.max()
        photon_map = self.hologram * scale
        # Poisson shot noise
        noisy = rng.poisson(photon_map).astype(float)
        # Read noise
        noisy += rng.normal(0, read_noise_sigma, noisy.shape)
        # Renormalise
        self.hologram = np.clip(noisy / scale, 0, None)

    # ── Reconstruction ────────────────────────────────────────────────────────

    def reconstruct(
        self,
        z_reconstruct: float,
        method: str = "angular_spectrum",
        filter_dc: bool = True,
        filter_twin: bool = False,
    ) -> WaveField:
        """
        Numerically reconstruct the object wave from the hologram.

        Steps:
        1. Multiply hologram by conjugate reference  R*  (or just R for simple cases)
        2. Propagate the product to z = z_reconstruct
        3. (Optionally) filter DC and twin image in Fourier space

        Parameters
        ----------
        z_reconstruct : distance from hologram to object [m] (positive = forward)
        method        : 'angular_spectrum' or 'fresnel'
        filter_dc     : remove DC term |O|²+|R|² by subtracting mean in Fourier
        filter_twin   : for off-axis holograms, isolate the +1 order (requires
                        off-axis recording geometry)

        Returns
        -------
        Reconstructed complex WaveField at the object plane.
        """
        lam = self.object_wave.wavelength
        dx = self.object_wave.dx

        # Step 1: Multiply hologram by reference (simulate illumination)
        R = self.reference_wave.field
        # Use conjugate of reference for proper reconstruction
        illuminated = self.hologram * np.conj(R)
        illuminated_wave = WaveField(illuminated, dx, dx, lam)

        # Step 2: (Optional) DC filtering in Fourier space
        if filter_dc:
            illuminated_wave = _filter_dc(illuminated_wave)

        # Step 3: Propagate to object plane
        if method == "angular_spectrum":
            recon = angular_spectrum(illuminated_wave, z_reconstruct)
        elif method == "fresnel":
            recon = fresnel_propagate(illuminated_wave, z_reconstruct)
        else:
            raise ValueError(f"Unknown method: {method}")

        # Step 4: (Optional) isolate +1 order for off-axis hologram
        if filter_twin:
            recon = _filter_plus_one_order(recon)

        return recon

    def reconstruct_focus_stack(
        self,
        z_range: tuple[float, float],
        n_planes: int = 20,
        method: str = "angular_spectrum",
    ) -> list[tuple[float, WaveField]]:
        """
        Reconstruct at multiple z planes — a 'digital focus stack'.

        In digital holography you can refocus AFTER recording, unlike
        conventional imaging.  This is a killer feature for 3-D microscopy.
        """
        z_values = np.linspace(*z_range, n_planes)
        stack = []
        for z in z_values:
            wave = self.reconstruct(z, method=method)
            stack.append((z, wave))
        return stack


# ─────────────────────────────────────────────────────────────────────────────
# Off-axis hologram recording
# ─────────────────────────────────────────────────────────────────────────────

def record_offaxis_hologram(
    object_wave: WaveField,
    tilt_angle: float = 2.0,   # degrees
    reference_amplitude: float = 2.0,
) -> DigitalHologram:
    """
    Record an off-axis hologram with a tilted reference beam.

    The tilt angle θ introduces a carrier frequency sin(θ)/λ.
    Choosing  sin(θ) > 3·max_object_freq  ensures the +1 order doesn't
    overlap with DC and twin image in the Fourier spectrum.

    Parameters
    ----------
    tilt_angle          : reference beam tilt [degrees]
    reference_amplitude : ratio R₀/O₀  (should be > 1 for good fringe visibility)
    """
    Ny, Nx = object_wave.shape
    theta = np.radians(tilt_angle)
    ref = WaveField.plane_wave(
        Ny=Ny, Nx=Nx,
        amplitude=reference_amplitude,
        theta_x=theta,
        dx=object_wave.dx,
        wavelength=object_wave.wavelength,
    )
    return DigitalHologram(object_wave, ref)


# ─────────────────────────────────────────────────────────────────────────────
# Fourier filtering helpers
# ─────────────────────────────────────────────────────────────────────────────

def _filter_dc(wave: WaveField) -> WaveField:
    """
    Remove DC bias by zeroing the low-frequency region in Fourier space.
    Simple high-pass: suppress the central 5% of frequencies.
    """
    spectrum = np.fft.fftshift(np.fft.fft2(wave.field))
    Ny, Nx = spectrum.shape
    cy, cx = Ny // 2, Nx // 2
    r = int(min(Ny, Nx) * 0.05)
    spectrum[cy-r:cy+r, cx-r:cx+r] = 0
    filtered = np.fft.ifft2(np.fft.ifftshift(spectrum))
    return WaveField(filtered, wave.dx, wave.dy, wave.wavelength)


def _filter_plus_one_order(wave: WaveField, tilt_angle_deg: float = 2.0) -> WaveField:
    """
    Isolate the +1 diffraction order from an off-axis hologram reconstruction.
    Applies a bandpass filter centred on the carrier frequency location.
    """
    spectrum = np.fft.fftshift(np.fft.fft2(wave.field))
    Ny, Nx = spectrum.shape
    theta = np.radians(tilt_angle_deg)
    carrier_shift = int(Nx * wave.dx * np.sin(theta) / wave.wavelength / (Nx // 2))

    # Build Gaussian bandpass mask centred on +1 order
    cx = Nx // 2 + carrier_shift
    cy = Ny // 2
    x = np.arange(Nx) - cx
    y = np.arange(Ny) - cy
    X, Y = np.meshgrid(x, y)
    sigma = min(Ny, Nx) * 0.1
    mask = np.exp(-(X**2 + Y**2) / (2 * sigma**2))

    filtered_spectrum = spectrum * mask
    filtered = np.fft.ifft2(np.fft.ifftshift(filtered_spectrum))
    return WaveField(filtered, wave.dx, wave.dy, wave.wavelength)


# ─────────────────────────────────────────────────────────────────────────────
# Phase retrieval (Gerchberg-Saxton algorithm)
# ─────────────────────────────────────────────────────────────────────────────

def gerchberg_saxton(
    target_amplitude: NDArray,
    source_amplitude: NDArray | None = None,
    n_iterations: int = 50,
    wavelength: float = WAVELENGTH_DEFAULT,
    dx: float = PIXEL_SIZE_DEFAULT,
) -> tuple[WaveField, list[float]]:
    """
    Gerchberg-Saxton (GS) phase retrieval algorithm.

    PROBLEM: Given intensity measurements |U₁|² and |U₂|² in two planes
    (e.g. object plane and Fourier/far-field plane), find the phase φ(x,y)
    that is consistent with BOTH measurements.

    ALGORITHM (iterative):
        1. Start with random phase in source plane
        2. Forward propagate (FFT) to target plane
        3. ENFORCE target amplitude: replace |E| with target_amplitude, keep phase
        4. Backward propagate (IFFT) to source plane
        5. ENFORCE source amplitude: keep phase, fix amplitude
        6. Repeat until convergence

    APPLICATIONS:
    - Hologram design for spatial light modulators (SLMs)
    - X-ray coherent diffractive imaging (CDI)
    - Adaptive optics wavefront sensing
    - Laser beam shaping

    Parameters
    ----------
    target_amplitude : desired amplitude at Fourier / observation plane
    source_amplitude : constraint at source plane (None → free amplitude)
    n_iterations     : number of GS cycles
    """
    Ny, Nx = target_amplitude.shape
    rng = np.random.default_rng(42)

    # Initialise with random phase in source plane
    if source_amplitude is None:
        source_amplitude = np.ones((Ny, Nx))

    phase = rng.uniform(-np.pi, np.pi, (Ny, Nx))
    field = source_amplitude * np.exp(1j * phase)

    errors = []

    for iteration in range(n_iterations):
        # Forward propagation: source → Fourier plane
        spectrum = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(field)))

        # Compute error BEFORE enforcement
        current_amp = np.abs(spectrum)
        err = np.sqrt(np.mean((current_amp - target_amplitude)**2))
        errors.append(float(err))

        # Enforce target amplitude in Fourier plane, preserve phase
        phase_fourier = np.angle(spectrum)
        spectrum_enforced = target_amplitude * np.exp(1j * phase_fourier)

        # Backward propagation: Fourier → source plane
        field = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(spectrum_enforced)))

        # Enforce source amplitude, preserve phase
        phase_source = np.angle(field)
        field = source_amplitude * np.exp(1j * phase_source)

    result_wave = WaveField(field, dx, dx, wavelength)
    return result_wave, errors
