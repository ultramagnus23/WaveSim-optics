"""
main.py
=======
Interactive Wave Interference & Digital Holography Simulator
============================================================
Run this file to generate all simulation outputs.

Usage:
    python main.py                  # run all demos with default params
    python main.py --demo double    # only double-slit
    python main.py --demo holo      # only holography pipeline
    python main.py --demo fourier   # only Fourier optics
    python main.py --demo gauss     # only Gaussian beam
    python main.py --demo phase     # only GS phase retrieval
    python main.py --wavelength 633 # change wavelength to HeNe red (nm)
"""

import sys
import os
import argparse
import numpy as np

# Make sure subpackages are importable when running from project root
sys.path.insert(0, os.path.dirname(__file__))

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving figures
import matplotlib.pyplot as plt

from core.wave         import WaveField
from core.propagation  import angular_spectrum, fresnel_propagate, fraunhofer
from core.apertures    import (double_slit, single_slit, circular_aperture,
                               gaussian_aperture, apply_aperture_to_wave, zone_plate)
from simulations.diffraction import simulate_double_slit, simulate_single_slit
from simulations.hologram    import (DigitalHologram, record_offaxis_hologram,
                                     gerchberg_saxton)
from visualizations.plots    import (plot_wave_field, plot_double_slit_result,
                                     plot_holography_pipeline, plot_fourier_optics,
                                     plot_gaussian_beam, plot_gs_convergence,
                                     animate_propagation)
from utils.constants import WAVELENGTH_DEFAULT, PIXEL_SIZE_DEFAULT


# ─────────────────────────────────────────────────────────────────────────────
os.makedirs("outputs", exist_ok=True)


def banner(msg):
    line = "─" * 60
    print(f"\n{line}\n  {msg}\n{line}")


# ─────────────────────────────────────────────────────────────────────────────
# DEMO 1 — Double-slit interference
# ─────────────────────────────────────────────────────────────────────────────

def demo_double_slit(wavelength=WAVELENGTH_DEFAULT, slit_sep=200e-6,
                     slit_w=50e-6, z=0.5, N=512, dx=PIXEL_SIZE_DEFAULT):
    banner(f"Demo 1 — Double Slit  λ={wavelength*1e9:.0f}nm  d={slit_sep*1e6:.0f}μm")

    result = simulate_double_slit(
        wavelength=wavelength,
        slit_width=slit_w,
        slit_separation=slit_sep,
        propagation_distance=z,
        dx=dx,
        N=N,
    )
    fig = plot_double_slit_result(result, save_path="outputs/01_double_slit.png")
    plt.close(fig)
    print("  → outputs/01_double_slit.png")

    # Also save wave-field overview of aperture field
    fig2 = plot_wave_field(result["after_aperture"],
                           title="Field Immediately After Double-Slit Aperture")
    fig2.savefig("outputs/01b_aperture_field.png", bbox_inches="tight", dpi=150,
                 facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print("  → outputs/01b_aperture_field.png")

    return result


# ─────────────────────────────────────────────────────────────────────────────
# DEMO 2 — Digital Holography Pipeline
# ─────────────────────────────────────────────────────────────────────────────

def demo_holography(wavelength=WAVELENGTH_DEFAULT, N=256, dx=4e-6, z_object=0.05):
    banner(f"Demo 2 — Digital Holography  λ={wavelength*1e9:.0f}nm  z_obj={z_object*100:.1f}cm")

    # Create a meaningful object: two Gaussian blobs with different phases
    x = (np.arange(N) - N//2) * dx
    X, Y = np.meshgrid(x, x)
    sig = 40 * dx
    obj_amp = (np.exp(-((X-20*dx)**2+(Y-10*dx)**2)/(2*sig**2)) +
               0.7*np.exp(-((X+25*dx)**2+(Y-15*dx)**2)/(2*sig**2)))
    obj_phase = 1.8 * np.exp(-((X+5*dx)**2+(Y+20*dx)**2)/(2*(2*sig)**2))
    obj_field = obj_amp * np.exp(1j * obj_phase)
    object_wave = WaveField(obj_field, dx, dx, wavelength)

    # Propagate object to sensor plane
    object_at_sensor = angular_spectrum(object_wave, z_object)

    # Record off-axis hologram
    hologram_obj = record_offaxis_hologram(
        object_at_sensor,
        tilt_angle=2.5,
        reference_amplitude=3.0,
    )
    hologram_obj.add_noise(photon_count=5e4, read_noise_sigma=5.0)

    # Reconstruct at the correct z (back-propagation)
    reconstructed = hologram_obj.reconstruct(
        z_reconstruct=-z_object,
        method="angular_spectrum",
        filter_dc=True,
    )

    fig = plot_holography_pipeline(
        object_wave,
        hologram_obj.hologram,
        reconstructed,
        save_path="outputs/02_holography_pipeline.png",
    )
    plt.close(fig)
    print("  → outputs/02_holography_pipeline.png")

    # Hologram Fourier spectrum detail
    fig2 = plot_fourier_optics(
        WaveField(hologram_obj.hologram.astype(complex), dx, dx, wavelength),
        save_path="outputs/02b_hologram_spectrum.png",
    )
    plt.close(fig2)
    print("  → outputs/02b_hologram_spectrum.png")

    return hologram_obj, reconstructed


# ─────────────────────────────────────────────────────────────────────────────
# DEMO 3 — Fourier Optics with various apertures
# ─────────────────────────────────────────────────────────────────────────────

def demo_fourier_optics(wavelength=WAVELENGTH_DEFAULT, N=512, dx=PIXEL_SIZE_DEFAULT):
    banner("Demo 3 — Fourier Optics & Aperture Diffraction")

    apertures = {
        "circular": circular_aperture(N, N, radius=200e-6, dx=dx),
        "zone_plate": zone_plate(N, N, focal_length=0.08, dx=dx, wavelength=wavelength),
        "gaussian_soft": gaussian_aperture(N, N, sigma=150e-6, dx=dx),
    }

    incident = WaveField.plane_wave(N, N, dx=dx, wavelength=wavelength)

    for name, mask in apertures.items():
        after = WaveField(incident.field * mask, dx, dx, wavelength)
        fig = plot_fourier_optics(after, save_path=f"outputs/03_{name}_fourier.png")
        plt.close(fig)

        # Also compute and plot far-field
        far, x_obs, y_obs = fraunhofer(after, z=0.3)
        fig2 = plot_wave_field(far, title=f"Fraunhofer Pattern — {name.replace('_',' ').title()}")
        fig2.savefig(f"outputs/03_{name}_farfield.png", bbox_inches="tight", dpi=150,
                     facecolor=fig2.get_facecolor())
        plt.close(fig2)
        print(f"  → outputs/03_{name}_fourier.png + farfield.png")


# ─────────────────────────────────────────────────────────────────────────────
# DEMO 4 — Gaussian Beam Propagation
# ─────────────────────────────────────────────────────────────────────────────

def demo_gaussian_beam(wavelength=WAVELENGTH_DEFAULT, w0=300e-6,
                       N=256, dx=4e-6, z_max=0.04):
    banner(f"Demo 4 — Gaussian Beam  w0={w0*1e6:.0f}μm  λ={wavelength*1e9:.0f}nm")

    beam_at_waist = WaveField.gaussian_beam(
        N, N, w0=w0, z=0.0, dx=dx, wavelength=wavelength
    )

    fig1 = plot_wave_field(beam_at_waist, title="Gaussian Beam at Waist (z=0)")
    fig1.savefig("outputs/04a_gaussian_waist.png", bbox_inches="tight", dpi=150,
                 facecolor=fig1.get_facecolor())
    plt.close(fig1)

    fig2 = plot_gaussian_beam(beam_at_waist, z_max=z_max, n_steps=60,
                               save_path="outputs/04b_gaussian_propagation.png")
    plt.close(fig2)

    # Show beam at Rayleigh range
    z_R = np.pi * w0**2 / wavelength
    beam_zR = angular_spectrum(beam_at_waist, z_R)
    fig3 = plot_wave_field(beam_zR,
                           title=f"Gaussian Beam at Rayleigh Range z_R = {z_R*1e3:.1f} mm")
    fig3.savefig("outputs/04c_gaussian_rayleigh.png", bbox_inches="tight", dpi=150,
                 facecolor=fig3.get_facecolor())
    plt.close(fig3)
    print("  → outputs/04a/b/c_gaussian_*.png")
    return beam_at_waist


# ─────────────────────────────────────────────────────────────────────────────
# DEMO 5 — Gerchberg-Saxton Phase Retrieval
# ─────────────────────────────────────────────────────────────────────────────

def demo_phase_retrieval(N=256, dx=4e-6, wavelength=WAVELENGTH_DEFAULT, n_iter=80):
    banner(f"Demo 5 — Gerchberg-Saxton Phase Retrieval  ({n_iter} iterations)")

    # Target: a smiley face pattern in the Fourier plane
    target = np.zeros((N, N))
    x = np.arange(N) - N//2
    X, Y = np.meshgrid(x, x)
    # Outer ring
    r = np.sqrt(X**2 + Y**2)
    target += (np.abs(r - 70) < 5).astype(float)
    # Eyes
    for ex, ey in [(-25, 25), (25, 25)]:
        target += (np.sqrt((X-ex)**2+(Y-ey)**2) < 10).astype(float)
    # Mouth arc
    theta = np.arctan2(Y, X)
    target += ((np.abs(r-45)<5) & (theta < -0.2) & (theta > -np.pi+0.2)).astype(float)
    target = np.clip(target, 0, 1)

    source_amp = np.ones((N, N))
    result_wave, errors = gerchberg_saxton(
        target_amplitude=target,
        source_amplitude=source_amp,
        n_iterations=n_iter,
        wavelength=wavelength,
        dx=dx,
    )

    fig = plot_gs_convergence(errors, result_wave,
                               save_path="outputs/05_gs_phase_retrieval.png")
    plt.close(fig)

    # Show the target vs achieved amplitude
    achieved = np.abs(np.fft.fftshift(np.fft.fft2(result_wave.field)))
    achieved /= achieved.max() + 1e-30

    fig2, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0a0a0f")
    fig2.suptitle("GS Phase Retrieval — Target vs Achieved Far-Field Amplitude",
                  fontsize=12, color="#7b9cff", fontweight="bold")
    axes[0].imshow(target, cmap="inferno", origin="lower")
    axes[0].set_title("Target amplitude", fontsize=10, color="#7b9cff")
    axes[0].set_facecolor("#0d0d18")
    axes[1].imshow(achieved, cmap="inferno", origin="lower")
    axes[1].set_title(f"Achieved amplitude after {n_iter} GS iterations", fontsize=10, color="#7b9cff")
    axes[1].set_facecolor("#0d0d18")
    plt.tight_layout()
    fig2.savefig("outputs/05b_gs_target_vs_achieved.png", bbox_inches="tight", dpi=150,
                 facecolor=fig2.get_facecolor())
    plt.close(fig2)
    print("  → outputs/05_gs_phase_retrieval.png")
    print("  → outputs/05b_gs_target_vs_achieved.png")
    return result_wave, errors


# ─────────────────────────────────────────────────────────────────────────────
# DEMO 6 — Propagation animation
# ─────────────────────────────────────────────────────────────────────────────

def demo_animation(wavelength=WAVELENGTH_DEFAULT, N=256, dx=4e-6):
    banner("Demo 6 — Propagation Animation (double slit)")
    from core.apertures import double_slit as ds

    incident = WaveField.plane_wave(N, N, dx=dx, wavelength=wavelength)
    mask = ds(N, N, slit_width=50e-6, slit_separation=200e-6, dx=dx)
    after = WaveField(incident.field * mask, dx, dx, wavelength)

    z_vals = np.linspace(0.005, 0.4, 48)

    fig, anim = animate_propagation(
        after, z_vals,
        propagation_fn=angular_spectrum,
        save_path="outputs/06_propagation.gif",
        interval=80,
    )
    plt.close(fig)
    print("  → outputs/06_propagation.gif")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Wave Optics & Holography Simulator")
    p.add_argument("--demo",       default="all",
                   choices=["all","double","holo","fourier","gauss","phase","anim"])
    p.add_argument("--wavelength", type=float, default=532,
                   help="Wavelength in nanometres (default 532 = green)")
    p.add_argument("--slit_sep",   type=float, default=200,  help="Slit separation [μm]")
    p.add_argument("--slit_w",     type=float, default=50,   help="Slit width [μm]")
    p.add_argument("--z",          type=float, default=0.5,  help="Propagation distance [m]")
    p.add_argument("--N",          type=int,   default=512,  help="Grid size (power of 2)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    lam = args.wavelength * 1e-9

    print("\n" + "═"*60)
    print("  Interactive Wave Optics & Digital Holography Simulator")
    print("  λ = {:.0f} nm   N = {}   outputs → ./outputs/".format(lam*1e9, args.N))
    print("═"*60)

    demo = args.demo

    if demo in ("all", "double"):
        demo_double_slit(wavelength=lam, slit_sep=args.slit_sep*1e-6,
                         slit_w=args.slit_w*1e-6, z=args.z, N=args.N)

    if demo in ("all", "holo"):
        demo_holography(wavelength=lam, N=min(args.N, 256))

    if demo in ("all", "fourier"):
        demo_fourier_optics(wavelength=lam, N=args.N)

    if demo in ("all", "gauss"):
        demo_gaussian_beam(wavelength=lam, N=min(args.N, 256))

    if demo in ("all", "phase"):
        demo_phase_retrieval(N=min(args.N, 256), wavelength=lam)

    if demo in ("all", "anim"):
        demo_animation(wavelength=lam, N=min(args.N, 256))

    print("\n✓ All outputs saved to ./outputs/")
    print("  Open them in any image viewer or run in Jupyter for interactive display.\n")
