"""
visualizations/plots.py
=======================
All plotting and visualization functions for the wave optics simulator.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from matplotlib.animation import FuncAnimation
from core.wave import WaveField
from utils.constants import (CMAP_INTENSITY, CMAP_PHASE, CMAP_FIELD_REAL,
                              CMAP_HOLOGRAM, CMAP_SPECTRUM)

# ── Global style ──────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0a0a0f",
    "axes.facecolor":   "#0d0d18",
    "axes.edgecolor":   "#2a2a4a",
    "axes.labelcolor":  "#c8c8e0",
    "xtick.color":      "#888899",
    "ytick.color":      "#888899",
    "text.color":       "#e0e0f0",
    "grid.color":       "#1a1a30",
    "grid.alpha":       0.5,
    "font.family":      "monospace",
    "figure.dpi":       120,
})

ACCENT  = "#7b9cff"
ACCENT2 = "#ff6b9d"
ACCENT3 = "#43e8a0"


def _label_axes(ax, xlabel="", ylabel="", title=""):
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(title, fontsize=10, color=ACCENT, pad=6)


# ─────────────────────────────────────────────────────────────────────────────
# 1. Wave field overview (amplitude, phase, real, imaginary)
# ─────────────────────────────────────────────────────────────────────────────

def plot_wave_field(wave: WaveField, title: str = "Wave Field", save_path: str | None = None):
    fig = plt.figure(figsize=(14, 9), facecolor="#0a0a0f")
    fig.suptitle(title, fontsize=14, color=ACCENT, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.35)

    X, Y = wave.coords()
    ext_mm = [X.min()*1e3, X.max()*1e3, Y.min()*1e3, Y.max()*1e3]

    panels = [
        (fig.add_subplot(gs[0, 0]), wave.intensity,   CMAP_INTENSITY,  "Intensity  |E|²",    "mm", "mm"),
        (fig.add_subplot(gs[0, 1]), wave.amplitude,   "viridis",       "Amplitude  |E|",     "mm", ""),
        (fig.add_subplot(gs[0, 2]), wave.phase,       CMAP_PHASE,      "Phase  arg(E) [rad]","mm", ""),
        (fig.add_subplot(gs[1, 0]), wave.real,        CMAP_FIELD_REAL, "Real component  Re(E)","mm", "mm"),
        (fig.add_subplot(gs[1, 1]), wave.imaginary,   CMAP_FIELD_REAL, "Imag component Im(E)","mm", ""),
    ]

    ims = []
    for ax, data, cmap, ttl, xl, yl in panels:
        im = ax.imshow(data, cmap=cmap, extent=ext_mm, origin="lower", aspect="equal")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        _label_axes(ax, xl, yl, ttl)
        ims.append(im)

    # 1D cross-section intensity
    ax_cross = fig.add_subplot(gs[1, 2])
    mid = wave.intensity.shape[0] // 2
    x_mm = X[mid] * 1e3
    ax_cross.plot(x_mm, wave.intensity[mid], color=ACCENT, lw=1.5, label="I(x, y=0)")
    ax_cross.set_xlabel("x [mm]", fontsize=9)
    ax_cross.set_ylabel("Intensity", fontsize=9)
    ax_cross.set_title("Horizontal cross-section", fontsize=10, color=ACCENT)
    ax_cross.grid(True)
    ax_cross.legend(fontsize=8)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    plt.tight_layout()
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 2. Double-slit interference pattern
# ─────────────────────────────────────────────────────────────────────────────

def plot_double_slit_result(result: dict, save_path: str | None = None):
    fig = plt.figure(figsize=(16, 10), facecolor="#0a0a0f")
    fig.suptitle("Young's Double-Slit Experiment — Wave Optics Simulation",
                 fontsize=14, color=ACCENT, fontweight="bold", y=0.99)

    gs = gridspec.GridSpec(2, 4, figure=fig, hspace=0.5, wspace=0.4)

    params = result["params"]
    lam_nm = params["wavelength"] * 1e9
    w_um   = params["slit_width"] * 1e6
    d_um   = params["slit_separation"] * 1e6
    z_cm   = params["z"] * 100

    # --- Aperture mask ---
    ax0 = fig.add_subplot(gs[0, 0])
    mask = result["mask"]
    N = mask.shape[0]
    dx = result["after_aperture"].dx
    x_mm = (np.arange(N) - N // 2) * dx * 1e3
    mid = N // 2
    half = N // 4
    ax0.imshow(mask[mid-half:mid+half, mid-half:mid+half], cmap="gray",
               extent=[x_mm[mid-half], x_mm[mid+half]]*2, origin="lower")
    _label_axes(ax0, "x [mm]", "y [mm]", "Aperture mask")

    # --- After-aperture intensity ---
    ax1 = fig.add_subplot(gs[0, 1])
    aa = result["after_aperture"]
    X, Y = aa.coords()
    im1 = ax1.imshow(aa.intensity, cmap=CMAP_INTENSITY,
                     extent=[X.min()*1e3, X.max()*1e3]*2, origin="lower")
    plt.colorbar(im1, ax=ax1, fraction=0.046)
    _label_axes(ax1, "x [mm]", "y [mm]", "Field after aperture  |E|²")

    # --- Propagated intensity (2D) ---
    ax2 = fig.add_subplot(gs[0, 2])
    prop = result["propagated"]
    Xp, Yp = prop.coords()
    im2 = ax2.imshow(prop.intensity, cmap=CMAP_INTENSITY,
                     extent=[Xp.min()*1e3, Xp.max()*1e3]*2, origin="lower",
                     norm=LogNorm(vmin=prop.intensity.max()*1e-5+1e-30,
                                  vmax=prop.intensity.max()))
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    _label_axes(ax2, "x [mm]", "y [mm]", f"Intensity at z = {z_cm:.1f} cm (log)")

    # --- Phase of propagated field ---
    ax3 = fig.add_subplot(gs[0, 3])
    im3 = ax3.imshow(prop.phase, cmap=CMAP_PHASE,
                     extent=[Xp.min()*1e3, Xp.max()*1e3]*2, origin="lower",
                     vmin=-np.pi, vmax=np.pi)
    plt.colorbar(im3, ax=ax3, fraction=0.046, label="rad")
    _label_axes(ax3, "x [mm]", "y [mm]", "Phase map  arg(E)")

    # --- 1D profile: simulation vs analytical ---
    ax4 = fig.add_subplot(gs[1, :2])
    x_obs = result["x_obs"] * 1e3       # → mm
    I_sim_1d = prop.intensity[prop.intensity.shape[0] // 2]
    I_sim_norm = I_sim_1d / (I_sim_1d.max() + 1e-30)
    I_ana = result["I_analytical"]
    I_ana = I_ana / (I_ana.max() + 1e-30)
    # match array lengths
    Ns, Na = len(I_sim_norm), len(I_ana)
    if Ns != Na:
        from scipy.interpolate import interp1d
        x_sim = np.linspace(x_obs.min(), x_obs.max(), Ns)
        f = interp1d(x_sim, I_sim_norm, bounds_error=False, fill_value=0)
        I_sim_plot = f(x_obs)
    else:
        I_sim_plot = I_sim_norm

    ax4.plot(x_obs, I_sim_plot, color=ACCENT, lw=1.5, label="Simulation (Fresnel/Fraunhofer)")
    ax4.plot(x_obs, I_ana, color=ACCENT2, lw=1.2, ls="--", label="Analytical: cos²·sinc²")
    ax4.set_xlabel("x [mm]", fontsize=9)
    ax4.set_ylabel("Normalised Intensity", fontsize=9)
    ax4.set_title("Interference Pattern — Horizontal Cross-Section", fontsize=10, color=ACCENT)
    ax4.legend(fontsize=9)
    ax4.grid(True)
    ax4.set_xlim(x_obs.min(), x_obs.max())

    # --- Fourier spectrum of aperture ---
    ax5 = fig.add_subplot(gs[1, 2:])
    spectrum = np.abs(np.fft.fftshift(np.fft.fft(result["mask"][N//2]))) ** 2
    freq = np.fft.fftshift(np.fft.fftfreq(N, d=dx)) * lam_nm * 1e-9 * params["z"] * 1e3
    ax5.semilogy(freq, spectrum + 1e-10, color=ACCENT3, lw=1.5)
    ax5.set_xlabel("x_obs [mm]  (Fourier conjugate via λz)", fontsize=9)
    ax5.set_ylabel("Power spectrum (log)", fontsize=9)
    ax5.set_title("Fourier Transform of Aperture  →  Far-Field Pattern", fontsize=10, color=ACCENT)
    ax5.grid(True)
    ax5.set_xlim(-15, 15)

    # param text box
    info = (f"λ = {lam_nm:.0f} nm   w = {w_um:.0f} μm   d = {d_um:.0f} μm\n"
            f"z = {z_cm:.1f} cm   NF = {result['fresnel_number']:.3f}")
    fig.text(0.5, 0.02, info, ha="center", fontsize=9, color="#aabbcc",
             bbox=dict(boxstyle="round,pad=0.4", facecolor="#0d0d25", edgecolor="#2a2a5a"))

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 3. Holography visualization
# ─────────────────────────────────────────────────────────────────────────────

def plot_holography_pipeline(
    object_wave: WaveField,
    hologram_intensity: np.ndarray,
    reconstructed: WaveField,
    save_path: str | None = None,
):
    fig = plt.figure(figsize=(18, 10), facecolor="#0a0a0f")
    fig.suptitle("Digital Holography Pipeline: Record → Store → Reconstruct",
                 fontsize=14, color=ACCENT, fontweight="bold")
    gs = gridspec.GridSpec(2, 5, figure=fig, hspace=0.5, wspace=0.4)

    def _show(ax, data, cmap, title, norm=None, cbar_label=""):
        im = ax.imshow(data, cmap=cmap, origin="lower", aspect="equal", norm=norm)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        if cbar_label:
            cb.set_label(cbar_label, fontsize=8)
        _label_axes(ax, "", "", title)
        return im

    # Row 1: Object wave
    _show(fig.add_subplot(gs[0, 0]), object_wave.intensity, CMAP_INTENSITY, "Object  |E_obj|²")
    _show(fig.add_subplot(gs[0, 1]), object_wave.phase,     CMAP_PHASE,     "Object phase  φ_obj", cbar_label="rad")

    # Hologram
    ax_holo = fig.add_subplot(gs[0, 2])
    _show(ax_holo, hologram_intensity, CMAP_HOLOGRAM, "Recorded Hologram  I_H = |O+R|²")

    # Fourier spectrum of hologram
    spec = np.abs(np.fft.fftshift(np.fft.fft2(hologram_intensity))) ** 2
    _show(fig.add_subplot(gs[0, 3]), np.log1p(spec), CMAP_SPECTRUM,
          "Hologram Fourier Spectrum  (log)", cbar_label="log(1+|Ĩ|²)")

    # Zoom of hologram fringes
    ax_fringe = fig.add_subplot(gs[0, 4])
    N = hologram_intensity.shape[0]
    c = N // 2
    r = N // 8
    ax_fringe.imshow(hologram_intensity[c-r:c+r, c-r:c+r], cmap=CMAP_HOLOGRAM, origin="lower")
    _label_axes(ax_fringe, "", "", "Fringe detail (zoom)")

    # Row 2: Reconstruction
    _show(fig.add_subplot(gs[1, 0]), reconstructed.intensity, CMAP_INTENSITY, "Reconstructed  |E_recon|²")
    _show(fig.add_subplot(gs[1, 1]), reconstructed.phase,     CMAP_PHASE,     "Reconstructed phase  φ_recon", cbar_label="rad")

    # Phase error map (object vs reconstruction, centre crop)
    c = object_wave.phase.shape[0] // 2
    r = c // 2
    phase_obj  = object_wave.phase[c-r:c+r, c-r:c+r]
    phase_rec  = reconstructed.phase[c-r:c+r, c-r:c+r]
    phase_err  = np.angle(np.exp(1j * (phase_obj - phase_rec)))
    ax_err = fig.add_subplot(gs[1, 2])
    im_err = ax_err.imshow(phase_err, cmap=CMAP_PHASE, origin="lower", vmin=-np.pi, vmax=np.pi)
    plt.colorbar(im_err, ax=ax_err, fraction=0.046, label="rad")
    _label_axes(ax_err, "", "", "Phase error  Δφ = φ_obj − φ_recon")

    # 1D profile comparison
    ax_prof = fig.add_subplot(gs[1, 3:])
    mid = reconstructed.intensity.shape[0] // 2
    I_obj  = object_wave.intensity[mid]
    I_rec  = reconstructed.intensity[mid]
    norm_o = I_obj.max() + 1e-30
    ax_prof.plot(I_obj / norm_o, color=ACCENT,  lw=1.5, label="Object amplitude²")
    ax_prof.plot(I_rec / I_rec.max(), color=ACCENT2, lw=1.5, ls="--", label="Reconstructed amplitude²")
    ax_prof.set_title("Intensity Profile — Central Row", fontsize=10, color=ACCENT)
    ax_prof.legend(fontsize=9)
    ax_prof.grid(True)
    ax_prof.set_xlabel("Pixel", fontsize=9)
    ax_prof.set_ylabel("Normalised Intensity", fontsize=9)

    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 4. Fourier optics visualizer
# ─────────────────────────────────────────────────────────────────────────────

def plot_fourier_optics(wave: WaveField, save_path: str | None = None):
    fig, axes = plt.subplots(1, 4, figsize=(18, 5), facecolor="#0a0a0f")
    fig.suptitle("Fourier Optics — Spatial Frequency Analysis", fontsize=13,
                 color=ACCENT, fontweight="bold")

    spectrum = np.fft.fftshift(np.fft.fft2(wave.field))
    power    = np.abs(spectrum) ** 2
    phase_s  = np.angle(spectrum)

    Ny, Nx = wave.shape
    fx = np.fft.fftshift(np.fft.fftfreq(Nx, d=wave.dx))
    fy = np.fft.fftshift(np.fft.fftfreq(Ny, d=wave.dy))
    ext_fx = [fx.min()*1e-3, fx.max()*1e-3, fy.min()*1e-3, fy.max()*1e-3]  # cycles/mm

    panels = [
        (wave.intensity,    CMAP_INTENSITY, "Spatial domain  |E(x,y)|²",     None, "intensity"),
        (np.log1p(power),   CMAP_SPECTRUM,  "Power spectrum  log(1+|Ê|²)",   ext_fx, "log power"),
        (phase_s,           CMAP_PHASE,     "Spectral phase  arg(Ê)",         ext_fx, "rad"),
        (np.abs(spectrum),  "magma",        "Spectral amplitude  |Ê(fx,fy)|", ext_fx, "|Ê|"),
    ]

    for ax, (data, cmap, title, ext, label) in zip(axes, panels):
        ax.set_facecolor("#0d0d18")
        im = ax.imshow(data, cmap=cmap, origin="lower",
                       extent=ext if ext else None, aspect="equal")
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=label)
        ax.set_title(title, fontsize=9, color=ACCENT, pad=5)
        if ext:
            ax.set_xlabel("fx [cycles/mm]", fontsize=8)
            ax.set_ylabel("fy [cycles/mm]", fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 5. Propagation animation
# ─────────────────────────────────────────────────────────────────────────────

def animate_propagation(
    wave: WaveField,
    z_values: np.ndarray,
    propagation_fn,
    save_path: str | None = None,
    interval: int = 80,
):
    """Animate a wave field propagating through z_values."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="#0a0a0f")
    fig.suptitle("Wave Propagation Animation", fontsize=12, color=ACCENT)

    # Compute all frames first
    frames = []
    for z in z_values:
        w = propagation_fn(wave, z)
        frames.append(w)

    I_max = max(f.intensity.max() for f in frames) + 1e-30

    im0 = axes[0].imshow(frames[0].intensity, cmap=CMAP_INTENSITY,
                         origin="lower", vmin=0, vmax=I_max, aspect="equal")
    im1 = axes[1].imshow(frames[0].phase, cmap=CMAP_PHASE,
                         origin="lower", vmin=-np.pi, vmax=np.pi, aspect="equal")

    plt.colorbar(im0, ax=axes[0], fraction=0.046, label="Intensity")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, label="Phase [rad]")
    axes[0].set_title("Intensity |E|²", color=ACCENT)
    axes[1].set_title("Phase arg(E)", color=ACCENT)
    title_text = fig.text(0.5, 0.02, "", ha="center", color="#aabbcc", fontsize=10)

    def update(i):
        im0.set_data(frames[i].intensity)
        im1.set_data(frames[i].phase)
        title_text.set_text(f"z = {z_values[i]*100:.2f} cm")
        return im0, im1, title_text

    anim = FuncAnimation(fig, update, frames=len(frames), interval=interval, blit=True)
    if save_path:
        anim.save(save_path, writer="pillow", fps=12)
    return fig, anim


# ─────────────────────────────────────────────────────────────────────────────
# 6. Gaussian beam propagation plot
# ─────────────────────────────────────────────────────────────────────────────

def plot_gaussian_beam(wave_at_waist: WaveField, z_max: float = 0.05, n_steps: int = 60,
                       save_path: str | None = None):
    from core.propagation import angular_spectrum as prop_fn
    import numpy as np

    z_vals = np.linspace(0, z_max, n_steps)
    widths = []
    peak_I = []

    for z in z_vals:
        w = prop_fn(wave_at_waist, z)
        I = w.intensity
        mid = I[I.shape[0] // 2]
        half_max = mid.max() / 2
        above = np.where(mid >= half_max)[0]
        widths.append((above[-1] - above[0]) * wave_at_waist.dx * 1e6 if len(above) > 1 else 0)
        peak_I.append(I.max())

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0a0a0f")
    fig.suptitle("Gaussian Beam Propagation", fontsize=13, color=ACCENT, fontweight="bold")

    z_mm = z_vals * 1e3
    axes[0].plot(z_mm, widths, color=ACCENT, lw=2)
    axes[0].set_xlabel("z [mm]", fontsize=10)
    axes[0].set_ylabel("Beam FWHM [μm]", fontsize=10)
    axes[0].set_title("Beam width vs propagation distance", fontsize=11, color=ACCENT)
    axes[0].grid(True)

    axes[1].plot(z_mm, np.array(peak_I) / peak_I[0], color=ACCENT2, lw=2)
    axes[1].set_xlabel("z [mm]", fontsize=10)
    axes[1].set_ylabel("Normalised peak intensity", fontsize=10)
    axes[1].set_title("Peak intensity vs propagation distance", fontsize=11, color=ACCENT)
    axes[1].grid(True)

    for ax in axes:
        ax.set_facecolor("#0d0d18")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# 7. GS phase retrieval convergence
# ─────────────────────────────────────────────────────────────────────────────

def plot_gs_convergence(errors: list[float], final_wave: WaveField,
                        save_path: str | None = None):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), facecolor="#0a0a0f")
    fig.suptitle("Gerchberg-Saxton Phase Retrieval", fontsize=13, color=ACCENT, fontweight="bold")

    axes[0].semilogy(errors, color=ACCENT, lw=2)
    axes[0].set_xlabel("Iteration", fontsize=10)
    axes[0].set_ylabel("RMS error", fontsize=10)
    axes[0].set_title("Convergence curve", fontsize=11, color=ACCENT)
    axes[0].grid(True)
    axes[0].set_facecolor("#0d0d18")

    im1 = axes[1].imshow(final_wave.phase, cmap=CMAP_PHASE, origin="lower",
                         vmin=-np.pi, vmax=np.pi)
    plt.colorbar(im1, ax=axes[1], fraction=0.046, label="rad")
    axes[1].set_title("Retrieved Phase", fontsize=11, color=ACCENT)
    axes[1].set_facecolor("#0d0d18")

    spectrum = np.abs(np.fft.fftshift(np.fft.fft2(final_wave.field)))
    im2 = axes[2].imshow(np.log1p(spectrum**2), cmap=CMAP_SPECTRUM, origin="lower")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, label="log power")
    axes[2].set_title("Fourier spectrum of retrieved field", fontsize=11, color=ACCENT)
    axes[2].set_facecolor("#0d0d18")

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150, facecolor=fig.get_facecolor())
    return fig
