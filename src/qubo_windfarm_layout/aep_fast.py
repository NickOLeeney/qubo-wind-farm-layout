"""
AEP veloce per IEA37 CS4.

Re-implementazione vettorizzata di ``calcAEPcs3`` (``provided_model.py`` del
benchmark ufficiale): stesso modello (Gaussian wake semplificato, RSS, curva di
potenza a tratti), stesse formule e stesso ordine delle operazioni elementari,
quindi lo stesso valore a meno dell'ordine delle somme (errore relativo ~1e-14).

Unità: ``aep_fast`` / ``aep_batch`` restituiscono MWh, come
``compute_aep_from_coords`` in ``model.py``. Per i GWh usare ``aep_fast_gwh``.

Backend:
    - ``numba``: kernel compilato e parallelo su (layout, direzione);
    - ``numpy``: fallback senza dipendenze, una direzione-batch alla volta;
    - ``auto``: numba se importabile, altrimenti numpy.

L'AEP ufficiale (``compute_aep_from_coords``) resta il riferimento per la
validazione e per i numeri da riportare; questa serve per la ricerca.
"""

import math

import numpy as np

from src.qubo_windfarm_layout.model import (
    rated_pwr,
    rated_ws,
    turb_ci,
    turb_co,
    turb_diam,
    wind_dir,
    wind_dir_freq,
    wind_speed_probs,
    wind_speeds,
)

try:
    from numba import njit, prange

    NUMBA_AVAILABLE = True
except ImportError:  # pragma: no cover - dipende dall'ambiente
    NUMBA_AVAILABLE = False


# ============================================================
# Costanti del caso (identiche a provided_model.py)
# ============================================================

# Stessa espressione di GaussianWake: CT = 4 a (1 - a) con a = 1/3
CT = 4.0 * 1.0 / 3.0 * (1.0 - 1.0 / 3.0)
K_WAKE = 0.0324555
HOURS_PER_YEAR = 365.0 * 24.0

WIND_SPEEDS = np.ascontiguousarray(wind_speeds, dtype=np.float64)
WIND_SPEED_PROBS = np.ascontiguousarray(wind_speed_probs, dtype=np.float64)
WIND_DIR_FREQ = np.ascontiguousarray(wind_dir_freq, dtype=np.float64)


def _direction_rotation(wind_dir_deg):
    """cos/sin per direzione, calcolati come in ``WindFrame``."""
    cos_d = np.empty(len(wind_dir_deg))
    sin_d = np.empty(len(wind_dir_deg))
    for d, wd in enumerate(wind_dir_deg):
        wind_dir_rad = math.radians(270.0 - wd)
        cos_d[d] = np.cos(-wind_dir_rad)
        sin_d[d] = np.sin(-wind_dir_rad)
    return cos_d, sin_d


COS_DIR, SIN_DIR = _direction_rotation(wind_dir)


def _resolve_backend(backend):
    if backend == "auto":
        return "numba" if NUMBA_AVAILABLE else "numpy"
    if backend == "numba" and not NUMBA_AVAILABLE:
        raise ImportError("backend='numba' richiesto ma numba non è installato.")
    if backend not in ("numpy", "numba"):
        raise ValueError(f"Backend sconosciuto: {backend}")
    return backend


def _as_batch(coords):
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim == 2 and coords.shape[1] == 2:
        return coords[None, :, :], True
    if coords.ndim != 3 or coords.shape[-1] != 2:
        raise ValueError(
            "coords deve avere shape (n, 2) oppure (B, n, 2), "
            f"trovato {coords.shape}."
        )
    return coords, False


# ============================================================
# Backend numpy
# ============================================================

def _power_numpy(v):
    """Curva di potenza a tratti di DirPower, elemento per elemento."""
    cubic = rated_pwr * ((v - turb_ci) / (rated_ws - turb_ci)) ** 3
    power = np.where((turb_ci <= v) & (v < rated_ws), cubic, 0.0)
    power = np.where((rated_ws <= v) & (v < turb_co), rated_pwr, power)
    return power


def _aep_single_numpy(coords, dir_chunk):
    """AEP [MWh] di un singolo layout (n, 2)."""
    n_dir = len(COS_DIR)
    energy_dir = np.empty(n_dir)

    for start in range(0, n_dir, dir_chunk):
        stop = min(start + dir_chunk, n_dir)
        c = COS_DIR[start:stop, None]
        s = SIN_DIR[start:stop, None]

        # (Dc, n) coordinate nel frame del vento
        xf = coords[None, :, 0] * c - coords[None, :, 1] * s
        yf = coords[None, :, 0] * s + coords[None, :, 1] * c

        # (Dc, n_primary, n_target): x = x_i - x_j come in GaussianWake
        x = xf[:, :, None] - xf[:, None, :]
        y = yf[:, :, None] - yf[:, None, :]
        downwind = x > 0.0
        x_safe = np.where(downwind, x, 1.0)

        sigma = K_WAKE * x_safe + turb_diam / np.sqrt(8.0)
        exponent = -0.5 * (y / sigma) ** 2
        radical = 1.0 - CT / (8.0 * sigma**2 / turb_diam**2)
        loss_pair = (1.0 - np.sqrt(radical)) * np.exp(exponent)
        loss_pair = np.where(downwind, loss_pair, 0.0)

        loss = np.sqrt(np.sum(loss_pair**2, axis=2))  # (Dc, n)

        # (Dc, S, n) velocità effettiva e potenza
        v_eff = WIND_SPEEDS[None, :, None] * (1.0 - loss[:, None, :])
        power_ds = _power_numpy(v_eff).sum(axis=2)  # (Dc, S)

        energy_dir[start:stop] = (
            np.sum(power_ds * WIND_SPEED_PROBS[start:stop], axis=1)
            * WIND_DIR_FREQ[start:stop]
        )

    return float(np.sum(HOURS_PER_YEAR * energy_dir / 1.0e6))


# ============================================================
# Backend numba
# ============================================================

if NUMBA_AVAILABLE:

    @njit(parallel=True, cache=True)
    def _aep_batch_numba_kernel(
        coords,
        cos_dir,
        sin_dir,
        speeds,
        probs,
        freq,
        diam,
        ct,
        k_wake,
        ci,
        co,
        rws,
        rpwr,
    ):
        n_layouts = coords.shape[0]
        n_turb = coords.shape[1]
        n_dir = cos_dir.shape[0]
        n_speed = speeds.shape[0]
        energy = np.zeros((n_layouts, n_dir))
        sigma0 = diam / np.sqrt(8.0)

        for task in prange(n_layouts * n_dir):
            b = task // n_dir
            d = task % n_dir
            c = cos_dir[d]
            s = sin_dir[d]

            xf = np.empty(n_turb)
            yf = np.empty(n_turb)
            loss = np.empty(n_turb)

            for t in range(n_turb):
                xf[t] = coords[b, t, 0] * c - coords[b, t, 1] * s
                yf[t] = coords[b, t, 0] * s + coords[b, t, 1] * c

            for i in range(n_turb):
                acc = 0.0
                for j in range(n_turb):
                    x = xf[i] - xf[j]
                    if x > 0.0:
                        y = yf[i] - yf[j]
                        sigma = k_wake * x + sigma0
                        exponent = -0.5 * (y / sigma) ** 2
                        radical = 1.0 - ct / (8.0 * sigma**2 / diam**2)
                        lij = (1.0 - np.sqrt(radical)) * np.exp(exponent)
                        acc += lij * lij
                loss[i] = np.sqrt(acc)

            e_dir = 0.0
            for k in range(n_speed):
                p = 0.0
                for t in range(n_turb):
                    v = speeds[k] * (1.0 - loss[t])
                    if ci <= v and v < rws:
                        p += rpwr * ((v - ci) / (rws - ci)) ** 3
                    elif rws <= v and v < co:
                        p += rpwr
                e_dir += p * probs[d, k]
            energy[b, d] = e_dir * freq[d]

        out = np.empty(n_layouts)
        for b in range(n_layouts):
            tot = 0.0
            for d in range(n_dir):
                tot += 8760.0 * energy[b, d] / 1.0e6
            out[b] = tot
        return out


def _aep_batch_numba(coords_batch):
    return _aep_batch_numba_kernel(
        np.ascontiguousarray(coords_batch),
        COS_DIR,
        SIN_DIR,
        WIND_SPEEDS,
        WIND_SPEED_PROBS,
        WIND_DIR_FREQ,
        float(turb_diam),
        CT,
        K_WAKE,
        float(turb_ci),
        float(turb_co),
        float(rated_ws),
        float(rated_pwr),
    )


# ============================================================
# API pubblica
# ============================================================

def aep_batch(coords_batch, backend="auto", dir_chunk=90):
    """
    AEP [MWh] di un batch di layout.

    Args:
        coords_batch: array (B, n, 2) oppure (n, 2), coordinate in metri.
        backend: "auto" | "numba" | "numpy".
        dir_chunk: direzioni processate insieme dal backend numpy
            (RAM ~ dir_chunk * n^2 * 8 B * ~6 temporanei).

    Returns:
        np.ndarray di shape (B,).
    """
    batch, _ = _as_batch(coords_batch)
    backend = _resolve_backend(backend)
    if backend == "numba":
        return _aep_batch_numba(batch)
    return np.array([_aep_single_numpy(layout, dir_chunk) for layout in batch])


def aep_fast(coords, backend="auto"):
    """AEP [MWh] di un singolo layout (n, 2). Drop-in di compute_aep_from_coords."""
    batch, _ = _as_batch(coords)
    if batch.shape[0] != 1:
        raise ValueError("aep_fast accetta un solo layout; usare aep_batch.")
    return float(aep_batch(batch, backend=backend)[0])


def aep_fast_gwh(coords, backend="auto"):
    """AEP [GWh] di un singolo layout."""
    return aep_fast(coords, backend=backend) / 1.0e3


def aep_gradient_fd(coords, h=0.5, backend="auto"):
    """
    Gradiente dell'AEP [MWh/m] per differenze centrali.

    Valuta 4n layout in un unico batch. L'AEP è solo C0 a tratti
    (soglie x > 0 e curva di potenza): il gradiente è una direzione
    di salita locale, non una derivata esatta ovunque.

    Returns:
        np.ndarray (n, 2).
    """
    coords = np.asarray(coords, dtype=np.float64)
    n = coords.shape[0]
    perturbed = np.repeat(coords[None, :, :], 4 * n, axis=0)

    for t in range(n):
        for axis in range(2):
            idx = 4 * t + 2 * axis
            perturbed[idx, t, axis] += h
            perturbed[idx + 1, t, axis] -= h

    values = aep_batch(perturbed, backend=backend).reshape(n, 2, 2)
    return (values[:, :, 0] - values[:, :, 1]) / (2.0 * h)
