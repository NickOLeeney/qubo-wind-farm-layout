"""
SPSA per VQA campionati: loss = -CVaR dell'objective sui campioni del circuito.

A ogni iterazione si campionano due circuiti, theta + c_k * delta e
theta - c_k * delta, con le **stesse uniformi** (numeri casuali comuni): le
differenze fra i due campioni dipendono solo dai parametri, non dal rumore di
campionamento. Costo per iterazione: 2 * shots valutazioni (meno i bitstring
già in cache).

Gain standard di Spall: a_k = a / (k + 1 + A)^0.602, c_k = c / (k + 1)^0.101.
``a`` è calibrato in modo che il primo passo muova ogni parametro di circa
``target_step`` radianti.
"""

import time

import numpy as np

from src.solvers.vqa_mps import cvar


class BestTracker:
    """Tiene il miglior campione mai valutato."""

    def __init__(self):
        self.value = -np.inf
        self.aep_gwh = None
        self.coords = None
        self.bits = None

    def update(self, bits, result):
        i = int(np.argmax(result.value))
        if result.value[i] > self.value:
            self.value = float(result.value[i])
            self.aep_gwh = float(result.aep_gwh[i])
            self.coords = np.array(result.coords[i])
            self.bits = np.array(bits[i])


def run_spsa_vqa(
    objective,
    ansatz,
    budget,
    rng,
    shots=256,
    alpha=0.1,
    p0=0.03,
    c=0.15,
    target_step=0.05,
    calibration_steps=4,
    max_iters=10_000,
    patience_evals=None,
    callback=None,
):
    """
    Ottimizza i parametri dell'ansatz finché ``objective.n_evals`` < budget.
    Con ``patience_evals`` si ferma prima se il miglior campione non migliora
    da almeno quel numero di valutazioni.

    Returns:
        dict con best (BestTracker), theta finale, history (lista di dict).
    """
    n = ansatz.n_qubits
    theta = ansatz.warm_start(p0)
    best = BestTracker()
    history = []
    start_evals = objective.n_evals

    def loss_pair(theta_plus, theta_minus):
        uniforms = rng.random((shots, n))
        bits_p = ansatz.sample(theta_plus, uniforms)
        bits_m = ansatz.sample(theta_minus, uniforms)
        res_p = objective.evaluate(bits_p)
        res_m = objective.evaluate(bits_m)
        best.update(bits_p, res_p)
        best.update(bits_m, res_m)
        ones = 0.5 * (bits_p.mean() + bits_m.mean())
        return -cvar(res_p.value, alpha), -cvar(res_m.value, alpha), res_p, ones

    # Calibrazione di a
    mags = []
    for _ in range(calibration_steps):
        delta = rng.choice([-1.0, 1.0], size=theta.shape)
        lp, lm, _, _ = loss_pair(theta + c * delta, theta - c * delta)
        mags.append(abs(lp - lm) / (2.0 * c))
    evals_per_iter = max(1.0, (objective.n_evals - start_evals) / max(calibration_steps, 1))
    expected_iters = max(1.0, (budget - (objective.n_evals - start_evals)) / evals_per_iter)
    A = 0.1 * expected_iters
    mag = float(np.mean(mags))
    a = target_step * (A + 1.0) ** 0.602 / mag if mag > 0 else target_step

    last_value, last_improve = best.value, objective.n_evals
    for k in range(max_iters):
        if objective.n_evals - start_evals >= budget:
            break
        if patience_evals is not None and objective.n_evals - last_improve >= patience_evals:
            break
        t0 = time.time()
        ck = c / (k + 1.0) ** 0.101
        ak = a / (k + 1.0 + A) ** 0.602
        delta = rng.choice([-1.0, 1.0], size=theta.shape)
        lp, lm, _, ones = loss_pair(theta + ck * delta, theta - ck * delta)
        ghat = (lp - lm) / (2.0 * ck) * delta
        theta = theta - ak * ghat
        if best.value > last_value:
            last_value, last_improve = best.value, objective.n_evals

        record = {
            "iter": k,
            "evals": objective.n_evals - start_evals,
            "best_aep_gwh": best.aep_gwh,
            "cvar_gwh": -0.5 * (lp + lm),
            "mean_ones": float(ones),
            "max_bond": ansatz.last_max_bond,
            "mps_error": ansatz.last_error,
            "seconds": time.time() - t0,
        }
        history.append(record)
        if callback is not None:
            callback(record)

    return {"best": best, "theta": theta, "history": history, "a": a, "A": A}
