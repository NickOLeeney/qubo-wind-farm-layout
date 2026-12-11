"""
Controllo classico: hill climbing stocastico sui bitstring della codifica.

A ogni passo si genera un batch di proposte, ognuna ottenuta flippando da 1 a
``max_flips`` bit casuali del bitstring corrente; si accetta la migliore se
migliora il valore corrente. Con ``patience_evals`` si ferma quando il miglior
valore non migliora da quel numero di valutazioni. Usa lo stesso objective (e la stessa cache) dei
VQA, quindi il confronto è a parità di valutazioni AEP.
"""

import time

import numpy as np

from src.solvers.spsa import BestTracker


def run_local_search(
    objective,
    n_qubits,
    budget,
    rng,
    batch=64,
    max_flips=3,
    max_stall=200,
    patience_evals=None,
    callback=None,
):
    best = BestTracker()
    history = []
    start_evals = objective.n_evals

    current = np.zeros(n_qubits, dtype=np.int8)
    res0 = objective.evaluate(current)
    best.update(current[None, :], res0)
    current_value = float(res0.value[0])

    stall = 0
    step = 0
    last_value, last_improve = best.value, objective.n_evals
    while objective.n_evals - start_evals < budget and stall < max_stall:
        if patience_evals is not None and objective.n_evals - last_improve >= patience_evals:
            break
        t0 = time.time()
        before = objective.n_evals
        proposals = np.repeat(current[None, :], batch, axis=0)
        for p in proposals:
            k = rng.integers(1, max_flips + 1)
            flip = rng.choice(n_qubits, size=k, replace=False)
            p[flip] ^= 1
        res = objective.evaluate(proposals)
        best.update(proposals, res)
        i = int(np.argmax(res.value))
        if res.value[i] > current_value:
            current = proposals[i].copy()
            current_value = float(res.value[i])
        # nessuna valutazione nuova (tutto in cache): conta come stallo
        stall = stall + 1 if objective.n_evals == before else 0
        if best.value > last_value:
            last_value, last_improve = best.value, objective.n_evals

        record = {
            "iter": step,
            "evals": objective.n_evals - start_evals,
            "best_aep_gwh": best.aep_gwh,
            "current_gwh": current_value,
            "ones": int(current.sum()),
            "seconds": time.time() - t0,
        }
        history.append(record)
        if callback is not None:
            callback(record)
        step += 1

    return {"best": best, "current": current, "history": history}
