"""
Ansatz variazionali simulati come MPS (quimb) e campionamento di bitstring.

Il circuito agisce su una catena 1D di qubit (l'ordine spaziale delle turbine
lo fissa ``MoveEncoding.turbine_order``). Gli entangler sono CNOT fra qubit
vicini sulla catena, quindi l'MPS non ha bisogno di swap.

Ansatz:
    - "real_amplitudes": (L+1) layer di RY, con L layer di CNOT in mezzo;
    - "efficient_su2":   (L+1) layer di RY+RZ, con L layer di CNOT in mezzo.

Entanglement:
    - "brickwork": layer pari su coppie (0,1),(2,3),..., layer dispari su (1,2),(3,4),...;
    - "linear":    catena di CNOT (0,1),(1,2),... a ogni layer;
    - "none":      nessun CNOT (product state, stesso numero di parametri);
    - "wake":      N-local guidato dalla scia: le coppie di ogni layer arrivano da
                   ``wake_entangler_layers`` (CNOT fra i qubit di turbine che si
                   fanno scia, vicine sulla catena). Il CNOT fra qubit non adiacenti
                   è gestito da quimb con swap.

Warm start: tutti i layer a 0 tranne l'ultimo layer di RY, posto a
theta0 = 2 asin(sqrt(p0)). I CNOT su |0...0> non fanno nulla, quindi lo stato
iniziale è un prodotto di Bernoulli(p0) indipendenti, identico con e senza
entangler.
"""

from itertools import combinations

import numpy as np
import quimb.tensor as qtn

from src.qubo_windfarm_layout.aep_fast import aep_batch

ANSATZE = ("real_amplitudes", "efficient_su2")
ENTANGLEMENTS = ("brickwork", "linear", "none", "wake")


def _rotations_per_layer(ansatz):
    if ansatz not in ANSATZE:
        raise ValueError(f"ansatz sconosciuto: {ansatz}")
    return 1 if ansatz == "real_amplitudes" else 2


def n_params(n_qubits, n_layers, ansatz="real_amplitudes"):
    return (n_layers + 1) * _rotations_per_layer(ansatz) * n_qubits


def params_shape(n_qubits, n_layers, ansatz="real_amplitudes"):
    return (n_layers + 1, _rotations_per_layer(ansatz), n_qubits)


def entangler_pairs(n_qubits, layer, entanglement, entangler_layers=None):
    if entanglement not in ENTANGLEMENTS:
        raise ValueError(f"entanglement sconosciuto: {entanglement}")
    if entanglement == "none":
        return []
    if entanglement == "wake":
        if entangler_layers is None:
            raise ValueError('entanglement "wake" richiede entangler_layers.')
        return entangler_layers[layer]
    if entanglement == "linear":
        return [(q, q + 1) for q in range(n_qubits - 1)]
    return [(q, q + 1) for q in range(layer % 2, n_qubits - 1, 2)]


def warm_start_params(n_qubits, n_layers, ansatz="real_amplitudes", p0=0.03):
    """Parametri che producono Bernoulli(p0) indipendenti su ogni qubit."""
    params = np.zeros(params_shape(n_qubits, n_layers, ansatz))
    params[-1, 0, :] = 2.0 * np.arcsin(np.sqrt(p0))
    return params.ravel()


def build_circuit(
    params,
    n_qubits,
    n_layers,
    ansatz="real_amplitudes",
    entanglement="brickwork",
    max_bond=32,
    cutoff=1e-10,
    entangler_layers=None,
):
    """Costruisce e simula il circuito come quimb.tensor.CircuitMPS."""
    theta = np.asarray(params, dtype=np.float64).reshape(
        params_shape(n_qubits, n_layers, ansatz)
    )
    circ = qtn.CircuitMPS(n_qubits, max_bond=max_bond, cutoff=cutoff)
    for layer in range(n_layers + 1):
        for q in range(n_qubits):
            circ.ry(theta[layer, 0, q], q)
            if theta.shape[1] == 2:
                circ.rz(theta[layer, 1, q], q)
        if layer < n_layers:
            for a, b in entangler_pairs(n_qubits, layer, entanglement, entangler_layers):
                circ.cnot(a, b)
    return circ


def mps_site_arrays(psi):
    """
    Tensori dell'MPS right-canonico come array (chi_left, 2, chi_right),
    con bond fittizi di dimensione 1 agli estremi.
    """
    psi = psi.copy()
    psi.right_canonize()
    n = psi.L
    arrays = []
    for i in range(n):
        inds = []
        if i > 0:
            inds.append(psi.bond(i - 1, i))
        inds.append(psi.site_ind(i))
        if i < n - 1:
            inds.append(psi.bond(i, i + 1))
        data = psi[i].transpose(*inds).data
        if i == 0:
            data = data[None, :, :]
        if i == n - 1:
            data = data[:, :, None]
        arrays.append(np.asarray(data))
    return arrays


def sample_mps(arrays, uniforms):
    """
    Campionamento sequenziale esatto da un MPS right-canonico.

    Args:
        arrays: output di ``mps_site_arrays``.
        uniforms: (shots, n) numeri uniformi in [0, 1). Passare le stesse
            uniformi a due circuiti dà campioni correlati (numeri casuali
            comuni, riducono la varianza della differenza in SPSA).

    Returns:
        bits (shots, n) int8.
    """
    uniforms = np.asarray(uniforms)
    shots, n = uniforms.shape
    if n != len(arrays):
        raise ValueError("uniforms deve avere una colonna per qubit.")
    env = np.ones((shots, 1), dtype=arrays[0].dtype)
    bits = np.empty((shots, n), dtype=np.int8)
    for k, a in enumerate(arrays):
        v0 = env @ a[:, 0, :]
        v1 = env @ a[:, 1, :]
        w0 = np.sum(np.abs(v0) ** 2, axis=1)
        w1 = np.sum(np.abs(v1) ** 2, axis=1)
        p1 = w1 / (w0 + w1)
        b = uniforms[:, k] < p1
        bits[:, k] = b
        env = np.where(b[:, None], v1, v0)
        env /= np.sqrt(np.where(b, w1, w0))[:, None]
    return bits


def bit_marginals(arrays):
    """P(bit_k = 1) per ogni qubit, esatte (contrazione dell'MPS)."""
    n = len(arrays)
    # ambienti sinistri (matrici densità ridotte sul bond)
    left = np.ones((1, 1), dtype=arrays[0].dtype)
    probs = np.empty(n)
    for k, a in enumerate(arrays):
        rho = [np.einsum("ab,aic,bid->cd", left, a[:, [b], :], a[:, [b], :].conj()) for b in (0, 1)]
        w = [np.real(np.trace(r)) for r in rho]
        probs[k] = w[1] / (w[0] + w[1])
        left = rho[0] + rho[1]
    return probs


class MPSAnsatz:
    """Wrapper: parametri -> MPS -> campioni, con diagnostica di troncamento."""

    def __init__(
        self,
        n_qubits,
        n_layers=6,
        ansatz="real_amplitudes",
        entanglement="brickwork",
        max_bond=32,
        cutoff=1e-10,
        entangler_layers=None,
    ):
        if entanglement == "wake" and (entangler_layers is None or len(entangler_layers) < n_layers):
            raise ValueError('entanglement "wake" richiede una lista di coppie per ogni layer.')
        self.entangler_layers = entangler_layers
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.ansatz = ansatz
        self.entanglement = entanglement
        self.max_bond = max_bond
        self.cutoff = cutoff
        self.last_max_bond = None
        self.last_error = None

    @property
    def n_params(self):
        return n_params(self.n_qubits, self.n_layers, self.ansatz)

    def warm_start(self, p0=0.03):
        return warm_start_params(self.n_qubits, self.n_layers, self.ansatz, p0)

    def circuit(self, params):
        return build_circuit(
            params,
            self.n_qubits,
            self.n_layers,
            ansatz=self.ansatz,
            entanglement=self.entanglement,
            max_bond=self.max_bond,
            cutoff=self.cutoff,
            entangler_layers=self.entangler_layers,
        )

    def sample(self, params, uniforms):
        circ = self.circuit(params)
        self.last_max_bond = int(circ.psi.max_bond())
        self.last_error = float(max(circ.error_estimate(), 0.0))
        return sample_mps(mps_site_arrays(circ.psi), uniforms)


def wake_pair_losses(base_layout, radius=2500.0, backend="auto"):
    """
    Perdita per scia di ogni coppia di turbine entro ``radius`` [GWh]:
    L_ij = 2 AEP({i}) - AEP({i, j}), calcolata con il modello ufficiale su
    layout di 2 turbine.

    Returns:
        (W (n, n) simmetrica, n_pair_evals)
    """
    base = np.asarray(base_layout, dtype=np.float64)
    n = len(base)
    d = np.linalg.norm(base[:, None] - base[None], axis=2)
    pairs = [(i, j) for i, j in combinations(range(n), 2) if d[i, j] < radius]
    w = np.zeros((n, n))
    if not pairs:
        return w, 1
    single = aep_batch(base[:1], backend=backend)[0]
    two = aep_batch(np.stack([base[[i, j]] for i, j in pairs]), backend=backend)
    loss = np.maximum(2.0 * single - two, 0.0) / 1e3
    for (i, j), value in zip(pairs, loss):
        w[i, j] = w[j, i] = value
    return w, len(pairs) + 1


def wake_entangler_layers(
    base_layout,
    turbine_order,
    n_layers,
    bits_per_turbine=2,
    k=2,
    max_chain_dist=4,
    radius=2500.0,
    backend="auto",
):
    """
    Coppie di CNOT per ogni layer dell'N-local guidato dalla scia.

    - Grafo: per ogni turbina i ``k`` partner con perdita per scia più alta,
      fra quelli a distanza <= ``max_chain_dist`` blocchi sulla catena
      (limita la bond dimension dell'MPS).
    - Gli archi sono divisi in gruppi senza turbine in comune (greedy,
      archi più pesanti prima).
    - Layer pari: CNOT fra i qubit dello stesso blocco (bit x -> bit y).
    - Layer dispari: ogni layer ha ``bits_per_turbine`` posti, uno per bit
      (x, y). Il bit x e il bit y di una turbina sono qubit diversi, quindi in
      uno stesso layer convivono un gruppo sui bit x e uno sui bit y. I gruppi
      riempiono i posti in ordine (prima i più pesanti), ognuno una sola volta:
      ripetere un gruppo per riempire i posti avanzati raddoppia χ (sul
      baseline da 30 a 63) per legami già presenti. Con 6 layer ci sono 6
      posti: sul baseline bastano per tutti i 5 gruppi (101 legami, χ = 30,
      esatto con max_bond = 32). Se i gruppi sono più dei posti, gli ultimi
      (i più deboli) restano fuori: vedi ``info["n_edges_used"]``.

    Returns:
        (layers: lista di n_layers liste di coppie di qubit, info dict)
    """
    order = np.asarray(turbine_order, dtype=np.int64)
    n = len(order)
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(n)
    w, n_pair_evals = wake_pair_losses(base_layout, radius=radius, backend=backend)

    edges = set()
    for i in range(n):
        cand = [
            j
            for j in np.argsort(w[i])[::-1]
            if w[i, j] > 0 and abs(pos[i] - pos[j]) <= max_chain_dist
        ][:k]
        edges.update(tuple(sorted((i, int(j)))) for j in cand)

    remaining = sorted(edges, key=lambda e: -w[e])
    groups = []
    while remaining:
        used, group, rest = set(), [], []
        for e in remaining:
            if e[0] in used or e[1] in used:
                rest.append(e)
            else:
                group.append(e)
                used.update(e)
        groups.append(group)
        remaining = rest

    b = bits_per_turbine
    layers = []
    slot = 0
    used_groups = set()
    for layer in range(n_layers):
        if layer % 2 == 0 or not groups:
            pairs = [(blk * b + q, blk * b + q + 1) for blk in range(n) for q in range(b - 1)]
        else:
            pairs = []
            for bit in range(b):
                if slot < len(groups):
                    used_groups.add(slot)
                    pairs += [(pos[i] * b + bit, pos[j] * b + bit) for i, j in groups[slot]]
                slot += 1
        layers.append([(int(a), int(c)) for a, c in pairs])

    info = {
        "n_edges": len(edges),
        "n_groups": len(groups),
        "n_edges_used": int(sum(len(groups[g]) for g in used_groups)),
        "n_pair_evals": int(n_pair_evals),
        "max_chain_dist": int(max(abs(pos[i] - pos[j]) for i, j in edges)) if edges else 0,
        "edges": sorted(edges),
        "weights": [float(w[e]) for e in sorted(edges)],
    }
    return layers, info


def cvar(values, alpha=0.1):
    """Media del miglior alpha-quantile (massimizzazione)."""
    values = np.sort(np.asarray(values, dtype=np.float64))[::-1]
    k = max(1, int(np.ceil(alpha * len(values))))
    return float(values[:k].mean())
