"""
Pauli Correlation Encoding (PCE) sulla vera AEP.

Idea (Sciorilli et al., 2024): le m variabili binarie si codificano nei segni di
correlatori di Pauli a k corpi su n qubit, con m fino a 3·C(n, k). Con k = 2
bastano 11 qubit per le 162 variabili della codifica a 2 bit per turbina.

    variabile i  <->  correlatore Π_i = P_a P_b   (P ∈ {X, Y, Z}, a < b)
    bit morbido     s_i = (1 - tanh(α ⟨Π_i⟩)) / 2  ∈ (0, 1)
    bit discreto    b_i = 1 se s_i > 0.5

Loss (deterministica): con i bit morbidi il layout è continuo,
x(s) = base + Σ_i s_i · mossa_i (``MoveEncoding.decode_soft``), e

    loss(θ) = -AEP(x(s(θ))) + μ · violazione(x(s(θ)))

Gradiente esatto per catena:
    ∂loss/∂x  : gradiente AEP per differenze finite (4n valutazioni, contate nel
                budget) + differenze finite della penalty (senza AEP);
    ∂x/∂s     : mossa del bit;
    ∂s/∂⟨Π⟩   : -(α/2)(1 - tanh²);
    ∂⟨Π⟩/∂θ   : parameter-shift esatto sullo statevector (gate RY, RZ).
Ottimizzatore: Adam.

A ogni passo i bit discreti vengono valutati con ``LayoutObjective`` (repair,
feasible): il miglior layout discreto è il risultato del round.

Simulatore: statevector numpy proprio (2^n ampiezze), vettorizzato su un batch
di set di parametri (serve al parameter-shift). Qubit 0 = bit più significativo,
come in quimb.

Controlli:
    - ``entanglement="none"``: stesso circuito senza CNOT (i correlatori si
      fattorizzano in prodotti di valori a 1 qubit);
    - ``TanhModel``: s_i = (1 - tanh θ_i)/2, un parametro per variabile, stessa
      loss e stesso Adam (nessun circuito).
"""

import time
from math import comb

import numpy as np

from src.solvers.spsa import BestTracker
from src.solvers.vqa_mps import entangler_pairs

PAULIS = ("X", "Y", "Z")


# ------------------------------------------------------------------
# Codifica nei correlatori
# ------------------------------------------------------------------

def min_qubits(n_vars, k=2):
    n = k
    while 3 * comb(n, k) < n_vars:
        n += 1
    return n


def correlator_list(n_qubits, n_vars, k=2):
    """Lista di (pauli, a, b) per le prime n_vars variabili (coppie, poi Pauli)."""
    if k != 2:
        raise NotImplementedError("Implementato solo k = 2.")
    if 3 * comb(n_qubits, 2) < n_vars:
        raise ValueError(f"{n_qubits} qubit non bastano per {n_vars} variabili con k = 2.")
    # prima tutte le coppie con X, poi con Y, poi con Z
    pairs = [(a, b) for a in range(n_qubits) for b in range(a + 1, n_qubits)]
    out = [(p, a, b) for p in PAULIS for a, b in pairs]
    return out[:n_vars]


# ------------------------------------------------------------------
# Statevector vettorizzato
# ------------------------------------------------------------------

def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    m = np.empty(theta.shape + (2, 2), dtype=np.complex128)
    m[..., 0, 0], m[..., 0, 1], m[..., 1, 0], m[..., 1, 1] = c, -s, s, c
    return m


def _rz(theta):
    m = np.zeros(theta.shape + (2, 2), dtype=np.complex128)
    m[..., 0, 0] = np.exp(-0.5j * theta)
    m[..., 1, 1] = np.exp(0.5j * theta)
    return m


def _apply_1q(state, mats, q):
    """state (B, 2, ..., 2); mats (B, 2, 2) sul qubit q."""
    batch = state.shape[0]
    st = state.reshape(batch, 2**q, 2, -1)  # (B, sinistra, qubit q, destra)
    out = np.empty_like(st)
    out[:, :, 0, :] = mats[:, 0, 0, None, None] * st[:, :, 0, :] + mats[:, 0, 1, None, None] * st[:, :, 1, :]
    out[:, :, 1, :] = mats[:, 1, 0, None, None] * st[:, :, 0, :] + mats[:, 1, 1, None, None] * st[:, :, 1, :]
    return out.reshape(state.shape)


def _apply_cnot(state, control, target):
    state = state.copy()
    idx = [slice(None)] * state.ndim
    idx[control + 1] = 1
    sub = state[tuple(idx)]
    axis = target + 1 if target < control else target
    state[tuple(idx)] = np.flip(sub, axis=axis)
    return state


def simulate(params_batch, n_qubits, n_layers, entanglement="brickwork"):
    """
    Statevector del circuito (L+1 layer di RY+RZ, L layer di CNOT) per un batch
    di parametri (B, P). Restituisce (B, 2, ..., 2).
    """
    theta = np.asarray(params_batch, dtype=np.float64).reshape(-1, n_layers + 1, 2, n_qubits)
    batch = theta.shape[0]
    state = np.zeros((batch,) + (2,) * n_qubits, dtype=np.complex128)
    state[(slice(None),) + (0,) * n_qubits] = 1.0
    for layer in range(n_layers + 1):
        for q in range(n_qubits):
            state = _apply_1q(state, _ry(theta[:, layer, 0, q]), q)
            state = _apply_1q(state, _rz(theta[:, layer, 1, q]), q)
        if layer < n_layers:
            for a, b in entangler_pairs(n_qubits, layer, entanglement):
                state = _apply_cnot(state, a, b)
    return state


def _apply_pauli(state, pauli, q):
    st = np.moveaxis(state, q + 1, 1)
    if pauli == "X":
        out = st[:, ::-1]
    elif pauli == "Y":
        out = np.stack([-1j * st[:, 1], 1j * st[:, 0]], axis=1)
    else:
        out = np.stack([st[:, 0], -st[:, 1]], axis=1)
    return np.moveaxis(out, 1, q + 1)


def pauli_pair_expectations(state, n_qubits):
    """
    ⟨P_a P_b⟩ per ogni Pauli e coppia: dict P -> (B, n, n), via
    ⟨ψ|P_a P_b|ψ⟩ = ⟨P_a ψ | P_b ψ⟩.
    """
    batch = state.shape[0]
    out = {}
    for p in PAULIS:
        phi = np.stack([_apply_pauli(state, p, q).reshape(batch, -1) for q in range(n_qubits)], axis=1)
        out[p] = np.real(np.matmul(phi.conj(), phi.transpose(0, 2, 1)))
    return out


# ------------------------------------------------------------------
# Modelli: circuito PCE e controllo tanh diretto
# ------------------------------------------------------------------

def _alpha_for(p0, corr0):
    """α tale che (1 - tanh(α corr0))/2 = p0."""
    return float(np.arctanh(1.0 - 2.0 * p0) / corr0)


class PCEModel:
    """Parametri del circuito -> correlatori -> bit morbidi, con jacobiano esatto."""

    def __init__(self, n_vars, n_qubits=None, n_layers=6, entanglement="brickwork", k=2, p0=0.03):
        self.n_vars = n_vars
        self.n_qubits = n_qubits or min_qubits(n_vars, k)
        self.n_layers = n_layers
        self.entanglement = entanglement
        self.correlators = correlator_list(self.n_qubits, n_vars, k)
        self.p0 = p0
        # warm start: ogni qubit verso (1,1,1)/√3, tutti i correlatori = 1/3
        self.alpha = _alpha_for(p0, 1.0 / 3.0)
        self._p_idx = np.array([PAULIS.index(p) for p, _, _ in self.correlators])
        self._a = np.array([a for _, a, _ in self.correlators])
        self._b = np.array([b for _, _, b in self.correlators])

    @property
    def n_params(self):
        return (self.n_layers + 1) * 2 * self.n_qubits

    def warm_start(self):
        params = np.zeros((self.n_layers + 1, 2, self.n_qubits))
        params[-1, 0, :] = np.arccos(1.0 / np.sqrt(3.0))
        params[-1, 1, :] = np.pi / 4.0
        return params.ravel()

    def expectations(self, params_batch):
        """⟨Π_i⟩ per un batch di parametri: (B, n_vars)."""
        state = simulate(params_batch, self.n_qubits, self.n_layers, self.entanglement)
        ev = pauli_pair_expectations(state, self.n_qubits)
        stacked = np.stack([ev[p] for p in PAULIS], axis=1)  # (B, 3, n, n)
        return stacked[:, self._p_idx, self._a, self._b]

    def soft_bits(self, params):
        corr = self.expectations(np.asarray(params)[None])[0]
        return 0.5 * (1.0 - np.tanh(self.alpha * corr))

    def soft_bits_and_vjp(self, params):
        """
        Bit morbidi e funzione v -> v^T ∂s/∂θ (parameter-shift esatto: i gate
        sono exp(-iθP/2), quindi ∂⟨O⟩/∂θ_j = (⟨O⟩(θ+π/2 e_j) - ⟨O⟩(θ-π/2 e_j))/2).
        """
        params = np.asarray(params, dtype=np.float64)
        n_p = len(params)
        shifts = np.eye(n_p) * (np.pi / 2.0)
        batch = np.vstack([params[None], params + shifts, params - shifts])
        corr = self.expectations(batch)
        c0 = corr[0]
        jac_corr = 0.5 * (corr[1 : 1 + n_p] - corr[1 + n_p :]).T  # (n_vars, n_params)
        t = np.tanh(self.alpha * c0)
        s = 0.5 * (1.0 - t)
        ds_dcorr = -0.5 * self.alpha * (1.0 - t**2)

        def vjp(v):
            return (np.asarray(v) * ds_dcorr) @ jac_corr

        return s, vjp


class TanhModel:
    """Controllo classico: s_i = (1 - tanh θ_i)/2, un parametro per variabile."""

    def __init__(self, n_vars, p0=0.03):
        self.n_vars = n_vars
        self.p0 = p0

    @property
    def n_params(self):
        return self.n_vars

    def warm_start(self):
        return np.full(self.n_vars, np.arctanh(1.0 - 2.0 * self.p0))

    def soft_bits(self, params):
        return 0.5 * (1.0 - np.tanh(params))

    def soft_bits_and_vjp(self, params):
        t = np.tanh(np.asarray(params, dtype=np.float64))

        def vjp(v):
            return np.asarray(v) * (-0.5 * (1.0 - t**2))

        return 0.5 * (1.0 - t), vjp


# ------------------------------------------------------------------
# Ottimizzazione (Adam) sulla loss rilassata
# ------------------------------------------------------------------

class Adam:
    def __init__(self, lr=0.05, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = self.v = None
        self.t = 0

    def step(self, params, grad):
        if self.m is None:
            self.m = np.zeros_like(params)
            self.v = np.zeros_like(params)
        self.t += 1
        self.m = self.beta1 * self.m + (1 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1 - self.beta2) * grad**2
        m_hat = self.m / (1 - self.beta1**self.t)
        v_hat = self.v / (1 - self.beta2**self.t)
        return params - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


def _penalty_and_grad(checker, coords, h=0.5):
    """Violazione [m] e suo gradiente per differenze centrali (nessuna AEP)."""
    base = checker.violation_measure(coords)
    grad = np.zeros_like(coords)
    if base == 0.0:
        # la violazione è nulla e localmente piatta solo lontano dai vincoli;
        # basta controllare le turbine vicine a un vincolo
        near = _near_constraints(checker, coords, h)
    else:
        near = np.arange(len(coords))
    for t in near:
        for d in range(2):
            plus, minus = coords.copy(), coords.copy()
            plus[t, d] += h
            minus[t, d] -= h
            grad[t, d] = (checker.violation_measure(plus) - checker.violation_measure(minus)) / (2 * h)
    return base, grad


def _near_constraints(checker, coords, h):
    import shapely

    dist_boundary = shapely.distance(checker.farm_area.boundary, shapely.points(coords))
    d = np.linalg.norm(coords[:, None] - coords[None], axis=2) + np.eye(len(coords)) * 1e9
    close = d.min(axis=1) < checker.min_spacing + h
    return np.flatnonzero((dist_boundary < h) | close)


def run_pce(
    objective,
    model,
    budget,
    lr=0.3,
    penalty_mu=0.1,
    grad_h=0.5,
    patience_evals=None,
    max_iters=10_000,
    readout="discrete",
    callback=None,
):
    """
    Ottimizza i parametri di ``model`` (PCEModel o TanhModel) con Adam sulla
    loss rilassata, finché ``objective.n_evals`` < budget. Ogni passo costa
    1 + 4n valutazioni AEP (layout continuo + gradiente) + 1 per il bit
    discreto (meno se in cache).

    readout:
        - "discrete": candidato = layout dei bit arrotondati (s > 0.5), con repair;
        - "best":     candidati = layout discreto **e** layout continuo x(s),
                      quest'ultimo passato per il repair se viola i vincoli
                      (+1 valutazione AEP solo in quel caso; se è feasible la
                      sua AEP è già nel batch del gradiente). Vince il migliore.

    Returns:
        dict con best (BestTracker), theta, history, best_source
        ("discrete" | "continuous": da dove viene il miglior layout).
    """
    if readout not in ("discrete", "best"):
        raise ValueError(f"readout sconosciuto: {readout}")
    enc = objective.encoding
    checker = objective.checker
    turbine, vectors = enc.qubit_vectors()
    n = enc.n_turbines
    theta = model.warm_start()
    opt = Adam(lr=lr)
    best = BestTracker()
    history = []
    start_evals = objective.n_evals
    last_value, last_relaxed, last_improve = -np.inf, -np.inf, objective.n_evals

    # punto di partenza discreto (bitstring tutto zero = layout base)
    best.update(enc.zero_state()[None], objective.evaluate(enc.zero_state()[None]))
    best_source = "base"

    for k in range(max_iters):
        if objective.n_evals - start_evals >= budget:
            break
        if patience_evals is not None and objective.n_evals - last_improve >= patience_evals:
            break
        t0 = time.time()
        s, vjp = model.soft_bits_and_vjp(theta)
        x = enc.decode_soft(s)

        # AEP del layout continuo e gradiente per differenze centrali, in un batch
        batch = np.repeat(x[None], 1 + 4 * n, axis=0)
        for t in range(n):
            for d in range(2):
                j = 1 + 4 * t + 2 * d
                batch[j, t, d] += grad_h
                batch[j + 1, t, d] -= grad_h
        aep = objective.evaluate_coords(batch)
        grad_aep = np.zeros((n, 2))
        for t in range(n):
            for d in range(2):
                j = 1 + 4 * t + 2 * d
                grad_aep[t, d] = (aep[j] - aep[j + 1]) / (2 * grad_h)
        violation, grad_viol = _penalty_and_grad(checker, x, h=grad_h)

        grad_x = -grad_aep + penalty_mu * grad_viol  # ∂loss/∂x
        grad_s = np.einsum("qd,qd->q", grad_x[turbine], vectors)
        theta = opt.step(theta, vjp(grad_s))

        bits = (s > 0.5).astype(np.int8)
        before = best.value
        disc = objective.evaluate(bits[None])
        best.update(bits[None], disc)
        if best.value > before:
            best_source = "discrete"
        cont_aep = None
        if readout == "best":
            if checker.is_feasible(x):
                cont_coords, cont_aep = x, float(aep[0])
            else:
                cont_coords, _ = checker.repair(x.copy(), enc.base_layout)
                cont_aep = float(objective.evaluate_coords(cont_coords)[0])
            if cont_aep > best.value:
                best.value, best.aep_gwh = cont_aep, cont_aep
                best.coords, best.bits = np.array(cont_coords), bits.copy()
                best_source = "continuous"
        # la pazienza conta come progresso sia il miglior layout discreto sia la
        # loss rilassata (i bit discreti cambiano solo quando s attraversa 0.5)
        relaxed = float(aep[0]) - penalty_mu * violation
        if best.value > last_value or relaxed > last_relaxed + 1e-6:
            last_improve = objective.n_evals
        last_value = max(last_value, best.value)
        last_relaxed = max(last_relaxed, relaxed)

        record = {
            "iter": k,
            "evals": objective.n_evals - start_evals,
            "best_aep_gwh": best.aep_gwh,
            "relaxed_aep_gwh": float(aep[0]),
            "discrete_aep_gwh": float(disc.aep_gwh[0]),
            "continuous_aep_gwh": cont_aep,
            "best_source": best_source,
            "violation_m": float(violation),
            "mean_soft": float(s.mean()),
            "frac_ones": float(bits.mean()),
            "seconds": time.time() - t0,
        }
        history.append(record)
        if callback is not None:
            callback(record)

    return {"best": best, "theta": theta, "history": history, "best_source": best_source}
