"""
Codifica binaria a spostamenti per turbina.

Ogni turbina t ha una tabella di mosse ``move_table[t]`` di shape (2^b, 2):
la riga m è lo spostamento [m] applicato alla posizione base quando i b bit
del suo blocco codificano l'intero m (little-endian: il primo bit del blocco
è il bit meno significativo). La riga 0 è sempre (0, 0), quindi:

    bitstring tutto zero  <=>  layout base   (warm start naturale)

La cardinalità è 81 per costruzione; spacing e boundary vanno gestiti con
``repair.py``.

Ordine dei qubit: blocchi turbine-major secondo ``turbine_order``
(blocco k -> turbina ``turbine_order[k]``). Per simulazioni MPS conviene un
ordine che metta vicine sulla catena le turbine vicine nello spazio
(``spatial_chain_order``).
"""

import numpy as np


class MoveEncoding:
    def __init__(self, base_layout, move_table, turbine_order=None):
        base = np.asarray(base_layout, dtype=np.float64)
        table = np.asarray(move_table, dtype=np.float64)

        if base.ndim != 2 or base.shape[1] != 2:
            raise ValueError(f"base_layout deve essere (n, 2), trovato {base.shape}.")
        n = base.shape[0]

        if table.ndim == 2:
            # Stessa tabella per tutte le turbine
            table = np.repeat(table[None, :, :], n, axis=0)
        if table.ndim != 3 or table.shape[0] != n or table.shape[2] != 2:
            raise ValueError(
                f"move_table deve essere (n, 2^b, 2) o (2^b, 2), trovato {table.shape}."
            )

        n_moves = table.shape[1]
        bits = int(round(np.log2(n_moves)))
        if n_moves < 2 or 2**bits != n_moves:
            raise ValueError(f"Il numero di mosse deve essere 2^b con b >= 1, trovato {n_moves}.")
        if not np.all(table[:, 0, :] == 0.0):
            raise ValueError("La mossa 0 di ogni turbina deve essere (0, 0).")

        if turbine_order is None:
            turbine_order = np.arange(n)
        turbine_order = np.asarray(turbine_order, dtype=np.int64)
        if sorted(turbine_order.tolist()) != list(range(n)):
            raise ValueError("turbine_order deve essere una permutazione di range(n).")

        self.base_layout = base
        self.move_table = table
        self.turbine_order = turbine_order
        self.n_turbines = n
        self.bits_per_turbine = bits
        self._weights = (1 << np.arange(bits)).astype(np.int64)

    @property
    def n_qubits(self):
        return self.n_turbines * self.bits_per_turbine

    def zero_state(self):
        return np.zeros(self.n_qubits, dtype=np.int8)

    def _as_bits_batch(self, bits):
        bits = np.asarray(bits)
        single = bits.ndim == 1
        if single:
            bits = bits[None, :]
        if bits.ndim != 2 or bits.shape[1] != self.n_qubits:
            raise ValueError(
                f"bits deve avere shape ({self.n_qubits},) o (B, {self.n_qubits}), "
                f"trovato {bits.shape}."
            )
        if not np.all((bits == 0) | (bits == 1)):
            raise ValueError("bits deve contenere solo 0/1.")
        return bits.astype(np.int64), single

    def decode_indices(self, bits):
        """Indice di mossa per turbina, (B, n) in ordine di turbina."""
        bits, single = self._as_bits_batch(bits)
        blocks = bits.reshape(bits.shape[0], self.n_turbines, self.bits_per_turbine)
        idx_by_block = blocks @ self._weights  # (B, n) in ordine di qubit
        idx = np.empty_like(idx_by_block)
        idx[:, self.turbine_order] = idx_by_block
        return idx[0] if single else idx

    def encode_indices(self, move_indices):
        """Inverso di decode_indices: indici (n,) o (B, n) -> bit."""
        move_indices = np.asarray(move_indices, dtype=np.int64)
        single = move_indices.ndim == 1
        if single:
            move_indices = move_indices[None, :]
        by_block = move_indices[:, self.turbine_order]
        bits = (by_block[:, :, None] >> np.arange(self.bits_per_turbine)) & 1
        bits = bits.reshape(move_indices.shape[0], self.n_qubits).astype(np.int8)
        return bits[0] if single else bits

    # --------------------------------------------------------
    # Rilassamento continuo (PCE, tanh_direct)
    # --------------------------------------------------------

    @property
    def is_additive(self):
        """True se ogni mossa è la somma delle mosse dei suoi bit (es. quadrant, line)."""
        b = self.bits_per_turbine
        vectors = self.move_table[:, [1 << k for k in range(b)], :]  # (n, b, 2)
        for m in range(1 << b):
            bits = (m >> np.arange(b)) & 1
            expected = np.einsum("k,nkd->nd", bits.astype(float), vectors)
            if not np.allclose(self.move_table[:, m, :], expected):
                return False
        return True

    def qubit_vectors(self):
        """
        Per ogni qubit q: turbina controllata e spostamento del suo bit.

        Returns:
            (turbine (n_qubits,), vectors (n_qubits, 2))
        """
        b = self.bits_per_turbine
        q = np.arange(self.n_qubits)
        turbine = self.turbine_order[q // b]
        vectors = self.move_table[turbine, 1 << (q % b), :]
        return turbine, vectors

    def decode_soft(self, soft_bits):
        """
        Bit continui in [0, 1] -> coordinate: base + Σ_q s_q · (mossa del bit q).
        Coincide con ``decode`` sui bit 0/1. Solo per tabelle additive.
        """
        if not self.is_additive:
            raise ValueError("decode_soft richiede una tabella di mosse additiva.")
        s = np.asarray(soft_bits, dtype=np.float64)
        single = s.ndim == 1
        if single:
            s = s[None, :]
        if s.ndim != 2 or s.shape[1] != self.n_qubits:
            raise ValueError(f"soft_bits deve avere {self.n_qubits} colonne, trovato {s.shape}.")
        turbine, vectors = self.qubit_vectors()
        offsets = np.zeros((s.shape[0], self.n_turbines, 2))
        for q in range(self.n_qubits):
            offsets[:, turbine[q], :] += s[:, q, None] * vectors[q]
        coords = self.base_layout[None] + offsets
        return coords[0] if single else coords

    def decode(self, bits):
        """Bit -> coordinate (n, 2) oppure (B, n, 2)."""
        idx = self.decode_indices(bits)
        single = idx.ndim == 1
        if single:
            idx = idx[None, :]
        turbines = np.arange(self.n_turbines)
        offsets = self.move_table[turbines[None, :], idx]  # (B, n, 2)
        coords = self.base_layout[None, :, :] + offsets
        return coords[0] if single else coords


# ============================================================
# Factory delle tabelle di mosse
# ============================================================

def _unit_directions(grad):
    grad = np.asarray(grad, dtype=np.float64)
    norm = np.linalg.norm(grad, axis=1, keepdims=True)
    unit = np.zeros_like(grad)
    nonzero = norm[:, 0] > 0.0
    unit[nonzero] = grad[nonzero] / norm[nonzero]
    return unit


def gradient_line_moves(step_m, grad):
    """
    1 bit per turbina: {resta, passo di step_m lungo la direzione di grad}.

    Le turbine con gradiente nullo hanno entrambe le mosse = (0, 0).
    Returns (n, 2, 2).
    """
    unit = _unit_directions(grad)
    table = np.zeros((unit.shape[0], 2, 2))
    table[:, 1, :] = step_m * unit
    return table


def gradient_quadrant_moves(step_m, grad):
    """
    2 bit per turbina, un bit per asse orientato secondo il segno di grad:
        m=0 (0,0), m=1 (sx,0), m=2 (0,sy), m=3 (sx,sy)
    con sx = step_m * sign(dAEP/dx) (segno 0 -> +1). Returns (n, 4, 2).
    """
    grad = np.asarray(grad, dtype=np.float64)
    sign = np.where(grad >= 0.0, 1.0, -1.0)
    table = np.zeros((grad.shape[0], 4, 2))
    table[:, 1, 0] = step_m * sign[:, 0]
    table[:, 2, 1] = step_m * sign[:, 1]
    table[:, 3, 0] = step_m * sign[:, 0]
    table[:, 3, 1] = step_m * sign[:, 1]
    return table


def twos_complement_levels(bits_per_axis):
    """Livelli interi in complemento a due: indice i -> i se i < 2^(b-1) altrimenti i - 2^b."""
    size = 2**bits_per_axis
    idx = np.arange(size)
    return np.where(idx < size // 2, idx, idx - size)


def grid_moves(n_turbines, step_m, bits_per_axis):
    """
    Griglia simmetrica di mosse, ``bits_per_axis`` bit per asse in
    complemento a due (2 bit/asse -> offset {-2s, -s, 0, s} per asse).
    Indice m: ix = m & (2^b - 1) (bit bassi), iy = m >> b (bit alti).
    Returns (n_turbines, 2^(2b), 2).
    """
    if bits_per_axis < 1:
        raise ValueError("bits_per_axis deve essere >= 1.")
    levels = twos_complement_levels(bits_per_axis)
    size = 2**bits_per_axis
    m = np.arange(size * size)
    ix = m & (size - 1)
    iy = m >> bits_per_axis
    table = np.column_stack([levels[ix], levels[iy]]).astype(np.float64) * step_m
    return np.repeat(table[None, :, :], n_turbines, axis=0)


# ============================================================
# Ordine dei qubit
# ============================================================

def _path_length(points, order):
    return float(np.sum(np.linalg.norm(np.diff(points[order], axis=0), axis=1)))


def spatial_chain_order(base_layout, max_passes=50):
    """
    Ordina le turbine lungo un cammino aperto corto (nearest neighbour +
    2-opt), così turbine vicine nello spazio sono vicine sulla catena di
    qubit. Partenza dalla turbina con x minima.
    """
    pts = np.asarray(base_layout, dtype=np.float64)
    n = len(pts)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)

    start = int(np.argmin(pts[:, 0]))
    order = [start]
    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    for _ in range(n - 1):
        d = np.where(visited, np.inf, dist[order[-1]])
        nxt = int(np.argmin(d))
        order.append(nxt)
        visited[nxt] = True
    order = np.array(order)

    # 2-opt su cammino aperto: inverte order[i:j+1]
    for _ in range(max_passes):
        improved = False
        for i in range(1, n - 1):
            for j in range(i + 1, n):
                a, b = order[i - 1], order[i]
                c = order[j]
                before = dist[a, b]
                after = dist[a, c]
                if j + 1 < n:
                    e = order[j + 1]
                    before += dist[c, e]
                    after += dist[b, e]
                if after < before - 1e-9:
                    order[i : j + 1] = order[i : j + 1][::-1]
                    improved = True
        if not improved:
            break
    return order
