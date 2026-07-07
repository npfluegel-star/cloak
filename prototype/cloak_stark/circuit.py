"""Compile a 2-layer neural network into a PLONK circuit — the capstone.

y = W2 . square(W1 . x), compiled to gates:
  * each dot product  h_i = sum_k W1[i][k] * x_k  becomes a chain of multiply-add gates
    (scalar weights are public selectors; the x_k are wired to a single hidden source);
  * each activation   p_i = h_i^2                  is one multiply gate, its inputs WIRED to h_i;
  * layer 2 dots      y_j = sum_i W2[j][i] * p_i   reuse the wired p_i;
  * each output y_j is pinned public by a gate.

Copy constraints (the wires) bind the hidden intermediates x, h, p across the whole computation,
so the ENTIRE network is one circuit and one proof — the intermediates are committed and bound but
never appear in the public statement (only W1, W2, y do). This is verifiable multi-layer inference.
"""

from __future__ import annotations

from .plonk import Circuit


class _Builder:
    """Accumulates gates as (selectors, signal-tagged cells), then materializes a Circuit and
    wires all cells that share a signal."""

    def __init__(self):
        self.rows = []   # each: (qL,qR,qM,qO,qC, (a_sig,a_val),(b_sig,b_val),(c_sig,c_val))

    def gate(self, qL, qR, qM, qO, qC, a, b, c):
        self.rows.append((qL, qR, qM, qO, qC, a, b, c))

    def build(self):
        n = 1
        while n < max(1, len(self.rows)):
            n <<= 1
        ck = Circuit(n)
        cells_of = {}   # signal -> list of (col,row)
        for i, (qL, qR, qM, qO, qC, a, b, c) in enumerate(self.rows):
            ck.qL[i], ck.qR[i], ck.qM[i], ck.qO[i], ck.qC[i] = qL, qR, qM, qO, qC
            for col, (sig, val) in enumerate((a, b, c)):
                (ck.a, ck.b, ck.c)[col][i] = val
                if sig is not None:
                    cells_of.setdefault(sig, []).append((col, i))
        for cells in cells_of.values():
            if len(cells) > 1:
                ck.wire(*cells)
        return ck


def _dot(bld, w_row, x_sigs, x_vals, out_sig):
    """Emit gates for sum_k w_row[k]*x_k; the final accumulator carries signal `out_sig`."""
    acc_val, acc_sig = 0, None
    L = len(w_row)
    for k in range(L):
        last = k == L - 1
        c_sig = out_sig if last else f"{out_sig}#acc{k}"
        if k == 0:
            acc_val = w_row[0] * x_vals[0]
            bld.gate(w_row[0], 0, 0, -1, 0,
                     (x_sigs[0], x_vals[0]), (None, 0), (c_sig, acc_val))
        else:
            new_val = w_row[k] * x_vals[k] + acc_val
            bld.gate(w_row[k], 1, 0, -1, 0,
                     (x_sigs[k], x_vals[k]), (acc_sig, acc_val), (c_sig, new_val))
            acc_val = new_val
        acc_sig = c_sig
    return acc_sig, acc_val


def build_network_circuit(W1, W2, x):
    """Build the PLONK circuit for y = W2 . square(W1 . x). Returns (circuit, y_public)."""
    bld = _Builder()
    x_sigs = [f"x{k}" for k in range(len(x))]

    # layer 1: h_i = W1[i] . x
    h_sigs, h_vals = [], []
    for i, row in enumerate(W1):
        hs, hv = _dot(bld, row, x_sigs, x, f"h{i}")
        h_sigs.append(hs)
        h_vals.append(hv)

    # square activation: p_i = h_i^2  (inputs wired to h_i)
    p_sigs, p_vals = [], []
    for i, (hs, hv) in enumerate(zip(h_sigs, h_vals)):
        pv = hv * hv
        bld.gate(0, 0, 1, -1, 0, (hs, hv), (hs, hv), (f"p{i}", pv))
        p_sigs.append(f"p{i}")
        p_vals.append(pv)

    # layer 2: y_j = W2[j] . p
    y_pub = []
    for j, row in enumerate(W2):
        ys, yv = _dot(bld, row, p_sigs, p_vals, f"y{j}")
        # pin y_j public: a - y_j = 0  (a wired to the layer-2 output)
        bld.gate(1, 0, 0, 0, -yv, (ys, yv), (None, 0), (None, 0))
        y_pub.append(yv)

    return bld.build(), y_pub


def network_plain(x, W1, W2):
    """Plaintext reference over the field (integers): y = W2 . (W1 x)^2."""
    h = [sum(w * xi for w, xi in zip(row, x)) for row in W1]
    p = [hi * hi for hi in h]
    y = [sum(w * pi for w, pi in zip(row, p)) for row in W2]
    return y
