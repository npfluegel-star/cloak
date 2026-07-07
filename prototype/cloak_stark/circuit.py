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


def add_range_check(bld, sig, val, k):
    """Emit gates proving the value carried by `sig` is in [0, 2^k): bit-decompose it, force each
    bit boolean, and recompose. Range checks are the tool needed to prove FHE rescale/relin steps
    in-circuit — and they fit PLONK's gate model directly (no separate lookup argument)."""
    acc_sig, acc_val = None, 0
    for j in range(k):
        bit = (val >> j) & 1
        bsig = f"{sig}#bit{j}"
        bld.gate(-1, 0, 1, 0, 0, (bsig, bit), (bsig, bit), (None, 0))   # bit^2 - bit = 0 (boolean)
        if j == 0:
            acc_val, acc_sig = bit, f"{sig}#racc0"
            bld.gate(1, 0, 0, -1, 0, (bsig, bit), (None, 0), (acc_sig, acc_val))  # acc = bit
        else:
            out_sig = sig if j == k - 1 else f"{sig}#racc{j}"   # last recomposition IS the value
            new = acc_val + (bit << j)
            bld.gate(1 << j, 1, 0, -1, 0, (bsig, bit), (acc_sig, acc_val), (out_sig, new))
            acc_val, acc_sig = new, out_sig


def build_range_circuit(value, k):
    """A circuit proving a PUBLIC `value` is in [0, 2^k)."""
    bld = _Builder()
    add_range_check(bld, "v", value, k)
    bld.gate(1, 0, 0, 0, -value, ("v", value), (None, 0), (None, 0))    # pin v public
    return bld.build()


def build_modreduce_circuit(a, k):
    """Verifiable modular reduction: prove a = quo * 2^k + r with r in [0, 2^k), so r = a mod 2^k.
    This is the atom every verifiable-FHE step needs — ring ops reduce mod q, and proving that
    reduction correct in-circuit is exactly a division-with-remainder + a range check. `a` and the
    result r are public; quo is witness and range-checked to stop field-wraparound cheating."""
    q = 1 << k
    r = a % q
    quo = a // q
    bld = _Builder()
    # q*quo + r - a = 0
    bld.gate(q, 1, 0, 0, -a, ("quo", quo), ("r", r), (None, 0))
    add_range_check(bld, "r", r, k)          # 0 <= r < 2^k  (so r is genuinely a mod 2^k)
    add_range_check(bld, "quo", quo, k)      # bound quo so quo*q can't wrap the field
    bld.gate(1, 0, 0, 0, -r, ("r", r), (None, 0), (None, 0))    # pin r public
    return bld.build(), r


def build_fhe_mac_circuit(cs, ws, k):
    """Verifiable confidential linear-op coefficient WITH the mod-q reduction proven in-circuit:
    prove r = (sum_i ws[i]*cs[i]) mod 2^k. C3-C5 sidestepped the reduction (the un-reduced trick);
    here it is done properly by composing the MAC gates with the modular-reduction gadget. This is
    the atom of a verifiable *and* confidential FHE ring operation: the server proves it computed a
    ciphertext coefficient correctly, modulus and all, without the client re-doing the work."""
    bld = _Builder()
    c_sigs = [f"c{i}" for i in range(len(cs))]
    ssig, sval = _dot(bld, ws, c_sigs, cs, "macsum")     # sum_i ws[i]*cs[i]
    q = 1 << k
    r, quo = sval % q, sval // q
    bld.gate(q, 1, 0, -1, 0, ("quo", quo), ("r", r), (ssig, sval))   # q*quo + r - macsum = 0
    add_range_check(bld, "r", r, k)                       # r in [0, 2^k)
    add_range_check(bld, "quo", quo, k)                   # bound quo (no field wraparound)
    bld.gate(1, 0, 0, 0, -r, ("r", r), (None, 0), (None, 0))         # pin r public
    return bld.build(), r


def build_fhe_mul_rescale_circuit(c, cp, k, t):
    """Verifiable NONLINEAR FHE operation in-circuit: prove e = floor(t * c * cp / 2^k).

    A homomorphic ciphertext*ciphertext multiply is a product followed by a RESCALE (divide by q,
    round) — the rescale (a division) is the genuinely hard part to prove, and it is exactly the
    modular-reduction gadget: t*c*cp = e*q + rem with rem in [0,q), so e is the rescaled result.
    For a SQUARE activation, c = cp. This is the atomic verifiable *and* confidential nonlinear op
    (the linear ops are build_fhe_mac_circuit); the full network is these composed."""
    bld = _Builder()
    d = c * cp
    bld.gate(0, 0, 1, -1, 0, ("c", c), ("cp", cp), ("d", d))       # c*cp - d = 0
    td = t * d
    bld.gate(t, 0, 0, -1, 0, ("d", d), (None, 0), ("td", td))      # t*d - td = 0
    q = 1 << k
    e, rem = td // q, td % q
    bld.gate(q, 1, 0, -1, 0, ("e", e), ("rem", rem), ("td", td))   # q*e + rem - td = 0  (floor-rescale)
    add_range_check(bld, "rem", rem, k)                            # 0 <= rem < q
    add_range_check(bld, "e", e, 2 * k)                            # bound the rescaled result
    bld.gate(1, 0, 0, 0, -e, ("e", e), (None, 0), (None, 0))       # pin e public
    return bld.build(), e


def build_confidential_nonlinear_neuron_circuit(cs, ws, k, t):
    """The fusion, composed: prove a server computed a NONLINEAR neuron on ENCRYPTED data correctly.
    Given input ciphertext coefficients cs and public weights ws, prove
        h = (sum_i ws[i]*cs[i]) mod 2^k        (confidential linear op, reduction in-circuit)
        e = floor(t * h*h / 2^k)               (square activation: homomorphic multiply + rescale)
    all in ONE proof, with the intermediate ciphertext coefficient h bound across the two steps by
    copy constraints. Verifiable AND confidential nonlinear inference at the neuron level."""
    bld = _Builder()
    q = 1 << k
    c_sigs = [f"c{i}" for i in range(len(cs))]
    ssig, sval = _dot(bld, ws, c_sigs, cs, "macsum")
    hmac, mquo = sval % q, sval // q
    bld.gate(q, 1, 0, -1, 0, ("mquo", mquo), ("h", hmac), (ssig, sval))   # q*mquo + h - macsum = 0
    add_range_check(bld, "h", hmac, k)
    add_range_check(bld, "mquo", mquo, k)
    # square activation on the (wired) reduced coefficient h
    d = hmac * hmac
    bld.gate(0, 0, 1, -1, 0, ("h", hmac), ("h", hmac), ("d", d))          # h*h - d = 0
    td = t * d
    bld.gate(t, 0, 0, -1, 0, ("d", d), (None, 0), ("td", td))
    e, rem = td // q, td % q
    bld.gate(q, 1, 0, -1, 0, ("e", e), ("rem", rem), ("td", td))          # floor-rescale
    add_range_check(bld, "rem", rem, k)
    add_range_check(bld, "e", e, 2 * k)
    bld.gate(1, 0, 0, 0, -e, ("e", e), (None, 0), (None, 0))              # pin e public
    return bld.build(), e


def _mac_reduce(bld, ws, in_sigs, in_vals, out_sig, k):
    """Emit a MAC (sum ws*in) then reduce mod 2^k; `out_sig` carries the reduced coefficient."""
    q = 1 << k
    ssig, sval = _dot(bld, ws, in_sigs, in_vals, out_sig + "#sum")
    r, quo = sval % q, sval // q
    bld.gate(q, 1, 0, -1, 0, (out_sig + "#quo", quo), (out_sig, r), (ssig, sval))
    add_range_check(bld, out_sig, r, k)
    add_range_check(bld, out_sig + "#quo", quo, 2 * k)
    return out_sig, r


def _square_rescale_mod(bld, in_sig, in_val, out_sig, k, t):
    """Emit the FHE square activation on a ciphertext coefficient: multiply, rescale (floor t*./q),
    reduce mod 2^k -> a coefficient back in [0, 2^k). `out_sig` carries the result."""
    q = 1 << k
    d = in_val * in_val
    bld.gate(0, 0, 1, -1, 0, (in_sig, in_val), (in_sig, in_val), (out_sig + "#d", d))
    td = t * d
    bld.gate(t, 0, 0, -1, 0, (out_sig + "#d", d), (None, 0), (out_sig + "#td", td))
    eraw, rem = td // q, td % q
    bld.gate(q, 1, 0, -1, 0, (out_sig + "#er", eraw), (out_sig + "#rem", rem), (out_sig + "#td", td))
    add_range_check(bld, out_sig + "#rem", rem, k)
    add_range_check(bld, out_sig + "#er", eraw, 2 * k)
    a, quo2 = eraw % q, eraw // q
    bld.gate(q, 1, 0, -1, 0, (out_sig + "#q2", quo2), (out_sig, a), (out_sig + "#er", eraw))
    add_range_check(bld, out_sig, a, k)
    add_range_check(bld, out_sig + "#q2", quo2, k)
    return out_sig, a


def build_confidential_network_circuit(cs, W1, W2, k, t):
    """THE FULL FUSION: prove a whole nonlinear 2-layer network computed on ENCRYPTED data.
    y = layer2( square( layer1(cs) ) ), every FHE ring operation (MAC, mod-q reduction, multiply,
    rescale) proven in-circuit, the hidden intermediate ciphertext coefficients (h, a) bound across
    layers by copy constraints. Verifiable AND confidential multi-layer inference, end to end."""
    bld = _Builder()
    c_sigs = [f"c{i}" for i in range(len(cs))]

    h_sigs, h_vals = [], []
    for i, row in enumerate(W1):                       # layer 1 (confidential linear, reduced)
        hs, hv = _mac_reduce(bld, row, c_sigs, cs, f"h{i}", k)
        h_sigs.append(hs)
        h_vals.append(hv)

    a_sigs, a_vals = [], []
    for i, (hs, hv) in enumerate(zip(h_sigs, h_vals)):  # square activation (multiply + rescale)
        as_, av = _square_rescale_mod(bld, hs, hv, f"a{i}", k, t)
        a_sigs.append(as_)
        a_vals.append(av)

    y_pub = []
    for j, row in enumerate(W2):                        # layer 2
        ys, yv = _mac_reduce(bld, row, a_sigs, a_vals, f"y{j}", k)
        bld.gate(1, 0, 0, 0, -yv, (ys, yv), (None, 0), (None, 0))   # pin y_j public
        y_pub.append(yv)
    return bld.build(), y_pub


def confidential_network_ref(cs, W1, W2, k, t):
    """Plaintext reference matching the circuit's exact integer/mod arithmetic."""
    q = 1 << k
    h = [sum(w * c for w, c in zip(row, cs)) % q for row in W1]
    a = [((t * hi * hi) // q) % q for hi in h]
    y = [sum(w * ai for w, ai in zip(row, a)) % q for row in W2]
    return y


def _to_limbs(v, w, L):
    B = 1 << w
    return [(v >> (w * i)) & (B - 1) for i in range(L)]


def build_bigmul_circuit(x, y, w, L):
    """CRACK THE WALL: prove z = (x*y) mod 2^(w*L) for values that DON'T fit one field element.

    Real FHE uses a modulus q > the field prime p, so a ciphertext coefficient can't live in one
    field element. Represent it as L limbs of w bits each (base B = 2^w, so the modulus 2^(w*L) can
    exceed p). This proves a full multi-limb SCHOOLBOOK multiply in-circuit: form every column sum
    of partial products, carry-normalize it (each limb < B via a range check, the carry split off
    by the modular-reduction gadget), and read the low L limbs as z = x*y mod 2^(w*L). Every value
    handled inside the circuit stays below p; the big number is only ever the limbs' composition.
    This is the mechanism the production-scale fusion needs (real q > p)."""
    B = 1 << w
    xl, yl = _to_limbs(x, w, L), _to_limbs(y, w, L)
    bld = _Builder()
    xs = [f"x{i}" for i in range(L)]
    ys = [f"y{i}" for i in range(L)]
    for i in range(L):
        add_range_check(bld, xs[i], xl[i], w)
        add_range_check(bld, ys[i], yl[i], w)

    carry_sig, carry_val = None, 0
    z_limbs = []
    for k in range(2 * L):
        terms = [(i, k - i) for i in range(L) if 0 <= k - i < L]
        acc_sig, acc_val = carry_sig, carry_val
        for (i, j) in terms:
            p = xl[i] * yl[j]
            psig = f"p{k}_{i}"
            bld.gate(0, 0, 1, -1, 0, (xs[i], xl[i]), (ys[j], yl[j]), (psig, p))   # x_i*y_j
            if acc_sig is None:
                acc_sig, acc_val = psig, p
            else:
                nsig, nval = f"ca{k}_{i}", acc_val + p
                bld.gate(1, 1, 0, -1, 0, (acc_sig, acc_val), (psig, p), (nsig, nval))
                acc_sig, acc_val = nsig, nval
        # split acc into limb (< B) and carry:  B*carry + limb - acc = 0
        limb, ncarry = acc_val % B, acc_val // B
        bld.gate(B, 1, 0, -1, 0, (f"cy{k}", ncarry), (f"z{k}", limb), (acc_sig, acc_val))
        add_range_check(bld, f"z{k}", limb, w)
        add_range_check(bld, f"cy{k}", ncarry, w + 8)     # carry is a few bits wider than a limb
        carry_sig, carry_val = f"cy{k}", ncarry
        if k < L:
            bld.gate(1, 0, 0, 0, -limb, (f"z{k}", limb), (None, 0), (None, 0))   # pin z limb public
            z_limbs.append(limb)
    z = sum(limb << (w * i) for i, limb in enumerate(z_limbs))
    return bld.build(), z


def _schoolbook(bld, av, asig, bv, bsig, w, L, prefix, addend=None):
    """Canonical 2L-limb representation of (a*b + addend) in-circuit: column sums of partial
    products (+ optional addend limbs on the low columns), carry-normalized. Returns 2L (sig,val)."""
    B = 1 << w
    carry_sig, carry_val = None, 0
    out = []
    for kk in range(2 * L):
        acc_sig, acc_val = carry_sig, carry_val

        def push(sig, val):
            nonlocal acc_sig, acc_val
            if acc_sig is None:
                acc_sig, acc_val = sig, val
            else:
                nsig, nval = f"{prefix}s{kk}_{sig}", acc_val + val
                bld.gate(1, 1, 0, -1, 0, (acc_sig, acc_val), (sig, val), (nsig, nval))
                acc_sig, acc_val = nsig, nval

        for i in range(L):
            j = kk - i
            if 0 <= j < L:
                p = av[i] * bv[j]
                psig = f"{prefix}p{kk}_{i}"
                bld.gate(0, 0, 1, -1, 0, (asig[i], av[i]), (bsig[j], bv[j]), (psig, p))
                push(psig, p)
        if addend is not None and kk < len(addend):
            push(addend[kk][0], addend[kk][1])

        if acc_sig is None:
            lsig = f"{prefix}L{kk}"
            bld.gate(1, 0, 0, 0, 0, (lsig, 0), (None, 0), (None, 0))     # pin a zero limb
            out.append((lsig, 0))
            carry_sig, carry_val = None, 0
            continue
        limb, ncarry = acc_val % B, acc_val // B
        bld.gate(B, 1, 0, -1, 0, (f"{prefix}cy{kk}", ncarry), (f"{prefix}L{kk}", limb), (acc_sig, acc_val))
        add_range_check(bld, f"{prefix}L{kk}", limb, w)
        add_range_check(bld, f"{prefix}cy{kk}", ncarry, w + 8)
        out.append((f"{prefix}L{kk}", limb))
        carry_sig, carry_val = f"{prefix}cy{kk}", ncarry
    return out


def _modmul_emit(bld, av, asig, bv, bsig, q, w, L, pre):
    """Emit multi-limb z = (a*b) mod q (a,b given as already-range-checked limb signals) and return
    the result's limb signals+values, so modular multiplies can be CHAINED into a network."""
    B = 1 << w
    a = sum(av[i] << (w * i) for i in range(L))
    b = sum(bv[i] << (w * i) for i in range(L))
    z, kk = (a * b) % q, (a * b) // q
    zl, kl, ql = _to_limbs(z, w, L), _to_limbs(kk, w, L), _to_limbs(q, w, L)
    ks = [f"{pre}k{i}" for i in range(L)]
    zs = [f"{pre}z{i}" for i in range(L)]
    qs = [f"{pre}q{i}" for i in range(L)]
    for i in range(L):
        add_range_check(bld, ks[i], kl[i], w)
        add_range_check(bld, zs[i], zl[i], w)
        bld.gate(1, 0, 0, 0, -ql[i], (qs[i], ql[i]), (None, 0), (None, 0))   # q public constants

    lhs = _schoolbook(bld, av, asig, bv, bsig, w, L, pre + "L")
    rhs = _schoolbook(bld, kl, ks, ql, qs, w, L, pre + "R", addend=list(zip(zs, zl)))
    for (ls, lv), (rs, rv) in zip(lhs, rhs):
        bld.gate(1, -1, 0, 0, 0, (ls, lv), (rs, rv), (None, 0))              # x*y == k*q + z

    qm1 = _to_limbs(q - 1, w, L)                                             # z < q comparison
    bsig_c, bval_c = None, 0
    for i in range(L):
        if bsig_c is None:
            ssig, sval = zs[i], zl[i]
        else:
            ssig, sval = f"{pre}cs{i}", zl[i] + bval_c
            bld.gate(1, 1, 0, -1, 0, (zs[i], zl[i]), (bsig_c, bval_c), (ssig, sval))
        temp = qm1[i] - sval
        bo = 1 if temp < 0 else 0
        diff = temp + B * bo
        bld.gate(B, -1, 0, -1, qm1[i], (f"{pre}bo{i}", bo), (f"{pre}d{i}", diff), (ssig, sval))
        bld.gate(-1, 0, 1, 0, 0, (f"{pre}bo{i}", bo), (f"{pre}bo{i}", bo), (None, 0))
        add_range_check(bld, f"{pre}d{i}", diff, w)
        bsig_c, bval_c = f"{pre}bo{i}", bo
    bld.gate(1, 0, 0, 0, 0, (bsig_c, bval_c), (None, 0), (None, 0))          # final borrow = 0
    return zs, zl


def build_bigmul_modq_circuit(x, y, q, w, L):
    """Multi-limb modular multiply for ARBITRARY q > p: prove z = x*y mod q."""
    bld = _Builder()
    xs, ys = [f"x{i}" for i in range(L)], [f"y{i}" for i in range(L)]
    xl, yl = _to_limbs(x, w, L), _to_limbs(y, w, L)
    for i in range(L):
        add_range_check(bld, xs[i], xl[i], w)
        add_range_check(bld, ys[i], yl[i], w)
    zs, zl = _modmul_emit(bld, xl, xs, yl, ys, q, w, L, "m_")
    for i in range(L):
        bld.gate(1, 0, 0, 0, -zl[i], (zs[i], zl[i]), (None, 0), (None, 0))   # pin z public
    return bld.build(), sum(zl[i] << (w * i) for i in range(L))


def build_multilimb_nonlinear_circuit(a, b, q, w, L):
    """The mechanical scale-up: a real-q (q > p) NONLINEAR step chained from multi-limb modmuls —
    h = (a*b) mod q, then s = (h*h) mod q — with the intermediate ciphertext coefficient h bound to
    itself across the two ops by copy constraints. Production-modulus verifiable confidential
    nonlinearity (BGV-style: modular, no rescale)."""
    bld = _Builder()
    asig, bsig = [f"a{i}" for i in range(L)], [f"b{i}" for i in range(L)]
    al, bl = _to_limbs(a, w, L), _to_limbs(b, w, L)
    for i in range(L):
        add_range_check(bld, asig[i], al[i], w)
        add_range_check(bld, bsig[i], bl[i], w)
    hs, hl = _modmul_emit(bld, al, asig, bl, bsig, q, w, L, "h_")            # h = a*b mod q
    ss, sl = _modmul_emit(bld, hl, hs, hl, hs, q, w, L, "s_")                # s = h*h mod q
    for i in range(L):
        bld.gate(1, 0, 0, 0, -sl[i], (ss[i], sl[i]), (None, 0), (None, 0))   # pin s public
    return bld.build(), sum(sl[i] << (w * i) for i in range(L))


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
