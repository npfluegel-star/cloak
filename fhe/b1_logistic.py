"""B1 — encrypted inference, for real: logistic regression under FHE (Zama Concrete-ML).

This is the "confidential AI" half of the north star, felt directly: the server evaluates the
model on data it CANNOT read (it's homomorphically encrypted) and the decrypted prediction
matches what plaintext inference would have produced. No trust in the server for privacy.

Scoreboard: on a held-out set, the FHE predictions equal the clear-quantized predictions, and
FHE accuracy tracks plaintext accuracy. Prints latency so the cost of privacy is visible.
"""

import time

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression as SkLogisticRegression

from concrete.ml.sklearn import LogisticRegression as CmlLogisticRegression

N_FHE = 10   # FHE inference is slow; evaluate a handful of truly-encrypted samples


def main():
    X, y = load_breast_cancer(return_X_y=True)
    X = StandardScaler().fit_transform(X)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)

    # plaintext reference
    sk = SkLogisticRegression(max_iter=2000).fit(X_tr, y_tr)
    sk_acc = (sk.predict(X_te) == y_te).mean()

    # Concrete-ML: quantize, train, compile to an FHE circuit
    model = CmlLogisticRegression(n_bits=8)
    model.fit(X_tr, y_tr)
    t0 = time.time()
    model.compile(X_tr)
    compile_s = time.time() - t0

    Xs, ys = X_te[:N_FHE], y_te[:N_FHE]
    clear = model.predict(Xs, fhe="disable")            # quantized, in the clear

    t0 = time.time()
    enc = model.predict(Xs, fhe="execute")              # genuinely encrypted execution
    fhe_s = time.time() - t0

    agree = int((enc == clear).sum())
    fhe_acc = (enc == ys).mean()

    print(f"plaintext (sklearn) test accuracy : {sk_acc:.3f}")
    print(f"FHE vs clear-quantized agreement  : {agree}/{N_FHE}")
    print(f"FHE accuracy on {N_FHE} samples        : {fhe_acc:.3f}")
    print(f"compile time                      : {compile_s:.1f}s")
    print(f"FHE latency                       : {fhe_s/N_FHE*1000:.0f} ms/sample")

    assert agree == N_FHE, "FHE predictions must match the clear-quantized model exactly"
    print("\nSCOREBOARD: PASS — encrypted inference reproduces the plaintext result.")


if __name__ == "__main__":
    main()
