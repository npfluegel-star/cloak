"""B2 — a quantized neural network under FHE (Concrete-ML NeuralNetClassifier).

Step up from B1's linear model: a small MLP with quantization-aware training, then genuinely
encrypted inference. The point is to feel that a *nonlinear* model — the shape real inference
takes — also runs homomorphically, and its encrypted predictions track the clear ones.

Scoreboard: FHE predictions agree with the clear-quantized model on the encrypted samples.
"""

import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from concrete.ml.sklearn import NeuralNetClassifier

N_FHE = 5   # NN FHE inference is heavy; a few truly-encrypted samples


def main():
    X, y = load_digits(return_X_y=True)            # 8x8 images, 10 classes
    X = MinMaxScaler().fit_transform(X).astype(np.float32)
    y = y.astype(np.int64)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=0)

    model = NeuralNetClassifier(
        module__n_layers=2,
        module__n_w_bits=4,
        module__n_a_bits=4,
        module__n_hidden_neurons_multiplier=1,
        max_epochs=40,
        lr=0.02,
        verbose=0,
    )
    model.fit(X_tr, y_tr)

    clear_acc = (model.predict(X_te, fhe="disable") == y_te).mean()

    t0 = time.time()
    model.compile(X_tr)
    compile_s = time.time() - t0

    Xs, ys = X_te[:N_FHE], y_te[:N_FHE]
    clear = model.predict(Xs, fhe="disable")
    t0 = time.time()
    enc = model.predict(Xs, fhe="execute")
    fhe_s = time.time() - t0

    agree = int((enc == clear).sum())
    print(f"clear-quantized test accuracy : {clear_acc:.3f}")
    print(f"FHE vs clear agreement        : {agree}/{N_FHE}")
    print(f"FHE preds / true              : {list(enc)} / {list(ys)}")
    print(f"compile time                  : {compile_s:.1f}s")
    print(f"FHE latency                   : {fhe_s/N_FHE:.1f} s/sample")

    assert agree == N_FHE, "encrypted NN predictions must match the clear-quantized model"
    print("\nSCOREBOARD: PASS — encrypted neural-net inference reproduces the clear result.")


if __name__ == "__main__":
    main()
