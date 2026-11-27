"""Main model: recurrent network on the full landmark sequence of one sign.

    python train_lstm.py                 # LSTM
    python train_lstm.py --arch gru      # GRU (the dataset author's best model was a GRU)
    python train_lstm.py --arch cnn      # 1D-CNN fallback (faster)
"""
import argparse
import json
import numpy as np
from config import *
from dataset import load_all, split
from metrics import report


def augment(X, copies=5, seed=SEED):
    """Rotation, scale, noise, position shift, left/right mirror, speed/crop jitter."""
    rng = np.random.default_rng(seed)
    N, T, F = X.shape
    outs = [X]
    for _ in range(copies):
        A = X.copy()
        hands = A[..., :HAND_DIM].reshape(N, T, 2, 21, 3).copy()
        present = np.abs(hands).sum(-1, keepdims=True) > 0           # (N,T,2,21,1)
        ang = np.deg2rad(rng.uniform(-10, 10, (N, 1, 1, 1)))
        c, s = np.cos(ang), np.sin(ang)
        x, yy = hands[..., 0].copy(), hands[..., 1].copy()
        hands[..., 0] = c * x - s * yy
        hands[..., 1] = s * x + c * yy
        hands *= rng.uniform(0.9, 1.1, (N, 1, 1, 1, 1))
        hands += rng.normal(0, 0.01, hands.shape) * present

        if USE_POSITION:
            pos = A[..., HAND_DIM:].reshape(N, T, 2, 2).copy()
            hand_here = present[:, :, :, 0, :]                        # (N,T,2,1)
            pos += rng.normal(0, 0.04, (N, 1, 1, 2)) * hand_here

        mirror = rng.random(N) < 0.5                                  # left-handed signers
        hands[mirror, ..., 0] *= -1
        hands[mirror] = hands[mirror][:, :, ::-1]
        if USE_POSITION:
            pos[mirror, ..., 0] *= -1
            pos[mirror] = pos[mirror][:, :, ::-1]

        A[..., :HAND_DIM] = hands.reshape(N, T, HAND_DIM)
        if USE_POSITION:
            A[..., HAND_DIM:] = pos.reshape(N, T, 4)

        u0 = rng.uniform(0.0, 0.1, (N, 1))
        u1 = rng.uniform(0.9, 1.0, (N, 1))
        idx = np.round((u0 + (u1 - u0) * np.linspace(0, 1, T)[None]) * (T - 1)).astype(int)
        A = np.take_along_axis(A, idx[:, :, None], axis=1)
        outs.append(A.astype(np.float32))
    return np.concatenate(outs)


def build(arch, n_classes):
    from tensorflow.keras import layers, models
    inp = layers.Input((SEQ_LEN, NUM_FEATURES))
    if arch in ("lstm", "gru"):
        Rnn = layers.LSTM if arch == "lstm" else layers.GRU
        x = Rnn(128, return_sequences=True)(inp)
        x = layers.Dropout(0.3)(x)
        x = Rnn(128)(x)
    else:
        x = layers.Conv1D(96, 5, padding="same", activation="relu")(inp)
        x = layers.MaxPooling1D(2)(x)
        x = layers.Conv1D(160, 3, padding="same", activation="relu")(x)
        x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    out = layers.Dense(n_classes, activation="softmax")(x)
    m = models.Model(inp, out)
    m.compile(optimizer="adam", loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["lstm", "gru", "cnn"], default="lstm")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--copies", type=int, default=5, help="augmented copies of the training set")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
    tf.random.set_seed(SEED)

    X, y, sp, labels = load_all()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split(X, y, sp)
    print(f"{len(labels)} signs | train {len(Xtr)} | val {len(Xva)} | test {len(Xte)}")

    Xaug = augment(Xtr, args.copies)
    yaug = np.tile(ytr, args.copies + 1)
    model = build(args.arch, len(labels))
    model.summary()
    model.fit(Xaug, yaug, validation_data=(Xva, yva), epochs=args.epochs,
              batch_size=args.batch, shuffle=True,
              callbacks=[EarlyStopping(monitor="val_accuracy", patience=20,
                                       restore_best_weights=True),
                         ReduceLROnPlateau(patience=7, factor=0.5)])

    report(model.predict(Xva, verbose=0), yva, labels, f"{args.arch.upper()} validation")
    if len(Xte):
        report(model.predict(Xte, verbose=0), yte, labels, f"{args.arch.upper()} test",
               MODEL_DIR / "lstm_per_sign.csv")

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_DIR / "lstm.keras")
    (MODEL_DIR / "labels.json").write_text(json.dumps(labels, ensure_ascii=False), encoding="utf-8")
    print("saved models/lstm.keras")


if __name__ == "__main__":
    main()
