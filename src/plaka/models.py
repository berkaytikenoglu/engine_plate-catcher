import numpy as np

from .dataset import ALPHABET, MAX_TEXT, features


class Network:
    def __init__(self, outputs, rng):
        self.w1 = rng.normal(0, .04, (512, 64))
        self.b1 = np.zeros(64)
        self.w2 = rng.normal(0, .04, (64, outputs))
        self.b2 = np.zeros(outputs)

    def forward(self, x):
        hidden = np.tanh(x @ self.w1 + self.b1)
        return hidden, hidden @ self.w2 + self.b2

    def update(self, x, hidden, gradient, rate):
        dh = (gradient @ self.w2.T) * (1 - hidden ** 2)
        self.w2 -= rate * hidden.T @ gradient
        self.b2 -= rate * gradient.sum(axis=0)
        self.w1 -= rate * x.T @ dh
        self.b1 -= rate * dh.sum(axis=0)


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def probabilities(logits):
    logits = logits.reshape(-1, MAX_TEXT, len(ALPHABET))
    exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
    return exp / exp.sum(axis=-1, keepdims=True)


class Model:
    """Single-plate regressor plus fixed-length character classifier.

    Requires plate-containing frames; no absence classifier or multi-plate support.
    Untrained weights and synthetic checks do not establish real-world accuracy.
    """
    def __init__(self, seed=0):
        rng = np.random.default_rng(seed)
        self.detector = Network(4, rng)
        self.reader = Network(MAX_TEXT * len(ALPHABET), rng)
        self.trained = False

    def train(self, rows, epochs=100, rate=.05):
        if not rows or epochs < 1 or not np.isfinite(rate) or rate <= 0:
            raise ValueError("Invalid training parameters")
        x = np.stack([features(image) for image, _, _ in rows])
        boxes = np.stack([box for _, box, _ in rows])
        crops = []
        labels = []
        for image, box, text in rows:
            h, w = image.shape[:2]
            a, b, c, d = np.rint(box * [w, h, w, h]).astype(int)
            crops.append(features(image[b:d, a:c]))
            labels.append([ALPHABET.index(ch) for ch in text.ljust(MAX_TEXT, '_')])
        crops = np.stack(crops)
        targets = np.eye(len(ALPHABET))[labels]
        for _ in range(epochs):
            hidden, logits = self.detector.forward(x)
            pred = sigmoid(logits)
            self.detector.update(x, hidden, 2 * (pred - boxes) * pred * (1 - pred) / len(rows), rate)
            hidden, logits = self.reader.forward(crops)
            gradient = (probabilities(logits) - targets).reshape(len(rows), -1) / len(rows)
            self.reader.update(crops, hidden, gradient, rate)
        self.trained = True

    def predict(self, image):
        if not self.trained:
            raise ValueError("Train or load a model first")
        h, w = image.shape[:2]
        box = sigmoid(self.detector.forward(features(image)[None])[1])[0]
        xs = sorted(np.clip(np.rint(box[[0, 2]] * w).astype(int), 0, w - 1))
        ys = sorted(np.clip(np.rint(box[[1, 3]] * h).astype(int), 0, h - 1))
        a, b, c, d = int(xs[0]), int(ys[0]), min(w, int(xs[1]) + 1), min(h, int(ys[1]) + 1)
        probs = probabilities(self.reader.forward(features(image[b:d, a:c])[None])[1])[0]
        indices = probs.argmax(axis=-1)
        text = ''.join(ALPHABET[i] for i in indices).split('_', 1)[0]
        return [{"bbox": [a, b, c, d], "text": text}]

    def save(self, path):
        if not self.trained:
            raise ValueError("Cannot save untrained model")
        arrays = {f"{name}_{key}": getattr(net, key) for name, net in (("detector", self.detector), ("reader", self.reader)) for key in ("w1", "b1", "w2", "b2")}
        with open(path, 'wb') as stream:
            np.savez_compressed(stream, **arrays)

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as archive:
            for name in ("detector", "reader"):
                net = getattr(model, name)
                for key in ("w1", "b1", "w2", "b2"):
                    value = archive[f"{name}_{key}"]
                    if value.shape != getattr(net, key).shape or not np.isfinite(value).all():
                        raise ValueError("Invalid model weights")
                    setattr(net, key, value.copy())
        model.trained = True
        return model
