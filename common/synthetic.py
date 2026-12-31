# -*- coding: utf-8 -*-
"""Deterministic, originally generated teaching fixtures; no real people or posts."""
import numpy as np

TOPIC_WORDS = (
    ("pixel", "image", "render", "vector", "shader", "texture", "screen", "color", "frame", "graphics"),
    ("car", "engine", "wheel", "drive", "motor", "vehicle", "road", "brake", "tire", "speed"),
    ("orbit", "planet", "space", "moon", "rocket", "star", "telescope", "launch", "satellite", "gravity"),
)
COMMON_WORDS = ("system", "design", "test", "model", "field", "energy", "measure", "motion")
CN_NAMES = ["计算机图形", "汽车", "航天"]


def synthetic_documents(per_class=18, tokens=36, seed=42):
    """Three mixed synthetic topics; majority topic is a known teaching label.

    Every token is independently drawn: 75% from its majority topic, 15%
    from a randomly chosen other topic, 10% from shared vocabulary.
    """
    rng = np.random.RandomState(seed)
    docs, labels = [], []
    for c in range(len(TOPIC_WORDS)):
        for _ in range(per_class):
            words = []
            for _ in range(tokens):
                sample = rng.rand()
                if sample < 0.75:
                    vocab = TOPIC_WORDS[c]
                elif sample < 0.90:
                    vocab = TOPIC_WORDS[(c + rng.randint(1, 3)) % 3]
                else:
                    vocab = COMMON_WORDS
                words.append(vocab[rng.randint(len(vocab))])
            docs.append(" ".join(words))
            labels.append(c)
    return docs, np.asarray(labels)


def synthetic_network():
    """12-node undirected ring plus hub edges; original graph, no real people."""
    n = 12
    edges = {(min(i, (i+1) % n), max(i, (i+1) % n)) for i in range(n)}
    edges.update((0, j) for j in range(2, 11))
    edges.update((5, j) for j in (7, 8, 9, 10))
    A = np.zeros((n, n))
    for i, j in sorted(edges):
        A[i, j] = A[j, i] = 1.0
    return A
