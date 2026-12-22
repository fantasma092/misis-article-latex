"""Frame-independent grid selection. Coordinates are [x0,y0,x1,y1), in pixels."""
from math import ceil

def _starts(length, size, overlap):
    if min(length, size) <= 0 or not 0 <= overlap < 1:
        raise ValueError("Bad grid parameters")
    if length <= size:
        return [0]
    intervals = ceil((length - size) / max(1, int(size * (1 - overlap))))
    return [round(i * (length - size) / intervals) for i in range(intervals + 1)]

def grid(w, h, size=640, overlap=0.2):
    """Distribute edge slack evenly. Actual overlap may exceed the requested minimum."""
    return [(x, y, min(w, x + size), min(h, y + size))
            for y in _starts(h, size, overlap) for x in _starts(w, size, overlap)]

def frequencies(rows, count):
    """Each row is a set of zero-based grid indices chosen by a human."""
    if not rows or count < 1:
        raise ValueError("Need annotations")
    votes = [0] * count
    for row in rows:
        for i in set(row):
            if not 0 <= i < count:
                raise ValueError("Out of bounds")
            votes[i] += 1
    return [n / len(rows) for n in votes]

def select(scores, k):
    if not 1 <= k <= len(scores):
        raise ValueError("Bad budget")
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]
