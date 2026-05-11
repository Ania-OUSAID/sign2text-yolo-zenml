from collections import Counter, deque
from typing import Optional


class SlidingVoteInterpreter:
    """Interpreteur temporel simple pour une webcam/video courte.

    Il prend les labels predits frame par frame et retourne le label dominant
    si sa frequence depasse un seuil.
    """

    def __init__(self, window_size: int = 12, min_confidence_ratio: float = 0.6):
        self.buffer = deque(maxlen=window_size)
        self.min_confidence_ratio = min_confidence_ratio

    def update(self, label: str) -> Optional[str]:
        self.buffer.append(label)
        if not self.buffer:
            return None
        label, count = Counter(self.buffer).most_common(1)[0]
        if count / len(self.buffer) >= self.min_confidence_ratio:
            return label
        return None

    def reset(self):
        self.buffer.clear()
