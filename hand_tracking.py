# Seguimiento de manos
from itertools import permutations

import numpy as np


class HandTracker:
    def __init__(self, max_gap_ms=500, max_distance=0.35):
        self.max_gap_ms = max_gap_ms
        self.max_distance = max_distance
        self.history = [[], []]
        self.last_timestamp = -1

    def update(self, hands, labels, timestamp_ms):
        if timestamp_ms <= self.last_timestamp:
            raise ValueError('Timestamps must increase')
        if len(hands) > 2 or len(hands) != len(labels):
            raise ValueError('Expected up to two hands with labels')
        hands = [np.asarray(hand, dtype=np.float32) for hand in hands]
        if any(hand.shape != (21, 3) or not np.isfinite(hand).all() for hand in hands):
            raise ValueError('Invalid hand coordinates')
        self.last_timestamp = timestamp_ms
        for slot in range(2):
            if self.history[slot] and timestamp_ms - self.history[slot][-1][0] > self.max_gap_ms:
                self.history[slot] = []
        points = np.full((2, 21, 3), np.nan, dtype=np.float32)
        source = np.full(2, -1, dtype=np.int16)
        if not hands:
            return points, source, False, 0
        centers = [hand[[0, 5, 9, 13, 17], :2].mean(axis=0) for hand in hands]
        costs = np.zeros((len(hands), 2))
        distances = np.full_like(costs, np.inf)
        for index, center in enumerate(centers):
            for slot, history in enumerate(self.history):
                preferred = 0 if labels[index] == 'Left' else 1
                if history:
                    last_time, last_center = history[-1]
                    predicted = last_center.copy()
                    if len(history) == 2:
                        previous_time, previous_center = history[0]
                        velocity = (last_center - previous_center) / (last_time - previous_time)
                        predicted += velocity * min(timestamp_ms - last_time, 100)
                    distances[index, slot] = np.linalg.norm(center - predicted)
                    costs[index, slot] = distances[index, slot] + (0.02 if slot != preferred else 0)
                    if distances[index, slot] > self.max_distance:
                        costs[index, slot] += 1
                else:
                    costs[index, slot] = 0.25 + (0.02 if slot != preferred else 0)
        assignments = sorted((sum(costs[i, slot] for i, slot in enumerate(slots)), slots)
                             for slots in permutations(range(2), len(hands)))
        ambiguous = bool(len(assignments) > 1 and assignments[1][0] - assignments[0][0] < 0.01)
        resets = 0
        for index, slot in enumerate(assignments[0][1]):
            if self.history[slot] and distances[index, slot] > self.max_distance:
                self.history[slot] = []
                resets += 1
            points[slot] = hands[index]
            source[slot] = index
            self.history[slot].append((timestamp_ms, centers[index]))
            self.history[slot] = self.history[slot][-2:]
        return points, source, ambiguous, resets
