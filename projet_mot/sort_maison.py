"""Suiveur pedagogique de type SORT, implementation independante.
Etat x = [cx, cy, aire, ratio, vx, vy, v_aire]. Pas de reconnaissance d'apparence.
Reference : Bewley et al., Simple Online and Realtime Tracking, ICIP 2016.
"""
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment


def measurement(box):
    x1, y1, x2, y2 = np.asarray(box, dtype=float)
    w, h = x2 - x1, y2 - y1
    if not np.isfinite(box).all() or w <= 0 or h <= 0:
        raise ValueError('Boite invalide : coordonnees finies et aire positive requises')
    return np.array([(x1+x2)/2, (y1+y2)/2, w*h, w/h])


def iou_matrix(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    left = np.maximum(a[:, None, :2], b[None, :, :2])
    right = np.minimum(a[:, None, 2:], b[None, :, 2:])
    intersection = np.maximum(right-left, 0).prod(axis=2)
    area_a = np.maximum(a[:, 2:]-a[:, :2], 0).prod(axis=1)
    area_b = np.maximum(b[:, 2:]-b[:, :2], 0).prod(axis=1)
    return intersection / np.maximum(area_a[:, None]+area_b[None, :]-intersection, 1e-12)


class Track:
    def __init__(self, ident, box):
        self.id = ident
        self.x = np.r_[measurement(box), np.zeros(3)]
        # Une unite de temps = une image : vitesses en pixels/image (aire/image).
        self.F = np.eye(7)
        self.F[0, 4] = self.F[1, 5] = self.F[2, 6] = 1
        self.H = np.eye(4, 7)
        self.P = np.diag([10., 10., 10., 10., 1000., 1000., 1000.])
        self.Q = np.diag([1., 1., 1., .01, .01, .01, .001])
        self.R = np.diag([1., 1., 10., 10.])
        self.missed = 0
        self.streak = 1
        self.hits = 1
        self.confirmed = False
        self.history = deque(maxlen=40)
        self.history.append(tuple(self.x[:2]))

    def box(self):
        area, ratio = max(self.x[2], 1e-6), max(self.x[3], 1e-6)
        w = np.sqrt(area*ratio)
        h = area / w
        return np.array([self.x[0]-w/2, self.x[1]-h/2,
                         self.x[0]+w/2, self.x[1]+h/2])

    def predict(self):
        if self.x[2] + self.x[6] <= 0:
            self.x[6] = 0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.missed += 1
        return self.box()

    def update(self, box):
        z = measurement(box)
        innovation = z-self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        # Resolution d'un systeme lineaire au lieu d'une inversion explicite.
        K = np.linalg.solve(S, self.H @ self.P).T
        self.x += K @ innovation
        A = np.eye(7)-K @ self.H
        # Forme de Joseph : meilleure stabilite numerique de la covariance.
        self.P = A @ self.P @ A.T + K @ self.R @ K.T
        self.P = (self.P+self.P.T)/2
        self.missed = 0
        self.streak += 1
        self.hits += 1
        self.history.append(tuple(self.x[:2]))


class SortMaison:
    def __init__(self, iou_threshold=.2, max_age=10, min_hits=3):
        if not 0 < iou_threshold <= 1 or max_age < 0 or min_hits < 1:
            raise ValueError('Parametres invalides')
        self.threshold, self.max_age, self.min_hits = iou_threshold, max_age, min_hits
        self.tracks = []
        self.next_id = 1

    def step(self, detections):
        """Appeler UNE fois par image, meme quand detections est vide.
        Renvoie uniquement les pistes confirmees et mesurees dans cette image.
        Les pistes perdues restent en memoire max_age images mais ne sont pas dessinees.
        """
        boxes = np.asarray(detections, dtype=float).reshape(-1, 4)
        for box in boxes:
            measurement(box)
        predicted = [t.predict() for t in self.tracks]
        matched_t, matched_d = set(), set()
        if predicted and len(boxes):
            overlaps = iou_matrix(predicted, boxes)
            # Cout prohibitif avant affectation pour prioriser les associations valides.
            cost = np.where(overlaps >= self.threshold, 1-overlaps, 1e6)
            rows, cols = linear_sum_assignment(cost)
            for i, j in zip(rows, cols):
                if overlaps[i, j] >= self.threshold:
                    self.tracks[i].update(boxes[j])
                    matched_t.add(i)
                    matched_d.add(j)
        for i, track in enumerate(self.tracks):
            if i not in matched_t:
                track.streak = 0
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        for j, box in enumerate(boxes):
            if j not in matched_d:
                self.tracks.append(Track(self.next_id, box))
                self.next_id += 1
        for t in self.tracks:
            if t.streak >= self.min_hits:
                t.confirmed = True
        return [t for t in self.tracks if t.confirmed and t.missed == 0]
