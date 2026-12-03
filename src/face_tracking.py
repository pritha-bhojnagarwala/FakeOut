"""Associate nearby face boxes with short-lived, video-local track IDs."""
from dataclasses import dataclass
from math import hypot


def center(box):
    x, y, width, height = box
    return x + width / 2, y + height / 2


@dataclass
class Track:
    box: tuple
    step: int
    velocity: tuple = (0., 0.)

    def distance(self, box, step):
        x, y = center(self.box)
        bx, by = center(box)
        vx, vy = self.velocity
        gap = step - self.step
        scale = max(self.box[2:])
        return hypot(bx - x - vx * gap, by - y - vy * gap) / scale

    def update(self, box, step):
        x, y = center(self.box)
        bx, by = center(box)
        gap = step - self.step
        self.velocity = ((bx - x) / gap, (by - y) / gap)
        self.box, self.step = box, step


def clear_best(candidates, margin):
    """Return the closest match only when it is separated from alternatives."""
    candidates.sort()
    if not candidates or (len(candidates) > 1 and candidates[1][0] - candidates[0][0] <= margin):
        return None
    return candidates[0][1]


class FaceTracker:
    """Match by predicted centre and face size, allowing one missed sample.

    Ambiguous matches start new tracks so uncertain associations do not get
    merged into a sequence. Track IDs are local to one video.
    """

    def __init__(self):
        self.step = -1
        self.next_id = 0
        self.tracks = {}

    def update(self, boxes):
        """Return one track ID per valid box, in detection order."""
        self.step += 1
        self.tracks = {key: track for key, track in self.tracks.items()
                       if self.step - track.step <= 2}
        by_track = {key: [] for key in self.tracks}
        by_box = [[] for _ in boxes]
        for key, track in self.tracks.items():
            for index, box in enumerate(boxes):
                ratio = max(box[2:]) / max(track.box[2:])
                distance = track.distance(box, self.step)
                if .5 <= ratio <= 2 and distance <= .8:
                    by_track[key].append((distance, index))
                    by_box[index].append((distance, key))
        best_boxes = {key: clear_best(matches, .15) for key, matches in by_track.items()}
        ids = []
        for index, box in enumerate(boxes):
            key = clear_best(by_box[index], .15)
            if key is not None and best_boxes[key] == index:
                self.tracks[key].update(box, self.step)
            else:
                key = self.next_id
                self.next_id += 1
                self.tracks[key] = Track(box, self.step)
            ids.append(key)
        return ids
