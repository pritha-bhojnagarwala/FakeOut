"""Time-based, conservative multi-face association for the new extractor only."""
import numpy as np


class TimeTracker:
    def __init__(self, maximum_gap=.24):
        self.maximum_gap = maximum_gap
        self.tracks = {}; self.next_id = 0

    def update(self, boxes, timestamp):
        self.tracks = {i:r for i,r in self.tracks.items() if timestamp-r[1] <= self.maximum_gap+1e-6}
        proposals = []
        for j, box in enumerate(boxes):
            center = np.asarray(box[:2])+np.asarray(box[2:])/2
            for key,(old, when, velocity) in self.tracks.items():
                gap = timestamp-when
                old_center = np.asarray(old[:2])+np.asarray(old[2:])/2
                ratio = max(box[2:])/max(old[2:])
                distance = np.linalg.norm(center-old_center-velocity*gap)/max(old[2:])
                if .55 <= ratio <= 1.8 and distance <= .65:
                    proposals.append((float(distance), j, key))
        chosen = {}
        for distance,j,key in sorted(proposals):
            box_alternatives = [d for d,k,t in proposals if k==j and t!=key]
            track_alternatives = [d for d,k,t in proposals if t==key and k!=j]
            if j in chosen or key in chosen.values(): continue
            if any(d-distance <= .12 for d in box_alternatives+track_alternatives): continue
            chosen[j] = key
        ids = []
        for j, box in enumerate(boxes):
            key = chosen.get(j)
            velocity = np.zeros(2)
            if key is None:
                key=self.next_id; self.next_id+=1
            else:
                old,when,_=self.tracks[key]
                velocity=(np.asarray(box[:2])+np.asarray(box[2:])/2-np.asarray(old[:2])-np.asarray(old[2:])/2)/max(timestamp-when,1e-6)
            self.tracks[key]=(tuple(box),timestamp,velocity);ids.append(key)
        return ids


def continuous_windows(rows, duration=2.4, stride=1.2, minimum_span=1.2):
    """No gap interpolation: split tracks before overlapping window selection."""
    segments=[]
    for row in rows:
        if not segments or row['time']-segments[-1][-1]['time'] > .24+1e-6:segments.append([])
        segments[-1].append(row)
    result=[];seen=set()
    for segment in segments:
        start=segment[0]['time']
        while start<=segment[-1]['time']-minimum_span+1e-6:
            group=[r for r in segment if start-1e-6<=r['time']<start+duration]
            signature=tuple(r['frame_index'] for r in group)
            if len(group)>=15 and group[-1]['time']-group[0]['time']>=minimum_span and signature not in seen:
                result.append(group);seen.add(signature)
            start+=stride
    return result
