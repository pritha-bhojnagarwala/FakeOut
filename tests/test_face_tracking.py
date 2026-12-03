from src.face_tracking import FaceTracker


def box(x):
    return x, 0, 20, 20


def test_tracks_keep_identity_when_two_faces_cross_and_detection_order_changes():
    tracker = FaceTracker()
    left, right = tracker.update([box(0), box(36)])
    assert tracker.update([box(28), box(8)]) == [right, left]
    assert tracker.update([box(20), box(16)]) == [right, left]
    assert tracker.update([box(24), box(12)]) == [left, right]


def test_one_missed_sample_is_bridged_and_departed_tracks_expire():
    tracker = FaceTracker()
    first, = tracker.update([box(0)])
    assert tracker.update([box(5)]) == [first]
    assert tracker.update([]) == []
    assert tracker.update([box(15)]) == [first]
    assert tracker.update([]) == []
    assert tracker.update([]) == []
    returning, = tracker.update([box(15)])
    assert returning != first


def test_ambiguous_overlap_does_not_assign_an_existing_identity():
    tracker = FaceTracker()
    old = tracker.update([box(0), box(20)])
    new, = tracker.update([box(10)])
    assert new not in old


def test_new_face_gets_a_separate_track():
    tracker = FaceTracker()
    first, = tracker.update([box(0)])
    same, entering = tracker.update([box(5), box(80)])
    assert same == first and entering != first
