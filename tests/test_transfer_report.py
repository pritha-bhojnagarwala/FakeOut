from src.report_transfer import head_report, paired_interval


def test_paired_interval_preserves_equal_predictions_and_source_groups():
    rows = [{'video_id': str(i), 'group_id': str(i // 2), 'label': i % 2,
             'score': .9 if i % 2 else .1} for i in range(8)]
    result = paired_interval(rows, rows, .5, .5, repeats=100)
    assert result['source_groups'] == 4
    assert result['common_coverage'] == 8
    assert result['balanced_accuracy_change_95pct_interval_pp'] == [0, 0]


def test_unavailable_motion_predictions_are_not_counted_as_correct():
    records = []
    for i, (label, score) in enumerate([(0, .8), (1, None), (1, .9)]):
        head = {'key': 'blink', 'score': score, 'decision_threshold': .5}
        records.append({'video': {'video_id': str(i), 'group_id': str(i), 'label': label},
                        'prediction': {'motion_classifiers': {'baseline': [head], 'candidate': [head]}}})
    result = head_report(records)['candidate']['blink']
    assert result['covered'] == 2 and result['expected'] == 3
    assert result['fake_unavailable'] == 1
    assert result['metrics']['false_positive_rate'] == 1
    assert result['detected_fraction_of_all_fake_inputs'] == .5
