from make_report import comparative_verdict, number


def test_verdict_does_not_claim_advantage_for_negative_or_uncertain_result():
    assert 'ниже' in comparative_verdict({'estimate': -.01, 'ci95': [-.02, -.003]})
    assert 'выше' in comparative_verdict({'estimate': .01, 'ci95': [.003, .02]})
    assert 'не установлено' in comparative_verdict({'estimate': -.001, 'ci95': [-.02, .01]})


def test_unavailable_metric_is_not_formatted_as_a_result():
    assert number(None) == 'н/д'
    assert number(.012345) == '0.0123'
