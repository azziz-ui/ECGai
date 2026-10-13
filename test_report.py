from make_report import comparative_verdict, number
from make_guide import guide


def test_verdict_does_not_claim_advantage_for_negative_or_uncertain_result():
    assert 'ниже' in comparative_verdict({'estimate': -.01, 'ci95': [-.02, -.003]})
    assert 'выше' in comparative_verdict({'estimate': .01, 'ci95': [.003, .02]})
    assert 'не установлено' in comparative_verdict({'estimate': -.001, 'ci95': [-.02, .01]})


def test_unavailable_metric_is_not_formatted_as_a_result():
    assert number(None) == 'н/д'
    assert number(.012345) == '0.0123'


def test_guide_calculates_improvements_and_transferred_coverage_from_results():
    summary = {
        'internal': {'ranking': {'observed_residual_mae': {'0.8': .04},
                                'learned_risk': {'0.8': .03}}},
        'external': {'ranking': {'observed_residual_mae': {'0.8': .05},
                                'learned_risk': {'0.8': .04}},
                     'fixed_thresholds': {'learned_risk': {'0.8': {'coverage': .6}}}},
    }
    text = '\n'.join(payload for kind, payload in guide(summary) if kind == 'p')
    assert '25.0%' in text and '20.0%' in text and '60%' in text
    assert '4.8%' not in text and '6.2%' not in text
    assert 'не является вероятностью заболевания' in text


def test_named_guide_preserves_report_and_command_text(tmp_path, monkeypatch):
    import make_report
    from docx import Document
    monkeypatch.setattr(make_report, 'REPORTS', tmp_path)
    make_report.render([('title', 'Исследование'), ('p', 'Исходный отчёт.')])
    originals = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    command = '.\\.venv\\Scripts\\python.exe -m streamlit run app.py'
    make_report.render([('title', 'Инструкция'), ('code', command)], stem='ECG_Trust_Guide_RU')
    assert all((tmp_path / name).read_bytes() == content for name, content in originals.items())
    assert (tmp_path / 'ECG_Trust_Guide_RU.pdf').read_bytes().startswith(b'%PDF-')
    markdown = (tmp_path / 'ECG_Trust_Guide_RU.md').read_text(encoding='utf-8')
    assert '```powershell\n' + command + '\n```' in markdown
    word = Document(tmp_path / 'ECG_Trust_Guide_RU.docx')
    assert command in [p.text for p in word.paragraphs]
