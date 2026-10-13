"""Runtime self-check of the shipped Streamlit demonstrator and its fixed threshold."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent


def main():
    if not (ROOT / 'artifacts' / 'demo.npz').exists():
        raise FileNotFoundError('Run the experiment before checking the demonstrator.')
    app = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=120).run()
    assert not app.exception and not app.error
    assert len(app.metric) == 3
    threshold = app.metric[1].value
    initial_score = app.metric[0].value
    app.checkbox[0].set_value(True).run()
    assert not app.exception and not app.error
    assert app.metric[0].value == initial_score, 'Revealing hidden truth changed risk.'
    assert len(app.dataframe) == 2
    app.selectbox[0].set_value('external').run()
    assert not app.exception and not app.error
    assert app.metric[1].value == threshold, 'External source recalibrated the threshold.'
    app.selectbox[2].set_value('V6').run()
    assert not app.exception and not app.error
    app.select_slider[0].set_value(1.).run()
    assert not app.exception and not app.error
    app.selectbox[3].set_value(.5).run()
    assert not app.exception and not app.error
    assert app.metric[1].value != threshold
    print('Streamlit runtime check passed: both sources, reveal invariant, lead, gap length, fixed/calibration threshold, tables.')


if __name__ == '__main__':
    main()
