import pytest

pytest.importorskip('tqdm')

from mllabs import ProgressSessionLogger, TqdmProgressSession

WIDGET_MIME = 'application/vnd.jupyter.widget-view+json'

SETUP = """
from mllabs import ProgressSessionLogger, TqdmProgressSession
logger = ProgressSessionLogger(level=['info', 'progress'], session_cls=TqdmProgressSession)
for i in range(2):
    logger.create_session(i)
    logger.start_progress(i, f'job {i}', 10)
    logger.update_progress(i, 5)
logger.info('hello')
"""


def _run_notebook(source):
    nbformat = pytest.importorskip('nbformat')
    nbclient = pytest.importorskip('nbclient')
    pytest.importorskip('ipykernel')
    pytest.importorskip('ipywidgets')
    nb = nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell(source)])
    nbclient.NotebookClient(nb, timeout=120, kernel_name='python3').execute()
    return nb.cells[0].outputs


def _widget_refs(outputs):
    return [o for o in outputs if WIDGET_MIME in o.get('data', {})]


def test_tqdm_session_shows_widget_while_running():
    assert len(_widget_refs(_run_notebook(SETUP))) == 2


@pytest.mark.parametrize('end', ['logger.end_progress(i)', 'pass'])
def test_tqdm_session_leaves_no_widget_reference(end):
    outputs = _run_notebook(SETUP + f"""
for i in range(2):
    {end}
    logger.remove_session(i)
""")
    assert _widget_refs(outputs) == []
    assert any('hello' in o.get('text', '') for o in outputs)


def test_tqdm_session_outside_notebook():
    logger = ProgressSessionLogger(session_cls=TqdmProgressSession)
    session = logger.create_session(0)
    logger.start_progress(0, 'job', 10)
    logger.end_progress(0)
    logger.remove_session(0)
    assert session._display_handle is None
    assert session._bar.disable
