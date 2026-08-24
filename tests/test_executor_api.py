from __future__ import annotations

import importlib

import pytest

from src.binpacking.schema import BinPackingView
from src.scheduling2.schema import EnvironmentView

from src.binpacking.executor import _real_wrapper as binpacking_wrapper
from src.scheduling2.executor import _real_wrapper as scheduling_wrapper



def test_real_api_wrappers_are_valid_python_and_quote_urls() -> None:
    for wrapper in (scheduling_wrapper, binpacking_wrapper):
        source = wrapper("http://localhost:8121/api?x=1")
        compile(source, "run_candidate.py", "exec")
        assert 'os.environ["MCIO_ENV_API"] = "http://localhost:8121/api?x=1"' in source


@pytest.mark.parametrize(
    ("module_name", "view"),
    [
        (
            "src.scheduling2.session",
            EnvironmentView("FT06", "static", "FT06__static", 0, "makespan", [], []),
        ),
        (
            "src.binpacking.session",
            BinPackingView("BP01", "static", "BP01__static", 0, "min_bins"),
        ),
    ],
)
def test_sessions_record_verification_after_real_api_execution(monkeypatch, module_name, view) -> None:
    module = importlib.import_module(module_name)

    class Verification:
        hfr = 1.0
        ers = 1.0
        adapted = False

        def to_dict(self):
            return {"hfr": self.hfr, "ers": self.ers, "adapted": self.adapted}

    monkeypatch.setattr(module, "execute_candidate", lambda *args, **kwargs: {"execution_class": "ok"})
    monkeypatch.setattr(module, "verify_schedule", lambda *args, **kwargs: Verification())
    session = module.SchedulingSession(
        session_id="test", episode_id=view.view_id, view=view
    )
    record = session.execute("candidate")
    assert record.verification == {"hfr": 1.0, "ers": 1.0, "adapted": False}
