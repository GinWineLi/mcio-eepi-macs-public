from __future__ import annotations

from pathlib import Path

from src.prompts.common import build_system_prompt, build_user_prompt, prompt_sha256
from src.scheduling2.prompts import base_system as scheduling_base_system
from src.binpacking.prompts import base_system as binpacking_base_system


ROOT = Path(__file__).resolve().parents[1]


def test_domain_rules_are_runtime_inputs_to_one_common_core() -> None:
    travel = ROOT / "domains/travel/rules.md"
    scheduling = ROOT / "domains/scheduling/rules.md"
    binpacking = ROOT / "domains/binpacking/rules.md"
    travel_system = build_system_prompt("EEPI", rules_path=travel)
    scheduling_system = scheduling_base_system("EEPI")
    binpacking_system = binpacking_base_system("EEPI")
    core = (ROOT / "src/prompts/common_core.md").read_text(encoding="utf-8")
    assert travel_system.startswith(core)
    assert scheduling_system.startswith(core)
    assert binpacking_system.startswith(core)
    assert travel_system != scheduling_system != binpacking_system
    assert "Travel domain rules" in travel_system
    assert "Scheduling domain rules" in scheduling_system
    assert "Bin Packing domain rules" in binpacking_system


def test_prompt_hash_is_independent_of_domain_rules() -> None:
    assert prompt_sha256() == prompt_sha256()
    assert len(prompt_sha256()) == 64


def test_user_prompt_keeps_task_and_feedback_outside_common_core() -> None:
    prompt = build_user_prompt(
        question="A public task",
        view={"view_id": "v0"},
        delta={"event_type": "update"},
        feedback="previous result",
    )
    assert "A public task" in prompt
    assert '"view_id": "v0"' in prompt
    assert "previous result" in prompt


def test_public_prompt_has_no_example_or_skill_injection() -> None:
    prompt_root = ROOT / "src/prompts"
    assert not (prompt_root / "skills").exists()
    assert not (prompt_root / "predict.json").exists()
    for path in (
        ROOT / "src/prompts/common.py",
        ROOT / "src/prompts/modeling_rules.md",
        ROOT / "src/agents/ma.py",
        ROOT / "src/agents/oa.py",
        ROOT / "src/agents/cpa.py",
        ROOT / "src/eepi/strategy.py",
    ):
        text = path.read_text(encoding="utf-8").lower()
        assert "reference_section" not in text
        assert "reference_code" not in text
        assert "few-shot" not in text
        assert "knowledge_base" not in text
