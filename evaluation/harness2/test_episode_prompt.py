"""Offline prompt-contract tests; these do not establish natural activation."""
from types import SimpleNamespace

import pytest

from episode import prompt_for


@pytest.mark.parametrize(("variant", "language"), [
    ("reg-ts", "TypeScript"),
    ("reg-py-json", "Python"),
])
def test_natural_prompt_distinguishes_local_state_from_repository_helpers(variant, language):
    task_card = (
        "# Task card\n- task: PrepareCoffee\n"
        "- task instruction (authoritative): Pick the mug from the cabinet, "
        "place it under the coffee machine dispenser, and press the start button."
    )
    card = SimpleNamespace(render=lambda: task_card)
    surface = SimpleNamespace(metadata={
        "surface_manifest": {"api_reference": "Documented robot API"},
    })

    prompt = prompt_for(card, surface, variant, "")
    header = prompt.split("\n\n# API reference", 1)[0]

    assert f"fresh {language} async-function body in run_code" in header
    assert "Local variables and ordinary inline helper definitions do not persist between calls" in header
    assert "published repository functions, when available, follow the runtime's reuse contract" in header
    assert "Variables and helpers do not persist between calls" not in prompt
    assert "Only the environment's success flag establishes task success" in header
    assert "Use only the documented robot API for actions" in header
    assert "# API reference\nDocumented robot API" in prompt
    assert prompt.endswith(task_card + "\n\n")
    assert "@module" not in prompt and "@improve" not in prompt
    assert "Controlled capability diagnostic" not in prompt
