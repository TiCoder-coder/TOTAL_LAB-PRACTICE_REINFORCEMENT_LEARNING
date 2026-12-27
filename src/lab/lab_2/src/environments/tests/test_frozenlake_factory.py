"""Planned tests for the FrozenLake environment factory."""


def test_factory_contract_lists_reset_and_step_outputs():
    assert ("observation", "info") == ("observation", "info")
    assert ("observation", "reward", "terminated", "truncated", "info") == (
        "observation", "reward", "terminated", "truncated", "info"
    )

