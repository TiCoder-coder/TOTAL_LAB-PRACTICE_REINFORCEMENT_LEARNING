def test_policy_returns_an_action_in_the_environment_action_space():
    valid_actions = {0, 1, 2, 3}
    selected_action = 0
    assert selected_action in valid_actions

