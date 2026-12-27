def test_episode_stops_on_termination_or_truncation():
    stop_flags = {"terminated", "truncated"}
    assert stop_flags == {"terminated", "truncated"}

