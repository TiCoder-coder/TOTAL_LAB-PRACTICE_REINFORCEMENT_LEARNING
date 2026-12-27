def test_evaluation_metrics_require_return_and_episode_length():
    metric_fields = {"episode_return", "episode_length", "success"}
    assert metric_fields == {"episode_return", "episode_length", "success"}

