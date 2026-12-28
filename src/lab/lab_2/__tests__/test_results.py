from dataclasses import replace

import pytest

from src.lab.lab_2.config.experiment_config import ExperimentConfig
from src.lab.lab_2.src.experiments import comparison, results


def test_completed_run_loads_without_git(tmp_path, monkeypatch):
    config = ExperimentConfig(training_episodes=6, evaluation_episodes=2, window=3,
                              decays=(0.999,), base_seeds=(0,))
    manifest = comparison.run_comparison(config, output_root=tmp_path)
    monkeypatch.setattr(results, "_git", lambda *_: pytest.fail("Git called for replay"))
    loaded = results.read_manifest(manifest.directory)
    assert loaded.source_revision == manifest.source_revision
    assert loaded.runtime_versions == manifest.runtime_versions
    assert len(results.load_evaluation(loaded)) == 4


def test_replay_runtime_compatibility():
    versions = dict(python="3.12.7", numpy="2.4.6", gymnasium="1.2.3",
                    matplotlib="3.10.8", ipykernel="7.4.0")
    assert results.check_replay_runtime(versions, versions) is None
    assert "3.12.8" in results.check_replay_runtime(versions, dict(versions, python="3.12.8"))
    for name, value in (("python", "3.11.16"), ("numpy", "2.5.0"), ("gymnasium", None),
                        ("ipykernel", "6.0.0"), ("matplotlib", "3.11.0")):
        with pytest.raises(RuntimeError, match=name):
            results.check_replay_runtime(versions, {**versions, name: value})


def test_corruption_partial_and_key_recovery(tmp_path, monkeypatch):
    cfg = ExperimentConfig(training_episodes=6, evaluation_episodes=2, window=3,
                           decays=(0.999,), base_seeds=(0,))
    m = comparison.run_comparison(cfg, output_root=tmp_path)
    key = m.run_keys[0]
    path = m.directory / m.artifacts[key]["history.jsonl"]
    data = path.read_bytes()
    path.write_bytes(b"!" + data[1:])
    with pytest.raises(ValueError, match="checksum"):
        results.read_manifest(m.directory)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        results.read_manifest(m.directory)
    results.publish(replace(m, status="partial"))
    with pytest.raises(ValueError, match="complete"):
        results.read_manifest(m.directory)
    called = []
    original = comparison._execute

    def record(config, key, *args):
        called.append(key)
        return original(config, key, *args)

    monkeypatch.setattr(comparison, "_execute", record)
    comparison.run_comparison(cfg, resume=m.directory)
    assert called == [key]
    assert results.read_manifest(m.directory).status == "complete"
