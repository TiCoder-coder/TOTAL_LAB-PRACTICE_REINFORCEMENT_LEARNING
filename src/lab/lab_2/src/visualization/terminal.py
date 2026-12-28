"""Parent-only Rich rendering of compact progress messages."""

from time import monotonic

from rich.live import Live
from rich.table import Table


def due(completed, total):
    return completed > 0 and (completed % 100 == 0 or completed == total)


class Dashboard:
    def __init__(self, session, workers):
        self.session = session
        self.workers = workers
        self.started = monotonic()
        self.active = {}
        self.done = set(session.artifacts)
        self.live = Live(self.table(), auto_refresh=False, vertical_overflow="visible")

    def table(self):
        elapsed = int(monotonic() - self.started)
        cfg = self.session.config
        table = Table("Algorithm", "Decay", "Seed", "PID", "Phase", "Episodes", "Metrics",
                      title=f"M05 · {self.session.directory.name} · {self.workers} workers · "
                            f"{len(self.done)}/{len(self.session.run_keys)} verified · {elapsed}s",
                      caption=f"Train {cfg.training_episodes} · Eval {cfg.evaluation_episodes} · "
                              f"Slippery {cfg.is_slippery} · {self.session.directory}")
        for k, (pid, phase, progress, metrics) in self.active.items():
            table.add_row(k.algorithm, k.decay_id, str(k.base_seed), str(pid), phase, progress, metrics)
        return table

    def update(self, event):
        key, *details = event
        if key not in self.done:
            self.active[key] = details
            self.live.update(self.table(), refresh=True)

    def verified(self, key):
        self.done.add(key)
        self.active.pop(key, None)
        self.live.console.print(f"Verified {key}")
        self.live.update(self.table(), refresh=True)
