import pandas as pd

from rivwq.validation import budget

FIT_SECONDS = 0.01
PEAK_MB = 110.0


class FakeExecutor:
    def __init__(self, interrupt_at: int | None = None):
        self.interrupt_at = interrupt_at
        self.tasks = []

    def record(self, task: dict) -> None:
        if self.interrupt_at is not None and len(self.tasks) == self.interrupt_at:
            raise KeyboardInterrupt
        self.tasks.append(task)

    def single(self, task: dict) -> dict:
        self.record(task)
        return {
            "fit_seconds": FIT_SECONDS,
            "predict_seconds": FIT_SECONDS,
            "n_predict": task["synthetic"]["predict_rows"],
            "baseline_rss_mb": PEAK_MB,
            "peak_rss_mb": PEAK_MB,
            "peak_reset": True,
        }

    def throughput(self, task: dict, workers: int) -> dict:
        self.record(task)
        return {
            "wall_seconds": 1.0,
            "fits_per_hour": workers * task["fits"] * budget.SECONDS_PER_HOUR,
            "fit_seconds_median": FIT_SECONDS,
            "fit_seconds_min": FIT_SECONDS,
            "fit_seconds_max": FIT_SECONDS,
            "baseline_rss_mb": PEAK_MB,
            "peak_rss_mb_max_worker": PEAK_MB,
            "peak_rss_mb_sum_workers": PEAK_MB * workers,
            "peak_reset": True,
            "mem_available_min_mb": 1000.0,
            "swap_used_increase_mb": 0.0,
            "memory_flag": "",
        }


def quick_config() -> dict:
    return budget.load_config()


def quick_plan(config: dict) -> list[budget.Measurement]:
    return budget.build_plan(config, "quick")


def write_split(path, rows: list[tuple], extra_columns: dict | None = None) -> None:
    frame = pd.DataFrame(rows, columns=list(budget.SPLIT_COLUMNS))
    for name, value in (extra_columns or {}).items():
        frame[name] = value
    frame.to_parquet(path, index=False)
