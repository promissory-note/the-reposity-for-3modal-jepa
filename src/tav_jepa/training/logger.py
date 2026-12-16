from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


class CSVLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fieldnames: list[str] | None = None

    def log(self, row: Mapping[str, Any]) -> None:
        flattened = {
            key: value
            for key, value in row.items()
            if not isinstance(value, (dict, list, tuple))
        }
        keys = list(flattened)
        if self._fieldnames is None:
            if self.path.is_file():
                with self.path.open("r", encoding="utf-8", newline="") as handle:
                    reader = csv.reader(handle)
                    header = next(reader, None)
                    self._fieldnames = header if header else keys
            else:
                self._fieldnames = keys
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("w", encoding="utf-8", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
                    writer.writeheader()
        missing = [key for key in self._fieldnames if key not in flattened]
        for key in missing:
            flattened[key] = ""
        extra = [key for key in flattened if key not in self._fieldnames]
        # Sparse labels may first appear after the header has been written.
        if extra:
            fields = self._fieldnames + extra
            tmp = self.path.with_suffix(".csv.partial")
            with (
                self.path.open(encoding="utf-8", newline="") as src,
                tmp.open("w", encoding="utf-8", newline="") as dest,
            ):
                writer = csv.DictWriter(dest, fieldnames=fields)
                writer.writeheader()
                writer.writerows(csv.DictReader(src))
            tmp.replace(self.path)
            self._fieldnames = fields
        with self.path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self._fieldnames)
            writer.writerow(flattened)


class MetricLogger:
    def __init__(
        self,
        train_csv: str | Path,
        validation_csv: str | Path,
        tensorboard_dir: str | Path | None = None,
    ) -> None:
        self.train = CSVLogger(train_csv)
        self.validation = CSVLogger(validation_csv)
        self.writer = None
        if tensorboard_dir is not None:
            try:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=str(tensorboard_dir))
            except Exception:
                self.writer = None

    def log_train(self, row: Mapping[str, Any], step: int | None = None) -> None:
        self.train.log(row)
        if self.writer is not None:
            scalar_step = int(step if step is not None else row.get("global_step", 0))
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(f"train/{key}", float(value), scalar_step)

    def log_validation(
        self, row: Mapping[str, Any], step: int | None = None
    ) -> None:
        self.validation.log(row)
        if self.writer is not None:
            scalar_step = int(step if step is not None else row.get("global_step", 0))
            for key, value in row.items():
                if isinstance(value, (int, float)):
                    self.writer.add_scalar(f"val/{key}", float(value), scalar_step)

    def close(self) -> None:
        if self.writer is not None:
            self.writer.flush()
            self.writer.close()
            self.writer = None


def _read_series(
    path: str | Path,
    keys: Sequence[str],
    split: str,
) -> dict[str, tuple[list[float], list[float]]]:
    series: dict[str, tuple[list[float], list[float]]] = {}
    target = Path(path)
    if not target.is_file():
        return series
    with target.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    steps: list[float] = []
    for index, row in enumerate(rows):
        try:
            steps.append(float(row.get("global_step", index)))
        except (TypeError, ValueError):
            steps.append(float(index))
    for key in keys:
        values: list[float] = []
        valid = True
        for row in rows:
            try:
                values.append(float(row[key]))
            except (KeyError, TypeError, ValueError):
                valid = False
                break
        if valid and values:
            series[f"{split}/{key}"] = (steps[: len(values)], values)
    return series


def _write_svg_plot(
    series: dict[str, tuple[list[float], list[float]]],
    output_path: Path,
) -> Path:
    width, height, margin = 800, 450, 50
    all_steps = [value for steps, _ in series.values() for value in steps]
    all_values = [value for _, values in series.values() for value in values]
    min_step = min(all_steps) if all_steps else 0.0
    max_step = max(all_steps) if all_steps else 1.0
    min_value = min(all_values) if all_values else 0.0
    max_value = max(all_values) if all_values else 1.0
    step_span = max(max_step - min_step, 1e-9)
    value_span = max(max_value - min_value, 1e-9)
    colors = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#8c564b"]
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="#333"/>',
        f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="#333"/>',
    ]
    for index, (label, (steps, values)) in enumerate(sorted(series.items())):
        points = []
        for step, value in zip(steps, values):
            x = margin + (step - min_step) / step_span * (width - 2 * margin)
            y = height - margin - (value - min_value) / value_span * (
                height - 2 * margin
            )
            points.append(f"{x:.1f},{y:.1f}")
        if points:
            color = colors[index % len(colors)]
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="2" points="{" ".join(points)}"/>'
            )
            legend_y = margin + index * 18
            lines.append(
                f'<text x="{width-margin-260}" y="{legend_y}" font-size="12" fill="{color}">{label}</text>'
            )
    lines.append(
        f'<text x="{width//2-100}" y="25" font-size="16" fill="#111">TAV-JEPA C v0.1 training</text>'
    )
    lines.append("</svg>")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def plot_training_curves(
    train_csv: str | Path,
    validation_csv: str | Path | None,
    output_path: str | Path,
    keys: Sequence[str] = ("loss_total", "loss_shared", "loss_private"),
) -> Path:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        series = _read_series(train_csv, keys, "train")
        if validation_csv is not None:
            series.update(
                _read_series(
                    validation_csv,
                    ("loss_total", "loss_shared", "loss_private"),
                    "val",
                )
            )
        return _write_svg_plot(series, Path(output_path).with_suffix(".svg"))

    train_path = Path(train_csv)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(8, 4.5))
    plotted = False
    if train_path.is_file():
        with train_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        steps = [float(row.get("global_step", index)) for index, row in enumerate(rows)]
        for key in keys:
            values = []
            valid = True
            for row in rows:
                try:
                    values.append(float(row[key]))
                except (KeyError, TypeError, ValueError):
                    valid = False
                    break
            if valid and values:
                axis.plot(steps[: len(values)], values, label=f"train/{key}")
                plotted = True
    if validation_csv is not None and Path(validation_csv).is_file():
        with Path(validation_csv).open(
            "r", encoding="utf-8", newline=""
        ) as handle:
            rows = list(csv.DictReader(handle))
        steps = [float(row.get("global_step", index)) for index, row in enumerate(rows)]
        for key in ("loss_total", "loss_shared", "loss_private"):
            values = []
            valid = True
            for row in rows:
                try:
                    values.append(float(row[key]))
                except (KeyError, TypeError, ValueError):
                    valid = False
                    break
            if valid and values:
                axis.plot(steps[: len(values)], values, label=f"val/{key}")
                plotted = True
    axis.set_xlabel("step")
    axis.set_ylabel("loss")
    axis.set_title("TAV-JEPA C v0.1 training")
    if plotted:
        axis.legend()
    axis.grid(True, alpha=0.3)
    figure.tight_layout()
    figure.savefig(output, dpi=120)
    plt.close(figure)
    return output


def write_json(path: str | Path, data: Mapping[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
