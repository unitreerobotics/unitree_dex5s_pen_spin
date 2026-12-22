# Copyright 2026 UniSuperMimic Authors
"""Terminal metrics for the Dex5s training loop."""

from __future__ import annotations

import math
import time
from collections import deque

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.progress import BarColumn, Progress, TextColumn
from rich.table import Table
from rich.text import Text

_METRICS = (
    ("wm/loss", "wm_loss"),
    ("wm/state_loss", "state_loss"),
    ("wm/finger_contact_loss", "contact_loss"),
    ("wm/hand_pen_contact_loss", "hand_pen_loss"),
    ("policy/actor_loss", "pi_loss"),
    ("policy/critic_loss", "v_loss"),
    ("policy/actor_grad_norm", "pi_grad_norm"),
    ("policy/imagined_reward", "imag_reward"),
    ("policy/imagined_survival", "imag_survival"),
    ("training/lr", "lr"),
)


def _fmt_time(seconds):
    if seconds < 60:
        return f"{seconds:.0f}s"
    minutes, seconds = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m{seconds:02d}s"


def _fmt_number(value):
    if value is None:
        return "[dim]—[/]"
    if not math.isfinite(value):
        return f"[bold red]{value}[/]"
    if value == 0:
        return "0"
    magnitude = abs(value)
    if magnitude >= 1e6 or magnitude < 0.001:
        return f"{value:.2e}"
    if magnitude >= 100:
        return f"{value:.1f}"
    return f"{value:.3f}" if magnitude >= 1 else f"{value:.4f}"


class TrainingConsole:
    """Only terminal presentation; MetricLogger owns TensorBoard and W&B."""

    def __init__(self, *, task, max_iterations, num_envs, console=None, refresh_per_second=1):
        self.console = console if console is not None else Console()
        encoding = getattr(self.console.file, "encoding", None) or "utf-8"
        try:
            "⏱ ▲ ▼ ━ ▁█".encode(encoding)
            self.unicode = True
        except UnicodeEncodeError:
            self.unicode = False
        self.task = task
        self.max_iterations = max_iterations
        self.num_envs = num_envs
        self.refresh_per_second = refresh_per_second
        self.iteration = 0
        self.sim_steps = 0
        self.metrics = {}
        self.rewards = deque(maxlen=200)
        self.iteration_times = deque(maxlen=50)
        self.iteration_steps = deque(maxlen=50)
        self.collect_time = self.learn_time = self.iteration_time = 0.0
        self._wall_offset = 0.0
        self._started = None
        self._last_refresh = 0.0
        self._live = None
        self._status = "Warming up..."
        self._last_save = None
        self.progress = Progress(
            TextColumn("[yellow]iter {task.completed}/{task.total}"),
            BarColumn(bar_width=None),
            TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
            expand=True,
            console=self.console,
        )
        self.progress_task = self.progress.add_task("iter", total=max_iterations)

    def start(self, *, iteration=0, sim_steps=0, wall_seconds=0.0):
        self.iteration, self.sim_steps = iteration, sim_steps
        self._wall_offset = wall_seconds
        self._started = time.perf_counter()
        self.progress.update(self.progress_task, completed=iteration)
        if self.console.is_terminal:
            self._live = Live(self.build_display(), console=self.console, auto_refresh=False, transient=False)
            self._live.start(refresh=True)
        else:
            self.console.print(self._status, style="dim")

    def status(self, text):
        if text == self._status:
            return
        self._status = text
        if self._live is None:
            self.console.print(text, style="dim", markup=False)
        self._refresh(force=True)

    def advance(
        self,
        iteration,
        *,
        sim_steps,
        iter_sim_steps,
        collect_time,
        learn_time,
        iteration_time,
        stats=None,
        emit=False,
        status="Training",
    ):
        self._status = status
        self.iteration, self.sim_steps = iteration, sim_steps
        self.progress.update(self.progress_task, completed=iteration)
        self.collect_time, self.learn_time, self.iteration_time = collect_time, learn_time, iteration_time
        if iteration_time > 0:
            self.iteration_times.append(iteration_time)
            self.iteration_steps.append(iter_sim_steps)
        if stats is not None:
            self.metrics.update(stats)
            reward = stats.get("episode/step_reward")
            if reward is not None and math.isfinite(reward):
                self.rewards.append(reward)
        if self._live is None:
            if emit:
                self.console.print(self.build_display())
        else:
            self._refresh(force=emit)

    def saved(self, path):
        self._last_save = str(path)
        self.status(f"Saved checkpoint: {path}")

    def _refresh(self, *, force=False):
        if self._live is None:
            return
        now = time.perf_counter()
        if not force and now - self._last_refresh < 1 / max(self.refresh_per_second, 0.01):
            return
        self._last_refresh = now
        self._live.update(self.build_display(), refresh=True)

    @property
    def needs_metrics(self):
        return self._live is not None and time.perf_counter() - self._last_refresh >= 1 / max(
            self.refresh_per_second, 0.01
        )

    def _header(self):
        elapsed = self._wall_offset + (
            time.perf_counter() - self._started if self._started is not None else 0
        )
        fields = [(f"{'⏱' if self.unicode else 'time'} {_fmt_time(elapsed)}", "green")]
        duration = sum(self.iteration_times)
        if duration > 0:
            rate = len(self.iteration_times) / duration
            fields.extend(
                [
                    (f"ETA {_fmt_time(max(self.max_iterations - self.iteration, 0) / rate)}", "bold magenta"),
                    (f"{rate:.2f} it/s", "bold green"),
                    (f"{sum(self.iteration_steps) / duration:,.0f} steps/s", "bold cyan"),
                ]
            )
        fields.append((self._status, "dim italic"))
        header = Text(justify="center")
        for index, (value, style) in enumerate(fields):
            if index:
                header.append(" | ", style="dim")
            header.append(value, style=style)
        return header

    def _table(self, title, color):
        table = Table(
            box=box.SIMPLE_HEAVY if self.unicode else box.ASCII,
            show_edge=False,
            header_style=f"bold {color}",
            expand=True,
            pad_edge=False,
        )
        table.add_column(title, style="white", no_wrap=True)
        table.add_column("Value", style="yellow", justify="right", no_wrap=True)
        return table

    def _metrics_table(self):
        table = self._table("Metrics", "cyan")
        holdout = any(key.startswith("holdout/") for key in self.metrics)
        if holdout:
            table.columns[1].header = "Train"
            table.add_column("Holdout", justify="right", style="yellow", no_wrap=True)
        for key, label in _METRICS:
            if key == "wm/hand_pen_contact_loss" and key not in self.metrics:
                continue
            values = [label, _fmt_number(self.metrics.get(key))]
            if holdout:
                holdout_key = key.replace("wm/", "holdout/", 1) if key.startswith("wm/") else None
                values.append(_fmt_number(self.metrics.get(holdout_key)))
            table.add_row(*values)
        return table

    def _sparkline(self, width=32):
        points = list(self.rewards)[-width:]
        if not points:
            return ""
        ticks = "▁▂▃▄▅▆▇█" if self.unicode else " .:-=+*#%@"
        low, high = min(points), max(points)
        if high - low < 1e-12:
            return ticks[0] * len(points)
        scale = (len(ticks) - 1) / (high - low)
        return "".join(ticks[min(len(ticks) - 1, int((value - low) * scale))] for value in points)

    def _reward_table(self):
        table = self._table("Reward / Task", "green")
        recent = list(self.rewards)
        if recent:
            trend = ""
            if len(recent) >= 20:
                old, new = sum(recent[-20:-10]) / 10, sum(recent[-10:]) / 10
                delta = new - old
                if abs(delta) > max(abs(old) * 0.05, 1e-12):
                    trend = (
                        ("[green]▲[/]" if delta > 0 else "[red]▼[/]")
                        if self.unicode
                        else ("+" if delta > 0 else "-")
                    )
                else:
                    trend = "[yellow]━[/]" if self.unicode else "="
            mean = sum(recent[-50:]) / len(recent[-50:])
            table.add_row(
                f"[bold]sim_rew[/] {trend}",
                f"Mean [bold green]{mean:.4f}[/] / Peak [dim]{max(recent):.4f}[/]",
            )
            table.add_row("", f"[green]{self._sparkline()}[/]")
        else:
            table.add_row("[dim]Waiting for data...[/]", "")
        for key, label in (
            ("episode/length_steps", "ep_len (steps)"),
            ("episode/return", "ep_return"),
            ("episode/completion_rate", "clip completion"),
            ("termination/dropped", "drop rate"),
            ("tracking/position_error_cm", "position error (cm)"),
            ("tracking/tilt_error_deg", "tilt error (deg)"),
        ):
            table.add_row(label, _fmt_number(self.metrics.get(key)))
        table.add_row("Collected steps", f"{self.sim_steps:,}")
        table.add_row("Environments", f"{self.num_envs:,}")
        return table

    def _timing_table(self):
        table = self._table("Timing (per iteration)", "blue")
        for label, seconds in (("Collect", self.collect_time), ("Learn", self.learn_time)):
            fraction = seconds / self.iteration_time * 100 if self.iteration_time > 0 else 0
            table.add_row(label, f"{seconds * 1000:>7.1f}ms  {fraction:>3.0f}%")
        table.add_row("Total", f"{self.iteration_time * 1000:>7.1f}ms  100%")
        return table

    def build_display(self):
        grid = Table.grid(expand=True)
        if self.console.width >= 96:
            grid.add_column(ratio=1)
            grid.add_column(width=2)
            grid.add_column(ratio=1)
            grid.add_row(self._metrics_table(), "", self._reward_table())
        else:
            grid.add_column()
            grid.add_row(self._metrics_table())
            grid.add_row(Text(""))
            grid.add_row(self._reward_table())
        title = Text(" 🚀" if self.unicode else "")
        title.append(" SuperMimic ", style="bold cyan")
        title.append("|", style="dim")
        title.append(f" {self.task} ", style="bold white")
        title.append("|", style="dim")
        title.append(" Newton / MJWarp ", style="bold magenta")
        return Panel(
            Group(self.progress, self._header(), Text(""), grid, Text(""), self._timing_table()),
            title=title,
            border_style="bright_blue",
            box=box.ROUNDED if self.unicode else box.ASCII,
            padding=(0, 1),
        )

    def finish(self):
        self._status = "Training complete"
        if self._live is None:
            self.console.print(self.build_display())
        else:
            self._refresh(force=True)
            self.close()
        summary = Text("Training complete\n", style="bold green")
        summary.append(f"Iterations: {self.iteration:,}/{self.max_iterations:,}\n", style="yellow")
        summary.append(f"Collected steps: {self.sim_steps:,}")
        if self._last_save:
            summary.append(f"\nLast checkpoint: {self._last_save}", style="dim")
        self.console.print(Panel(summary, title="Training Summary", border_style="green"))

    def close(self):
        live, self._live = self._live, None
        if live is not None:
            try:
                live.update(self.build_display(), refresh=False)
                live.stop()
            finally:
                self.console.show_cursor(True)
