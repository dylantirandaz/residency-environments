"""calcium-spike-events taskset (Verifiers v1).

Verifiable single-turn spike-inference tasks on the simultaneous cell-attached recordings and two-photon imaging of
DANDI 000168 (GENIE project, HHMI Janelia; CC BY 4.0): one 30 s fluorescence trace of one mouse V1 layer 2/3 neuron,
given as the data file ``trace.csv``, and the agent lists the onset time of every spike event in seconds on the file's
time axis. The key is the cell-attached electrical recording of the same neuron. The tasks are frozen in the dataset's
one config, ``tasks``. A row holds the file, the exact question and the expected answer, so this module plans nothing.

The answer space is open (a list of times) and the reward is binary: 1 only if the listed times and the key events pair
one-to-one within 50 ms, none missing and none extra (see ``scoring.py``).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator

from .scoring import Evaluation, score_events

__all__ = ["CalciumSpikeConfig", "CalciumSpikeData", "CalciumSpikeTask", "CalciumSpikeTaskset", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/calcium-spike-events"
DATASET_REVISION: str | None = None
"""Immutable dataset input; every evaluation must identify its dataset revision. Set this to the commit of the uploaded
release. ``None`` loads the repo's default branch."""
CONFIG = "tasks"
"""The dataset's only config. There is no ``hard`` config; each row carries the cheap-script flags instead."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""The midog-mitosis sandbox: Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled
(``scripts/midog-mitosis/sandbox/Dockerfile``), so a rollout installs nothing. Prime image references take a tag, not a
digest, and a tag can be pushed again; midog-mitosis records the registry build behind ``0.8.0``: image
``zmex6nh1qoljeb1kgxinfhdc``, build ``w24lzpop0w7jt9l4jtd0izi7``, pushed 2026-10-05."""
WORKSPACE_NOTE = (
    "The trace is saved as trace.csv in the working directory. Python 3 has Pillow and NumPy installed. "
    "The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""


class CalciumSpikeData(vf.TaskData):
    """One immutable task: a 30 s fluorescence trace of one neuron and the onset of every spike event in it."""

    row_key: str
    """Source of the window: ``<cell>/movie<m>/window<k>``, for example ``jGCaMP8f_ANM478349_cell02/movie0/window0``."""
    case_id: str
    """The cell. Several tasks come from one cell, so pass rates are clustered by it."""
    group_id: str
    """The animal; no animal is in two splits."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset."""
    task_file_name: str
    """Name of the file staged in the working directory (``trace.csv``)."""
    task_file: str
    """The file's text: CSV with the header ``time_s,f,neuropil``, ASCII only, kept as text so the task data survives a
    JSON round trip unchanged."""
    n_events: int
    """Number of spike events in the key."""
    events_s: list[float] = Field(min_length=1)
    """The key: the onset (first spike) of each event, in s on the file's ``time_s`` axis."""
    indicator: str
    """The cell's calcium indicator (jGCaMP8f, jGCaMP8m or jGCaMP8s); not shown to the agent."""
    cell_snr: float
    """The cell's single-spike SNR (see the dataset card); not shown to the agent."""
    cheap_solved: bool
    """True when one of the dataset's three cheap scripts (threshold, derivative, matched filter) passes the task."""

    @model_validator(mode="after")
    def _one_time_per_event(self) -> CalciumSpikeData:
        if self.n_events != len(self.events_s):
            raise ValueError(f"{self.name}: {self.n_events} events but {len(self.events_s)} times")
        return self


def final_reply(trace: vf.Trace) -> str:
    """The agent's last reply in the conversation that began with the task prompt.

    A harness may call the model again after the answer for its own bookkeeping: Pi summarizes its context once it nears
    the window. Such a call is a separate conversation in the trace, so it is never taken for the agent's reply.
    """
    if not trace.nodes:
        return ""
    first = trace.nodes[0]
    main = [branch for branch in trace.branches if branch.nodes[0] is first]
    replies = [
        node.message for node in main[-1].nodes if node.sampled and isinstance(node.message, vf.AssistantMessage)
    ]
    return (replies[-1].content or "").strip() if replies else ""


class CalciumSpikeTask(vf.Task[CalciumSpikeData]):
    NEEDS_CONTAINER = True

    def file_bytes(self) -> bytes:
        """The bytes of the task file, exactly as stored in the dataset."""
        return self.data.task_file.encode("ascii")

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        await runtime.write(self.data.task_file_name, self.file_bytes())

    @property
    def key(self) -> str:
        return self.data.row_key

    def evaluate(self, reply: str) -> Evaluation:
        return score_events(reply, self.data.events_s)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if the listed times and the key events pair one-to-one within 50 ms, none missing and none extra, else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def event_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether the reply parsed, times listed, events in the key, and the F1, precision
        and recall of a one-to-one matching within 50 ms."""
        return {f"events/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks; the prompt is text only; setup staged the file."""
        parts = self.data.prompt[0].content
        text_only = len(parts) == 2 and all(isinstance(p, vf.TextContentPart) for p in parts)
        staged = await runtime.read(self.data.task_file_name) == self.file_bytes()
        return self.evaluate(self.gold_reply()).reward == 1.0 and text_only and staged


class CalciumSpikeConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by ``generators/calcium-spike-events/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to ``DATASET_REVISION``."""
    split: Literal["train", "validation", "test"] = "test"
    """Split by animal: no animal, and so no cell, is in two splits. ``test`` is the benchmark."""


class CalciumSpikeTaskset(vf.Taskset[CalciumSpikeTask, CalciumSpikeConfig]):
    def load(self) -> Iterator[CalciumSpikeTask]:
        from datasets import Dataset, load_dataset

        config = self.config
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / CONFIG).glob(f"{config.split}-*.parquet"))
            dataset = Dataset.from_parquet(files)
        else:
            dataset = load_dataset(config.dataset, CONFIG, split=config.split, revision=config.revision)
        dataset = dataset.sort("rank")
        for idx, row in enumerate(dataset.to_list()):
            message = vf.UserMessage(
                content=[vf.TextContentPart(text=row["question"]), vf.TextContentPart(text=WORKSPACE_NOTE)]
            )
            data = CalciumSpikeData(
                idx=idx,
                name=row["task_id"],
                image=SANDBOX_IMAGE,
                network_allow=[],
                timeout=TIMEOUT,
                prompt=[message],
                row_key=row["source_id"],
                case_id=row["case_id"],
                group_id=row["group_id"],
                answer=row["answer"],
                task_file_name=row["task_file_name"],
                task_file=row["task_file"].decode("ascii"),
                n_events=row["n_events"],
                events_s=row["events_s"],
                indicator=row["indicator"],
                cell_snr=row["cell_snr"],
                cheap_solved=row["cheap_solved"],
            )
            yield CalciumSpikeTask(data, config.task)
