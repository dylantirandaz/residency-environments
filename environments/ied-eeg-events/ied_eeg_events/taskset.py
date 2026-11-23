"""ied-eeg-events taskset (Verifiers v1).

Verifiable single-turn EEG reading tasks on vEpiSet (Lin et al. 2025, figshare 28069568 version 2; CC BY 4.0): one
60 s window of clinical scalp EEG from a patient evaluated for epilepsy, given as the data file ``eeg.npy`` with
``channels.txt`` and a plot of the window, ``overview.png``. The agent lists the time of every interictal epileptiform
discharge in seconds from the window start. The key is the set of discharges the source's experts marked. A row holds
the files, the exact question and the expected answer, so this module plans nothing.

The answer space is open (a list of times) and the reward is binary. The dataset has one set of rows (its ``tasks``
config) and the taskset two pass rules over it: ``tasks`` passes when the listed times and the key pair one-to-one
within 0.2 s with F1 >= 0.8, and ``strict`` when every mark is paired and at most max(1, k // 4) listed times are left
unpaired for k marks (see ``scoring.py``). The prompt states the rule of the configured config.
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, field_validator, model_validator

from .scoring import Evaluation, Rule, score_events

__all__ = ["IedConfig", "IedData", "IedTask", "IedTaskset", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/ied-eeg-events"
DATASET_REVISION: str | None = None
"""Immutable dataset input; every evaluation must identify its dataset revision. Set this to the commit of the uploaded
release. ``None`` loads the repo's default branch."""
DATASET_CONFIG = "tasks"
"""The dataset's only config. Both pass rules (``IedConfig.config``) score these rows; there is no ``hard`` config, and
each row carries the cheap-detector flags for both rules instead."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""The midog-mitosis sandbox: Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled
(``scripts/midog-mitosis/sandbox/Dockerfile``), so a rollout installs nothing. Prime image references take a tag, not a
digest, and a tag can be pushed again; midog-mitosis records the registry build behind ``0.8.0``: image
``zmex6nh1qoljeb1kgxinfhdc``, build ``w24lzpop0w7jt9l4jtd0izi7``, pushed 2026-10-05."""
WORKSPACE_NOTE = (
    "eeg.npy, channels.txt and overview.png are saved in the working directory. Python 3 has Pillow and NumPy "
    "installed. The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
RULE_NOTES: dict[Rule, str] = {
    "tasks": (
        "A listed time matches a marked discharge when it lies within 0.2 s of it, and each time and each discharge "
        "can be matched only once. The answer passes when the F1 score of the matches is at least 0.8, where F1 is "
        "twice the number of matches divided by the number of listed times plus the number of marked discharges."
    ),
    "strict": (
        "A listed time matches a marked discharge when it lies within 0.2 s of it, and each time and each discharge "
        "can be matched only once. The answer passes when every marked discharge is matched and at most one listed "
        "time is left unmatched, or at most a quarter of the number of marked discharges (rounded down) when that is "
        "more than one."
    ),
}
"""Added to every prompt after the question: the pass rule of the configured rule, as ``scoring.py`` applies it, so the
instructions and the reward agree. The dataset's ``question`` is the same for both rules."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""
CHANNELS_FILE = "channels.txt"
OVERVIEW_FILE = "overview.png"


class IedData(vf.TaskData):
    """One immutable task: a 60 s EEG window, its plot and the time of every marked discharge in it."""

    row_key: str
    """Source of the window: ``<patient>/<window start in s>``, for example ``DA00100W/1250``."""
    case_id: str
    """The patient. Several tasks come from one patient, so pass rates are clustered by it."""
    group_id: str
    """The patient; no patient is in two splits."""
    rule: Rule
    """The pass rule this task is scored by: ``tasks`` (F1 >= 0.8) or ``strict`` (every mark paired, at most
    max(1, k // 4) unpaired times)."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset."""
    task_file_name: str
    """Name of the EEG file staged in the working directory (``eeg.npy``)."""
    task_file_b64: str
    """The EEG file's bytes in base64 (an int16 NumPy array in microvolts, 29 channels by 30,000 samples), kept as text
    so the task data survives a JSON round trip unchanged."""
    channels_txt: str
    """The text of ``channels.txt``: one channel name per line, in row order."""
    overview_png_b64: str
    """The bytes of ``overview.png`` in base64: the 19 bipolar channels of the window, plotted without marks."""
    n_ied: int
    """Number of discharges in the key."""
    ied_times_s: list[float] = Field(min_length=1)
    """The key: the time of each marked discharge, in s from the window start."""
    state: str
    """The source's wake or sleep state over the window; not shown to the agent."""
    cheap_solved: bool
    """True when one of the dataset's three cheap detectors (amplitude, line length, spike detector) passes the task
    under the ``tasks`` rule."""
    cheap_solved_strict: bool
    """The same under the ``strict`` rule."""

    @model_validator(mode="after")
    def _one_time_per_discharge(self) -> IedData:
        if self.n_ied != len(self.ied_times_s):
            raise ValueError(f"{self.name}: {self.n_ied} discharges but {len(self.ied_times_s)} times")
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


class IedTask(vf.Task[IedData]):
    NEEDS_CONTAINER = True

    def files(self) -> dict[str, bytes]:
        """The files staged in the working directory, by name, exactly as stored in the dataset."""
        data = self.data
        return {
            data.task_file_name: base64.b64decode(data.task_file_b64),
            CHANNELS_FILE: data.channels_txt.encode("ascii"),
            OVERVIEW_FILE: base64.b64decode(data.overview_png_b64),
        }

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        for name, content in self.files().items():
            await runtime.write(name, content)

    @property
    def key(self) -> str:
        return self.data.row_key

    def evaluate(self, reply: str) -> Evaluation:
        return score_events(reply, self.data.ied_times_s, self.data.rule)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if the listed times pass the task's rule against the key marks (pairs within 0.2 s; ``tasks``: F1 >= 0.8,
        ``strict``: none missing and at most max(1, k // 4) unpaired times for k marks), else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def event_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether the reply parsed, times listed, marks in the key, listed times left
        unpaired, the F1, precision and recall of a one-to-one pairing within 0.2 s, whether it passes each rule
        (``f1_pass`` for ``tasks``, ``strict_pass`` for ``strict``) and whether it is an exact match (``exact``)."""
        return {f"events/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks; the prompt is text only and states the task's pass
        rule; setup staged the files."""
        parts = self.data.prompt[0].content
        text_only = len(parts) == 3 and all(isinstance(p, vf.TextContentPart) for p in parts)
        text_only = text_only and parts[1].text == RULE_NOTES[self.data.rule] and parts[2].text == WORKSPACE_NOTE
        staged = [await runtime.read(name) == content for name, content in self.files().items()]
        return self.evaluate(self.gold_reply()).reward == 1.0 and text_only and all(staged)


class IedConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by ``generators/ied-eeg-events/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to ``DATASET_REVISION``."""
    config: Rule = "tasks"
    """The pass rule over the same rows: ``tasks`` (F1 >= 0.8 within 0.2 s) is the benchmark; ``strict`` asks for every
    mark with at most max(1, k // 4) unpaired times for k marks. The prompt states the chosen rule."""
    split: Literal["train", "test"] = "test"
    """Split by patient, train and test only (about half the tasks each): no patient is in both. ``test`` is the
    benchmark."""

    @field_validator("split", mode="before")
    @classmethod
    def _known_split(cls, value: object) -> object:
        if value not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test' (this dataset has no {value!r} split)")
        return value


class IedTaskset(vf.Taskset[IedTask, IedConfig]):
    def load(self) -> Iterator[IedTask]:
        from datasets import Dataset, load_dataset

        config = self.config
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / DATASET_CONFIG).glob(f"{config.split}-*.parquet"))
            dataset = Dataset.from_parquet(files)
        else:
            dataset = load_dataset(config.dataset, DATASET_CONFIG, split=config.split, revision=config.revision)
        dataset = dataset.sort("rank")
        for idx, row in enumerate(dataset.to_list()):
            message = vf.UserMessage(
                content=[
                    vf.TextContentPart(text=row["question"]),
                    vf.TextContentPart(text=RULE_NOTES[config.config]),
                    vf.TextContentPart(text=WORKSPACE_NOTE),
                ]
            )
            data = IedData(
                idx=idx,
                name=row["task_id"],
                image=SANDBOX_IMAGE,
                network_allow=[],
                timeout=TIMEOUT,
                prompt=[message],
                row_key=row["source_id"],
                case_id=row["case_id"],
                group_id=row["group_id"],
                rule=config.config,
                answer=row["answer"],
                task_file_name=row["task_file_name"],
                task_file_b64=base64.b64encode(row["task_file"]).decode("ascii"),
                channels_txt=row["channels_txt"],
                overview_png_b64=base64.b64encode(row["overview_png"]).decode("ascii"),
                n_ied=row["n_ied"],
                ied_times_s=row["ied_times_s"],
                state=row["state"],
                cheap_solved=row["cheap_solved"],
                cheap_solved_strict=row["cheap_solved_strict"],
            )
            yield IedTask(data, config.task)
