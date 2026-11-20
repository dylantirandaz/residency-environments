"""patchseq-spike-times taskset (Verifiers v1).

Verifiable single-turn vision tasks on the mouse motor cortex Patch-seq recordings of Scala et al. 2021 (DANDI 000008,
CC BY 4.0): one image of one whole-cell current-clamp sweep, and the agent lists the time of every action-potential
peak in ms on the plot's time axis. The tasks are frozen in the dataset's one config, ``tasks``. A row holds the image
shown, the exact question and the expected answer, so this module plans nothing.

The answer space is open (a list of times) and the reward is binary: 1 only if the list has as many times as the key
and, after sorting both, every listed time lies within 3 ms of its key spike (see ``scoring.py``).
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator

from .scoring import Evaluation, score_spikes

__all__ = ["PatchseqSpikeConfig", "PatchseqSpikeData", "PatchseqSpikeTask", "PatchseqSpikeTaskset", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/patchseq-spike-times"
DATASET_REVISION: str | None = None
"""Immutable dataset input; every evaluation must identify its dataset revision. Set this to the commit of the uploaded
release. ``None`` loads the repo's default branch."""
CONFIG = "tasks"
"""The dataset's only config. There is no ``hard`` config: a short pixel script solves every task."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""The midog-mitosis sandbox: Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled
(``scripts/midog-mitosis/sandbox/Dockerfile``), so a rollout installs nothing. Prime image references take a tag, not a
digest, and a tag can be pushed again; midog-mitosis records the registry build behind ``0.8.0``: image
``zmex6nh1qoljeb1kgxinfhdc``, build ``w24lzpop0w7jt9l4jtd0izi7``, pushed 2026-10-05."""
WORKSPACE_NOTE = (
    "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. "
    "The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""


class PatchseqSpikeData(vf.TaskData):
    """One immutable task: an image of one sweep and the peak time of every action potential in it."""

    row_key: str
    """Source of the image: ``<cell id>/<sweep name>``, for example ``20180208_sample_2/CurrentClampSeries024``."""
    case_id: str
    """The neuron (cell id). Several tasks come from one neuron, so pass rates are clustered by it."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset."""
    width: int
    height: int
    n_spikes: int
    """Number of action potentials in the sweep."""
    spike_ms: list[float] = Field(min_length=1)
    """The key: the peak time of each action potential, in ms on the plot's time axis."""

    @model_validator(mode="after")
    def _one_time_per_spike(self) -> PatchseqSpikeData:
        if self.n_spikes != len(self.spike_ms):
            raise ValueError(f"{self.name}: {self.n_spikes} spikes but {len(self.spike_ms)} times")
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


class PatchseqSpikeTask(vf.Task[PatchseqSpikeData]):
    NEEDS_CONTAINER = True

    def image_bytes(self) -> bytes:
        """The JPEG shown to the model, decoded from the prompt's data URL."""
        url = next(p.image_url.url for p in self.data.prompt[0].content if isinstance(p, vf.ImageUrlContentPart))
        return base64.b64decode(url.partition(",")[2])

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        await runtime.write("image.jpg", self.image_bytes())

    @property
    def key(self) -> str:
        return self.data.row_key

    def evaluate(self, reply: str) -> Evaluation:
        return score_spikes(reply, self.data.spike_ms)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if the listed times and the key spikes pair one-to-one within 3 ms, none missing and none extra, else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def spike_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether the reply parsed, whether the count matched, times listed, spikes in the
        key, the largest error when the count matched, and the F1 of a one-to-one matching within 3 ms."""
        return {f"spikes/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks; the prompt carries a JPEG; setup staged that JPEG."""
        urls = [p.image_url.url for p in self.data.prompt[0].content if isinstance(p, vf.ImageUrlContentPart)]
        has_jpeg = len(urls) == 1 and urls[0].startswith("data:image/jpeg;base64,/9j/")
        staged = await runtime.read("image.jpg") == self.image_bytes()
        return self.evaluate(self.gold_reply()).reward == 1.0 and has_jpeg and staged


class PatchseqSpikeConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by ``generators/patchseq-spike-times/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to ``DATASET_REVISION``."""
    split: Literal["train", "validation", "test"] = "test"
    """Split by mouse: no mouse, and so no neuron, is in two splits. ``test`` is the benchmark."""


def data_url(image: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(image).decode()


class PatchseqSpikeTaskset(vf.Taskset[PatchseqSpikeTask, PatchseqSpikeConfig]):
    def load(self) -> Iterator[PatchseqSpikeTask]:
        from datasets import Dataset, Image, load_dataset

        config = self.config
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / CONFIG).glob(f"{config.split}-*.parquet"))
            dataset = Dataset.from_parquet(files)
        else:
            dataset = load_dataset(config.dataset, CONFIG, split=config.split, revision=config.revision)
        dataset = dataset.sort("rank")
        rows = dataset.select_columns([c for c in dataset.column_names if c != "image"]).to_list()
        images = dataset.select_columns(["image"]).cast_column("image", Image(decode=False))
        for idx, row in enumerate(rows):
            message = vf.UserMessage(
                content=[
                    vf.ImageUrlContentPart(image_url=vf.ImageUrlSource(url=data_url(images[idx]["image"]["bytes"]))),
                    vf.TextContentPart(text=row["question"]),
                    vf.TextContentPart(text=WORKSPACE_NOTE),
                ]
            )
            data = PatchseqSpikeData(
                idx=idx,
                name=row["task_id"],
                image=SANDBOX_IMAGE,
                network_allow=[],
                timeout=TIMEOUT,
                prompt=[message],
                row_key=row["source_id"],
                case_id=row["case_id"],
                answer=row["answer"],
                width=row["width"],
                height=row["height"],
                n_spikes=row["n_spikes"],
                spike_ms=row["spike_ms"],
            )
            yield PatchseqSpikeTask(data, config.task)
