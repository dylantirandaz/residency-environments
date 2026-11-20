"""covid-lesion-box taskset (Verifiers v1).

Verifiable single-turn vision tasks on COVID-19-20 (CT CC BY 4.0, masks CC0): one axial chest CT slice in a lung window
from a patient with COVID-19, and the agent boxes the largest lung lesion. The tasks are frozen in two configs of the
dataset: ``tasks``, every clean slice that no blind or prior box passes, and ``hard``, the subset that none of three
cheap lesion detectors boxes among its top five boxes. A row holds the image shown, the exact question and the expected
answer, so this module plans nothing.

The reward is binary: 1 if the answered box overlaps the box of the largest lesion component with an intersection over
union of at least 0.5, else 0 (see ``scoring.py``).
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import model_validator

from .scoring import BOX_SCALE, Evaluation, score_box

__all__ = ["CovidBoxConfig", "CovidBoxData", "CovidBoxTask", "CovidBoxTaskset", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/covid-lesion-box"
DATASET_REVISION: str | None = None
"""Immutable dataset input; set to the commit of the uploaded release so every evaluation identifies its revision."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled (``scripts/midog-mitosis/sandbox/Dockerfile``), so a rollout
installs nothing. The image holds no data; this taskset reuses midog-mitosis's build of it."""
WORKSPACE_NOTE = (
    "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. "
    "The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""


class CovidBoxData(vf.TaskData):
    """One immutable task: a CT slice and the box of the largest lesion component on it."""

    row_key: str
    """Source of the image: ``<volume id>:<slice index>``, one axial slice of one COVID-19-20 volume."""
    case_id: str
    """The patient; several tasks can come from one patient (different slices at least 15 mm apart)."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset (the key box)."""
    width: int
    height: int
    box: tuple[float, float, float, float]
    """The key on the 0-1000 canvas: ``(x0, y0, x1, y1)`` of the largest lesion component, rounded outward."""
    det_top5_hit: bool
    """Whether any of the three cheap detectors boxes the key (IoU at least 0.5) among its top five boxes; never true in
    the ``hard`` config."""

    @model_validator(mode="after")
    def _box_on_canvas(self) -> CovidBoxData:
        x0, y0, x1, y1 = self.box
        if not (0.0 <= x0 < x1 <= BOX_SCALE and 0.0 <= y0 < y1 <= BOX_SCALE):
            raise ValueError(f"{self.name}: key {self.box} is not a box on the 0-{BOX_SCALE:g} canvas")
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


class CovidBoxTask(vf.Task[CovidBoxData]):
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
        return score_box(reply, self.data.box)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if the answered box overlaps the key box with IoU at least 0.5, else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def box_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether the reply parsed and the IoU with the key box."""
        return {f"box/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks; the prompt carries a JPEG; setup staged that JPEG."""
        urls = [p.image_url.url for p in self.data.prompt[0].content if isinstance(p, vf.ImageUrlContentPart)]
        has_jpeg = len(urls) == 1 and urls[0].startswith("data:image/jpeg;base64,/9j/")
        staged = await runtime.read("image.jpg") == self.image_bytes()
        return self.evaluate(self.gold_reply()).reward == 1.0 and has_jpeg and staged


class CovidBoxConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by ``generators/covid-lesion-box/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to the pinned release."""
    config: Literal["tasks", "hard"] = "tasks"
    """``tasks`` holds every clean case; ``hard`` only those no cheap detector boxes at top-5 (same split membership)."""
    split: Literal["train", "validation", "test"] = "test"
    """Patient-disjoint split; a patient can give several tasks, all in one split."""


def data_url(image: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(image).decode()


class CovidBoxTaskset(vf.Taskset[CovidBoxTask, CovidBoxConfig]):
    def load(self) -> Iterator[CovidBoxTask]:
        from datasets import Dataset, Image, load_dataset

        config = self.config
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / config.config).glob(f"{config.split}-*.parquet"))
            dataset = Dataset.from_parquet(files)
        else:
            dataset = load_dataset(config.dataset, config.config, split=config.split, revision=config.revision)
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
            data = CovidBoxData(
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
                box=tuple(row["box_px"]),
                det_top5_hit=row["det_top5_hit"],
            )
            yield CovidBoxTask(data, config.task)
