"""autopet-lesion-points taskset (Verifiers v1).

Verifiable single-turn vision tasks on TCIA FDG-PET-CT-Lesions (defaced release, CC BY 4.0): one maximum-intensity
projection (MIP) of a whole-body FDG PET scan, on which the agent marks the centre of every lesion the physicians
segmented as malignant. The tasks are frozen in two configs of the dataset: ``tasks``, every clean view that no fixed
set of points passes, and ``hard``, the subset that none of four cheap pixel detectors solves among its five best
settings. A row holds the image shown, the exact question, the expected answer and each target's projected mask, so this
module plans nothing.

The reward is binary: 1 if the answered points and the lesion targets match one-to-one, none missing and none extra
(see ``scoring.py``).
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import BaseModel, model_validator

from .scoring import Evaluation, score_reply

__all__ = ["AutopetConfig", "AutopetData", "AutopetTask", "AutopetTaskset", "Target", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/autopet-lesion-points"
DATASET_REVISION: str | None = None
"""Immutable dataset input; set to the commit of the uploaded release so every evaluation identifies its revision."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled (``scripts/midog-mitosis/sandbox/Dockerfile``), so a
rollout installs nothing. The image holds no data; this taskset reuses midog-mitosis's build of it."""
WORKSPACE_NOTE = (
    "The image is also saved as image.jpg in the working directory. Python 3 has Pillow and NumPy installed. "
    "The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""


class Target(BaseModel):
    """One lesion target: the projection of one or more segmented lesions that overlap, touch or lie within about 6 mm of each other in the image."""

    centroid_px: tuple[float, float]
    """Centroid of the projected mask in image pixels (x, y)."""
    runs: list[tuple[int, int, int]]
    """The mask as runs of image pixels: (row, first column, last column), both ends included."""


class AutopetData(vf.TaskData):
    """One immutable task: a PET projection and the targets the physicians' lesion masks give on it."""

    row_key: str
    """Source of the image: ``<StudyInstanceUID>:<angle>``, one view of one study."""
    case_id: str
    """The study (several train tasks can show one study from different angles)."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset (target centroids on the 0-1000 canvas)."""
    width: int
    height: int
    mm_per_px: float
    """Pixel size in millimetres; the scorer measures its 10 mm and 15 mm tolerances with it."""
    angle_deg: int
    """The view: 0 is the front, 90 a view from the patient's left. Validation and test are all 0."""
    targets: list[Target]
    det_top5_hit: bool
    """Whether any of the four detector families solves this task among its five best settings; never true in the
    ``hard`` config."""

    @model_validator(mode="after")
    def _targets_on_image(self) -> AutopetData:
        if not self.targets:
            raise ValueError(f"{self.name}: no target")
        for target in self.targets:
            x, y = target.centroid_px
            if not (0 <= x <= self.width and 0 <= y <= self.height):
                raise ValueError(f"{self.name}: target centroid {target.centroid_px} is off the image")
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


class AutopetTask(vf.Task[AutopetData]):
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
        data = self.data
        targets = [target.model_dump() for target in data.targets]
        return score_reply(reply, targets, data.width, data.height, data.mm_per_px)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if the answered points and the lesion targets match one-to-one, none missing and none extra, else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def lesion_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether the reply parsed, the number of points and targets, F1, precision and
        recall of the one-to-one matching."""
        return {f"lesion/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks; the prompt carries a JPEG; setup staged that
        JPEG."""
        urls = [p.image_url.url for p in self.data.prompt[0].content if isinstance(p, vf.ImageUrlContentPart)]
        has_jpeg = len(urls) == 1 and urls[0].startswith("data:image/jpeg;base64,/9j/")
        staged = await runtime.read("image.jpg") == self.image_bytes()
        return self.evaluate(self.gold_reply()).reward == 1.0 and has_jpeg and staged


class AutopetConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by
    ``generators/autopet-lesion-points/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to the pinned release."""
    config: Literal["tasks", "hard"] = "tasks"
    """``tasks`` holds every clean view; ``hard`` only those no cheap detector solves (same split membership)."""
    split: Literal["train", "validation", "test"] = "test"
    """Patient-disjoint split; train adds views at other angles, validation and test hold the front view of each
    study."""


def data_url(image: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(image).decode()


class AutopetTaskset(vf.Taskset[AutopetTask, AutopetConfig]):
    def load(self) -> Iterator[AutopetTask]:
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
        wanted = ["task_id", "source_id", "case_id", "question", "answer", "width", "height", "mm_per_px"]
        wanted += ["angle_deg", "lesions", "det_top5_hit"]
        rows = dataset.select_columns(wanted).to_list()
        images = dataset.select_columns(["image"]).cast_column("image", Image(decode=False))
        for idx, row in enumerate(rows):
            message = vf.UserMessage(
                content=[
                    vf.ImageUrlContentPart(image_url=vf.ImageUrlSource(url=data_url(images[idx]["image"]["bytes"]))),
                    vf.TextContentPart(text=row["question"]),
                    vf.TextContentPart(text=WORKSPACE_NOTE),
                ]
            )
            data = AutopetData(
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
                mm_per_px=row["mm_per_px"],
                angle_deg=row["angle_deg"],
                targets=[Target(centroid_px=lesion["centroid_px"], runs=lesion["runs"]) for lesion in row["lesions"]],
                det_top5_hit=row["det_top5_hit"],
            )
            yield AutopetTask(data, config.task)
