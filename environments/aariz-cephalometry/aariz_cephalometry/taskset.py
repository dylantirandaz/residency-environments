"""aariz-cephalometry taskset (Verifiers v1).

Verifiable single-turn vision tasks on Aariz (Sci Data 2025, CC BY 4.0): one lateral cephalometric radiograph, and the
agent gives the pixel position of all 29 Aariz landmarks (15 skeletal, 8 dental, 6 soft tissue) as one JSON object.
Two configs share the same tasks and splits and differ only in the pass threshold: ``tasks`` (at least 22 of the 29
landmarks within tolerance) and ``strict`` (all 29). A row holds the image shown, the exact question, the key and the
tolerances, so this module plans nothing.

The reward is binary: 1 when enough landmarks lie within their tolerance (3 to 5 mm, converted with the pixel size the
prompt states) of the key, the mean of the junior and senior orthodontists' markings, else 0 (see ``scoring.py``).
"""

from __future__ import annotations

import base64
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, model_validator

from .scoring import K_REQUIRED, SYMBOLS, Evaluation, score_landmarks

__all__ = ["AarizConfig", "AarizData", "AarizTask", "AarizTaskset", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/aariz-cephalometry"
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
DATA_CONFIG = "tasks"
"""Both configs read the parquet files of the dataset's ``tasks`` directory; the config only sets the threshold."""


class AarizData(vf.TaskData):
    """One immutable task: a cephalogram, the key position of each of the 29 landmarks and their tolerances."""

    row_key: str
    """Source of the image: the Aariz cephalogram id (one image per patient)."""
    case_id: str
    """The patient; equal to ``row_key``, since every patient has one image."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset (the key rounded to 0.1 px)."""
    width: int
    height: int
    device: str
    """The X-ray unit named in the Aariz device table; never shown to the agent."""
    pixel_size_mm: float
    """mm per task-image pixel, as the prompt states it and the scorer uses it."""
    pixel_size_source: Literal["stated", "anatomy"]
    """``stated``: the Aariz device table; ``anatomy``: a device-level correction (see the dataset card)."""
    key_px: list[tuple[float, float]] = Field(min_length=len(SYMBOLS), max_length=len(SYMBOLS))
    """Key position of each landmark in task-image pixels, in ``scoring.SYMBOLS`` order."""
    tolerance_mm: list[float] = Field(min_length=len(SYMBOLS), max_length=len(SYMBOLS))
    """Tolerance of each landmark in mm, in ``scoring.SYMBOLS`` order."""
    k_required: int
    """Landmarks that must lie within tolerance for reward 1: 22 in ``tasks``, 29 in ``strict``."""

    @model_validator(mode="after")
    def _keys_on_image(self) -> AarizData:
        for symbol, (x, y) in zip(SYMBOLS, self.key_px, strict=True):
            if not (0.0 <= x < self.width and 0.0 <= y < self.height):
                raise ValueError(
                    f"{self.name}: key {symbol} at ({x}, {y}) is outside the {self.width} x {self.height} image"
                )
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


class AarizTask(vf.Task[AarizData]):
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
        return score_landmarks(reply, data.key_px, data.tolerance_mm, data.pixel_size_mm, data.k_required)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if at least ``k_required`` of the 29 landmarks lie within their tolerance of the key, else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def landmark_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether it parsed, usable landmarks, landmarks within tolerance (all and per
        group) and the mean error in mm."""
        return {f"landmarks/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks with all 29 landmarks within tolerance; the prompt
        carries a JPEG; setup staged that JPEG."""
        urls = [p.image_url.url for p in self.data.prompt[0].content if isinstance(p, vf.ImageUrlContentPart)]
        has_jpeg = len(urls) == 1 and urls[0].startswith("data:image/jpeg;base64,/9j/")
        staged = await runtime.read("image.jpg") == self.image_bytes()
        gold = self.evaluate(self.gold_reply())
        return gold.reward == 1.0 and gold.metrics["n_within"] == len(SYMBOLS) and has_jpeg and staged


class AarizConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by
    ``generators/aariz-cephalometry/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to the pinned release."""
    config: Literal["tasks", "strict"] = "tasks"
    """``tasks`` passes at 22 of 29 landmarks within tolerance; ``strict`` needs all 29 (same tasks and splits)."""
    split: Literal["train", "validation", "test"] = "test"
    """The official Aariz split with copies of one radiograph removed, so no radiograph is in two splits."""


def data_url(image: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(image).decode()


class AarizTaskset(vf.Taskset[AarizTask, AarizConfig]):
    def load(self) -> Iterator[AarizTask]:
        from datasets import Dataset, Image, load_dataset

        config = self.config
        k_required = K_REQUIRED[config.config]
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / DATA_CONFIG).glob(f"{config.split}-*.parquet"))
            dataset = Dataset.from_parquet(files)
        else:
            dataset = load_dataset(config.dataset, config.config, split=config.split, revision=config.revision)
        dataset = dataset.sort("rank")
        rows = dataset.select_columns([c for c in dataset.column_names if c != "image"]).to_list()
        images = dataset.select_columns(["image"]).cast_column("image", Image(decode=False))
        for idx, row in enumerate(rows):
            if list(row["symbols"]) != list(SYMBOLS) or row[f"k_required_{config.config}"] != k_required:
                raise ValueError(f"{row['task_id']}: landmark order or k_required differs from scoring.py")
            message = vf.UserMessage(
                content=[
                    vf.ImageUrlContentPart(image_url=vf.ImageUrlSource(url=data_url(images[idx]["image"]["bytes"]))),
                    vf.TextContentPart(text=row["question"]),
                    vf.TextContentPart(text=WORKSPACE_NOTE),
                ]
            )
            data = AarizData(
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
                device=row["device"],
                pixel_size_mm=row["pixel_size_mm"],
                pixel_size_source=row["pixel_size_source"],
                key_px=[tuple(point) for point in row["key_px"]],
                tolerance_mm=list(row["tolerance_mm"]),
                k_required=k_required,
            )
            yield AarizTask(data, config.task)
