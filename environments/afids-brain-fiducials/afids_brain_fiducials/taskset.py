"""afids-brain-fiducials taskset (Verifiers v1).

Verifiable single-turn tasks on two open AFIDs datasets (OpenNeuro ds004471 and ds004470; CC BY 4.0): one T1-weighted
brain MRI volume, given as the data file ``brain_t1.npy`` (uint8, 150 x 200 x 160 voxels of 1 mm), and the agent gives
the voxel position of all 32 AFIDs anatomical fiducials as one JSON object. A row holds the file, the exact question,
the key and the tolerances, so this module plans nothing.

This is an evaluation set: only 72 subjects with AFIDs annotations have openly redistributable images, so every task is
in the ``test`` split and there is no train or validation split. There is one config, ``strict``: the reward is 1 only
when all 32 fiducials lie within their tolerance (3 to 7.5 mm) of the key, the mean of 3 or 5 trained raters'
placements, else 0 (see ``scoring.py``).
"""

from __future__ import annotations

import base64
import hashlib
import io
import zlib
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import Field, field_validator, model_validator

from .scoring import FIDUCIALS, K_REQUIRED, Evaluation, score_fiducials

__all__ = ["AfidsConfig", "AfidsData", "AfidsTask", "AfidsTaskset", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/afids-brain-fiducials"
DATASET_REVISION: str | None = None
"""Immutable dataset input; set to the commit of the uploaded release so every evaluation identifies its revision."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled (``scripts/midog-mitosis/sandbox/Dockerfile``), so a
rollout installs nothing. The image holds no data; this taskset reuses midog-mitosis's build of it."""
TASK_FILE = "brain_t1.npy"
"""The one file staged in the working directory: a NumPy ``.npy`` array (uint8, no pickled objects)."""
VOLUME_SHAPE = (150, 200, 160)
"""Shape of every task volume: axis 0 to the patient's right, axis 1 anterior, axis 2 superior; 1 mm voxels."""
WORKSPACE_NOTE = (
    "The volume is saved as brain_t1.npy in the working directory (load it with numpy.load). Python 3 has Pillow and "
    "NumPy installed. The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""
DATA_DIR = "tasks"
"""The dataset directory that holds the parquet files; the dataset card maps the config name ``strict`` to it."""
SPLIT = "test"
EVAL_ONLY = (
    "afids-brain-fiducials is an evaluation set: all of its tasks are in the 'test' split, and there is no train or "
    "validation split (only 72 subjects with AFIDs annotations have openly redistributable images)."
)


class AfidsData(vf.TaskData):
    """One immutable task: a brain MRI volume, the key position of each of the 32 fiducials and their tolerances."""

    row_key: str
    """Source of the volume: ``<OpenNeuro dataset>/sub-<subject>``, for example ``ds004470/sub-C007``."""
    case_id: str
    """The subject; equal to ``row_key``, since every subject has one task."""
    source_name: Literal["LHSCPD", "SNSX"]
    """The source dataset: LHSCPD (ds004471, 1.5 T, 5 raters) or SNSX (ds004470, 7 T, 3 raters); never shown."""
    n_raters: int
    """How many raters' placements the key averages (5 for LHSCPD, 3 for SNSX); the prompt states it."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset (the key rounded to 0.1 voxel)."""
    task_file_zb64: str
    """The bytes of ``brain_t1.npy``, compressed with zlib and encoded in base64, kept as text so the task data
    survives a JSON round trip unchanged. The framework copies the task data into every trace record; compression
    makes each copy 3.9 MB on average instead of 6.4 MB."""
    task_file_sha256: str
    """SHA-256 of the uncompressed ``brain_t1.npy`` bytes, as stored in the dataset."""
    key_ijk: list[tuple[float, float, float]] = Field(min_length=len(FIDUCIALS), max_length=len(FIDUCIALS))
    """Key position of each fiducial in voxels of the task volume, in ``scoring.FIDUCIALS`` order."""
    tolerance_mm: list[float] = Field(min_length=len(FIDUCIALS), max_length=len(FIDUCIALS))
    """Tolerance of each fiducial in mm (= voxels), in ``scoring.FIDUCIALS`` order."""
    k_required: int
    """Fiducials that must lie within tolerance for reward 1: 32 in ``strict``."""
    key_differs_from_rater_mean: list[str] = Field(default_factory=list)
    """Fiducials where the released key leaves out an outlier rater placement (3 SNSX subjects); usually empty."""

    @model_validator(mode="after")
    def _keys_in_volume(self) -> AfidsData:
        for name, point in zip(FIDUCIALS, self.key_ijk, strict=True):
            if not all(0.0 <= c <= n - 1 for c, n in zip(point, VOLUME_SHAPE, strict=True)):
                raise ValueError(f"{self.name}: key {name} at {point} is outside the {VOLUME_SHAPE} volume")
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


def volume_is_valid(content: bytes) -> bool:
    """The bytes are a plain ``.npy`` file of a uint8 array of ``VOLUME_SHAPE`` that loads without pickle."""
    import numpy as np

    try:
        array = np.load(io.BytesIO(content), allow_pickle=False)
    except ValueError:
        return False
    return array.dtype == np.uint8 and array.shape == VOLUME_SHAPE


class AfidsTask(vf.Task[AfidsData]):
    NEEDS_CONTAINER = True

    def file_bytes(self) -> bytes:
        """The bytes of ``brain_t1.npy``, exactly as stored in the dataset."""
        return zlib.decompress(base64.b64decode(self.data.task_file_zb64))

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        await runtime.write(TASK_FILE, self.file_bytes())

    @property
    def key(self) -> str:
        return self.data.row_key

    def evaluate(self, reply: str) -> Evaluation:
        data = self.data
        return score_fiducials(reply, data.key_ijk, data.tolerance_mm, data.k_required)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if all 32 fiducials lie within their tolerance of the key, else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def fiducial_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether it parsed, usable fiducials, fiducials within tolerance (all and the 10
        midline ones) and the mean error in mm."""
        return {f"fiducials/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks with all 32 fiducials within tolerance; the prompt is
        text only; setup staged the stored file, which is a uint8 volume that loads without pickle."""
        parts = self.data.prompt[0].content
        text_only = len(parts) == 2 and all(isinstance(p, vf.TextContentPart) for p in parts)
        content = self.file_bytes()
        intact = hashlib.sha256(content).hexdigest() == self.data.task_file_sha256 and volume_is_valid(content)
        staged = await runtime.read(TASK_FILE) == content
        gold = self.evaluate(self.gold_reply())
        return gold.reward == 1.0 and gold.metrics["n_within"] == len(FIDUCIALS) and text_only and intact and staged


class AfidsConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by
    ``generators/afids-brain-fiducials/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to the pinned release."""
    config: Literal["strict"] = "strict"
    """The pass rule: ``strict`` needs all 32 fiducials within tolerance. No lower threshold is offered: at every k
    below 32 a shape prior placed on the case's true fiducial centroid passes more than 5% of cases."""
    split: Literal["test"] = SPLIT
    """The only split: this is an evaluation set (all tasks are in ``test``)."""

    @field_validator("split", mode="before")
    @classmethod
    def _eval_only(cls, value: object) -> object:
        if value != SPLIT:
            raise ValueError(f"split {value!r} does not exist. {EVAL_ONLY}")
        return value


class AfidsTaskset(vf.Taskset[AfidsTask, AfidsConfig]):
    def load(self) -> Iterator[AfidsTask]:
        from datasets import Dataset, load_dataset

        config = self.config
        k_required = K_REQUIRED[config.config]
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / DATA_DIR).glob(f"{config.split}-*.parquet"))
            if not files:
                raise FileNotFoundError(f"no {config.split}-*.parquet under {root / DATA_DIR}. {EVAL_ONLY}")
            dataset = Dataset.from_parquet(files)
        else:
            dataset = load_dataset(config.dataset, config.config, split=config.split, revision=config.revision)
        dataset = dataset.sort("rank")
        for idx, row in enumerate(dataset.to_list()):
            if list(row["fiducials"]) != list(FIDUCIALS) or row[f"k_required_{config.config}"] != k_required:
                raise ValueError(f"{row['task_id']}: fiducial order or k_required differs from scoring.py")
            if row["task_file_name"] != TASK_FILE or tuple(row["shape"]) != VOLUME_SHAPE:
                raise ValueError(f"{row['task_id']}: task file {row['task_file_name']!r} of shape {row['shape']}")
            message = vf.UserMessage(
                content=[vf.TextContentPart(text=row["question"]), vf.TextContentPart(text=WORKSPACE_NOTE)]
            )
            data = AfidsData(
                idx=idx,
                name=row["task_id"],
                image=SANDBOX_IMAGE,
                network_allow=[],
                timeout=TIMEOUT,
                prompt=[message],
                row_key=row["source_id"],
                case_id=row["case_id"],
                source_name=row["source_name"],
                n_raters=len(row["rater_ids"]),
                answer=row["answer"],
                task_file_zb64=base64.b64encode(zlib.compress(row["task_file"], 6)).decode("ascii"),
                task_file_sha256=row["task_file_sha256"],
                key_ijk=[tuple(point) for point in row["key_ijk"]],
                tolerance_mm=list(row["tolerance_mm"]),
                k_required=k_required,
                key_differs_from_rater_mean=list(row["key_differs_from_rater_mean"]),
            )
            yield AfidsTask(data, config.task)
