"""lung-nodule-list taskset (Verifiers v1).

Verifiable single-turn tasks on low-dose chest CT: one CT volume (NLST with NLST501 reads, or LIDC-IDRI), given as the
data file ``ct.npz`` (int16 Hounsfield units, axis order z, y, x), and the agent lists every non-calcified pulmonary
nodule of 4 to 30 mm that all four radiologists marked, as voxel positions in one JSON object. A row holds the exact
question, the targets, the don't-care zones and the path of the volume in the dataset, so this module plans nothing.

The reward is binary: 1 when every target is matched one-to-one within its radius and every other point lies in a
don't-care zone, else 0 (see ``scoring.py``). Two configs share one patient split: ``tasks`` and ``hard`` (the tasks no
cheap 3D blob detector solves).
"""

from __future__ import annotations

import hashlib
import io
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf
from pydantic import BaseModel, model_validator

from .scoring import MAX_POINTS, Evaluation, score_reply

__all__ = ["NoduleConfig", "NoduleData", "NoduleTask", "NoduleTaskset", "Zone", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/lung-nodule-list"
DATASET_REVISION: str | None = "b1fc3de8a4fe7a385cbc53c90feebc40ca316200"
"""Immutable dataset input; set to the commit of the uploaded release so every evaluation identifies its revision."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled (``scripts/midog-mitosis/sandbox/Dockerfile``), so a
rollout installs nothing. The image holds no data; this taskset reuses midog-mitosis's build of it."""
TASK_FILE = "ct.npz"
"""The one file staged in the working directory: a NumPy ``.npz`` with ``hu`` (int16), ``spacing_mm`` and ``offset``
(the crop's position in the original scan), no pickled objects."""
WORKSPACE_NOTE = (
    "The scan is saved as ct.npz in the working directory (load it with numpy.load). Python 3 has Pillow and NumPy "
    "installed. The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
MEMORY_GB = 8.0
"""3D filters on a float copy of a volume need several GB; the default 2 GB sandbox is too small."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""


class Zone(BaseModel):
    centre_zyx: tuple[float, float, float]
    """Centre in voxels of the task volume."""
    radius_mm: float


class NoduleData(vf.TaskData):
    """One immutable task: where its CT volume lives, the targets and the don't-care zones."""

    row_key: str
    """Source of the volume: ``<source>/<patient>/<SeriesInstanceUID>``."""
    case_id: str
    """The scan; equal to ``row_key``, since every scan has one task."""
    source_name: Literal["NLST501", "LIDC-IDRI"]
    """Whose reads the key comes from; never shown. NLST501 reads are four independent blinded reads; LIDC-IDRI final
    reads were made after each reader saw the others' blinded marks."""
    answer: str
    """The JSON object of the expected ``Answer:`` line (target centres rounded to 0.1 voxel)."""
    dataset: str
    revision: str | None
    volume_file: str
    """Path of the task's ``.npz`` inside the dataset (``volumes/<task_id>.npz``). The volumes are 12 to 177 MB, so they
    are fetched at setup instead of being copied into every trace record with the task data."""
    volume_sha256: str
    shape: tuple[int, int, int]
    spacing_mm: tuple[float, float, float]
    targets: list[Zone]
    dont_care: list[Zone]
    det_pass: bool
    """Whether a cheap 3D blob detector's first k candidates pass for some k; never true in the ``hard`` config."""

    @model_validator(mode="after")
    def _targets_in_volume(self) -> NoduleData:
        if not 1 <= len(self.targets) <= MAX_POINTS:
            raise ValueError(f"{self.name}: {len(self.targets)} targets")
        for target in self.targets:
            if not all(0.0 <= c <= n - 1 for c, n in zip(target.centre_zyx, self.shape, strict=True)):
                raise ValueError(f"{self.name}: target {target.centre_zyx} is outside the {self.shape} volume")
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


def volume_bytes(data: NoduleData) -> bytes:
    """The task's ``.npz``, read from a local build or the Hub (cached by ``huggingface_hub``), checksum verified."""
    root = Path(data.dataset).expanduser()
    if root.is_dir():
        content = (root / data.volume_file).read_bytes()
    else:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(data.dataset, data.volume_file, repo_type="dataset", revision=data.revision)
        content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != data.volume_sha256:
        raise ValueError(f"{data.name}: {data.volume_file} does not match its SHA-256")
    return content


def volume_is_valid(content: bytes, shape: tuple[int, int, int]) -> bool:
    """The bytes are an ``.npz`` whose ``hu`` is an int16 array of ``shape``, loadable without pickle."""
    import numpy as np

    try:
        arrays = np.load(io.BytesIO(content), allow_pickle=False)
        hu = arrays["hu"]
    except (ValueError, KeyError, OSError):
        return False
    return hu.dtype == np.int16 and hu.shape == tuple(shape)


class NoduleTask(vf.Task[NoduleData]):
    NEEDS_CONTAINER = True

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        await runtime.write(TASK_FILE, volume_bytes(self.data))

    @property
    def key(self) -> str:
        return self.data.row_key

    def evaluate(self, reply: str) -> Evaluation:
        data = self.data
        targets = [(t.centre_zyx, t.radius_mm) for t in data.targets]
        zones = [(z.centre_zyx, z.radius_mm) for z in data.dont_care]
        return score_reply(reply, targets, zones, data.spacing_mm)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if every target is matched and every other point lies in a don't-care zone, else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def nodule_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether it parsed, points, targets, matched targets, recall, penalised points."""
        return {f"nodules/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks; the empty answer earns none; the prompt is text
        only; setup staged the stored volume, which loads without pickle."""
        parts = self.data.prompt[0].content
        text_only = len(parts) == 2 and all(isinstance(p, vf.TextContentPart) for p in parts)
        content = volume_bytes(self.data)
        staged = await runtime.read(TASK_FILE) == content
        gold = self.evaluate(self.gold_reply()).reward == 1.0
        empty = self.evaluate('Answer: {"nodules": []}').reward == 0.0
        return gold and empty and text_only and staged and volume_is_valid(content, self.data.shape)


class NoduleConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by ``generators/lung-nodule-list/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to the pinned release."""
    config: Literal["tasks", "hard"] = "tasks"
    """``tasks`` holds every scan; ``hard`` only those no cheap detector solves (same split membership)."""
    split: Literal["train", "validation", "test"] = "test"
    """Patient-disjoint split, made within each source."""
    source: Literal["all", "NLST501", "LIDC-IDRI"] = "all"
    """Keep only the scans of one source: NLST501 keys come from four blinded independent reads, LIDC-IDRI keys from
    reads made after an unblinded review."""


class NoduleTaskset(vf.Taskset[NoduleTask, NoduleConfig]):
    def load(self) -> Iterator[NoduleTask]:
        from datasets import Dataset, load_dataset

        config = self.config
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / config.config).glob(f"{config.split}-*.parquet"))
            if not files:
                raise FileNotFoundError(f"no {config.split}-*.parquet under {root / config.config}")
            dataset = Dataset.from_parquet(files)
            source = str(root.resolve())
        else:
            dataset = load_dataset(config.dataset, config.config, split=config.split, revision=config.revision)
            source = config.dataset
        dataset = dataset.sort("rank")
        for idx, row in enumerate(dataset.to_list()):
            if config.source != "all" and row["source_name"] != config.source:
                continue
            message = vf.UserMessage(
                content=[vf.TextContentPart(text=row["question"]), vf.TextContentPart(text=WORKSPACE_NOTE)]
            )
            data = NoduleData(
                idx=idx,
                name=row["task_id"],
                image=SANDBOX_IMAGE,
                network=vf.NetworkPolicyConfig(allow=[], block=["*"]),
                resources=vf.TaskResources(memory=MEMORY_GB),
                timeout=TIMEOUT,
                prompt=[message],
                row_key=row["source_id"],
                case_id=row["case_id"],
                source_name=row["source_name"],
                answer=row["answer"],
                dataset=source,
                revision=None if root.is_dir() else config.revision,
                volume_file=row["volume_file"],
                volume_sha256=row["volume_sha256"],
                shape=tuple(row["shape"]),
                spacing_mm=tuple(row["spacing_mm"]),
                targets=[Zone(centre_zyx=t["centre_zyx"], radius_mm=t["radius_mm"]) for t in row["targets"]],
                dont_care=[Zone(centre_zyx=z["centre_zyx"], radius_mm=z["radius_mm"]) for z in row["dont_care"]],
                det_pass=row["det_pass"],
            )
            yield NoduleTask(data, config.task)
