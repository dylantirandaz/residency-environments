"""peptide-sequencing taskset (Verifiers v1).

Verifiable single-turn tasks on ProteomeTools (PRIDE PXD010595 and PXD021013, CC0): one tandem mass spectrum (MS/MS) of
a chemically synthesised peptide, saved as ``spectrum.mgf``, and the agent gives the peptide's sequence. The tasks are
frozen in two configs of the dataset: ``tasks``, every spectrum that passes the quality and uniqueness rules and that no
blind guess solves, and ``hard``, the peptides of at least 15 residues whose key is not among the five answers of a
cheap de novo program nor of the same program's 20 best paths re-ranked by fragment evidence, plus sparse spectra (a
task's most intense peaks only) and co-isolated spectra (a task's spectrum summed with another peptide's) that both
programs miss. A row holds the file, the exact question and the expected answer, so this module plans nothing.

The answer space is open (any peptide) and the reward is binary: 1 only if the answered sequence equals the synthesised
one with I and L the same (see ``scoring.py``).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import verifiers.v1 as vf

from .scoring import Evaluation, score_sequence

__all__ = ["PeptideConfig", "PeptideData", "PeptideTask", "PeptideTaskset", "final_reply"]

DEFAULT_DATASET = "tirandazdylan/peptide-sequencing"
DATASET_REVISION: str | None = None
"""Immutable dataset input; set to the commit of the uploaded release so every evaluation identifies its revision."""
SANDBOX_IMAGE = "prime/dtirandaz/midog-mitosis-sandbox:0.8.0"
"""Python 3.11 with Pillow 12.3.0 and NumPy 2.4.6 preinstalled (``scripts/midog-mitosis/sandbox/Dockerfile``), so a
rollout installs nothing. The image holds no data; this taskset reuses midog-mitosis's build of it."""
TASK_FILE = "spectrum.mgf"
"""Name of the file setup writes into the sandbox working directory."""
WORKSPACE_NOTE = (
    f"The spectrum is saved as {TASK_FILE} in the working directory. Python 3 has Pillow and NumPy installed. "
    "The sandbox has no network."
)
"""Added to every prompt: what the sandbox holds, nothing about how to use it."""
TIMEOUT = vf.TaskTimeout(setup=15 * 60, agent=2 * 60 * 60)
"""Applies only where the agent sets no timeout of its own (by default it sets none and waits forever): a hung setup or
agent then ends as an errored rollout instead of stalling the run."""


class PeptideData(vf.TaskData):
    """One immutable task: an MGF spectrum and the sequence that was synthesised."""

    row_key: str
    """Source of the spectrum: ``<source file tag>:<row>`` in the ``InstaDeepAI/ms_proteometools`` copy."""
    case_id: str
    """The peptide without ``M(ox)`` and with I written as L; an oxidised and an unoxidised form share it."""
    answer: str
    """The content of the expected ``Answer:`` line, as stored in the dataset: the synthesised sequence, ``M(ox)`` for an
    oxidised methionine."""
    spectrum: str
    """The text of ``spectrum.mgf``, ASCII, exactly as setup writes it."""
    charge: int
    precursor_mz: float
    """The measured precursor m/z written in the file."""
    length: int
    oxidised: bool
    pool_type: str
    """``tryptic``, ``HLA class I``, ``HLA class II``, ``LysN`` or ``AspN``."""
    dp_rank: int
    """Place of the key among the five answers of the cheap de novo program (1 to 5), 0 when absent; always 0 in the
    ``hard`` config."""
    rerank_rank: int
    """Place of the key among the top five of the program's 20 best paths re-ranked by fragment evidence, 0 when absent;
    always 0 in the ``hard`` config."""
    hard: bool
    """Whether the task is in the ``hard`` config."""
    variant: str
    """``none`` for a spectrum as recorded; in the ``hard`` config also ``sparse`` (the source task's most intense peaks)
    or ``coisolated`` (the source task's spectrum summed with another peptide's)."""
    memory_risk: bool
    """Whether the peptide lies in the canonical sequence of one of the 50 most-studied human proteins."""
    runner_up_close: bool
    """Whether the best alternative sequence matches as many ions as the key and loses only on matched intensity, by
    less than 5%."""

    def file_bytes(self) -> bytes:
        return self.spectrum.encode("ascii")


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


class PeptideTask(vf.Task[PeptideData]):
    NEEDS_CONTAINER = True

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        await runtime.write(TASK_FILE, self.data.file_bytes())

    @property
    def key(self) -> str:
        return self.data.row_key

    def evaluate(self, reply: str) -> Evaluation:
        data = self.data
        return score_sequence(reply, data.answer, data.precursor_mz, data.charge)

    def gold_reply(self) -> str:
        return f"Answer: {self.data.answer}"

    @vf.reward(weight=1.0)
    async def answer_reward(self, trace: vf.Trace) -> float:
        """1 if the answered sequence equals the synthesised one (I and L the same), else 0."""
        return self.evaluate(final_reply(trace)).reward

    @vf.metric
    async def sequence_metrics(self, trace: vf.Trace) -> dict[str, float]:
        """How close the answer was: whether the reply parsed, the length, the residues and the mass."""
        return {f"sequence/{key}": value for key, value in self.evaluate(final_reply(trace)).metrics.items()}

    async def validate(self, runtime: vf.Runtime) -> bool:
        """The stored answer, phrased as a reply, earns full marks; the prompt is text only and does not hold the
        spectrum; setup staged the stored bytes."""
        parts = self.data.prompt[0].content
        text_only = all(isinstance(p, vf.TextContentPart) for p in parts)
        peaks_in_prompt = any(self.data.spectrum in p.text for p in parts if isinstance(p, vf.TextContentPart))
        staged = await runtime.read(TASK_FILE) == self.data.file_bytes()
        return self.evaluate(self.gold_reply()).reward == 1.0 and text_only and not peaks_in_prompt and staged


class PeptideConfig(vf.TasksetConfig):
    dataset: str = DEFAULT_DATASET
    """HuggingFace dataset repo id, or a local directory produced by ``generators/peptide-sequencing/build_dataset.py``."""
    revision: str | None = DATASET_REVISION
    """Dataset git revision (branch, tag, or commit); defaults to the pinned release."""
    config: Literal["tasks", "hard"] = "tasks"
    """``tasks`` holds every unique, unguessable spectrum; ``hard`` the peptides of at least 15 residues that neither
    the cheap de novo program nor its re-ranker solves at top-5, and sparse and co-isolated spectra of other peptides
    that both miss (rows keep their ``tasks`` split; ``hard`` has its own prompt sentence and order)."""
    split: Literal["train", "validation", "test"] = "test"
    """Split by groups of peptides that share 7 residues, so no group is in two splits."""


class PeptideTaskset(vf.Taskset[PeptideTask, PeptideConfig]):
    def load(self) -> Iterator[PeptideTask]:
        from datasets import Dataset, load_dataset

        config = self.config
        root = Path(config.dataset).expanduser()
        if root.is_dir():
            # Card-based local loads can share a cache key with another directory of the same name.
            files = sorted(str(path) for path in (root.resolve() / config.config).glob(f"{config.split}-*.parquet"))
            dataset = Dataset.from_parquet(files)
        else:
            dataset = load_dataset(config.dataset, config.config, split=config.split, revision=config.revision)
        dataset = dataset.sort("rank")
        for idx, row in enumerate(dataset.to_list()):
            if row["task_file_name"] != TASK_FILE:
                raise ValueError(f"{row['task_id']}: task file {row['task_file_name']!r}, expected {TASK_FILE!r}")
            message = vf.UserMessage(
                content=[vf.TextContentPart(text=row["question"]), vf.TextContentPart(text=WORKSPACE_NOTE)]
            )
            data = PeptideData(
                idx=idx,
                name=row["task_id"],
                image=SANDBOX_IMAGE,
                network_allow=[],
                timeout=TIMEOUT,
                prompt=[message],
                row_key=row["source_id"],
                case_id=row["case_id"],
                answer=row["answer"],
                spectrum=row["task_file"].decode("ascii"),
                charge=row["charge"],
                precursor_mz=row["precursor_mz"],
                length=row["length"],
                oxidised=row["oxidised"],
                pool_type=row["pool_type"],
                dp_rank=row["dp_rank"],
                rerank_rank=row["rerank_rank"],
                hard=row["hard"],
                variant=row.get("variant", "none"),
                memory_risk=row["memory_risk"],
                runner_up_close=row["runner_up_close"],
            )
            yield PeptideTask(data, config.task)
