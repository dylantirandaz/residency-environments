# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "numpy==2.5.5",
#     "pyarrow==26.0.1",
# ]
# ///
"""Mutation test for ``validate_dataset.py``: corrupt a copy of the test tasks and require every fault to be caught.

    uv run generators/peptide-sequencing/mutation_test.py --work-dir ~/peptide-sequencing

A validator that passes everything proves nothing, so this plants faults in ``<work-dir>/mutant``: a work directory
whose stage and sources link to the real ones, except for the staged spectra of the test file, and whose dataset is a
copy of the build with an altered test split. It runs ``validate_dataset.py --quick --no-source`` on it and exits
non-zero unless the validator reports each fault under the expected check, naming the corrupted task. Every fault
sits on its own task, so one fault cannot be credited for another.
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_dataset as builder  # noqa: E402  (only to construct planted variant rows; the validator stays independent)

HARD_MIN_LENGTH = 15
"""The build's ``hard`` length cutoff."""


def swap_adjacent(answer: str) -> str:
    tokens = re.findall(r"M\(ox\)|[A-Z]", answer)
    norm = [t.replace("I", "L") for t in tokens]
    i = next(k for k in range(len(tokens) - 1) if norm[k] != norm[k + 1])
    return "".join(tokens[:i] + [tokens[i + 1], tokens[i]] + tokens[i + 2 :])


def plant(rows: list[dict], hard: list[dict], train_group: str, stage: pa.Table) -> tuple[list, pa.Table]:
    """Corrupt ``rows`` (and ``hard`` and the staged test spectra) in place. Returns ``(fault, check, pattern)`` triples: the
    validator must print a failure of ``check`` whose detail contains ``id``, and the altered stage table."""
    faults = []
    candidates = sorted(rows, key=lambda r: r["task_id"])
    pick = iter(candidates)

    def fault(name: str, check: str, row: dict, key: str = "source_id", detail: str = "") -> None:
        faults.append((name, check, re.escape(row[key]) + detail))

    row = next(pick)
    row["answer"] = swap_adjacent(row["answer"])
    fault("answer: two adjacent residues swapped", "key equals staged sequence", row)

    row = next(pick)
    text = row["task_file"].decode()
    head = re.search(r"PEPMASS=(\S+)", text).group(1)
    row["task_file"] = text.replace(f"PEPMASS={head}", f"PEPMASS={float(head) + 0.01:.5f}").encode()
    fault("task_file: precursor 0.01 m/z high", "file header", row)

    row = next(pick)
    row["task_file"] = row["task_file"].replace(b"BEGIN IONS\n", f"BEGIN IONS\nTITLE={row['answer']}\n".encode())
    fault("task_file: TITLE line naming the peptide", "file format", row)

    row = next(pick)
    lines = row["task_file"].split(b"\n")
    del lines[10]
    row["task_file"] = b"\n".join(lines)
    fault("task_file: one peak removed", "file equals staged spectrum", row)

    a, b = next(pick), next(pick)
    a["task_file"], b["task_file"] = b["task_file"], a["task_file"]
    fault("task_file: swapped with another task's", "file equals staged spectrum", a)

    row = next(pick)
    row["question"] += f" The peptide has {row['length']} residues."
    fault("question: states the length", "question text", row)

    row = next(pick)
    row["task_id"] = hashlib.sha1(row["answer"].encode()).hexdigest()[:12]
    fault("task_id: derived from the key", "task_id", row)

    row = next(pick)
    row["group_id"] = train_group
    fault("group_id: a train group", "group_id", row)

    row = next(pick)
    row["pool"] = "TUM_first_pool"
    fault("pool: a Part I pool", "provenance equals the stage", row)

    row = next(pick)
    row["precursor_mz"] += 0.01
    fault("precursor_mz column: 0.01 high", "file header", row)

    row = next(pick)
    row["oxidised"] = not row["oxidised"]
    fault("oxidised: flipped", "length and oxidation", row)

    row = next(pick)
    row["memory_risk"] = not row["memory_risk"]
    fault("memory_risk: flipped", "memory_risk", row)

    row = next(r for r in pick if r["dp_rank"] > 0)
    row["dp_rank"] = 0
    fault("dp_rank: a solved task marked unsolved", "dp_rank", row)

    row = next(pick)
    row["matched_ions"] += 1
    fault("matched_ions: one more", "uniqueness, evidence and de novo flags", row, "task_id")

    row = next(r for r in pick if r["runner_up"])
    row["runner_up"] = swap_adjacent(row["answer"]) + "G"
    fault("runner_up: replaced by another sequence", "uniqueness, evidence and de novo flags", row, "task_id")

    row = next(pick)
    rows.append(dict(row))
    fault("row: a task listed twice", "task ids unique", row, "task_id")

    victim = next(pick)
    rows.remove(victim)
    hard[:] = [h for h in hard if h["task_id"] != victim["task_id"]]
    faults.append(("row: one task removed", "every non-guessable peptide is a task", ""))

    first, second = next(pick), next(pick)
    second["rank"] = first["rank"]
    faults.append(("rank: duplicated", "rank values", "test"))

    row = next(r for r in pick if r["hard"])
    hard[:] = [h for h in hard if h["task_id"] != row["task_id"]]
    faults.append(("hard: one hard task left out", "hard plain rows are the hard-flag tasks", ""))

    row = next(r for r in pick if r["length"] < HARD_MIN_LENGTH and r["dp_rank"] == 0 and r["rerank_rank"] == 0)
    row["hard"] = True
    add_to_hard(hard, row)
    fault("hard: a peptide shorter than the cutoff added", "hard flag", row)

    row = next(r for r in pick if r["length"] >= HARD_MIN_LENGTH and r["dp_rank"] == 0 and r["rerank_rank"] > 0)
    row["rerank_top5"] = [p for p in row["rerank_top5"] if p != row["answer"].replace("I", "L")]
    row["rerank_rank"], row["hard"] = 0, True
    add_to_hard(hard, row)
    fault(
        "hard: a re-ranker-solved task added (key dropped from rerank_top5)",
        "uniqueness, evidence and de novo flags",
        row,
        "task_id",
        ": rerank_top5",
    )

    # Remove the peaks behind one bond's ions from the staged spectrum: an adjacent swap then explains it as well.
    row = next(r for r in pick if r["source_id"] in set(stage.column("source_id").to_pylist()))
    stage = remove_bond_peaks(stage, row)
    fault(
        "stage: the ions of one bond removed",
        "uniqueness, evidence and de novo flags",
        row,
        "task_id",
        ": [^;]* explains the spectrum as well as the key",
    )
    return faults, stage


def add_to_hard(hard: list[dict], row: dict) -> None:
    """Append ``row`` to the ``hard`` rows as a plain row (or as given, when it already is a variant row)."""
    extra = {"variant": "none", "source_task_id": row["task_id"], "partner_task_id": None, "partner_ratio": None}
    hard.append({**extra, **row, "question": builder.HARD_QUESTION, "rank": len(hard)})


def drop_bond(task_file: bytes, answer: str) -> bytes:
    """The file without the peaks within 25 ppm of any b, a or y ion (1+ and 2+) of the key's middle bond."""
    seq = builder.tokens_of(answer)
    k = len(seq) // 2
    prefix = builder.residue_mass(seq[:k])
    b = prefix + builder.denovo.PROTON
    y = builder.residue_mass(seq) - prefix + builder.denovo.H2O + builder.denovo.PROTON
    ions = np.array([b, y, b - builder.denovo.CO])
    ions = np.concatenate([ions, (ions + builder.denovo.PROTON) / 2])
    lines = task_file.decode().split("\n")
    keep = [
        line
        for line in lines
        if not re.fullmatch(r"[\d.]+ [\d.]+", line) or np.all(np.abs(float(line.split()[0]) - ions) > 25e-6 * ions)
    ]
    return "\n".join(keep).encode()


def variant_row(source: dict, kind: str, task_file: bytes, partner: dict | None = None, ratio: float | None = None):
    """A variant row built the way the builder builds one, with the flags and evidence of ``task_file``."""
    seq = builder.tokens_of(source["answer"])
    _, fields = builder.variant_check(seq, task_file, None)
    fields = fields or builder.program_flags(task_file, seq)
    sid = f"{kind}:{source['source_id']}" + (f"+{partner['source_id']}" if partner else "")
    row = {**source, **fields, "task_file": task_file, "source_id": sid, "task_id": builder.task_id(sid)}
    row.update(
        variant=kind,
        source_task_id=source["task_id"],
        partner_task_id=partner["task_id"] if partner else None,
        partner_ratio=ratio,
        hard=True,
        n_peaks=len(builder.denovo.parse_mgf(task_file)[2]),
    )
    row["dp_solved"] = row["dp_rank"] == 1
    return row


def plant_variants(rows: list[dict], hard: list[dict], train_ids: list[str]) -> list:
    """Faults on the variant rows of ``hard`` (test split)."""
    faults = []
    variants = sorted((h for h in hard if h["variant"] != "none"), key=lambda h: h["task_id"])
    pick = iter(variants)

    def fault(name: str, check: str, row: dict, detail: str = "") -> None:
        faults.append((name, check, re.escape(row["task_id"]) + detail))

    row = next(pick)
    row["task_file"] = drop_bond(row["task_file"], row["answer"])
    fault(
        "variant: the ions of one bond removed",
        "variant: file, coverage, filters and strict best",
        row,
        ": .*have no b or y ion",
    )

    row = next(r for r in pick if r["variant"] == "coisolated")
    row["partner_task_id"] = train_ids[0]
    fault("variant: partner from the train split", "variant: partner in the same split", row)

    pairs = sorted(rows, key=lambda r: (r["charge"], r["precursor_mass"]))
    a, b = next(
        (a, b)
        for a, b in zip(pairs, pairs[1:])
        if a["charge"] == b["charge"]
        and a["group_id"] != b["group_id"]
        and abs(a["precursor_mass"] - b["precursor_mass"]) <= 10e-6 * a["precursor_mass"]
    )
    ratio = builder.partner_ratio(a["task_id"])
    row = variant_row(a, "coisolated", builder.coisolated_file(a["task_file"], b["task_file"], ratio), b, ratio)
    add_to_hard(hard, row)
    fault("variant: partner within 10 ppm of the target", "variant: partner mass differs by more than 10 ppm", row)

    hard_cases = {r["case_id"] for r in rows if r["hard"]}
    solved = None
    for r in sorted(rows, key=lambda r: r["task_id"]):
        if r["length"] >= 12 and r["case_id"] not in hard_cases and builder.variant_kind(r["case_id"]) == "sparse":
            f = builder.sparse_file(r["task_file"], builder.sparse_peaks(r["task_id"]))
            if f and builder.program_flags(f, builder.tokens_of(r["answer"]))["dp_rank"]:
                solved = variant_row(r, "sparse", f)
                break
    add_to_hard(hard, solved)
    fault("variant: one the de novo program solves", "variant: filter flags", solved)

    source = next(r for r in sorted(rows, key=lambda r: r["task_id"]) if r["hard"])
    row = variant_row(
        source, "sparse", builder.sparse_file(source["task_file"], builder.sparse_peaks(source["task_id"]))
    )
    add_to_hard(hard, row)
    fault("variant: of a case already in hard", "variant: source case has no plain hard row", row)
    return faults


def remove_bond_peaks(stage: pa.Table, row: dict) -> pa.Table:
    """Drop every peak within 25 ppm of a b, a or y ion (singly or doubly charged) of the key's middle bond."""
    masses = {
        "G": 57.02146, "A": 71.03711, "S": 87.03203, "P": 97.05276, "V": 99.06841, "T": 101.04768, "C": 160.03065,
        "L": 113.08406, "I": 113.08406, "N": 114.04293, "D": 115.02694, "Q": 128.05858, "K": 128.09496,
        "E": 129.04259, "M": 131.04049, "o": 147.03540, "H": 137.05891, "F": 147.06841, "R": 156.10111,
        "Y": 163.06333, "W": 186.07931,
    }  # fmt: skip
    tokens = row["answer"].replace("M(ox)", "o")
    k = len(tokens) // 2
    while tokens[k - 1].replace("I", "L") == tokens[k].replace("I", "L"):
        k += 1
    prefix = sum(masses[c] for c in tokens[:k])
    total = sum(masses[c] for c in tokens)
    b = prefix + 1.00728
    y = total - prefix + 18.01056 + 1.00728
    ions = np.array([b, b - 27.99491, y, (b + 1.00728) / 2, (y + 1.00728) / 2])
    records = stage.to_pylist()
    for r in records:
        if r["source_id"] == row["source_id"]:
            mz = np.array(r["mz"])
            keep = np.all(np.abs(mz[:, None] - ions[None, :]) > 25e-6 * ions[None, :], axis=1)
            r["mz"] = [m for m, k_ in zip(r["mz"], keep) if k_]
            r["intensity"] = [i for i, k_ in zip(r["intensity"], keep) if k_]
    return pa.Table.from_pylist(records, schema=stage.schema)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/peptide-sequencing")
    parser.add_argument("--dataset", help="Built dataset (default: <work-dir>/dataset).")
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    source = Path(args.dataset).expanduser() if args.dataset else work / "dataset"
    mutant = work / "mutant"
    shutil.rmtree(mutant, ignore_errors=True)
    (mutant / "stage").mkdir(parents=True)
    (mutant / "sources").symlink_to((work / "sources").resolve())
    for f in (work / "stage").iterdir():
        if f.name != "test-00000-accepted.parquet":
            (mutant / "stage" / f.name).symlink_to(f.resolve())
    data = mutant / "dataset"
    for config in ("tasks", "hard"):
        (data / config).mkdir(parents=True)
        for shard in (source / config).glob("*.parquet"):
            if not shard.name.startswith("test-"):
                (data / config / shard.name).symlink_to(shard.resolve())
    for name in ("README.md", "build_report.json"):
        shutil.copy(source / name, data / name)

    def load(config: str) -> Dataset:
        return Dataset.from_parquet(sorted(str(f) for f in (source / config).glob("test-*.parquet")))

    tasks, hard = load("tasks"), load("hard")
    rows, hard_rows = tasks.to_list(), hard.to_list()
    train = pq.read_table(sorted((source / "tasks").glob("train-*.parquet"))[0], columns=["task_id", "group_id"])
    train_group = train.column("group_id")[0].as_py()
    stage = pq.read_table(work / "stage" / "test-00000-accepted.parquet")
    variant_faults = plant_variants(rows, hard_rows, train.column("task_id").to_pylist()[:5])
    faults, stage = plant(rows, hard_rows, train_group, stage)
    faults += variant_faults
    pq.write_table(stage, mutant / "stage" / "test-00000-accepted.parquet")
    Dataset.from_list(rows, features=tasks.features).to_parquet(data / "tasks" / "test-00000-of-00001.parquet")
    Dataset.from_list(hard_rows, features=hard.features).to_parquet(data / "hard" / "test-00000-of-00001.parquet")

    validator = Path(__file__).with_name("validate_dataset.py")
    command = ["uv", "run", "--quiet", str(validator), "--work-dir", str(mutant), "--quick", "--no-source"]
    run = subprocess.run([*command, "--show", "100000"], capture_output=True, text=True)
    shutil.rmtree(mutant, ignore_errors=True)
    if "checks of" not in run.stdout:
        print(f"the validator did not finish its checks (exit code {run.returncode}); its last output:")
        print((run.stderr or run.stdout)[-1500:])
        return 1
    missed = 0
    for name, check, pattern in faults:
        found = re.search(rf"^  {re.escape(check)}: .*{pattern}.*$", run.stdout, re.MULTILINE)
        missed += found is None
        print(
            f"{'caught' if found else 'MISSED':7s} {name}"
            + (f"\n          {found.group().strip()[:150]}" if found else "")
        )
    print(f"\nvalidator exit code {run.returncode}; {len(faults) - missed} of {len(faults)} faults caught")
    return int(missed > 0 or run.returncode == 0)


if __name__ == "__main__":
    sys.exit(main())
