# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "datasets==5.2.0",
#     "numpy==2.5.5",
#     "pyarrow==26.0.1",
# ]
# ///
"""Build the ``peptide-sequencing`` dataset from ProteomeTools Parts II and III (PRIDE PXD010595 and PXD021013, CC0).

Source: the synthetic-peptide spectra of ProteomeTools (Zolg et al. 2017, Nature Methods 14, 259-262; Gessulat et al.
2019, Nature Methods 16, 509-518; Wilhelm et al. 2021, Nature Communications 12, 3346), read from the per-spectrum
parquet copy ``InstaDeepAI/ms_proteometools`` on the Hugging Face Hub at a pinned commit. Only the pools of the two CC0
projects are used.

One task is one tandem mass spectrum (MS/MS) of one chemically synthesised peptide, given as a small MGF file. The key
is the synthesised sequence (an oxidised methionine is the search engine's call, confirmed by the precursor mass). A
spectrum is used only if no other sequence of the same precursor mass explains its peaks as well (the uniqueness rule),
and each peptide gives one task. No step uses a model.

1. Fetch and pin the inputs: the PRIDE licence records, the dataset card and nine parquet files of the Hub copy
   (SHA-256 from the Hub's LFS records) and the UniProt sequences of the 50 most-studied human genes.
2. For each parquet file (``--workers`` at a time): download it, apply the spectrum rules, rank each peptide's
   spectra by how well the sequence explains them and test them in that order against the uniqueness rule until one
   passes, stage the result under ``<work-dir>/stage`` and delete the file. An interrupted build resumes per file.
3. Keep each peptide's best accepted spectrum, group peptides that share a 7-residue stretch, split the groups 80/10/10,
   drop guessable spectra, run the cheap de novo program (``denovo.py``) and its re-ranker on every task file, and
   write the dataset; ``hard`` keeps the peptides of at least ``HARD_MIN_LENGTH`` residues that neither solves.

    uv run generators/peptide-sequencing/build_dataset.py --work-dir ~/peptide-sequencing

Output (``<work-dir>/dataset``): ``tasks/`` and ``hard/`` parquet splits, a dataset card and ``build_report.json``.
``--files N`` stages only the first N source files (test first) and ``--row-groups N`` only their first N row groups;
both write ``dataset-partial``. ``--assemble-only`` rebuilds the dataset from the stage without network access, and
``--out`` writes it elsewhere.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import multiprocessing
import platform
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from string import Template

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import denovo  # noqa: E402

HF_REPO = "InstaDeepAI/ms_proteometools"
HF_REVISION = "ffde6e4a2925f94dc28c87e33917db19a28f5869"
HF_BASE = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/"
SOURCE_FILES = (
    ("data/test-00000-of-00001-5f85882133d4ee76.parquet", 600916544, "058899028c3373bd0e86b568525979cc8ccdd2a4245f268292a7204e6b47a1b4"),
    ("data/validation-00000-of-00001-e2c92248063d5aac.parquet", 590016412, "c01a647a4ee7709338319e01b2b462cec89c9d1dde25aeb4f67acf253e5090a3"),
    ("data/train-00000-of-00007-a5c86c566742966b.parquet", 679746004, "a42afe203dee699152918961844d25025e08f4f9baf9fd575768937f48732afb"),
    ("data/train-00001-of-00007-838853c19901fd39.parquet", 674396906, "9c1b98e79779a7bba464ece8933082206850a30bf6b0a04726192c6ca0718dfc"),
    ("data/train-00002-of-00007-ddaa00a79e3bae07.parquet", 663085934, "f82687b756ef1461577eeb6da5cecfd42d2ba9f9945d1b13d11cb909b1f954d5"),
    ("data/train-00003-of-00007-ffc80f4fb981d52f.parquet", 685055468, "181079038b32ecf882be7303eabd8bc2dc4562284dd48def58df13f332517aa8"),
    ("data/train-00004-of-00007-8338805f28484bc6.parquet", 694666555, "7ba23aca001e3bcb4a414d3738e463783d0bc1f8a09a6e358b7a0e9b6ee5664d"),
    ("data/train-00005-of-00007-5707b02ee8059037.parquet", 698702775, "4226ffbd7b6e1a451a7b81fc9e0ce16a3d3ec5f1b0e9774824aaeaef0a9dae5d"),
    ("data/train-00006-of-00007-0439b5fa017d1454.parquet", 675474776, "0d31368625dcc2f1e829fcac60cd7c2770b5a4d7e5b1c6a07e3409f566cb34aa"),
)  # fmt: skip
"""Path, size and SHA-256 (the Hub's LFS object id) of every parquet file at ``HF_REVISION``."""
SOURCE_COLUMNS = [
    "experiment_name",
    "evidence_index",
    "scan_number",
    "sequence",
    "modified_sequence",
    "precursor_mz",
    "precursor_charge",
    "mz_array",
    "intensity_array",
]
PRIDE_API = "https://www.ebi.ac.uk/pride/ws/archive/v3/projects/"
CC0_LICENCE = "Creative Commons Public Domain (CC0)"
POOLS = {
    "TUM_isoform": ("PXD010595", "tryptic"),
    "TUM_second_addon": ("PXD010595", "tryptic"),
    "TUM_missing_first": ("PXD010595", "tryptic"),
    "TUM_proteo_TMT": ("PXD010595", "tryptic"),
    "TUM_HLA": ("PXD021013", "HLA class I"),
    "TUM_HLA2": ("PXD021013", "HLA class II"),
    "TUM_aspn": ("PXD021013", "AspN"),
    "TUM_lysn": ("PXD021013", "LysN"),
}
"""The pools of the two CC0 projects (from the PRIDE file listings): project and peptide type. The TMT pool's rows are
unlabelled (their measured precursor matches the unlabelled peptide), so they are used like any tryptic pool."""
EXCLUDED_POOLS = ("TUM_first_pool", "TUM_second_pool", "TUM_third_pool", "Thermo_SRM_Pool")
"""Part I pools (PXD004732, EBI terms of use). PXD021013 also holds re-runs of the first and second pool, but the
copy's ``experiment_name`` cannot tell them from Part I, so every row with these names is left out."""
UNIPROT_FASTA = "https://rest.uniprot.org/uniprotkb/{accession}.fasta"
TOP_PROTEINS = (
    ("7157", "TP53", "P04637", "e3ca60f18e3b6e98986ad6749215ee3b7a3abc09c191675213d1f243c035c9a3"),
    ("1956", "EGFR", "P00533", "dbb4583267ad40a7dfd854ee3c44ce4be38e137d0570e3eb76cf1854a74e7246"),
    ("2064", "ERBB2", "P04626", "a5f256fc653515d110f6dd48ad55b8ea21bf6d45af33b7f5c182c6c31455b636"),
    ("7422", "VEGFA", "P15692", "e2e37cb8956473db663196cc55b7336f68505552863364417d19cdb9aa1e0b78"),
    ("3569", "IL6", "P05231", "ce9be1b6049442dbd48e2100bcef53a760817c8223f6bb6b07a625132a04eff8"),
    ("2475", "MTOR", "P42345", "14c12f3038e6dde2d28b78c0961e52dae3040876f6c8e2ce7208899bca679c80"),
    ("6774", "STAT3", "P40763", "333835f403a04d992e92c0e4d969ebd9d7836efbeea46535bc6e28637a7f594c"),
    ("29126", "CD274", "Q9NZQ7", "b1b17c7fca3cbab15bc66b90bd4c07f73617cb5a03db105b0a38084fe7bca48b"),
    ("673", "BRAF", "P15056", "1a1d669b0622fbe831f52ddb1be8e99ed35c39eea791b55b52db12a80811e274"),
    ("3091", "HIF1A", "Q16665", "7b8d960f96e40af6d8b8eef938d9dccaeebc526e0bdbafcbff4b6711fae64da6"),
    ("836", "CASP3", "P42574", "81962b47787bfaba76936dd091396e21617e3f444f9efac4085cd2ac133f56d2"),
    ("5743", "PTGS2", "P35354", "e68aee34450b6e76702b13eaa365d21b896beea374590ad39bfdd7e8d6c145a8"),
    ("7040", "TGFB1", "P01137", "f878d83757db48cc3120917224e2369d0cdff3b9c6f56ef2558b6ed0eec8cdee"),
    ("1499", "CTNNB1", "P35222", "1e713d035af00ae7ec7e42f80259ed46e06120d2d5c617d320c91de02ce4dd1d"),
    ("7124", "TNF", "P01375", "8625b8e5664220caffd8c457d023faa6156bab712d487986eaeab87c99b668e5"),
    ("5728", "PTEN", "P60484", "2675a6cc946076d70342977845afe793269c5987a998382100bede64d1e61b42"),
    ("207", "AKT1", "P31749", "51db38ca000f0471707445dbc6e933598ffa1311b809a8da10aaf05174e5182d"),
    ("672", "BRCA1", "P38398", "80d7199c8d1550a5ba8387043481c1acf0f070df410b47c2bc1375584b59bdf1"),
    ("7099", "TLR4", "O00206", "f94b50d07a54dfafb481d544c5ae3034e5f8c23d13aeffce054621d6e348af4c"),
    ("5133", "PDCD1", "Q15116", "c0f5745899a44e73098e606f4e09050e0b63f9b4f00cab49981806296b53d591"),
    ("1080", "CFTR", "P13569", "a86f7dbeb9c5f48401a1a452b440d782c35067d2da152180a09ce26f76d11639"),
    ("3586", "IL10", "P22301", "6e718bfe44d9eeac1e5299f4a819ce7f7b315f192593265d7a0205b203dc78ef"),
    ("2099", "ESR1", "P03372", "59afaf3c8774c9cec06a003e9fa0d1fb1da47637c45ea570236e0ca79b5a0a44"),
    ("1576", "CYP3A4", "P08684", "d98b2269ed529294b838f8aa92181c343c8be8aaa38704c019ad61866028ee6d"),
    ("581", "BAX", "Q07812", "e2c7433b9cb73feb2daabeaa7e841d359b30313e06d8c084f3787ca45ac692fa"),
    ("3717", "JAK2", "O60674", "21017319c2c8714bf0b97157e13f2184664d2d13b899b37276195af86ca0720a"),
    ("4609", "MYC", "P01106", "655b0e233155e540ef48affcb42464bb12cc38b193cd9ef302606592bd7f7b73"),
    ("50943", "FOXP3", "Q9BZS1", "8cc5c5faf64c496fe53a793793ffa55f6e5a52f8e8a708b538578d48b136253e"),
    ("4780", "NFE2L2", "Q16236", "850aba8ba2a5e1681e7e3dbc08958a52248c816c95be57b749d282e591253998"),
    ("4318", "MMP9", "P14780", "a865eb88e9d38d1113581e1982794bf124434ae60b97220ecdb4f06d1a0ab662"),
    ("348", "APOE", "P02649", "eddd8b84fbb094df0b4067ca1d0b9b137ddaee4f8b3a548fcff5152e92a4dd4b"),
    ("3553", "IL1B", "P01584", "b418f70224777134a1f0353cbb08098e62eee040839bebd2320e4222211eb581"),
    ("4193", "MDM2", "Q00987", "77ed25650e717b3f610e42ef8e5c1c88d50e7485725032f8535448a0ca8b61b1"),
    ("675", "BRCA2", "P51587", "02fa9247ce635b2ffc79a7b91b6153d47dc1cc75811ca5003d3f3f68537e673d"),
    ("3576", "CXCL8", "P10145", "5bf71a3f94a1fbf95b03cc89afcf2c71c866f23917cba1a3b8f668321cca098c"),
    ("4846", "NOS3", "P29474", "6c35cd1282da037f96ef88d9bd0a167b581ba2c845bc453f2ed78aa6760ca879"),
    ("59272", "ACE2", "Q9BYF1", "87630d0ccd9e8de7f77cb47c03fd56d745d66fbdceb8a2149b3518b04d71e1ea"),
    ("5243", "ABCB1", "P08183", "e104bd0942475592d1b9846250cd047178657b11a0718e3dc71de016002d13f9"),
    ("367", "AR", "P10275", "043f80df5b673d9048e118735cb0230b0baaa23f788c3bae0010f9995412d852"),
    ("4137", "MAPT", "P10636", "9ad5ef9ba35def920a684e5d92e22b0a2e05baefcec3c9f173e2773ca8cc0646"),
    ("332", "BIRC5", "O15392", "1d357222746a8c0506b6f912e649e731e960fa33432c5c5a33f81a9c0beebcb8"),
    ("7852", "CXCR4", "P61073", "745dbb36c09682458fa172f0f7c03032517c82c090ad360605494be94709518b"),
    ("6347", "CCL2", "P13500", "3812ea62049d89f00803ff2754ba5bec5cfce74fac5689379e293376b1bf27d3"),
    ("596", "BCL2", "P10415", "fff13b41ef65181ecfd036c714d8c453d73781b4e2a5bd73a6cbe02d9829fb19"),
    ("472", "ATM", "Q13315", "e4c7fc0d4858de1013a202327bdb12ad34a0b5f238fa7cfc6e4543b0522b0212"),
    ("4524", "MTHFR", "P42898", "afd5e62b903eb642953b991f683bae2f9fc5b6220f2ea855627910d55974d7b4"),
    ("7015", "TERT", "O14746", "9f78fdccd40dfd933c741c4cb1434d732f76b20a11abd0922c50fd63493bf5ce"),
    ("1493", "CTLA4", "P16410", "0bf1f3a7b18a8a95d11f0f139917ecd97ad681a0e03704abbc83058db79d0fff"),
    ("1029", "CDKN2A", "Q8N726", "7cf960d07153b3d0311cf285c4fd69580aca0865a7c12cf214bbb94f4cee0cd6"),
    ("1029", "CDKN2A", "P42771", "7a2d16efe0bed2c12560ef3a9b1678b1f7aff329bbb1cf55ad9f8d826f5ed98a"),
    ("356", "FASLG", "P48023", "53a6da74b7f56161c0ca6ecefc9966b7566ee3b75ef1afa0dd752d168b8d4ea0"),
)  # fmt: skip
"""NCBI GeneID, gene symbol, UniProt accession and SHA-256 of the canonical sequence of the 50 human genes with the
most PubMed records in NCBI ``gene2pubmed`` (file of 19 November 2026, SHA-256 b23b76bada60d006a717e7a28c3224ee38e50605a
7e2f481bdf76aa6d4003cfa), mapped to reviewed UniProt entries (release 2026_04; CDKN2A has two). A task whose peptide
lies in one of these sequences gets ``memory_risk``."""
USER_AGENT = "peptide-sequencing-build/1.0 (open-source dataset build)"

STAGE_VERSION = 1
"""Bump when the staged per-file results change in a way the constants in ``stage_settings`` do not capture."""
CHARGES = (2, 3)
MIN_LENGTH, MAX_LENGTH = 7, 25
MIN_PEAKS = 60
PRECURSOR_PPM = 10.0
"""The measured precursor m/z must lie this close to the m/z of the synthesised sequence. The copy's
``precursor_recalibrated_mz`` is not used: it equals the sequence's theoretical m/z to 0.03 ppm, so it would hand the
agent the exact elemental composition. Raw values further off are mostly isotope-peak picks."""
FRAGMENT_PPM = 20.0
"""A theoretical fragment ion matches a peak within this tolerance (Orbitrap readout)."""
ALTERNATIVE_PPM = 20.0
"""An alternative sequence competes when its mass lies this close to the measured precursor mass."""
DENOVO_ALTERNATIVES = 10
"""How many de novo paths (on the source peaks) the uniqueness rule tests. The ``dp_*`` and ``rerank_*`` flags come
from a separate run of the program on the task file itself."""
INTENSITY_SLACK = 1e-9
"""Relative slack when comparing summed intensities, for floating-point rounding."""

SEED = "peptide-sequencing-v1"
SPLIT_SHARES = {"test": 0.1, "validation": 0.1}
SPLITS = ("train", "validation", "test")
CONFIGS = ("tasks", "hard")
HARD_MIN_LENGTH = 15
"""``hard`` keeps tasks of at least this many residues that neither the program nor its re-ranker solves at top-5:
the largest length in ``HARD_SWEEP`` that leaves at least 1,000 ``hard`` test tasks (the sweep is in
``build_report.json`` under ``counts.hard_by_min_length``)."""
HARD_SWEEP = tuple(range(12, 19))
KMER = 7
LARGE_GROUP_SHARE = 0.01
"""A group holding more than this share of all tasks goes to train, so that no split depends on one group."""
MASS_BIN_DA = 1.0
"""Bin width of the precursor-mass prior: the most common train sequence of the same length and mass bin."""
BLIND_GUESSES = 5
CLOSE_INTENSITY = 0.95
"""``runner_up_close`` marks tasks whose runner-up matches at least as many ions, leaves no more bonds uncovered and
matches at least this share of the key's matched intensity: the key wins on intensity alone, by under 5%."""
VARIANT_KINDS = ("sparse", "coisolated")
VARIANT_SWEEP = tuple(range(10, 16))
"""Minimum source lengths tried for the variant rows of ``hard``. The build uses the largest that leaves at least
``VARIANT_TEST_TARGET`` variant test rows (``counts.variants.by_min_length`` in ``build_report.json``)."""
VARIANT_TEST_TARGET = 1000
SPARSE_PERCENTILES = (10, 25)
SPARSE_PEAKS = (47, 84)
"""A sparse row keeps the N most intense peaks of its source task, N drawn per row from this range: the 10th to 25th
percentile of the peak counts of the source's spectra (``peak_census.json`` in the stage, ``--peak-census``)."""
ISOLATION_MZ = 1.0
"""A co-isolated partner's precursor m/z lies in the window from this far below the target's (inclusive) to this far
above it (exclusive). The copy records no isolation window; 2 m/z wide is a common Orbitrap setting."""
PARTNER_RATIO = (0.3, 1.0)
"""The partner's peaks are scaled to this share of the target's total ion current, drawn per row."""
PARTNER_MIN_PPM = 10.0
"""The partner's neutral mass differs from the target's by more than this."""
PARTNER_ATTEMPTS = 3
"""Partners tried per co-isolated row, in seeded order; the first that passes the variant rules is used."""
MERGE_PPM = FRAGMENT_PPM
"""Peaks of the target and the partner closer than this merge into one: summed intensity, the stronger one's m/z."""
STRICT_PATHS = 50
"""De novo paths (besides the local replacements) a variant's key must beat strictly, and the held-out script's width."""
VARIANT_BATCH = 4000
WORKER_CONTEXT = multiprocessing.get_context("forkserver")
"""Workers start from a small server process, not as copies of the assembling process and its task files."""
SHARD_BYTES = 400 * 1024**2
"""Largest task-file payload per parquet shard."""
TASK_FILE_NAME = "spectrum.mgf"

QUESTION = (
    "The MGF file holds one tandem mass spectrum (MS/MS) of a synthetic peptide, recorded on an Orbitrap after HCD "
    "fragmentation: the precursor m/z (PEPMASS), the precursor charge (CHARGE) and one line per peak with its m/z and "
    "intensity. Every cysteine is carbamidomethylated (+57.021 Da), a methionine may be oxidised (+15.995 Da, written "
    "M(ox)), and there are no other modifications. Give the peptide's sequence in one-letter codes from the N- to the "
    "C-terminus; I and L count as the same residue.\n\n"
    'End your reply with a line of the form "Answer: PEPTIDESEQ".'
)
HARD_QUESTION = QUESTION.replace(
    "\n\n",
    " The spectrum may have few peaks, or may also hold fragment ions of a second peptide isolated together with this "
    "one; the answer is the peptide with the precursor m/z and charge given in the file.\n\n",
)
"""The prompt of every ``hard`` row (plain, sparse and co-isolated alike)."""

NH3 = 17.0265491015
H_ATOM = 1.00782503207
_TOKENS = sorted(denovo.RESIDUES)
_STRINGS = ["".join(p) for n in (1, 2, 3) for p in itertools.product(_TOKENS, repeat=n)]
_STRING_MASSES = np.array([sum(denovo.RESIDUES[c] for c in s) for s in _STRINGS])
_ORDER = np.argsort(_STRING_MASSES, kind="stable")
_STRINGS = [_STRINGS[i] for i in _ORDER]
_STRING_MASSES = _STRING_MASSES[_ORDER]
"""Every string of one to three residues, sorted by mass: the replacements the uniqueness rule tries."""


# --------------------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------------------
def request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def http_get(url: str, retries: int = 6) -> bytes:
    """GET with exponential backoff on network errors and 429/5xx answers."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(request(url), timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
        except OSError:
            if attempt == retries - 1:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def download(url: str, dest: Path, sha256: str, size: int) -> None:
    """Fetch ``url`` to ``dest`` and verify its size and SHA-256; never leaves a partial or corrupt file behind."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        for attempt in range(6):
            digest = hashlib.sha256()
            try:
                with urllib.request.urlopen(request(url), timeout=300) as response, dest.open("wb") as out:
                    while chunk := response.read(1 << 20):
                        out.write(chunk)
                        digest.update(chunk)
            except (urllib.error.HTTPError, OSError):
                if attempt == 5:
                    raise
                time.sleep(2**attempt)
                continue
            if digest.hexdigest() == sha256 and dest.stat().st_size == size:
                return
        raise RuntimeError(f"{dest.name}: SHA-256 or size differs from the pinned value after 6 attempts")
    except BaseException:
        dest.unlink(missing_ok=True)
        raise


def cached(path: Path, url: str) -> bytes:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(http_get(url))
    return path.read_bytes()


def fetch_sources(work: Path) -> dict:
    """The PRIDE licence records (must say CC0), the Hub dataset card and the pinned UniProt sequences."""
    sources = work / "sources"
    pride = {}
    for project in sorted({p for p, _ in POOLS.values()}):
        record = json.loads(cached(sources / f"pride_{project}.json", PRIDE_API + project))
        assert record["license"] == CC0_LICENCE, f"{project}: PRIDE licence is {record['license']!r}"
        pride[project] = {
            "title": record["title"],
            "license": record["license"],
            "references": [r.get("doi") for r in record.get("references", [])],
        }
    card = cached(sources / "hf_README.md", HF_BASE + "README.md").decode()
    licence = re.search(r"^license_name:\s*(\S+)", card, re.MULTILINE)
    proteins = {}
    for _, symbol, accession, sha in TOP_PROTEINS:
        fasta = cached(sources / "uniprot" / f"{accession}.fasta", UNIPROT_FASTA.format(accession=accession)).decode()
        seq = "".join(line.strip() for line in fasta.splitlines() if not line.startswith(">"))
        assert hashlib.sha256(seq.encode()).hexdigest() == sha, f"{accession}: sequence differs from the pinned one"
        proteins[accession] = {"symbol": symbol, "sequence": seq}
    return {
        "pride": pride,
        "hf_licence": licence.group(1) if licence else None,
        "hf_card_sha256": hashlib.sha256(card.encode()).hexdigest(),
        "proteins": proteins,
    }


# --------------------------------------------------------------------------------------
# Spectra
# --------------------------------------------------------------------------------------
def tokens_of(modified: str) -> str | None:
    """The sequence with one character per residue (``L`` for I and L, ``m`` for oxidised M), or None when it carries
    any other modification."""
    plain = modified.replace("M(ox)", "m")
    if not re.fullmatch(r"[ACDEFGHIKLMNPQRSTVWYm]+", plain):
        return None
    return plain.replace("I", "L")


def residue_mass(seq: str) -> float:
    return sum(denovo.RESIDUES[c] for c in seq)


def theoretical_mz(seq: str, charge: int) -> float:
    return (residue_mass(seq) + denovo.H2O + charge * denovo.PROTON) / charge


def fragment_ions(seqs: list[str], charge: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Theoretical b, a and y ions (and doubly charged b and y for charge 3) of many sequences at once.

    Returns the ion m/z values, the index of the sequence each belongs to, the bond each belongs to (a running index
    over all sequences' bonds) and the sequence index of every bond.
    """
    longest = max(len(s) for s in seqs)
    masses = np.zeros((len(seqs), longest))
    for row, s in enumerate(seqs):
        masses[row, : len(s)] = [denovo.RESIDUES[c] for c in s]
    lengths = np.array([len(s) for s in seqs])
    prefix = np.cumsum(masses, axis=1)[:, :-1]
    valid = np.arange(1, longest)[None, :] < lengths[:, None]
    bond_owner = np.broadcast_to(np.arange(len(seqs))[:, None], prefix.shape)[valid]
    p = prefix[valid]
    total = np.broadcast_to(masses.sum(axis=1)[:, None], prefix.shape)[valid]
    b = p + denovo.PROTON
    y = total - p + denovo.H2O + denovo.PROTON
    ions = [b, b - denovo.CO, y]
    if charge >= 3:
        ions += [(b + denovo.PROTON) / 2, (y + denovo.PROTON) / 2]
    bonds = np.arange(len(p))
    return np.concatenate(ions), np.tile(bond_owner, len(ions)), np.tile(bonds, len(ions)), bond_owner


def nearest_match(mz: np.ndarray, values: np.ndarray, ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """For every value: the index of the nearest peak and whether it lies within ``ppm``."""
    i = np.clip(np.searchsorted(mz, values), 1, len(mz) - 1)
    nearest = np.where(np.abs(values - mz[i - 1]) <= np.abs(mz[i] - values), i - 1, i)
    return nearest, np.abs(mz[nearest] - values) <= ppm * 1e-6 * values


def explain(seqs: list[str], mz: np.ndarray, intensity: np.ndarray, charge: int) -> np.ndarray:
    """Per sequence: matched ions, summed intensity of the peaks they match (each peak once), uncovered bonds."""
    values, owner, bond, bond_owner = fragment_ions(seqs, charge)
    peak, hit = nearest_match(mz, values, FRAGMENT_PPM)
    ions = np.bincount(owner[hit], minlength=len(seqs))
    pairs = np.unique(owner[hit] * len(mz) + peak[hit])
    matched = np.bincount(pairs // len(mz), weights=intensity[pairs % len(mz)], minlength=len(seqs))
    covered = np.bincount(bond_owner[np.unique(bond[hit])], minlength=len(seqs))
    uncovered = np.bincount(bond_owner, minlength=len(seqs)) - covered
    return np.stack([ions, matched, uncovered]).T


def hcd_like(seq: str, mz: np.ndarray, charge: int) -> bool:
    """False when c and z-dot ions (ETD-type) match more peaks than b and y ions do."""
    values, _, _, _ = fragment_ions([seq], 2)
    k = len(values) // 3
    b, y = values[:k], values[2 * k :]
    by = np.concatenate([b, y])
    cz = np.concatenate([b + NH3, y - NH3 + H_ATOM])
    return nearest_match(mz, cz, FRAGMENT_PPM)[1].sum() <= nearest_match(mz, by, FRAGMENT_PPM)[1].sum()


def first_failed_rule(pool: str, charge: int, seq: str | None, mz: np.ndarray, precursor_mz: float) -> str | None:
    """The first spectrum rule the row breaks, or None for a candidate."""
    if pool not in POOLS:
        assert pool in EXCLUDED_POOLS, f"unknown pool {pool!r}"
        return "pool from ProteomeTools Part I"
    if charge not in CHARGES:
        return "charge not 2 or 3"
    if seq is None:
        return "modification other than M(ox)"
    if not MIN_LENGTH <= len(seq) <= MAX_LENGTH:
        return f"length outside {MIN_LENGTH}-{MAX_LENGTH}"
    if len(mz) < MIN_PEAKS:
        return f"fewer than {MIN_PEAKS} peaks"
    expected = theoretical_mz(seq, charge)
    if abs(precursor_mz - expected) > PRECURSOR_PPM * 1e-6 * expected:
        return f"measured precursor more than {PRECURSOR_PPM:g} ppm off"
    if not hcd_like(seq, mz, charge):
        return "c/z ions dominate (not HCD-like)"
    return None


def replacements(seq: str, target: float, tolerance: float) -> tuple[list[str], list[str]]:
    """Sequences that differ from ``seq`` by an adjacent swap, and by replacing 1-3 consecutive residues with 1-3
    others, whose residue mass stays within ``tolerance`` of ``target``."""
    offset = target - residue_mass(seq)
    swaps, others = set(), set()
    for width in (1, 2, 3):
        for i in range(len(seq) - width + 1):
            window = seq[i : i + width]
            centre = residue_mass(window) + offset
            lo = np.searchsorted(_STRING_MASSES, centre - tolerance, "left")
            hi = np.searchsorted(_STRING_MASSES, centre + tolerance, "right")
            for k in range(lo, hi):
                alt = seq[:i] + _STRINGS[k] + seq[i + width :]
                if alt != seq:
                    (swaps if width == 2 and _STRINGS[k] == window[::-1] else others).add(alt)
    return sorted(swaps), sorted(others - swaps)


def strength(evidence: np.ndarray) -> tuple:
    """Sort key of a sequence's evidence: fewer uncovered bonds, then more matched ions, then more intensity."""
    return (int(evidence[2]), -int(evidence[0]), -float(evidence[1]))


def uniqueness(seq: str, mz: np.ndarray, intensity: np.ndarray, precursor_mz: float, charge: int) -> dict:
    """Test ``seq`` against the alternatives of the same precursor mass, one family after the other.

    An alternative beats the key when it matches at least as many ions and at least as much intensity and leaves no
    more bonds uncovered. Returns the verdict (the family of the first alternative that beats the key, None when the
    key is unique), the strongest alternative seen with its evidence, how many alternatives were scored, and the de
    novo paths (best first; only computed when the first two families pass).
    """
    target = (precursor_mz - denovo.PROTON) * charge - denovo.H2O
    tolerance = ALTERNATIVE_PPM * 1e-6 * (target + denovo.H2O)
    key = explain([seq], mz, intensity, charge)[0]
    swaps, others = replacements(seq, target, tolerance)
    result = {"verdict": None, "key": key, "best": None, "best_evidence": None, "tested": 0, "paths": []}
    for family in ("adjacent swap", "1-3 residue replacement", "de novo path"):
        if family == "adjacent swap":
            alternatives = swaps
        elif family == "1-3 residue replacement":
            alternatives = others
        else:
            result["paths"] = denovo.sequence(mz, intensity, precursor_mz, charge, k=DENOVO_ALTERNATIVES)
            seen = set(swaps) | set(others)
            alternatives = [
                p for p in result["paths"] if p != seq and p not in seen and abs(residue_mass(p) - target) <= tolerance
            ]
        if not alternatives:
            continue
        result["tested"] += len(alternatives)
        evidence = explain(alternatives, mz, intensity, charge)
        beats = np.flatnonzero(
            (evidence[:, 0] >= key[0]) & (evidence[:, 1] >= key[1] * (1 - INTENSITY_SLACK)) & (evidence[:, 2] <= key[2])
        )
        pool = beats if len(beats) else range(len(alternatives))
        top = min(pool, key=lambda i: (strength(evidence[i]), alternatives[i]))
        if len(beats) or result["best"] is None or strength(evidence[top]) < strength(result["best_evidence"]):
            result["best"], result["best_evidence"] = alternatives[top], evidence[top]
        if len(beats):
            result["verdict"] = family
            return result
    return result


# --------------------------------------------------------------------------------------
# Staging: one source file at a time
# --------------------------------------------------------------------------------------
def file_tag(path: str) -> str:
    """``test-00000``, ``train-00003``, ... from the source file path."""
    return Path(path).name.split("-of-")[0]


def stage_settings() -> dict:
    """Every constant that shapes the stage, in its JSON form (so it compares equal to a stored copy)."""
    settings = {
        "stage_version": STAGE_VERSION,
        "hf_revision": HF_REVISION,
        "pools": POOLS,
        "excluded_pools": EXCLUDED_POOLS,
        "charges": CHARGES,
        "length": [MIN_LENGTH, MAX_LENGTH],
        "min_peaks": MIN_PEAKS,
        "precursor_ppm": PRECURSOR_PPM,
        "fragment_ppm": FRAGMENT_PPM,
        "alternative_ppm": ALTERNATIVE_PPM,
        "denovo_alternatives": DENOVO_ALTERNATIVES,
        "intensity_slack": INTENSITY_SLACK,
        "denovo": {
            "node_penalty": denovo.NODE_PENALTY,
            "node_ppm": denovo.NODE_PPM,
            "edge_ppm": denovo.EDGE_PPM,
            "edge_slack": denovo.EDGE_SLACK,
            "edge_error_penalty": denovo.EDGE_ERROR_PENALTY,
            "top_k": denovo.TOP_K,
        },
        "seed": SEED,
    }
    return json.loads(json.dumps(settings))


def spectrum_order(source_id: str, evidence: np.ndarray, total_intensity: float) -> tuple:
    """Rank of a peptide's spectra: fewest uncovered bonds, most matched ions, most matched intensity, seeded hash."""
    tie = hashlib.sha256(f"{SEED}:spectrum:{source_id}".encode()).hexdigest()
    return (int(evidence[2]), -int(evidence[0]), -round(float(evidence[1]) / total_intensity, 12), tie)


def read_candidates(path: Path, tag: str, row_groups: int | None) -> tuple[dict[str, list[dict]], Counter, Counter]:
    """Candidate spectra of one source file grouped by peptide, the funnel by first failed rule, and rows per pool."""
    parquet = pq.ParquetFile(path)
    funnel: Counter = Counter()
    pools: Counter = Counter()
    by_peptide: dict[str, list[dict]] = defaultdict(list)
    row0 = 0
    for g in range(parquet.metadata.num_row_groups if row_groups is None else row_groups):
        table = parquet.read_row_group(g, columns=SOURCE_COLUMNS)
        meta = table.drop_columns(["mz_array", "intensity_array"]).to_pydict()
        mz_list = table.column("mz_array").combine_chunks()
        int_list = table.column("intensity_array").combine_chunks()
        offsets = mz_list.offsets.to_numpy()
        assert np.array_equal(offsets, int_list.offsets.to_numpy())
        mz_all = mz_list.values.to_numpy()
        int_all = int_list.values.to_numpy()
        for r in range(table.num_rows):
            pool = meta["experiment_name"][r]
            pools[pool] += 1
            mz32 = mz_all[offsets[r] : offsets[r + 1]]
            seq = tokens_of(meta["modified_sequence"][r])
            assert meta["sequence"][r] == meta["modified_sequence"][r].replace("(ox)", "")
            charge = meta["precursor_charge"][r]
            precursor = meta["precursor_mz"][r]
            mz = mz32.astype(np.float64)
            assert len(mz) < 2 or np.all(np.diff(mz) > 0), "peaks are not sorted"
            rule = first_failed_rule(pool, charge, seq, mz, precursor)
            funnel[rule or "candidate"] += 1
            if rule:
                continue
            intensity32 = int_all[offsets[r] : offsets[r + 1]]
            intensity = intensity32.astype(np.float64)
            source_id = f"{tag}:{row0 + r}"
            evidence = explain([seq], mz, intensity, charge)[0]
            by_peptide[seq].append(
                {
                    "source_id": source_id,
                    "hf_row": row0 + r,
                    "pool": pool,
                    "scan_number": meta["scan_number"][r],
                    "evidence_index": meta["evidence_index"][r],
                    "peptide": meta["sequence"][r],
                    "modified_sequence": meta["modified_sequence"][r],
                    "key": seq,
                    "charge": charge,
                    "precursor_mz": precursor,
                    "mz": mz32.copy(),
                    "intensity": intensity32.copy(),
                    "order": spectrum_order(source_id, evidence, float(intensity.sum())),
                }
            )
        row0 += table.num_rows
    return by_peptide, funnel, pools


def choose_spectra(by_peptide: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    """For each peptide, test its spectra in rank order until one is unique. Returns the accepted spectra (one per
    peptide that has one) and every tested spectrum with its verdict."""
    accepted, tested = [], []
    for seq in sorted(by_peptide):
        spectra = sorted(by_peptide[seq], key=lambda c: c["order"])
        for position, c in enumerate(spectra):
            mz, intensity = c["mz"].astype(np.float64), c["intensity"].astype(np.float64)
            result = uniqueness(seq, mz, intensity, c["precursor_mz"], c["charge"])
            total = float(intensity.sum())
            best = result["best_evidence"]
            tested.append(
                {
                    "source_id": c["source_id"],
                    "key": seq,
                    "order_uncovered": c["order"][0],
                    "order_ions": -c["order"][1],
                    "order_intensity": -c["order"][2],
                    "position": position,
                    "verdict": result["verdict"] or "unique",
                    "alternative": result["best"],
                }
            )
            if result["verdict"] is None:
                key = result["key"]
                accepted.append(
                    {
                        **{k: v for k, v in c.items() if k != "order"},
                        "spectra_of_peptide": len(spectra),
                        "tested_before": position,
                        "matched_ions": int(key[0]),
                        "matched_intensity_fraction": float(key[1]) / total,
                        "uncovered_bonds": int(key[2]),
                        "alternatives_checked": result["tested"],
                        "runner_up": result["best"],
                        "runner_up_matched_ions": None if best is None else int(best[0]),
                        "runner_up_intensity_fraction": None if best is None else float(best[1]) / total,
                        "runner_up_uncovered_bonds": None if best is None else int(best[2]),
                        "denovo_paths": result["paths"],
                    }
                )
                break
    return accepted, tested


def stage_file(work: Path, index: int, row_groups: int | None) -> dict:
    """Download one source file, stage its accepted and tested spectra, delete it. Returns the file's summary."""
    path, size, sha256 = SOURCE_FILES[index]
    tag = file_tag(path)
    stage = work / "stage"
    summary_path = stage / f"{tag}.json"
    if summary_path.exists():
        return json.loads(summary_path.read_text())
    local = work / "downloads" / Path(path).name
    started = time.time()
    download(HF_BASE + path, local, sha256, size)
    by_peptide, funnel, pools = read_candidates(local, tag, row_groups)
    read_s = time.time() - started
    accepted, tested = choose_spectra(by_peptide)
    stage.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(accepted, schema=ACCEPTED_SCHEMA), stage / f"{tag}-accepted.parquet")
    pq.write_table(pa.Table.from_pylist(tested, schema=TESTED_SCHEMA), stage / f"{tag}-tested.parquet")
    summary = {
        "file": path,
        "tag": tag,
        "sha256": sha256,
        "row_groups": row_groups,
        "rows": sum(pools.values()),
        "rows_by_pool": dict(sorted(pools.items())),
        "funnel": dict(funnel.most_common()),
        "candidate_peptides": len(by_peptide),
        "tested_spectra": len(tested),
        "verdicts": dict(Counter(t["verdict"] for t in tested).most_common()),
        "accepted": len(accepted),
        "seconds": {"download_and_rules": round(read_s), "uniqueness": round(time.time() - started - read_s)},
        "settings": stage_settings(),
    }
    summary_path.write_text(json.dumps(summary, indent=1))
    local.unlink()
    return summary


ACCEPTED_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("hf_row", pa.int64()),
        ("pool", pa.string()),
        ("scan_number", pa.int64()),
        ("evidence_index", pa.int64()),
        ("peptide", pa.string()),
        ("modified_sequence", pa.string()),
        ("key", pa.string()),
        ("charge", pa.int64()),
        ("precursor_mz", pa.float64()),
        ("mz", pa.list_(pa.float32())),
        ("intensity", pa.list_(pa.float32())),
        ("spectra_of_peptide", pa.int64()),
        ("tested_before", pa.int64()),
        ("matched_ions", pa.int64()),
        ("matched_intensity_fraction", pa.float64()),
        ("uncovered_bonds", pa.int64()),
        ("alternatives_checked", pa.int64()),
        ("runner_up", pa.string()),
        ("runner_up_matched_ions", pa.int64()),
        ("runner_up_intensity_fraction", pa.float64()),
        ("runner_up_uncovered_bonds", pa.int64()),
        ("denovo_paths", pa.list_(pa.string())),
    ]
)
TESTED_SCHEMA = pa.schema(
    [
        ("source_id", pa.string()),
        ("key", pa.string()),
        ("order_uncovered", pa.int64()),
        ("order_ions", pa.int64()),
        ("order_intensity", pa.float64()),
        ("position", pa.int64()),
        ("verdict", pa.string()),
        ("alternative", pa.string()),
    ]
)


def stage_all(work: Path, indices: list[int], row_groups: int | None, workers: int) -> list[dict]:
    settings_path = work / "stage" / "settings.json"
    if settings_path.exists() and json.loads(settings_path.read_text()) != stage_settings():
        raise SystemExit("the stage was built with different settings; use a new work directory")
    settings_path.parent.mkdir(parents=True, exist_ok=True)
    settings_path.write_text(json.dumps(stage_settings(), indent=1))
    summaries = {}
    with ProcessPoolExecutor(workers) as pool:
        futures = {pool.submit(stage_file, work, i, row_groups): i for i in indices}
        for future in as_completed(futures):
            s = future.result()
            summaries[futures[future]] = s
            print(f"staged {s['tag']}: {s['rows']} rows, {s['accepted']} accepted, {s['seconds']}", flush=True)
    return [summaries[i] for i in indices]


def census_file(work: Path, index: int) -> dict:
    """Peak counts of one source file's spectra that pass the pool, charge, modification and length rules."""
    path, size, sha256 = SOURCE_FILES[index]
    local = work / "downloads" / Path(path).name
    download(HF_BASE + path, local, sha256, size)
    parquet = pq.ParquetFile(local)
    peaks: Counter = Counter()
    for g in range(parquet.metadata.num_row_groups):
        table = parquet.read_row_group(
            g, columns=["experiment_name", "modified_sequence", "precursor_charge", "mz_array"]
        )
        offsets = table.column("mz_array").combine_chunks().offsets.to_numpy()
        meta = table.drop_columns(["mz_array"]).to_pydict()
        for r in range(table.num_rows):
            seq = tokens_of(meta["modified_sequence"][r])
            if (
                meta["experiment_name"][r] in POOLS
                and meta["precursor_charge"][r] in CHARGES
                and seq is not None
                and MIN_LENGTH <= len(seq) <= MAX_LENGTH
            ):
                peaks[int(offsets[r + 1] - offsets[r])] += 1
    local.unlink()
    return {"file": path, "sha256": sha256, "peaks": {str(k): v for k, v in sorted(peaks.items())}}


def peak_census(work: Path) -> dict:
    """The peak-count distribution of the source (``SPARSE_PEAKS`` comes from it), one file at a time, into the stage."""
    path = work / "stage" / "peak_census.json"
    if path.exists():
        return json.loads(path.read_text())
    files = [census_file(work, i) for i in range(len(SOURCE_FILES))]
    total: Counter = Counter()
    for f in files:
        total.update({int(k): v for k, v in f["peaks"].items()})
    counts = np.repeat(np.array(sorted(total)), [total[k] for k in sorted(total)])
    census = {
        "population": "rows of the CC0 pools with charge 2 or 3, length 7 to 25 and no modification but M(ox)",
        "spectra": int(len(counts)),
        "percentiles": {str(q): int(np.percentile(counts, q, method="lower")) for q in (5, 10, 25, 50, 75, 90)},
        "files": files,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(census, indent=1))
    return census


# --------------------------------------------------------------------------------------
# Assembly
# --------------------------------------------------------------------------------------
def task_id(source_id: str) -> str:
    return hashlib.sha1(f"{SEED}:{source_id}".encode()).hexdigest()[:12]


def case_of(key: str) -> str:
    """The unmodified peptide with L for I and L: the independent case."""
    return key.replace("m", "M")


def mgf(precursor_mz: float, charge: int, mz: np.ndarray, intensity: np.ndarray) -> bytes:
    lines = ["BEGIN IONS", f"PEPMASS={precursor_mz:.5f}", f"CHARGE={charge}+"]
    lines += [f"{m:.5f} {i:.1f}" for m, i in zip(mz.astype(np.float64), intensity.astype(np.float64))]
    lines += ["END IONS", ""]
    return "\n".join(lines).encode("ascii")


def load_stage(work: Path, summaries: list[dict]) -> tuple[pa.Table, pa.Table]:
    for s in summaries:
        if s["settings"] != stage_settings():
            raise SystemExit(f"{s['tag']} was staged with different settings")
    accepted = pa.concat_tables([pq.read_table(work / "stage" / f"{s['tag']}-accepted.parquet") for s in summaries])
    tested = pa.concat_tables([pq.read_table(work / "stage" / f"{s['tag']}-tested.parquet") for s in summaries])
    return accepted, tested


def best_per_peptide(accepted: pa.Table) -> list[int]:
    """Row indices of the best accepted spectrum of each peptide over all files (same order as within a file)."""
    meta = accepted.select(
        ["source_id", "key", "uncovered_bonds", "matched_ions", "matched_intensity_fraction"]
    ).to_pydict()
    best: dict[str, tuple] = {}
    for r, (sid, key, unc, ions, frac) in enumerate(
        zip(
            meta["source_id"],
            meta["key"],
            meta["uncovered_bonds"],
            meta["matched_ions"],
            meta["matched_intensity_fraction"],
        )
    ):
        order = (unc, -ions, -round(frac, 12), hashlib.sha256(f"{SEED}:spectrum:{sid}".encode()).hexdigest(), r)
        if key not in best or order < best[key]:
            best[key] = order
    return sorted(v[-1] for v in best.values())


def kmer_groups(cases: list[str]) -> dict[str, str]:
    """Union of peptides that share a ``KMER``-residue stretch; each group is named by its smallest member."""
    parent = {c: c for c in cases}

    def root(c: str) -> str:
        while parent[c] != c:
            parent[c] = parent[parent[c]]
            c = parent[c]
        return c

    first_owner: dict[str, str] = {}
    for c in sorted(cases):
        for i in range(len(c) - KMER + 1):
            owner = first_owner.setdefault(c[i : i + KMER], c)
            a, b = root(owner), root(c)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {c: root(c) for c in cases}


def assign_splits(group_sizes: dict[str, int]) -> dict[str, str]:
    """Groups in seeded hash order fill test, then validation, to their share of tasks; the rest and every group
    above ``LARGE_GROUP_SHARE`` go to train."""
    total = sum(group_sizes.values())
    order = sorted(group_sizes, key=lambda g: hashlib.sha256(f"{SEED}:split:{g}".encode()).hexdigest())
    targets = {s: SPLIT_SHARES[s] * total for s in ("test", "validation")}
    filled = Counter()
    split_of = {}
    for g in order:
        n = group_sizes[g]
        split = "train"
        if n <= LARGE_GROUP_SHARE * total:
            for s in ("test", "validation"):
                if filled[s] < targets[s]:
                    split = s
                    break
        split_of[g] = split
        filled[split] += n
    return split_of


def normalized(answer: str) -> str:
    return answer.upper().replace("I", "L")


def residue_tokens(answer: str) -> list[str]:
    """The residues of an answer, upper case with I written as L; ``M(OX)`` is one residue."""
    return re.findall(r"M\(OX\)|[A-Z]", normalized(answer))


def orderings(answer: str) -> int:
    """Number of distinct orderings of the residues (I and L the same)."""
    tokens = residue_tokens(answer)
    n = math.factorial(len(tokens))
    for count in Counter(tokens).values():
        n //= math.factorial(count)
    return n


def composition_guesses(answer: str) -> set[str]:
    """Orderings a guesser who knows only the residues would try: sorted up and down, each also with K and R moved to
    the end, and every ordering when there are at most ``BLIND_GUESSES``."""
    tokens = residue_tokens(answer)
    guesses = set()
    for base in (sorted(tokens), sorted(tokens, reverse=True)):
        guesses.add("".join(base))
        guesses.add("".join([t for t in base if t not in "KR"] + [t for t in base if t in "KR"]))
    if orderings(answer) <= BLIND_GUESSES:
        guesses |= {"".join(p) for p in itertools.permutations(tokens)}
    return guesses


def guess_policies(rows: list[dict], only: list[dict] | None = None) -> dict[str, set[str]]:
    """Task ids each blind policy passes, among ``only`` (default: ``rows``). The mass-bin prior uses the train rows of
    ``rows`` in other groups only."""
    train_bins: dict[tuple[int, int], Counter] = defaultdict(Counter)
    train_groups: dict[tuple[int, int, str], Counter] = defaultdict(Counter)
    for r in rows:
        if r["split"] == "train":
            b = (r["length"], int(r["precursor_mass"] // MASS_BIN_DA))
            train_bins[b][normalized(r["answer"])] += 1
            train_groups[(*b, r["group_id"])][normalized(r["answer"])] += 1
    passed = {"mass_bin_prior": set(), "composition": set()}
    for r in rows if only is None else only:
        b = (r["length"], int(r["precursor_mass"] // MASS_BIN_DA))
        counts = train_bins[b] - train_groups[(*b, r["group_id"])] if r["split"] == "train" else train_bins[b]
        if counts:
            mode = min(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
            if mode == normalized(r["answer"]):
                passed["mass_bin_prior"].add(r["task_id"])
        if normalized(r["answer"]) in composition_guesses(r["answer"]):
            passed["composition"].add(r["task_id"])
    return passed


def memory_genes(case: str, proteins: dict) -> list[str]:
    return sorted({p["symbol"] for p in proteins.values() if case in p["sequence"].replace("I", "L")})


def task_rows(accepted: pa.Table, chosen: list[int], proteins: dict) -> list[dict]:
    meta = accepted.drop_columns(["mz", "intensity"]).take(chosen).to_pylist()
    for m in meta:
        key = m["key"]
        total = residue_mass(key) + denovo.H2O
        m.pop("denovo_paths")
        project, pool_type = POOLS[m["pool"]]
        expected = theoretical_mz(key, m["charge"])
        m.update(
            {
                "task_id": task_id(m["source_id"]),
                "case_id": case_of(key),
                "question": QUESTION,
                "answer": m["modified_sequence"],
                "task_file_name": TASK_FILE_NAME,
                "length": len(key),
                "oxidised": "m" in key,
                "precursor_mass": total,
                "precursor_error_ppm": (m["precursor_mz"] - expected) / expected * 1e6,
                "runner_up": None if m["runner_up"] is None else denovo.answer_form(m["runner_up"]),
                "memory_genes": memory_genes(case_of(key), proteins),
                "pool_type": pool_type,
                "pride_project": project,
                "hf_file": next(p for p, _, _ in SOURCE_FILES if file_tag(p) == m["source_id"].split(":")[0]),
                "log10_orderings": math.log10(orderings(m["modified_sequence"])),
            }
        )
        m["memory_risk"] = bool(m["memory_genes"])
        m["runner_up_close"] = m["runner_up"] is not None and (
            m["runner_up_matched_ions"] >= m["matched_ions"]
            and m["runner_up_uncovered_bonds"] <= m["uncovered_bonds"]
            and m["runner_up_intensity_fraction"] >= CLOSE_INTENSITY * m["matched_intensity_fraction"]
        )
        m["n_peaks"] = None
    return meta


def program_flags(task_file: bytes, key: str) -> dict:
    """The de novo program's and the re-ranker's top five on the task file, and the key's place in each (0: absent)."""
    paths, reranked = denovo.program(task_file)
    dp, rr = paths[: denovo.TOP_K], reranked[: denovo.TOP_K]
    dp_rank = dp.index(key) + 1 if key in dp else 0
    return {
        "dp_top5": [denovo.answer_form(p) for p in dp],
        "dp_rank": dp_rank,
        "dp_solved": dp_rank == 1,
        "rerank_top5": [denovo.answer_form(p) for p in rr],
        "rerank_rank": rr.index(key) + 1 if key in rr else 0,
    }


def in_hard(row: dict, min_length: int = HARD_MIN_LENGTH) -> bool:
    return row["length"] >= min_length and row["dp_rank"] == 0 and row["rerank_rank"] == 0


# --------------------------------------------------------------------------------------
# Variant rows of ``hard``: sparse and co-isolated spectra
# --------------------------------------------------------------------------------------
def seeded_unit(label: str) -> float:
    """A number in [0, 1) from the build seed and ``label``."""
    return int(hashlib.sha256(f"{SEED}:{label}".encode()).hexdigest()[:13], 16) / 16**13


def variant_kind(case: str) -> str:
    return VARIANT_KINDS[int(hashlib.sha256(f"{SEED}:variant-kind:{case}".encode()).hexdigest(), 16) % 2]


def sparse_peaks(source_task_id: str) -> int:
    lo, hi = SPARSE_PEAKS
    return lo + int(seeded_unit(f"sparse-peaks:{source_task_id}") * (hi - lo + 1))


def partner_ratio(source_task_id: str) -> float:
    lo, hi = PARTNER_RATIO
    return round(lo + (hi - lo) * seeded_unit(f"partner-ratio:{source_task_id}"), 3)


def sparse_file(task_file: bytes, n: int) -> bytes | None:
    """The task file with only its ``n`` most intense peaks (ties: lower m/z first), or None when it has no more."""
    precursor, charge, mz, intensity = denovo.parse_mgf(task_file)
    if len(mz) <= n:
        return None
    keep = np.sort(np.argsort(-intensity, kind="stable")[:n])
    return mgf(precursor, charge, mz[keep], intensity[keep])


def merge_peaks(mz: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Peaks sorted by m/z (stronger first at equal m/z); a peak within ``MERGE_PPM`` of the previous one joins its
    group. A group keeps its strongest peak's m/z and the summed intensity (added in sorted order)."""
    order = sorted(range(len(mz)), key=lambda i: (mz[i], -intensity[i]))
    groups: list[list[float]] = []  # [m/z of the strongest, last m/z, summed intensity, strongest intensity]
    for i in order:
        m, v = float(mz[i]), float(intensity[i])
        if groups and m - groups[-1][1] <= MERGE_PPM * 1e-6 * m:
            g = groups[-1]
            g[1], g[2] = m, g[2] + v
            if v > g[3]:
                g[0], g[3] = m, v
        else:
            groups.append([m, m, v, v])
    return np.array([g[0] for g in groups]), np.array([g[2] for g in groups])


def coisolated_file(target_file: bytes, partner_file: bytes, ratio: float) -> bytes:
    """The target's peaks plus the partner's, scaled to ``ratio`` of the target's total ion current, merged; the
    header (precursor m/z and charge) stays the target's."""
    precursor, charge, mz, intensity = denovo.parse_mgf(target_file)
    _, _, pmz, pintensity = denovo.parse_mgf(partner_file)
    scale = ratio * float(np.sum(intensity)) / float(np.sum(pintensity))
    merged_mz, merged_intensity = merge_peaks(
        np.concatenate([mz, pmz]), np.concatenate([intensity, pintensity * scale])
    )
    return mgf(precursor, charge, merged_mz, merged_intensity)


def backbone_ions(seq: str) -> np.ndarray:
    """Per bond: b and y ions, singly and doubly charged (bonds x 4)."""
    m = np.array([denovo.RESIDUES[c] for c in seq])
    prefix = np.cumsum(m)[:-1]
    b = prefix + denovo.PROTON
    y = m.sum() - prefix + denovo.H2O + denovo.PROTON
    return np.stack([b, y, (b + denovo.PROTON) / 2, (y + denovo.PROTON) / 2], axis=1)


def all_fragments(seq: str) -> np.ndarray:
    """b, a and y ions of ``seq``, singly and doubly charged, sorted."""
    table = backbone_ions(seq)
    a = table[:, 0] - denovo.CO
    return np.sort(np.concatenate([table.ravel(), a, (a + denovo.PROTON) / 2]))


def covered_bonds(seq: str, mz: np.ndarray, partner: str | None = None) -> np.ndarray:
    """Per bond: whether a b or y ion (1+ or 2+) matches a peak within ``FRAGMENT_PPM`` that matches no fragment of
    ``partner``."""
    table = backbone_ions(seq)
    peak, hit = nearest_match(mz, table.ravel(), FRAGMENT_PPM)
    if partner is not None:
        fragments = all_fragments(partner)
        _, clash = nearest_match(fragments, mz[peak], FRAGMENT_PPM)
        hit &= ~clash
    return hit.reshape(table.shape).any(axis=1)


def strict_test(seq: str, task_file: bytes) -> dict:
    """The key against every adjacent swap, 1-3 residue replacement and ``STRICT_PATHS`` de novo path of the same
    mass, by the re-ranker's evidence order (fewest uncovered bonds, most ions, most intensity): passes only when the
    key is strictly first. Returns the verdict, the key's evidence and the strongest alternative with its evidence."""
    precursor, charge, mz, intensity = denovo.parse_mgf(task_file)
    target = (precursor - denovo.PROTON) * charge - denovo.H2O
    tolerance = ALTERNATIVE_PPM * 1e-6 * (target + denovo.H2O)
    swaps, others = replacements(seq, target, tolerance)
    paths = denovo.sequence(mz, intensity, precursor, charge, k=STRICT_PATHS)
    alternatives = sorted(
        set(swaps) | set(others) | {p for p in paths if p != seq and abs(residue_mass(p) - target) <= tolerance}
    )
    key = explain([seq], mz, intensity, charge)[0]
    best, best_evidence = None, None
    if alternatives:
        evidence = explain(alternatives, mz, intensity, charge)
        top = min(range(len(alternatives)), key=lambda i: (strength(evidence[i]), alternatives[i]))
        best, best_evidence = alternatives[top], evidence[top]
    return {
        "strict": best is None or strength(best_evidence) > strength(key),
        "key": key,
        "total": float(np.sum(intensity)),
        "n_peaks": len(mz),
        "alternatives": len(alternatives),
        "best": best,
        "best_evidence": best_evidence,
    }


def variant_check(seq: str, task_file: bytes, partner: str | None) -> tuple[str | None, dict]:
    """The variant rules on a shipped file: every bond covered (by an ion the partner does not explain), neither
    filter program solves it at top-5, and the key is strictly best. Returns the first rule broken (None: kept) and
    the row fields."""
    _, _, mz, _ = denovo.parse_mgf(task_file)
    if not covered_bonds(seq, mz, partner).all():
        return "a bond without a b or y ion", {}
    flags = program_flags(task_file, seq)
    if flags["dp_rank"] or flags["rerank_rank"]:
        return "a filter program solves it", {}
    test = strict_test(seq, task_file)
    if not test["strict"]:
        return "another sequence explains it as well", {}
    key, best = test["key"], test["best_evidence"]
    fields = {
        **flags,
        "n_peaks": test["n_peaks"],
        "matched_ions": int(key[0]),
        "matched_intensity_fraction": float(key[1]) / test["total"],
        "uncovered_bonds": int(key[2]),
        "alternatives_checked": test["alternatives"],
        "runner_up": None if test["best"] is None else denovo.answer_form(test["best"]),
        "runner_up_matched_ions": None if best is None else int(best[0]),
        "runner_up_intensity_fraction": None if best is None else float(best[1]) / test["total"],
        "runner_up_uncovered_bonds": None if best is None else int(best[2]),
    }
    return None, fields


def make_variant(job: dict) -> dict:
    """One variant row's file and fields from its source task (and partner candidates), or the rule that stops it."""
    seq = job["key"]
    if job["kind"] == "sparse":
        task_file = sparse_file(job["task_file"], job["n"])
        if task_file is None:
            return {"verdict": "no more peaks than N"}
        verdict, fields = variant_check(seq, task_file, None)
        return {"verdict": verdict, "task_file": task_file, "fields": fields}
    if not job["partners"]:
        return {"verdict": "no partner in the isolation window"}
    verdict = None
    for partner_id, partner_key, partner_file in job["partners"]:
        task_file = coisolated_file(job["task_file"], partner_file, job["ratio"])
        verdict, fields = variant_check(seq, task_file, partner_key)
        if verdict is None:
            return {"verdict": None, "task_file": task_file, "fields": fields, "partner": partner_id}
    return {"verdict": verdict}


def variant_jobs(kept: list[dict], files: dict[str, bytes]) -> list[dict]:
    """One job per case of at least ``min(VARIANT_SWEEP)`` residues with no row in plain ``hard``: its source row
    (seeded among the case's rows), its kind (seeded by case), N or the ratio, and the partner candidates."""
    hard_cases = {r["case_id"] for r in kept if r["hard"]}
    by_case: dict[str, list[dict]] = defaultdict(list)
    for r in kept:
        if r["length"] >= min(VARIANT_SWEEP) and r["case_id"] not in hard_cases:
            by_case[r["case_id"]].append(r)
    pool: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for r in kept:
        pool[(r["split"], r["charge"])].append(r)
    for members in pool.values():
        members.sort(key=lambda r: (r["precursor_mz"], r["task_id"]))
    pool_mz = {k: np.array([r["precursor_mz"] for r in v]) for k, v in pool.items()}
    jobs = []
    for case in sorted(by_case):
        source = min(
            by_case[case], key=lambda r: hashlib.sha256(f"{SEED}:variant-row:{r['task_id']}".encode()).digest()
        )
        job = {
            "source": source,
            "key": source["key"],
            "kind": variant_kind(case),
            "task_file": files[source["task_id"]],
        }
        if job["kind"] == "sparse":
            job["n"] = sparse_peaks(source["task_id"])
        else:
            job["ratio"] = partner_ratio(source["task_id"])
            k = (source["split"], source["charge"])
            lo, hi = np.searchsorted(
                pool_mz[k], [source["precursor_mz"] - ISOLATION_MZ, source["precursor_mz"] + ISOLATION_MZ]
            )
            candidates = [
                p
                for p in pool[k][lo:hi]
                if abs(p["precursor_mz"] - source["precursor_mz"]) <= ISOLATION_MZ
                and p["group_id"] != source["group_id"]
                and abs(p["precursor_mass"] - source["precursor_mass"])
                > PARTNER_MIN_PPM * 1e-6 * source["precursor_mass"]
            ]
            candidates.sort(
                key=lambda p: hashlib.sha256(f"{SEED}:partner:{source['task_id']}:{p['task_id']}".encode()).digest()
            )
            job["candidates"] = len(candidates)
            job["partners"] = [(p["task_id"], p["key"], files[p["task_id"]]) for p in candidates[:PARTNER_ATTEMPTS]]
        jobs.append(job)
    return jobs


def variant_rows(kept: list[dict], files: dict[str, bytes], workers: int) -> tuple[list[dict], dict]:
    """Build every variant row (sources of at least ``min(VARIANT_SWEEP)`` residues), apply the guess filters, pick
    the minimum length and return the kept variant rows (their files added to ``files``) and the counts."""
    jobs = variant_jobs(kept, files)
    results = []
    with ProcessPoolExecutor(workers, mp_context=WORKER_CONTEXT) as pool:
        for start in range(0, len(jobs), VARIANT_BATCH):
            batch = [{k: v for k, v in j.items() if k != "source"} for j in jobs[start : start + VARIANT_BATCH]]
            results += pool.map(make_variant, batch, chunksize=16)
            print(f"variants: {len(results)} of {len(jobs)} cases", flush=True)
    by_id = {r["task_id"]: r for r in kept}
    made = []
    for job, result in zip(jobs, results):
        job["verdict"] = result["verdict"]
        if result["verdict"] is not None:
            continue
        src = job["source"]
        partner = by_id[result["partner"]] if job["kind"] == "coisolated" else None
        source_id = f"{job['kind']}:{src['source_id']}" + (f"+{partner['source_id']}" if partner else "")
        row = dict(src)
        row.update(result["fields"])
        row.update(
            {
                "task_id": task_id(source_id),
                "source_id": source_id,
                "variant": job["kind"],
                "source_task_id": src["task_id"],
                "partner_task_id": partner["task_id"] if partner else None,
                "partner_ratio": job["ratio"] if partner else None,
                "hard": True,
                "file_size": len(result["task_file"]),
            }
        )
        row["dp_solved"] = row["dp_rank"] == 1
        row["runner_up_close"] = row["runner_up"] is not None and (
            row["runner_up_matched_ions"] >= row["matched_ions"]
            and row["runner_up_uncovered_bonds"] <= row["uncovered_bonds"]
            and row["runner_up_intensity_fraction"] >= CLOSE_INTENSITY * row["matched_intensity_fraction"]
        )
        files[row["task_id"]] = result["task_file"]
        made.append(row)
    guessed = guess_policies(kept, only=made)
    guessable = set().union(*guessed.values())
    made = [r for r in made if r["task_id"] not in guessable]
    sweep = {}
    for n in VARIANT_SWEEP:
        sweep[str(n)] = {
            split: {
                kind: {
                    "cases": sum(
                        j["source"]["split"] == split and j["kind"] == kind and j["source"]["length"] >= n for j in jobs
                    ),
                    "kept": sum(r["split"] == split and r["variant"] == kind and r["length"] >= n for r in made),
                }
                for kind in VARIANT_KINDS
            }
            for split in SPLITS
        }
    passing = [
        n for n in VARIANT_SWEEP if sum(sweep[str(n)]["test"][k]["kept"] for k in VARIANT_KINDS) >= VARIANT_TEST_TARGET
    ]
    min_length = max(passing) if passing else min(VARIANT_SWEEP)
    in_range = [j for j in jobs if j["source"]["length"] >= min_length]
    counts = {
        "min_length": min_length,
        "by_min_length": sweep,
        "verdicts": {
            kind: dict(
                Counter(
                    "kept" if j["verdict"] is None else j["verdict"] for j in in_range if j["kind"] == kind
                ).most_common()
            )
            for kind in VARIANT_KINDS
        },
        "guessable_by_policy": {p: len(v) for p, v in guessed.items()},
        "partner_candidates_median": float(
            np.median([j["candidates"] for j in in_range if j["kind"] == "coisolated"] or [0])
        ),
    }
    return [r for r in made if r["length"] >= min_length], counts


def features(config: str = "tasks"):
    from datasets import Features, List, Value

    columns = {
        "task_id": Value("string"),
        "source_id": Value("string"),
        "group_id": Value("string"),
        "case_id": Value("string"),
        "rank": Value("int32"),
        "question": Value("string"),
        "answer": Value("string"),
        "task_file": Value("binary"),
        "task_file_name": Value("string"),
        "peptide": Value("string"),
        "length": Value("int32"),
        "oxidised": Value("bool"),
        "charge": Value("int32"),
        "precursor_mz": Value("float64"),
        "precursor_mass": Value("float64"),
        "precursor_error_ppm": Value("float64"),
        "n_peaks": Value("int32"),
        "matched_ions": Value("int32"),
        "matched_intensity_fraction": Value("float64"),
        "uncovered_bonds": Value("int32"),
        "alternatives_checked": Value("int32"),
        "runner_up": Value("string"),
        "runner_up_matched_ions": Value("int32"),
        "runner_up_intensity_fraction": Value("float64"),
        "runner_up_uncovered_bonds": Value("int32"),
        "runner_up_close": Value("bool"),
        "dp_top5": List(Value("string")),
        "dp_rank": Value("int32"),
        "dp_solved": Value("bool"),
        "rerank_top5": List(Value("string")),
        "rerank_rank": Value("int32"),
        "hard": Value("bool"),
        "memory_risk": Value("bool"),
        "memory_genes": List(Value("string")),
        "log10_orderings": Value("float64"),
        "pool": Value("string"),
        "pool_type": Value("string"),
        "pride_project": Value("string"),
        "hf_file": Value("string"),
        "hf_row": Value("int64"),
        "scan_number": Value("int64"),
        "evidence_index": Value("int64"),
        "spectra_of_peptide": Value("int32"),
        "tested_before": Value("int32"),
    }
    if config == "hard":
        columns |= {
            "variant": Value("string"),
            "source_task_id": Value("string"),
            "partner_task_id": Value("string"),
            "partner_ratio": Value("float64"),
        }
    return Features(columns)


def write_splits(out: Path, rows_of: dict[str, list[dict]], files: dict[str, bytes]) -> dict:
    """Write both configs' parquet shards (in rank order); returns per-config, per-split counts."""
    from datasets import Dataset

    summary: dict[str, dict] = {}
    for config in CONFIGS:
        columns = features(config)
        rows = rows_of[config]
        (out / config).mkdir(parents=True)
        summary[config] = {}
        for split in SPLITS:
            members = sorted((r for r in rows if r["split"] == split), key=lambda r: r["rank"])
            records = {key: [files[r["task_id"]] if key == "task_file" else r[key] for r in members] for key in columns}
            dataset = Dataset.from_dict(records, features=columns)
            nbytes = sum(len(files[r["task_id"]]) for r in members)
            shards = max(1, -(-nbytes // SHARD_BYTES))
            for i in range(shards):
                dataset.shard(num_shards=shards, index=i, contiguous=True).to_parquet(
                    out / config / f"{split}-{i:05d}-of-{shards:05d}.parquet"
                )
            summary[config][split] = split_summary(members, nbytes, shards)
            print(f"{config}/{split}: {summary[config][split]['tasks']} tasks, {shards} shards", flush=True)
        summary[config]["all"] = split_summary(
            rows,
            sum(summary[config][s]["file_bytes"] for s in SPLITS),
            sum(summary[config][s]["shards"] for s in SPLITS),
        )
    return summary


def split_summary(members: list[dict], nbytes: int, shards: int) -> dict:
    return {
        "tasks": len(members),
        "cases": len({r["case_id"] for r in members}),
        "groups": len({r["group_id"] for r in members}),
        "shards": shards,
        "file_bytes": nbytes,
        "dp_solved": sum(r["dp_solved"] for r in members),
        "dp_top5": sum(r["dp_rank"] > 0 for r in members),
        "rerank_top5": sum(r["rerank_rank"] > 0 for r in members),
        "hard": sum(r["hard"] for r in members),
        "memory_risk": sum(r["memory_risk"] for r in members),
        "runner_up_close": sum(r["runner_up_close"] for r in members),
        "oxidised": sum(r["oxidised"] for r in members),
        "by_variant": dict(sorted(Counter(r.get("variant", "none") for r in members).items())),
        "by_pool_type": dict(sorted(Counter(r["pool_type"] for r in members).items())),
        "by_pool": dict(sorted(Counter(r["pool"] for r in members).items())),
        "by_charge": dict(sorted(Counter(str(r["charge"]) for r in members).items())),
        "length": {
            "min": min((r["length"] for r in members), default=0),
            "median": float(np.median([r["length"] for r in members])) if members else 0.0,
            "max": max((r["length"] for r in members), default=0),
        },
        "peaks": {
            "min": min((r["n_peaks"] for r in members), default=0),
            "median": float(np.median([r["n_peaks"] for r in members])) if members else 0.0,
            "max": max((r["n_peaks"] for r in members), default=0),
        },
        "file_size_max": max((r["file_size"] for r in members), default=0),
    }


def assemble(work: Path, out: Path, summaries: list[dict], sources: dict, partial: bool, workers: int) -> None:
    accepted, tested = load_stage(work, summaries)
    chosen = best_per_peptide(accepted)
    rows = task_rows(accepted, chosen, sources["proteins"])
    mz_col = accepted.column("mz").combine_chunks().take(pa.array(chosen))
    int_col = accepted.column("intensity").combine_chunks().take(pa.array(chosen))
    files: dict[str, bytes] = {}
    for k, r in enumerate(rows):
        mz = mz_col[k].values.to_numpy()
        intensity = int_col[k].values.to_numpy()
        files[r["task_id"]] = mgf(r["precursor_mz"], r["charge"], mz, intensity)
        r["n_peaks"] = len(mz)
        r["file_size"] = len(files[r["task_id"]])
    group_of = kmer_groups(sorted({r["case_id"] for r in rows}))
    for r in rows:
        r["group_id"] = group_of[r["case_id"]]
    group_sizes = Counter(r["group_id"] for r in rows)
    split_of = assign_splits(dict(group_sizes))
    for r in rows:
        r["split"] = split_of[r["group_id"]]
    passed = guess_policies(rows)
    guessable = set().union(*passed.values())
    kept = [r for r in rows if r["task_id"] not in guessable]
    for split in SPLITS:
        members = sorted(
            (r for r in kept if r["split"] == split),
            key=lambda r: hashlib.sha256(f"{SEED}:rank:{r['task_id']}".encode()).hexdigest(),
        )
        for rank, r in enumerate(members):
            r["rank"] = rank
    with ProcessPoolExecutor(workers, mp_context=WORKER_CONTEXT) as pool:
        flags = pool.map(program_flags, [files[r["task_id"]] for r in kept], [r["key"] for r in kept], chunksize=64)
        for r, f in zip(kept, flags):
            r.update(f)
            r["hard"] = in_hard(r)
    print(f"de novo program and re-ranker run on {len(kept)} task files", flush=True)
    base_counts = counts(summaries, accepted, tested, chosen, rows, kept, passed, group_sizes, split_of)
    del accepted, tested, mz_col, int_col
    variants, variant_counts = variant_rows(kept, files, workers)
    print(f"{len(variants)} variant rows (minimum length {variant_counts['min_length']})", flush=True)
    hard_rows = hard_config_rows(kept, variants)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    splits = write_splits(out, {"tasks": kept, "hard": hard_rows}, files)
    census = json.loads((work / "stage" / "peak_census.json").read_text())
    expected = tuple(census["percentiles"][str(q)] for q in SPARSE_PERCENTILES)
    assert expected == SPARSE_PEAKS, f"SPARSE_PEAKS should be {expected} (the peak census)"
    report = {
        "partial": partial,
        "configs": splits,
        "counts": base_counts | {"variants": variant_counts, "hard_rows": len(hard_rows)},
        "peak_census": {k: census[k] for k in ("population", "spectra", "percentiles")},
        "split_membership": {split: sorted({r["group_id"] for r in kept if r["split"] == split}) for split in SPLITS},
        "provenance": provenance(summaries, sources),
        "settings": settings(),
    }
    (out / "build_report.json").write_text(json.dumps(report, indent=1, sort_keys=True))
    (out / "README.md").write_text(dataset_card(report, None))
    print(json.dumps({"configs": {c: splits[c]["all"]["tasks"] for c in CONFIGS}}), flush=True)


def hard_config_rows(kept: list[dict], variants: list[dict]) -> list[dict]:
    """The ``hard`` config: the plain hard rows and the variant rows, all with ``HARD_QUESTION``, in a seeded order of
    their own per split."""
    plain = [
        dict(r, variant="none", source_task_id=r["task_id"], partner_task_id=None, partner_ratio=None)
        for r in kept
        if r["hard"]
    ]
    rows = [dict(r, question=HARD_QUESTION) for r in [*plain, *variants]]
    for split in SPLITS:
        members = sorted(
            (r for r in rows if r["split"] == split),
            key=lambda r: hashlib.sha256(f"{SEED}:hard-rank:{r['task_id']}".encode()).hexdigest(),
        )
        for rank, r in enumerate(members):
            r["rank"] = rank
    return rows


def counts(summaries, accepted, tested, chosen, rows, kept, passed, group_sizes, split_of) -> dict:
    """Every filter step: spectra by first failed rule, uniqueness verdicts, peptides, groups, guessable drops."""
    funnel: Counter = Counter()
    pools: Counter = Counter()
    for s in summaries:
        funnel.update(s["funnel"])
        pools.update(s["rows_by_pool"])
    verdicts = Counter(tested.column("verdict").to_pylist())
    meta = tested.select(
        ["key", "verdict", "order_uncovered", "order_ions", "order_intensity", "source_id"]
    ).to_pydict()
    peptides_with_candidates = set(meta["key"])
    accepted_keys = set(accepted.column("key").to_pylist())
    first_verdict: dict[str, tuple] = {}
    for key, verdict, unc, ions, frac, sid in zip(*meta.values()):
        order = (unc, -ions, -round(frac, 12), hashlib.sha256(f"{SEED}:spectrum:{sid}".encode()).hexdigest())
        if key not in accepted_keys and (key not in first_verdict or order < first_verdict[key][0]):
            first_verdict[key] = (order, verdict)
    candidates = funnel["candidate"]
    sizes = sorted(group_sizes.values(), reverse=True)
    return {
        "source_rows": sum(s["rows"] for s in summaries),
        "rows_by_pool": dict(sorted(pools.items())),
        "spectra_by_first_failed_rule": dict(funnel.most_common()),
        "candidate_spectra": candidates,
        "candidate_peptides_per_file_summed": sum(s["candidate_peptides"] for s in summaries),
        "candidate_peptides": len(peptides_with_candidates),
        "tested_spectra": len(meta["key"]),
        "untested_spectra": candidates - len(meta["key"]),
        "tested_spectra_by_verdict": dict(verdicts.most_common()),
        "peptides_without_unique_spectrum": len(first_verdict),
        "peptides_without_unique_spectrum_by_best_spectrum_verdict": dict(
            Counter(v for _, v in first_verdict.values()).most_common()
        ),
        "peptides_accepted": len(accepted_keys),
        "accepted_in_more_than_one_file": accepted.num_rows - len(chosen),
        "oxidised_peptides_before_guess_drops": sum(r["oxidised"] for r in rows),
        "groups_before_guess_drops": len(group_sizes),
        "largest_groups": sizes[:5],
        "groups_over_large_share_to_train": sum(n > LARGE_GROUP_SHARE * len(rows) for n in sizes),
        "guessable_by_policy": {p: len(v) for p, v in passed.items()},
        "guessable_dropped": len(rows) - len(kept),
        "tasks": len(kept),
        "hard_tasks": sum(r["hard"] for r in kept),
        "hard_by_min_length": hard_sweep(kept),
        "rerank_top5_tasks": sum(r["rerank_rank"] > 0 for r in kept),
        "memory_risk_tasks": sum(r["memory_risk"] for r in kept),
        "runner_up_close_tasks": sum(r["runner_up_close"] for r in kept),
        "dp_solved_tasks": sum(r["dp_solved"] for r in kept),
        "file_bytes": {
            "max": max(r["file_size"] for r in kept),
            "median": float(np.median([r["file_size"] for r in kept])),
        },
    }


def hard_sweep(kept: list[dict]) -> dict:
    """Per minimum length and split: tasks that long, how many each filter solves at top-5, and what is left."""
    sweep = {}
    for n in HARD_SWEEP:
        sweep[str(n)] = {}
        for split in SPLITS:
            long = [r for r in kept if r["split"] == split and r["length"] >= n]
            sweep[str(n)][split] = {
                "tasks": len(long),
                "dp_top5": sum(r["dp_rank"] > 0 for r in long),
                "rerank_top5": sum(r["rerank_rank"] > 0 for r in long),
                "hard": sum(in_hard(r, n) for r in long),
            }
    return sweep


def provenance(summaries: list[dict], sources: dict) -> dict:
    import datasets

    return {
        "hf_repo": HF_REPO,
        "hf_revision": HF_REVISION,
        "hf_licence_tag": sources["hf_licence"],
        "hf_card_sha256": sources["hf_card_sha256"],
        "files": [
            {"file": s["file"], "sha256": s["sha256"], "rows": s["rows"], "row_groups": s["row_groups"]}
            for s in summaries
        ],
        "pride": sources["pride"],
        "top_proteins": [
            {"geneid": g, "symbol": sym, "accession": acc, "sequence_sha256": sha} for g, sym, acc, sha in TOP_PROTEINS
        ],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "datasets": datasets.__version__,
        },
    }


def settings() -> dict:
    return stage_settings() | {
        "split_shares": SPLIT_SHARES,
        "kmer": KMER,
        "large_group_share": LARGE_GROUP_SHARE,
        "mass_bin_da": MASS_BIN_DA,
        "blind_guesses": BLIND_GUESSES,
        "close_intensity": CLOSE_INTENSITY,
        "rerank_paths": denovo.RERANK_PATHS,
        "rerank_fragment_ppm": denovo.FRAGMENT_PPM,
        "hard_min_length": HARD_MIN_LENGTH,
        "hard_sweep": list(HARD_SWEEP),
        "variant_kinds": list(VARIANT_KINDS),
        "variant_sweep": list(VARIANT_SWEEP),
        "variant_test_target": VARIANT_TEST_TARGET,
        "sparse_percentiles": list(SPARSE_PERCENTILES),
        "sparse_peaks": list(SPARSE_PEAKS),
        "isolation_mz": ISOLATION_MZ,
        "partner_ratio": list(PARTNER_RATIO),
        "partner_min_ppm": PARTNER_MIN_PPM,
        "partner_attempts": PARTNER_ATTEMPTS,
        "merge_ppm": MERGE_PPM,
        "strict_paths": STRICT_PATHS,
        "hard_question": HARD_QUESTION,
        "task_file_name": TASK_FILE_NAME,
        "question": QUESTION,
    }


# --------------------------------------------------------------------------------------
# Dataset card
# --------------------------------------------------------------------------------------
CARD = Template("""---
license: cc0-1.0
language:
- en
pretty_name: peptide-sequencing
size_categories:
- $size_category
task_categories:
- text-generation
tags:
- proteomics
- mass-spectrometry
- de-novo-peptide-sequencing
- ms-ms
- verifiers
configs:
- config_name: tasks
  data_files:
  - split: train
    path: tasks/train-*.parquet
  - split: validation
    path: tasks/validation-*.parquet
  - split: test
    path: tasks/test-*.parquet
- config_name: hard
  data_files:
  - split: train
    path: hard/train-*.parquet
  - split: validation
    path: hard/validation-*.parquet
  - split: test
    path: hard/test-*.parquet
---

# peptide-sequencing

Each row is one tandem mass spectrum (MS/MS) of one chemically synthesised peptide, given as a small MGF text file
(`task_file`, saved as `spectrum.mgf`): the measured precursor m/z, the precursor charge and one `m/z intensity` line
per peak. The task is to give the peptide's sequence. The answer counts only if it equals the key after mapping I to L
and ignoring case. The key is the sequence that was synthesised, so the sequence is experimental ground truth, not a
search engine's call. The oxidation state is the exception: no synthesis step makes M(ox), so it is inferred from the
precursor mass, and the oxidised site comes from the search-engine identification in the source. It is what the
`peptide-sequencing` [Verifiers](https://github.com/PrimeIntellect-ai/verifiers) environment serves.

## Source and licence

The spectra come from ProteomeTools Part II ([PXD010595](https://www.ebi.ac.uk/pride/archive/projects/PXD010595)) and
Part III ([PXD021013](https://www.ebi.ac.uk/pride/archive/projects/PXD021013)); the PRIDE API lists both as
"$cc0". They were read from the per-spectrum parquet copy
[`$hf_repo`](https://huggingface.co/datasets/$hf_repo) at commit `$hf_revision`, whose card carries the tag
`other: $hf_licence`. The CC0 status comes from PRIDE, not from that copy. Rows of ProteomeTools Part I
([PXD004732](https://www.ebi.ac.uk/pride/archive/projects/PXD004732), EBI terms of use) are left out: the pools
`TUM_first_pool`, `TUM_second_pool`, `TUM_third_pool` and `Thermo_SRM_Pool`. Part III also holds re-runs of the
first and second pool, but the copy cannot tell them apart from Part I, so they are left out too. This derivative is
released under CC0 1.0. Please cite:

> Zolg, D. P., Wilhelm, M., Schnatbaum, K., et al. (2017). Building ProteomeTools based on a complete synthetic human
> proteome. *Nature Methods*, 14, 259-262. [10.1038/nmeth.4153](https://doi.org/10.1038/nmeth.4153)
>
> Gessulat, S., Schmidt, T., Zolg, D. P., et al. (2019). Prosit: proteome-wide prediction of peptide tandem mass
> spectra by deep learning. *Nature Methods*, 16, 509-518.
> [10.1038/s41592-019-0426-7](https://doi.org/10.1038/s41592-019-0426-7)
>
> Wilhelm, M., Zolg, D. P., Graber, M., et al. (2021). Deep learning boosts sensitivity of mass spectrometry-based
> immunopeptidomics. *Nature Communications*, 12, 3346.
> [10.1038/s41467-021-23713-9](https://doi.org/10.1038/s41467-021-23713-9)

PRIDE links PXD010595 to Gessulat et al. 2019 and PXD021013 to Zolg et al. 2017; Wilhelm et al. 2021 uses the HLA
peptide spectra of PXD021013.

**Changes made:** each spectrum is written as an MGF block with the measured precursor m/z (5 decimals), the charge
and the peaks as stored in the copy (m/z with 5 decimals, intensity with 1). In the `tasks` config and the plain
rows of `hard`, nothing else is altered and no peak is removed. The sparse rows of `hard` keep only a spectrum's most
intense peaks, and the co-isolated rows add a second peptide's peaks (see below). The file carries no title, scan
number, retention time or sequence.

## The task

- Fragmentation: HCD, read out in the Orbitrap. The copy has no method column; spectra in which c and z ions match
  more peaks than b and y ions are dropped, and the 20 ppm matching below removes ion-trap readouts.
- Fixed modification: carbamidomethyl cysteine (C +57.021 Da). The copy does not annotate it, but the precursor
  masses fit only with it.
- Variable modification: oxidised methionine (+15.995 Da), written `M(ox)` in the answer. $oxidised of the
  $tasks tasks carry it. No other modification occurs.
- I and L have the same mass and are scored as the same residue.
- The `hard` prompt adds one sentence: "$hard_sentence"

## How the tasks are made

1. **Spectrum rules.** A CC0 pool, charge 2 or 3, length 7 to 25 residues, no modification but M(ox), at least 60
   peaks, a measured precursor m/z within 10 ppm of the synthesised sequence's m/z, and b and y ions matching at least
   as many peaks as c and z ions. The copy's `precursor_recalibrated_mz` equals the sequence's theoretical m/z (within
   0.03 ppm), so it would give away the exact composition; the measured `precursor_mz` is used instead.
1. **Evidence.** A fragment ion matches a peak within 20 ppm. Ions are b, a and y (singly charged) and, for charge 3,
   doubly charged b and y. For a sequence, the evidence is the number of matched ions, the summed intensity of the
   peaks they match (each peak once) and the number of bonds with no matched ion.
1. **Uniqueness rule.** A spectrum is rejected if another sequence within 20 ppm of the measured precursor mass
   matches at least as many ions, at least as much intensity and leaves no more bonds uncovered. The alternatives
   searched are every adjacent swap, every replacement of 1 to 3 consecutive residues by 1 to 3 others of the same
   mass (N and GG, Q and AG or GA, K and AG at heavy masses, permutations of three residues, and so on), and the 10
   best paths of the de novo program. The bond count is part of the rule because N to GG and Q to AG add a bond: the
   longer sequence keeps every ion of the true one, so on ions and intensity alone every peptide with N or Q would
   fail. In effect the rule needs a fragment for every bond between two different residues.
1. **One spectrum per peptide.** A peptide's spectra are ranked by fewest uncovered bonds, then most matched ions,
   then most matched intensity (seeded tie-break) and tested in that order; the first one that passes is its task.
   Oxidised and unoxidised forms of a peptide count as two peptides with different answers.
1. **Groups and splits.** Peptides (I and L the same, M(ox) as M) that share a stretch of 7 residues form one group
   (overlapping HLA, tryptic and isoform peptides). Groups in seeded order fill test and validation to 10% of the
   tasks each; the rest go to train.
1. **Guessable spectra dropped.** A spectrum goes if the most common train sequence of its length and 1 Da precursor
   bin (train rows: other groups only) equals it, or if a composition-only guess passes (the residues sorted up or
   down, either with K and R last, or every ordering when there are at most five).
1. **Flags.** Two cheap programs read each task file. `dp_top5` holds the five best answers of a short
   spectrum-graph dynamic program (`denovo.py` in the generator); `dp_solved` is true when its first answer is right.
   `rerank_top5` holds the same program's $rerank_paths best paths re-ranked by fragment evidence (fewest uncovered
   bonds, then most matched ions, then most matched intensity). `dp_rank` and `rerank_rank` give the key's place in
   each list (0: absent). `memory_risk` marks peptides found in the canonical sequence of one of the 50 human genes
   with the most PubMed records (NCBI `gene2pubmed`), where a model may remember the sequence.
1. **The `hard` config, plain rows.** The tasks of at least $hard_min_length residues whose key is in neither top
   five (column `hard`). The length cutoff is the largest in 12 to 18 that leaves at least 1,000 `hard` test tasks
   (table below).
1. **The `hard` config, variant rows** (column `variant`). Sources: the `tasks` rows of at least $variant_min_length
   residues whose peptide (`case_id`) has no plain `hard` row, one row per case (seeded), the kind chosen by a seeded
   hash of the case. A **sparse** row is a derived spectrum: the N most intense peaks of the source task, N drawn per
   row from $sparse_lo to $sparse_hi, the 10th to 25th percentile of the peak counts of the $census_spectra source
   spectra of the CC0 pools with charge 2 or 3 and 7 to 25 residues. A **co-isolated** row is a sum of two real
   spectra: the source task plus a `tasks` spectrum of another peptide of the same charge and split, from another
   group, whose precursor m/z lies from $isolation m/z below the target's (inclusive) to $isolation above (exclusive; the copy records no isolation window) and
   whose mass differs by more than 10 ppm; the partner is scaled to a share of the target's total ion current drawn
   per row from 0.3 to 1.0, peaks closer than 20 ppm merge (summed intensity, the stronger peak's m/z), and up to 3
   partners are tried in seeded order. `PEPMASS` and `CHARGE` stay the target's. A variant is kept only when the
   shipped peaks fix the key: every bond has a b or y ion (singly or doubly charged) within 20 ppm, on a peak that
   matches no fragment of the partner; the key is strictly first by the re-ranker's evidence order among every
   adjacent swap, every 1-3 residue replacement and the program's $strict_paths best paths of the same mass; and
   neither filter program has it in its top five. The guess filters above run on the variants too. Real
   lower-quality spectra of the same precursor exist in the copy, but a probe of its test file found they rarely pass
   these rules and are not sparse (median 162 peaks, above the source median), so sparse rows are derived. The minimum
   source length is the largest in 10 to 15 that leaves at least 1,000 variant test rows (table below). Variant rows
   keep their source's split, group and key and carry `source_task_id` (and `partner_task_id`, `partner_ratio`).
1. **Order.** `hard` has a seeded order of its own per split, so its first 1,000 test rows mix the three kinds.

No model is used at any step.

## Counts

$rule_table

$uniqueness_table

$peptide_table

## Splits

$split_table

$pool_table

`hard` by minimum length (L): tasks of at least L residues, how many each program solves at top-5, and how many
neither solves. The build uses L = $hard_min_length.

$sweep_table

Variant rows by minimum source length (L): cases of at least L residues per kind (test), how many of them give a kept
variant, and the kept rows over all splits. The build uses L = $variant_min_length.

$variant_sweep_table

$variant_verdict_table

$kind_table

## Columns

$column_table

## Usage

```python
from datasets import load_dataset

tasks = load_dataset("__REPO_ID__", "tasks", split="test")
row = tasks[0]  # row["task_file"] (bytes of spectrum.mgf), row["question"], row["answer"]
```

## Baselines

$baselines

## Limitations

- The uniqueness rule searches local replacements and the de novo program's paths, not every sequence of the right
  mass. A sequence far from the key that explains the peaks as well could exist and has not been ruled out.
- The rule favours clean spectra with a fragment for nearly every bond; the tasks are a cleaner subset of the
  source, and long or non-tryptic peptides pass less often.
- The rule follows the specification: the key must beat every alternative on ions, intensity or uncovered bonds,
  with no margin. In $close of the $tasks tasks (`runner_up_close`) the best alternative matches as many ions or
  more and leaves no more bonds uncovered, and the key wins only on matched intensity, by less than 5%. Those keys
  rest on small peaks; filter on the column for a stricter set.
- Peptides from well-studied proteins could be completed from memory; `memory_risk` flags the obvious ones only.
- The cheap program solves $dp_solved of the $tasks tasks at top-1 and $dp_top5 at top-5, and its re-ranker
  $rerank_top5 at top-5. `hard` ($hard_rows rows, $hard of them plain) is a filter on these two programs, not a
  measure of difficulty: a wider search by the same program, held out of the filter (see Baselines), still solves
  part of it, because only spectra whose key explains every bond are admitted.
- Sparse rows are derived, not recorded: keeping the most intense peaks keeps the strongest backbone ions, so they
  are cleaner than a real low-abundance spectrum of the same peak count, and only spectra with a b or y ion for every
  bond among those peaks qualify. Co-isolated rows sum two spectra recorded separately; a real co-isolation also
  shares ion statistics and isotope envelopes, which a sum does not reproduce. Co-isolated files hold more peaks than
  plain ones, so the kind can be told from the file.
- The key is the synthesised sequence plus an inferred oxidation call: $oxidised tasks carry `M(ox)`, whose
  presence rests on the precursor mass and whose site comes from the source's search-engine identification.
- "No blind guess passes" holds for the listed policies only (mass-bin prior, composition guesses; see Baselines). A
  later check with other orderings of the right residues (sorted with I and L kept apart, K and R last in either
  order) found 6 train tasks a sorted guess solves (`YVNIIKILL`, `ELLQVRK`, `EFLYYRK`, `MMQSWRK`, `EEEEAKR`,
  `SLFEDKR`) and none in validation or test. They were not removed.
- The uniqueness test ran on the unrounded float32 source peaks, while the task file holds them rounded to 5
  decimals. A fragment ion within 0.01 ppm of the 20 ppm cutoff can flip: an independent re-run on the file text
  rejected 2 of the 15,806 test tasks (0.013%); a similar share is expected elsewhere. The `dp_*` and `rerank_*`
  flags are computed on the file text, so they match what a script run on the task file gets.
- No model evaluation has been published for these tasks.

Built by `generators/peptide-sequencing/build_dataset.py` (seed `$seed`). `build_report.json` records the settings,
the source files with their SHA-256, the PRIDE records, the pinned UniProt sequences, every split's groups and the
library versions.
""")

RULE_ORDER = [
    "pool from ProteomeTools Part I",
    "charge not 2 or 3",
    "modification other than M(ox)",
    f"length outside {MIN_LENGTH}-{MAX_LENGTH}",
    f"fewer than {MIN_PEAKS} peaks",
    f"measured precursor more than {PRECURSOR_PPM:g} ppm off",
    "c/z ions dominate (not HCD-like)",
    "candidate",
]

COLUMN_DOCS = [
    ("`task_id`", "opaque id: first 12 hex digits of SHA-1 of the build seed and `source_id`"),
    ("`source_id`", "`<source file tag>:<row>` in the Hub copy"),
    ("`group_id`", "the group of peptides that share 7 residues (no group is in two splits)"),
    ("`case_id`", "the peptide without M(ox), I written as L; use it to cluster intervals"),
    ("`rank`", "position in the split's seeded order (`hard` has an order of its own)"),
    ("`question`", "the exact prompt text (one text for `tasks`, one for `hard`)"),
    ("`answer`", "the content of the expected `Answer:` line: the synthesised sequence, `M(ox)` for oxidised M"),
    ("`task_file`, `task_file_name`", "the MGF bytes the model sees and their file name (`spectrum.mgf`)"),
    ("`peptide`, `length`, `oxidised`", "the unmodified sequence, its length in residues and whether it has M(ox)"),
    ("`charge`, `precursor_mz`", "precursor charge and measured m/z, as in the file"),
    ("`precursor_mass`, `precursor_error_ppm`", "the key's neutral mass and the measured m/z error against it"),
    ("`n_peaks`", "peaks in the file"),
    (
        "`matched_ions`, `matched_intensity_fraction`, `uncovered_bonds`",
        "the key's evidence: matched ions, share of the total intensity they match, bonds without a matched ion",
    ),
    (
        "`alternatives_checked`, `runner_up`, `runner_up_*`",
        "alternatives the uniqueness rule scored, the best of them and its evidence",
    ),
    (
        "`runner_up_close`",
        "the runner-up matches as many ions or more, no more uncovered bonds, and at least 95% of the key's intensity",
    ),
    ("`dp_top5`, `dp_rank`, `dp_solved`", "the de novo program's five answers, the key's place in them (0: absent)"),
    ("`rerank_top5`, `rerank_rank`", "its 20 best paths re-ranked by fragment evidence: top five, the key's place"),
    ("`hard`", "the task is in the `hard` config (long enough, and in neither top five)"),
    ("`memory_risk`, `memory_genes`", "the peptide lies in a top-50 studied protein, and which"),
    ("`log10_orderings`", "log10 of the number of distinct orderings of the key's residues"),
    ("`pool`, `pool_type`, `pride_project`", "ProteomeTools pool, peptide type and PRIDE project"),
    ("`hf_file`, `hf_row`, `scan_number`, `evidence_index`", "provenance in the Hub copy"),
    (
        "`spectra_of_peptide`, `tested_before`",
        "candidate spectra of the peptide in its source file, spectra tested first",
    ),
    ("`variant` (`hard` only)", "`none` (plain), `sparse` or `coisolated`"),
    ("`source_task_id` (`hard` only)", "the `tasks` row the row comes from (its own id for plain rows)"),
    (
        "`partner_task_id`, `partner_ratio` (`hard` only)",
        "co-isolated rows: the partner's `tasks` id and its share of the target's total ion current",
    ),
]


def markdown_table(header: list[str], rows: list[list]) -> str:
    """A table with padded columns (text left-aligned, numbers right-aligned)."""
    cells = [[f"{x:,}" if isinstance(x, int) else str(x) for x in row] for row in [header, *rows]]
    numeric = [all(isinstance(row[k], (int, float)) for row in rows) for k in range(len(header))]
    widths = [max(3, *(len(row[k]) for row in cells)) for k in range(len(header))]

    def line(row: list[str]) -> str:
        return "| " + " | ".join(c.rjust(w) if n else c.ljust(w) for c, w, n in zip(row, widths, numeric)) + " |"

    rule = "| " + " | ".join("-" * (w - 1) + ":" if n else "-" * w for w, n in zip(widths, numeric)) + " |"
    return "\n".join([line(cells[0]), rule, *(line(row) for row in cells[1:])])


def dataset_card(report: dict, baselines: dict | None) -> str:
    c = report["counts"]
    funnel = c["spectra_by_first_failed_rule"]
    rule_table = markdown_table(
        ["source spectra, by the first rule they break", "spectra"],
        [["passes every rule (candidate)" if r == "candidate" else r, funnel.get(r, 0)] for r in RULE_ORDER]
        + [["all source spectra", c["source_rows"]]],
    )
    verdicts = c["tested_spectra_by_verdict"]
    uniqueness_table = markdown_table(
        ["candidate spectra in the uniqueness test (checks in this order)", "spectra"],
        [
            ["rejected: an adjacent swap explains the peaks as well", verdicts.get("adjacent swap", 0)],
            ["rejected: a 1-3 residue replacement explains them as well", verdicts.get("1-3 residue replacement", 0)],
            ["rejected: a de novo path explains them as well", verdicts.get("de novo path", 0)],
            ["unique (accepted)", verdicts.get("unique", 0)],
            ["not tested (a better spectrum of the peptide was accepted first)", c["untested_spectra"]],
        ],
    )
    lost = c["peptides_without_unique_spectrum_by_best_spectrum_verdict"]
    peptide_table = markdown_table(
        ["peptides", "count"],
        [
            ["with at least one candidate spectrum", c["candidate_peptides"]],
            ["no unique spectrum; best spectrum lost to an adjacent swap", lost.get("adjacent swap", 0)],
            [
                "no unique spectrum; best spectrum lost to a 1-3 residue replacement",
                lost.get("1-3 residue replacement", 0),
            ],
            ["no unique spectrum; best spectrum lost to a de novo path", lost.get("de novo path", 0)],
            ["with a unique spectrum", c["peptides_accepted"]],
            ["dropped: mass-bin prior passes", c["guessable_by_policy"]["mass_bin_prior"]],
            ["dropped: composition-only guess passes", c["guessable_by_policy"]["composition"]],
            ["tasks", c["tasks"]],
            [
                f"tasks of at least {report['settings']['hard_min_length']} residues",
                sum(v["tasks"] for v in c["hard_by_min_length"][str(report["settings"]["hard_min_length"])].values()),
            ],
            ["`hard` (of those, in neither program's top five)", c["hard_tasks"]],
        ],
    )
    configs = report["configs"]
    split_rows = []
    for config in CONFIGS:
        for split in [*SPLITS, "all"]:
            s = configs[config][split]
            split_rows.append(
                [config, split, s["tasks"], s["cases"], s["groups"], s["dp_solved"], s["dp_top5"], s["rerank_top5"]]
                + [s["memory_risk"]]
            )
    split_table = markdown_table(
        ["config", "split", "tasks", "peptides (case_id)", "groups", "dp_solved", "dp top-5", "rerank top-5"]
        + ["memory_risk"],
        split_rows,
    )
    sweep = c["hard_by_min_length"]
    sweep_table = markdown_table(
        ["L", "tasks test", "dp top-5 test", "rerank top-5 test", *[f"hard {s}" for s in SPLITS], "hard all"],
        [
            [
                int(n),
                v["test"]["tasks"],
                v["test"]["dp_top5"],
                v["test"]["rerank_top5"],
                *[v[s]["hard"] for s in SPLITS],
                sum(v[s]["hard"] for s in SPLITS),
            ]
            for n, v in sorted(sweep.items(), key=lambda kv: int(kv[0]))
        ],
    )
    pool_types = sorted(configs["tasks"]["all"]["by_pool_type"])
    pool_table = markdown_table(
        ["peptide type", *[f"tasks {s}" for s in SPLITS], "hard (all splits)"],
        [
            [
                t,
                *[configs["tasks"][s]["by_pool_type"].get(t, 0) for s in SPLITS],
                configs["hard"]["all"]["by_pool_type"].get(t, 0),
            ]
            for t in pool_types
        ],
    )
    v = c["variants"]
    variant_sweep_table = markdown_table(
        ["L", "sparse cases test", "sparse kept test", "co-isolated cases test", "co-isolated kept test", "kept all"],
        [
            [
                int(n),
                d["test"]["sparse"]["cases"],
                d["test"]["sparse"]["kept"],
                d["test"]["coisolated"]["cases"],
                d["test"]["coisolated"]["kept"],
                sum(d[s][k]["kept"] for s in SPLITS for k in VARIANT_KINDS),
            ]
            for n, d in sorted(v["by_min_length"].items(), key=lambda kv: int(kv[0]))
        ],
    )
    reasons = sorted({r for k in VARIANT_KINDS for r in v["verdicts"][k]}, key=lambda r: (r == "kept", r))
    variant_verdict_table = markdown_table(
        [f"variant cases of at least {v['min_length']} residues (all splits), by outcome", "sparse", "co-isolated"],
        [[r, v["verdicts"]["sparse"].get(r, 0), v["verdicts"]["coisolated"].get(r, 0)] for r in reasons],
    )
    kind_table = markdown_table(
        ["`hard` rows by kind", *SPLITS, "all"],
        [
            [
                k,
                *[configs["hard"][s]["by_variant"].get(k, 0) for s in SPLITS],
                configs["hard"]["all"]["by_variant"].get(k, 0),
            ]
            for k in ("none", *VARIANT_KINDS)
        ],
    )
    hard_settings = report["settings"]
    tasks = c["tasks"]
    prov = report["provenance"]
    return CARD.substitute(
        size_category="100K<n<1M" if tasks >= 100_000 else "10K<n<100K" if tasks >= 10_000 else "1K<n<10K",
        cc0=CC0_LICENCE,
        hf_repo=prov["hf_repo"],
        hf_revision=prov["hf_revision"],
        hf_licence=prov["hf_licence_tag"],
        oxidised=f"{configs['tasks']['all']['oxidised']:,}",
        tasks=f"{tasks:,}",
        rule_table=rule_table,
        uniqueness_table=uniqueness_table,
        peptide_table=peptide_table,
        split_table=split_table,
        pool_table=pool_table,
        sweep_table=sweep_table,
        hard_min_length=report["settings"]["hard_min_length"],
        rerank_paths=report["settings"]["rerank_paths"],
        rerank_top5=f"{c['rerank_top5_tasks']:,}",
        column_table=markdown_table(["column", "meaning"], [list(row) for row in COLUMN_DOCS]),
        baselines=baselines["markdown"]
        if baselines
        else "Not yet measured: run `scripts/peptide-sequencing/baselines.py` and rebuild the card with `--card-only`.",
        dp_solved=f"{c['dp_solved_tasks']:,}",
        dp_top5=f"{configs['tasks']['all']['dp_top5']:,}",
        hard=f"{c['hard_tasks']:,}",
        close=f"{c['runner_up_close_tasks']:,}",
        seed=report["settings"]["seed"],
        hard_sentence=hard_settings["hard_question"].split("\n\n")[0].split("same residue. ")[1],
        variant_min_length=v["min_length"],
        sparse_lo=hard_settings["sparse_peaks"][0],
        sparse_hi=hard_settings["sparse_peaks"][1],
        census_spectra=f"{report['peak_census']['spectra']:,}",
        isolation=hard_settings["isolation_mz"],
        strict_paths=hard_settings["strict_paths"],
        variant_sweep_table=variant_sweep_table,
        variant_verdict_table=variant_verdict_table,
        kind_table=kind_table,
        hard_rows=f"{c['hard_rows']:,}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", default="~/peptide-sequencing", help="Source cache, stage and output root.")
    parser.add_argument("--files", type=int, help="Smoke test: stage only the first N source files (test first).")
    parser.add_argument("--row-groups", type=int, help="Smoke test: read only the first N row groups of each file.")
    parser.add_argument("--workers", type=int, default=2, help="Source files processed at a time.")
    parser.add_argument("--assemble-only", action="store_true", help="Rebuild the dataset from the stage (no network).")
    parser.add_argument("--out", help="Output directory (default <work-dir>/dataset or dataset-partial).")
    parser.add_argument("--card-only", action="store_true", help="Re-render the dataset card from an existing build.")
    parser.add_argument(
        "--peak-census", action="store_true", help="Only measure the source's peak-count distribution (downloads)."
    )
    parser.add_argument(
        "--baselines", help="baselines.json from scripts/peptide-sequencing/baselines.py, for the card."
    )
    args = parser.parse_args()
    work = Path(args.work_dir).expanduser()
    partial = bool(args.files or args.row_groups)
    out = Path(args.out).expanduser() if args.out else work / ("dataset-partial" if partial else "dataset")
    if args.card_only:
        report = json.loads((out / "build_report.json").read_text())
        baselines = json.loads(Path(args.baselines).read_text()) if args.baselines else None
        (out / "README.md").write_text(dataset_card(report, baselines))
        return
    if args.peak_census:
        print(json.dumps(peak_census(work)["percentiles"]))
        return
    indices = list(range(args.files or len(SOURCE_FILES)))
    if args.assemble_only:
        summaries = [json.loads((work / "stage" / f"{file_tag(SOURCE_FILES[i][0])}.json").read_text()) for i in indices]
        sources = fetch_sources(work)
    else:
        sources = fetch_sources(work)
        summaries = stage_all(work, indices, args.row_groups, args.workers)
    if any(s["row_groups"] != args.row_groups for s in summaries):
        raise SystemExit("the stage holds files read with another --row-groups setting")
    assemble(work, out, summaries, sources, partial, args.workers)


if __name__ == "__main__":
    sys.exit(main())
