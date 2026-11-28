"""lung-nodule-list: list every nodule that four radiologists marked on a low-dose chest CT volume.

A Verifiers v1 taskset over NLST CT scans read by NLST501 (CC BY 4.0) and LIDC-IDRI scans with their XML reads
(CC BY 3.0). Each task is one CT volume, cropped to the lungs and given as ``ct.npz`` (int16 HU, axis order z, y, x).
The agent answers with the voxel positions of every non-calcified nodule of 4 to 30 mm that all four readers marked.
The reward is 1 only when every such nodule is matched one-to-one within ``max(8 mm, 0.75 x diameter)`` of the readers'
mean centre and every other point lies in a don't-care zone (another reader mark or a calcified focus); else 0.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the volume as a file,
with NumPy installed.
"""

from .taskset import NoduleConfig, NoduleData, NoduleTask, NoduleTaskset, Zone

__all__ = ["NoduleConfig", "NoduleData", "NoduleTask", "NoduleTaskset", "Zone"]
