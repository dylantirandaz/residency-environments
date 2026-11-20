"""covid-lesion-box: box the largest COVID-19 lung lesion on one chest CT slice.

A Verifiers v1 taskset over the COVID-19-20 Lung CT Lesion Segmentation Challenge (CT from TCIA "CT Images in COVID-19",
CC BY 4.0; radiologist-corrected lesion masks, CC0). Each task is one axial CT slice in a lung window from a patient with
RT-PCR-confirmed COVID-19. The agent answers with one box; the reward is 1 if it overlaps the box of the largest lesion
component with an intersection over union of at least 0.5, else 0. Slices that a fixed box or a lung's box would pass
are left out. Two configs: ``tasks`` (every clean case) and ``hard`` (the cases no cheap lesion detector boxes among
its top five boxes).

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the image as a file, with
Pillow and NumPy installed. ``eval covid-lesion-box`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import CovidBoxConfig, CovidBoxData, CovidBoxTask, CovidBoxTaskset

__all__ = ["CovidBoxConfig", "CovidBoxData", "CovidBoxTask", "CovidBoxTaskset"]
