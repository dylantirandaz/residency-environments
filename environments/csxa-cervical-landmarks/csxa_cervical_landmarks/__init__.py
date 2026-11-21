"""csxa-cervical-landmarks: mark the 23 CSXA vertebral keypoints on a lateral cervical spine radiograph.

A Verifiers v1 taskset over the Cervical Spine X-ray Atlas (CSXA V3.0, Sci Data 2024, CC BY 4.0): 4,809 lateral
cervical spine radiographs, one per person, annotated by spine surgeons. Each task is one radiograph; the agent answers
with one JSON object giving the pixel position of 23 keypoints: both corners of the C2 lower endplate, the C2 centroid
and the four body corners of C3 to C7. A keypoint counts when it lies within its tolerance (3 mm for a corner, 4 mm for
the C2 centroid) of the key. The reward is binary, and the one config, ``strict``, needs all 23.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the image as a file, with
Pillow and NumPy installed. ``eval csxa-cervical-landmarks`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import CsxaConfig, CsxaData, CsxaTask, CsxaTaskset

__all__ = ["CsxaConfig", "CsxaData", "CsxaTask", "CsxaTaskset"]
