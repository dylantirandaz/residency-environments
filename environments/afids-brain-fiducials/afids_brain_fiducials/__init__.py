"""afids-brain-fiducials: place the 32 AFIDs anatomical fiducials in a T1-weighted brain MRI volume.

A Verifiers v1 taskset over two open AFIDs datasets on OpenNeuro (ds004471, 40 patients with Parkinson's disease at
1.5 T, 5 raters; ds004470, 32 healthy participants at 7 T, 3 raters; CC BY 4.0). Each task is one subject's volume,
given as the NumPy file ``brain_t1.npy``; the agent answers with one JSON object giving the voxel position of all 32
fiducials. A fiducial counts when it lies within its tolerance (3 to 7.5 mm) of the key, the mean of the raters'
placements. The reward is binary, and the only config, ``strict``, needs all 32. The 71 tasks are split by
subject into ``train`` (35) and ``test`` (36, the benchmark), with no validation split. Cases that the build's blind
shape priors pass are left out (mean, median and k-means shapes over several seeds, learnt from the train subjects or
those of the same source, cross-fitted within train, in three image-derived frames); other priors, such as other
k-means seeds, are not ruled out.

The taskset carries no tools: a coding harness plays it in a network-free sandbox that holds the volume as a file, with
Pillow and NumPy installed. ``eval afids-brain-fiducials`` uses the built-in ``bash`` harness unless told otherwise.
"""

from .taskset import AfidsConfig, AfidsData, AfidsTask, AfidsTaskset

__all__ = ["AfidsConfig", "AfidsData", "AfidsTask", "AfidsTaskset"]
