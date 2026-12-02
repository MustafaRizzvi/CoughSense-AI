# Model development records

The installed app uses the two small logistic regression heads under `models/`. The candidate under this folder is an offline experiment with 550 additional cough recordings. It was evaluated against the installed V2 head and did not consistently improve the results. See the [evaluation comparison](../docs/evidence/cough-event-expansion-comparison.txt).

The scripts are snapshots of the training and data preparation code. They refer to the original research layout with `work/` data and `outputs/` model folders. To reproduce the experiments, download the public datasets under their applicable terms, map those paths to your checkout, and use a training environment with scikit-learn, PyArrow, librosa, SciPy, SoundFile and cached HeAR. The checked-in runtime classifiers can be used without running these scripts.

Preserve held-out speakers or recording IDs during training. Report full-app and standalone classifier results separately, including false acceptance and uncertainty. The wet/dry assessment has limited coverage and represents how a cough sounds.
