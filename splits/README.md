# Patient split input for image-only baselines

Create a CSV with `patient_id,exam_id,split`. The split must be `train`,
`validation`, or `external`, and identifiers must exactly match the imaging
inventory. Keep every examination from a patient in one split. Split decisions
are frozen before training and preserved with the run. The full UTSW image-only
pilot uses `utsw_full_v1.csv`: 500 train and 125 validation patients. It is
separate from the original 15-case technical inventory and does not assign an
external cohort.

The training command reads MRI files only for `train` and `validation`; it
never loads `external` images. A patient used in the earlier Brat debug run
cannot be marked as untouched `external` evaluation. The split file and
imaging inventory are fingerprinted in every checkpoint.
