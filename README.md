# MRI-Based MGMT Prediction and Multi-Omics Supervision in Glioblastoma: A Multicohort Assessment of Predictive Performance

Research code accompanying the submitted manuscript by Watcharapong Timklaypachara, Monrada Chiewhawan, Abhiraj Pudhota, Stephanie Marie Aguilera, Anusha Kanagala, Kelly Powell, and Sandeep Bodduluri. Watcharapong Timklaypachara and Monrada Chiewhawan contributed equally.

**Affiliations:** Faculty of Medicine Ramathibodi Hospital, Mahidol University, Bangkok, Thailand; Diagnostic Intelligence Group, The University of Alabama at Birmingham, Birmingham, AL, USA.

**Corresponding author:** Sandeep Bodduluri — sbodduluri@uabmc.edu.

## Overview

This study assesses whether preoperative MRI can predict **MGMT promoter methylation** and whether patient-matched multi-omics supervision improves MRI-only prediction. It compares pretrained and locally adapted NeuroVFM representations with VICReg-based self-supervised and untrained ResNet-18 representations. Molecular experiments evaluate TMO-Net, OmiEmbed, and CustOmics; distillation uses a TMO-Net teacher.

**Main finding:** Pretrained NeuroVFM achieved the highest frozen-encoder development AUROC (0.592), but evidence did not remain significant after correction for model selection, and external AUROC was 0.544. Multi-omics distillation using 46 paired MRI–omics patients provided no clear benefit over supervised training or molecular-target controls. Reliable generalization remains unconfirmed.

Molecular data provide supervision during training; **inference requires MRI alone**.

## Cohorts and inputs

UTSW-Glioma, UPenn-GBM, and BraTS-TCGA-LGG form the development cohorts. UCSF-PDGM is reserved for external evaluation.

| Imaging cohort | Role | Available patients | Known MGMT | Methylated, n (%) |
| --- | --- | ---: | ---: | ---: |
| UTSW-Glioma | Development | 625 | 281 | 114 (40.6) |
| UPenn-GBM | Development | 611 | 262 | 111 (42.4) |
| BraTS-TCGA-LGG | Development | 65 | 61 | 51 (83.6) |
| UCSF-PDGM | External evaluation | 495 | 410 | 297 (72.4) |

Percentages use patients with known MGMT status as the denominator. Development includes 1,301 patients, of whom 604 have usable MGMT labels (276 methylated and 328 unmethylated). Patients without MGMT labels are excluded from supervised training and outcome evaluation. The frozen-encoder comparison uses 483 development patients, separate from the reserved development test.

- **MRI:** Contrast-enhanced T1-weighted (T1ce) and FLAIR images, skull-stripped and atlas-aligned to 240 × 240 × 155 voxels at 1-mm isotropic resolution in left–posterior–superior orientation. ResNet inputs are resized to 64 × 64 × 48; NeuroVFM inputs use 2 × 2 × 4-mm spacing and center-cropping to at most 48 × 128 × 128 voxels. Tumor masks are excluded.
- **Molecular data:** TCGA-GBM and TCGA-LGG expression, DNA methylation, and clinical data. Requiring both molecular modalities in the TMO-Net release retains 115 GBM and 498 LGG patients. Inputs comprise 6,016 expression features and 6,607 methylation probes after excluding 10 MGMT-related probes, including the label-defining STP27 probes.
- **Paired supervision:** Of 65 TCGA-LGG imaging patients, 59 have both molecular modalities. Among 49 MGMT-labelled patients in imaging training/validation, 46 are eligible for distillation: 39 methylated and 7 unmethylated.
- **Labels:** Cohort-specific assay definitions are retained; indeterminate or unavailable labels are treated as missing. External UCSF evaluation primarily defines methylation as MGMT index ≥ 9, with published binary labels used for sensitivity analysis.

## Evaluation and distillation

Imaging evaluation uses five repeats of stratified 5-fold patient-level cross-validation. The primary imaging metric is the unweighted mean of within-UTSW and within-UPenn AUROCs. Inner cross-validation selects MLP configurations and distillation settings. Paired AUROC differences use 2,000 within-cohort patient-bootstrap resamples; image-level checkpoint comparisons are exploratory.

Molecular evaluation uses a separate stratified 15% hold-out. It compares frozen embeddings, partial fine-tuning, and full fine-tuning, with GBM-only and pooled GBM/LGG training. LGG patients enter training folds only; GBM AUROC is the primary molecular metric.

| Setting | MRI student objective |
| --- | --- |
| S0 | Supervised binary cross-entropy (BCE) |
| S1 | BCE plus prediction distillation from the molecular teacher |
| S2 | BCE plus prediction and feature distillation |

The distillation objective is:

```math
\mathcal{L} = \mathcal{L}_{\mathrm{BCE}} + \alpha T^2 D_{\mathrm{KL}}\left(p_T^{(T)} \parallel p_S^{(T)}\right) + \beta \operatorname{MSE}\left(g(h_S), z_T\right)
```

Here, the temperature is 2; inner cross-validation selects α from {0, 0.25, 0.5}, and primary S2 experiments use β = 0.1. S0 sets α = β = 0; S1 sets β = 0. Teacher probes are refitted within every outer/inner imaging fold, excluding held-out and reserved development-test patients, and remain frozen during student training. All eligible labelled MRI training patients contribute to BCE; only eligible paired patients contribute to distillation.

Within-MGMT-class shuffled targets preserve class distributions while breaking patient matching; class-mean targets remove individual variation. These controls assess whether any benefit depends on patient-specific molecular information.

## Results

### Frozen MRI representations

| Encoder | Development CV AUROC (95% CI) | External UCSF AUROC (95% CI) |
| --- | ---: | ---: |
| Pretrained NeuroVFM | **0.592 (0.538–0.646)** | **0.544 (0.489–0.601)** |
| Adapted NeuroVFM | 0.562 (0.503–0.619) | 0.537 (0.481–0.594) |
| Self-supervised ResNet-18 | 0.531 (0.475–0.589) | 0.457 (0.399–0.513) |
| Untrained ResNet-18 | 0.509 (0.455–0.564) | 0.530 (0.471–0.587) |

The full-pipeline permutation test for pretrained NeuroVFM did not remain significant after correcting for selection among eight configurations (p = 0.079). Its multiplicity-adjusted external 98.33% CI was 0.479–0.609 and did not meet the success criterion. Bold values mark the highest point estimate in each column, not statistical superiority.

### Reserved development test and clinical baseline

| Model | Development-test AUROC (95% CI) | External UCSF AUROC (95% CI) |
| --- | ---: | ---: |
| Pretrained NeuroVFM + MLP | 0.455 (0.347–0.568) | 0.544 (0.489–0.601) |
| Age + sex baseline | 0.438 (0.327–0.549) | 0.535 (0.477–0.591) |

Paired differences versus the post hoc age/sex baseline were compatible with zero on both tests. For external evaluation, the final ResNet excluded known IDH-mutant tumors; NeuroVFM used the full development cohort following a post hoc protocol change. Age/sex baselines used each model's training population.

### Multi-omics distillation

Selected self-supervised ResNet-18 comparisons from the manuscript are shown below. ΔAUROC is student minus reference, with paired-bootstrap 95% CIs.

| Comparison | Student / reference AUROC | ΔAUROC (95% CI) |
| --- | ---: | ---: |
| Embedding-level S1 vs. S0 | 0.526 / 0.531 | −0.005 (−0.023 to +0.014) |
| Embedding-level S2 vs. S0 | 0.520 / 0.531 | −0.011 (−0.031 to +0.009) |
| Embedding-level S1 vs. shuffled targets | 0.526 / 0.530 | −0.005 (−0.020 to +0.011) |
| Image-level frozen S1 vs. S0 | 0.574 / 0.562 | +0.012 (−0.004 to +0.028) |
| Image-level frozen S1 vs. shuffled targets | 0.574 / 0.564 | +0.010 (−0.005 to +0.025) |
| Image-level frozen S1 vs. class-mean targets | 0.574 / 0.567 | +0.008 (−0.004 to +0.019) |

Across 88 embedding-level comparisons, differences versus supervised references ranged from −0.018 to +0.009, with none significant after Holm correction. All reported image-level paired-difference intervals included zero, including IDH-mutant exclusion and final-stage adaptation experiments.

### Molecular models

OmiEmbed had the most consistent pooled development AUROC (0.69–0.70). Partially fine-tuned TMO-Net achieved the highest hold-out AUROCs (0.84 for GBM-only training and 0.77 for pooled training). Rankings and pooling benefits varied between development and hold-out evaluation. These molecular-input results are separate from the MRI-only prediction results above.

## Data availability

The study uses public research datasets: UTSW-Glioma, UPenn-GBM, BraTS-TCGA-LGG, UCSF-PDGM, and TCGA molecular and clinical data obtained through UCSC Xena and the TMO-Net release. MGMT labels are derived from released cohort metadata, STP27 methylation-array classifications, and identifier-linked cBioPortal records, as described in the manuscript. Data must be obtained from the respective providers under their access and use conditions.

## Limitations

Paired molecular supervision is limited to 46 TCGA-LGG patients, with substantial class imbalance (39 methylated, 7 unmethylated), constraining statistical power and transfer to GBM. Cohort and MGMT-assay differences, limited self-supervised training, and the post hoc changes described above further constrain interpretation. The results suggest a possible weak MRI signal, but do not establish reliable external generalization or a benefit from multi-omics distillation. Larger, representative paired cohorts are needed.

## Disclosure and acknowledgments

AI tools assisted with language refinement and coding. The study ideas originated from the authors, who reviewed and refined all content and take responsibility for the final work. The authors declare no conflicts of interest and thank the Biomedical and Data Lab, Mahidol University, for providing computational resources.
