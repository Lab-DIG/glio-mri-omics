"""Conservative metadata candidacy, distinct from download/training eligibility."""
import json
from collections import defaultdict
from .metadata import COHORTS

REVIEW_FIELDS = ['metadata_candidate', 'metadata_candidate_exclusion', 'label_evidence',
                 'availability_evidence', 'primary_status_evidence', 'mask_provenance']
VERSION = 'historical-binary-v0.2'
UPENN_PAPER = 'https://www.nature.com/articles/s41597-022-01560-7'
UTSW_PAPER = 'https://pmc.ncbi.nlm.nih.gov/articles/PMC13287574/'
UCSF_SOURCE = 'https://www.cancerimagingarchive.net/collection/ucsf-pdgm/'
ASTRO_PAIRS = {('ASTROCYTOMA, ANAPLASTIC','3'), ('ASTROCYTOMA, DIFFUSE','2'),
               ('ASTROCYTOMA, INFILTRATING','2'), ('ASTROCYTOMA, INFILTRATING','3'),
               ('ASTROCYTOMA, NOS','2'), ('ASTROCYTOMA, NOS','3')}
OLIGO_PAIRS = {('OLIGODENDROGLIOMA GRADE 2','2'), ('OLIGODENDROGLIOMA, ANAPLASTIC','3'),
               ('OLIGODENDROGLIOMA, NOS','2'), ('OLIGODENDROGLIOMA, NOS','3')}


def review_rows(rows):
    reviewed=[]
    for original in rows:
        r=dict(original)
        if r['dataset'] not in COHORTS: raise ValueError('Unapproved cohort in metadata review')
        raw=json.loads(r['source_fields_json'])
        for key in REVIEW_FIELDS: r[key]='unknown'
        r['label_mapping_version']=VERSION
        r['label_evidence']='unknown'
        baseline=r['baseline_or_followup'] in ('baseline','preoperative')
        if r['dataset']=='UPENN-GBM':
            r['label_harmonized']='unknown'
            # Preserve missing diagnosis_original/grade_original; label evidence is cohort inclusion + IDH.
            if r['idh_status']=='Wildtype':
                r['label_harmonized']='GBM'
                r['label_evidence']=UPENN_PAPER+'; explicit study inclusion diagnosis; local IDH1 Wildtype; historical binary mapping'
            availability=raw.get('_availability_evidence',{}).get('source_fields',{})
            if availability.get('Structural imaging')=='available':
                for k in ('has_t1','has_t1ce','has_t2','has_flair'): r[k]='true'
                r['availability_evidence']=UPENN_PAPER+'; four structural contrasts defined in Methods; joined local availability flag; files unverified'
            corrected=availability.get('Corrected Tumor Segmentation')=='available'
            automatic=availability.get('Automatic Tumor Segmentation')=='available'
            r['mask_provenance']='corrected_available' if corrected else ('automatic_only' if automatic else 'unavailable')
            if baseline:
                r['primary_or_recurrent']='primary'
                r['primary_status_evidence']=UPENN_PAPER+'; de novo baseline cohort; zero baseline interval'
        elif r['dataset']=='UTSW-Glioma':
            diagnosis,grade=raw['Tumor Type'],raw['Tumor Grade']
            idh,codeletion=raw['IDH'],raw['1p19Q CODEL']
            r['label_harmonized']='unknown'
            if diagnosis=='GLIOBLASTOMA' and grade=='4' and idh=='wild type':
                r['label_harmonized']='GBM'
            elif (diagnosis,grade) in ASTRO_PAIRS and idh=='mutated' and codeletion=='non co-deleted':
                r['label_harmonized']='historical_LGG'
            elif (diagnosis,grade) in OLIGO_PAIRS and idh=='mutated' and codeletion=='co-deleted':
                r['label_harmonized']='historical_LGG'
            if r['label_harmonized']!='unknown':
                r['label_evidence']=UTSW_PAPER+'; local explicit diagnosis/grade plus concordant IDH/codeletion; historical binary only'
            r['availability_evidence']='local TSV four Available flags; '+UTSW_PAPER+'; files unverified'
            r['has_segmentation']='true'
            refined=raw['Manually Refined Segmentation']
            if refined not in ('Yes','No'): raise ValueError('Unknown UTSW mask refinement flag')
            r['mask_provenance']='corrected_available' if refined=='Yes' else 'automatic_only'
            if baseline:
                r['primary_or_recurrent']='primary'
                r['primary_status_evidence']=UTSW_PAPER+'; untreated preoperative cohort, no prior resection; cohort-level evidence'
        else:
            # UCSF exact WHO2021 mapping was performed by clinical_rows; do not invent molecular reclassification.
            if r['label_harmonized']!='unknown':
                r['label_evidence']='local WHO2021 diagnosis/grade columns; configs/label_mapping.csv'
            for k in ('has_t1','has_t1ce','has_t2','has_flair','has_segmentation'): r[k]='true'
            r['availability_evidence']=UCSF_SOURCE+'; documented protocol and masks; cohort-level evidence; files unverified'
            r['mask_provenance']='reviewed_multicompartment; numeric_labels_unverified'
            if baseline:
                r['primary_or_recurrent']='primary'
                r['primary_status_evidence']=UCSF_SOURCE+'; initial resection, prior tumor treatment excluded; biopsy allowed'
        reasons=[]
        if not baseline: reasons.append('not_verified_baseline')
        if r['primary_or_recurrent']!='primary': reasons.append('primary_status_unverified')
        if r['label_harmonized'] not in ('GBM','historical_LGG'): reasons.append('unresolved_or_excluded_label')
        if any(r[k]!='true' for k in ('has_t1','has_t1ce','has_t2','has_flair')):
            reasons.append('structural_availability_unverified')
        r['metadata_candidate']=str(not reasons).lower()
        r['metadata_candidate_exclusion']=';'.join(reasons)
        # Never promote cohort-level evidence into confirmed image access or QC.
        r['eligible']='false'
        r['exclusion_reason']=';'.join(reasons+['release_file_linkage_unverified','technical_qc_pending'])
        reviewed.append(r)
    return reviewed


def select_candidates(rows, per_cohort=5):
    if not 0 < per_cohort <= 5: raise ValueError('Technical stage permits 1–5 patients per cohort')
    selected=[]
    for cohort in COHORTS:
        pool=[r for r in rows if r['dataset']==cohort and r.get('metadata_candidate')=='true']
        # First cover diagnosis classes, then rotate mask provenance within each class.
        by_label=defaultdict(lambda:defaultdict(list))
        for r in sorted(pool,key=lambda r:(r['patient_id'],r['exam_id'])):
            by_label[r['label_harmonized']][r['mask_provenance']].append(r)
        seen=set(); positions=defaultdict(int)
        while by_label and len(seen)<per_cohort:
            for label in sorted(list(by_label)):
                groups=by_label[label]
                names=sorted(groups)
                name=names[positions[label] % len(names)]
                positions[label]+=1
                r=groups[name].pop(0)
                if r['patient_id'] not in seen:
                    selected.append(r);seen.add(r['patient_id'])
                if not groups[name]: del groups[name]
                if not groups: del by_label[label]
                if len(seen)==per_cohort: break
    return selected


def requested_files(candidates):
    files=[]
    for r in candidates:
        for modality in ('t1','t1ce','t2','flair','segmentation'):
            if modality=='segmentation' and r['has_segmentation']!='true': continue
            # These are local destination suggestions, not claimed provider file paths.
            destination=r['dataset']+'/'+r['source_patient_id']+'/'+modality+'.nii.gz'
            files.append({'dataset':r['dataset'],'patient_id':r['patient_id'],'exam_id':r['exam_id'],
                          'series_id':'unknown','modality':modality,'source_url':'unknown',
                          'local_path':destination,'download_size_bytes':'unknown','sha256':'unknown',
                          'subset_access_verified':'false','record_type':'file_request_not_verified_source',
                          'mask_preference':r['mask_provenance'] if modality=='segmentation' else 'not_applicable'})
    return files
