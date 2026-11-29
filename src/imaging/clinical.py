"""Adapters for supplied clinical tables; no inference from collection names."""
import json
import re
from .metadata import FIELDS, label

# Explicit follow-ups documented in TCIA's UCSF release correction notes.
UCSF_FOLLOWUPS = {'UCSF-PDGM-0429_FU003d':429, 'UCSF-PDGM-0396_FU175d':396,
                  'UCSF-PDGM-0409_FU001d':409, 'UCSF-PDGM-0431_FU001d':431,
                  'UCSF-PDGM-0391_FU016d':391, 'UCSF-PDGM-0433_FU007d':433}


def upenn_identity(exam, elapsed):
    match = re.fullmatch(r'(UPENN-GBM-\d{5})_(11|21)', exam)
    if not match: raise ValueError('Unrecognized UPENN examination ID: '+exam)
    if elapsed in ('', 'Not Available', 'NA'):
        status='unknown'
    else:
        days=float(elapsed)
        if days < 0: raise ValueError('Negative baseline interval')
        status='preoperative' if days == 0 else 'followup'
    # Suffix groups records into a patient; elapsed metadata determines status.
    return match[1], status


def ucsf_identity(exam):
    if exam in UCSF_FOLLOWUPS:
        number=UCSF_FOLLOWUPS[exam]; status='followup'
    else:
        match=re.fullmatch(r'UCSF-PDGM-(\d{3,4})',exam)
        if not match: raise ValueError('Unrecognized UCSF examination ID: '+exam)
        number=int(match[1]); status='preoperative'
    return f'UCSF-PDGM-{number:04d}',status


def clinical_rows(raw, dataset, digest, source_url, rules):
    rows=[]; seen=set()
    for index, source in enumerate(raw,2):
        r={k:'unknown' for k in FIELDS}
        exam=source['ID'].strip()
        if dataset=='UPENN-GBM':
            patient,status=upenn_identity(exam,source['Time_since_baseline_preop'].strip())
            r.update(idh_status=source['IDH1'].strip(),mgmt_status=source['MGMT'].strip())
            # This clinical table has no diagnosis, grade or WHO-version column.
        elif dataset=='UCSF-PDGM':
            patient,status=ucsf_identity(exam)
            r.update(diagnosis_original=source['Final pathologic diagnosis (WHO 2021)'].strip(),
                     grade_original=source['WHO CNS Grade'].strip(),classification_version='WHO 2021',
                     idh_status=source['IDH'].strip(),mgmt_status=source['MGMT status'].strip())
        else: raise ValueError('Unsupported clinical adapter')
        # Canonical exam keys remove only baseline zero-padding differences.
        canonical_exam = patient if dataset=='UCSF-PDGM' and status!='followup' else exam
        key=dataset+':'+canonical_exam
        if key in seen: raise ValueError('Duplicate canonical examination: '+key)
        seen.add(key)
        r.update(dataset=dataset,patient_id=dataset+':'+patient,exam_id=key,
                 baseline_or_followup=status,source_url=source_url,
                 label_mapping_version='historical-binary-v0.1' if dataset=='UCSF-PDGM' else 'unreviewed-v0',
                 source_patient_id=patient,source_exam_id=source['ID'],source_row=str(index),source_sha256=digest,
                 source_fields_json=json.dumps(source,sort_keys=True))
        for field in ('idh_status','mgmt_status'):
            if r[field] in ('','NA','Not Available'): r[field]='unknown'
        r['label_harmonized']=label(r,rules)
        reasons=['release_unverified','primary_unverified','structural_sequences_unverified_or_missing']
        if status not in ('baseline','preoperative'): reasons.append('followup_or_baseline_unverified')
        if r['label_harmonized']=='unknown': reasons.append('unresolved_diagnosis_mapping')
        r.update(eligible='false',exclusion_reason=';'.join(reasons))
        rows.append(r)
    if dataset=='UCSF-PDGM':
        baseline={r['patient_id'] for r in rows if r['baseline_or_followup']=='preoperative'}
        for r in rows:
            if r['baseline_or_followup']=='followup' and r['patient_id'] not in baseline:
                raise ValueError('UCSF follow-up has no linked baseline: '+r['source_exam_id'])
    return rows


def join_upenn_availability(rows, availability, digest):
    """Join exam-level availability without replacing clinical values by flags."""
    index={}
    for number, source in enumerate(availability,2):
        key=source['ID'].strip()
        if not key or key in index: raise ValueError('Duplicate or empty availability exam ID')
        index[key]=(number,source)
    clinical_keys=[r['source_exam_id'].strip() for r in rows]
    if len(set(clinical_keys))!=len(clinical_keys): raise ValueError('Duplicate clinical exam ID')
    if set(clinical_keys)!=set(index):
        raise ValueError('Clinical/availability exam ID sets do not match')
    result=[]
    for row in rows:
        if row['dataset']!='UPENN-GBM': raise ValueError('Availability join is UPENN only')
        number,source=index[row['source_exam_id'].strip()]
        flags={}
        for field in ('Structural imaging','Automatic Tumor Segmentation','Corrected Tumor Segmentation'):
            value=source[field].strip().lower()
            if value not in ('available','not available'): raise ValueError('Unrecognized availability flag: '+field)
            flags[field]=value=='available'
        r=dict(row)
        r['has_segmentation']=str(flags['Automatic Tumor Segmentation'] or flags['Corrected Tumor Segmentation']).lower()
        # A bundle-level Structural imaging flag is not yet a verified per-modality file listing.
        raw=json.loads(r['source_fields_json'])
        raw['_availability_evidence']={'source_sha256':digest,'source_row':number,
                                      'source_fields':source,'join_key':source['ID'].strip()}
        r['source_fields_json']=json.dumps(raw,sort_keys=True)
        result.append(r)
    return result
