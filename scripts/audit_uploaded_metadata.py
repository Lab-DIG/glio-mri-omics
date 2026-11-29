#!/usr/bin/env python3
"""Audit the exact user-supplied metadata bundle without downloading images."""
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from imaging.metadata import FIELDS, EXTRA, normalize, read_csv, write_csv, audit, technical_selection

ROOT = Path(__file__).resolve().parents[1]
META = ROOT / 'data/metadata'
MANIFESTS = ROOT / 'data/manifests'
REPORTS = ROOT / 'reports'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upenn_inventory(frame, digest, source_name):
    required = {'Patient ID','Study Instance UID','Series Instance UID','Project','File Size'}
    if not required <= set(frame.columns): raise ValueError('Missing NBIA inventory columns')
    if any(frame[c].eq('').any() for c in ('Patient ID','Study Instance UID','Series Instance UID')):
        raise ValueError('Empty NBIA identifier')
    if not frame['Project'].eq('UPENN-GBM').all(): raise ValueError('Unexpected collection')
    if frame['Series Instance UID'].duplicated().any(): raise ValueError('Duplicate NBIA series ID')
    if (frame.groupby('Study Instance UID')['Patient ID'].nunique()>1).any():
        raise ValueError('Study UID linked to multiple patients')
    examinations, files = [], []
    for study, group in frame.groupby('Study Instance UID', sort=True):
        patient = group.iloc[0]['Patient ID']
        r = {k:'unknown' for k in FIELDS}
        diagnoses = sorted(set(group['Admitting Diagnosis Description']) - {''})
        r.update(dataset='UPENN-GBM',patient_id='UPENN-GBM:'+patient,
                 exam_id='UPENN-GBM:'+study,
                 diagnosis_original=' | '.join(diagnoses) or 'unknown',
                 label_mapping_version='unreviewed-v0',eligible='false',
                 exclusion_reason='clinical_table_missing;baseline_unverified;primary_unverified;sequence_assignment_unverified;release_unverified',
                 source_url='https://www.cancerimagingarchive.net/collection/upenn-gbm/',
                 source_patient_id=patient,source_exam_id=study,
                 source_row=';'.join(str(int(i)+2) for i in group.index),source_sha256=digest,
                 source_fields_json=json.dumps({'source_file':source_name,'sheet':'Metadata',
                    'study_identity':'DICOM Study Instance UID; may not equal distinct clinical visit',
                    'series_count':len(group)},sort_keys=True))
        examinations.append(r)
    for i, row in frame.iterrows():
        f={k:'unknown' for k in ('dataset','patient_id','exam_id','series_id','modality','source_url','local_path','download_size_bytes','sha256','subset_access_verified')}
        f.update(dataset='UPENN-GBM',patient_id='UPENN-GBM:'+row['Patient ID'],
                 exam_id='UPENN-GBM:'+row['Study Instance UID'],series_id=row['Series Instance UID'],
                 source_url=row['Collection URI'],subset_access_verified='false',
                 record_type='nbia_series_inventory_not_selected_file',
                 reported_series_size_bytes=row['File Size'],source_metadata_sha256=digest,
                 source_row=str(i+2),source_fields_json=json.dumps(row.to_dict(),sort_keys=True))
        files.append(f)
    return examinations, files


def main():
    from imaging.clinical import clinical_rows, join_upenn_availability
    from collections import Counter
    from imaging.review import review_rows, select_candidates, requested_files, REVIEW_FIELDS
    import shutil
    paths={'UTSW-Glioma':META/'UTSW_Glioma_Metadata-2-1.tsv',
           'UPENN-GBM':META/'UPENN-GBM_clinical_info_v2.1.csv',
           'UCSF-PDGM':META/'UCSF-PDGM-metadata_v5.csv'}
    for path in paths.values():
        if not path.exists(): raise ValueError('Missing required clinical input: '+str(path))
    received=[]; all_rows=[]; by_cohort={}
    rules=read_csv(ROOT/'configs/label_mapping.csv')
    for cohort,path in paths.items():
        source_url='https://www.cancerimagingarchive.net/collection/'+cohort.lower()+'/'
        raw=read_csv(path,'\t' if path.suffix=='.tsv' else ',')
        digest=sha(path)
        receipt={'path':str(path.relative_to(ROOT)),'sha256':digest,'bytes':path.stat().st_size,
            'role':'patient clinical metadata','observed_at':datetime.now(timezone.utc).isoformat(),
            'retrieved_at':'unknown; user supplied','original_download_url':'unknown',
            'collection_url':source_url,'current_official_release_verified':False}
        received.append(receipt)
        if cohort=='UTSW-Glioma':
            ids=[r['Subject ID'] for r in raw]
            if len(set(ids))!=len(ids) or any(not i.strip() for i in ids):
                raise ValueError('Duplicate or empty UTSW subject ID')
            profile=json.loads((ROOT/'configs/utsw-glioma.json').read_text())
            rows,_=normalize(path,profile,rules)
            for r in rows:
                r['exam_id']='UTSW-Glioma:subject-record:'+r['source_patient_id']
                r['source_exam_id']='unknown'
                r['exclusion_reason']+=';image_exam_linkage_pending'
        else:
            rows=clinical_rows(raw,cohort,digest,source_url,rules)
        if cohort=='UPENN-GBM':
            availability=META/'UPENN-GBM_data_availability.csv'
            if availability.exists():
                available_rows=read_csv(availability)
                rows=join_upenn_availability(rows,available_rows,sha(availability))
                received.append({'path':str(availability.relative_to(ROOT)),
                    'sha256':sha(availability),'bytes':availability.stat().st_size,
                    'role':'examination availability metadata',
                    'observed_at':datetime.now(timezone.utc).isoformat(),
                    'retrieved_at':'unknown; user supplied','original_download_url':'unknown',
                    'collection_url':source_url,'current_official_release_verified':False})
                counts={field:dict(Counter(r[field].strip() for r in available_rows)) for field in
                        ['Structural imaging','Automatic Tumor Segmentation','Corrected Tumor Segmentation',
                         'Associated Baseline Scan','Associated Recurrence Scan']}
                (REPORTS/'upenn_availability_audit.json').write_text(json.dumps({
                    'rows':len(available_rows),'matched_clinical_exams':len(rows),
                    'unmatched_clinical_exams':0,'unmatched_availability_exams':0,
                    'source_sha256':sha(availability),'flag_counts':counts},indent=2)+'\n')
        rows=review_rows(rows)
        all_rows.extend(rows);by_cohort[cohort]=rows
    # Preserve previous outputs once, then replace active inventories with current inputs.
    history=REPORTS/'history/before_clinical_update'
    if not history.exists():
        history.mkdir(parents=True)
        for path in [MANIFESTS/'examinations.csv',MANIFESTS/'files.csv',
                     REPORTS/'metadata_audit.md',REPORTS/'uploaded_metadata_summary.json',META/'received_files.json']:
            if path.exists(): shutil.copy2(path,history/path.name)
    for cohort,rows in by_cohort.items():
        write_csv(MANIFESTS/(cohort.lower()+'.csv'),rows,FIELDS+EXTRA+REVIEW_FIELDS)
        receipt=next(r for r in received if r['collection_url'].endswith(cohort.lower()+'/'))
        (MANIFESTS/(cohort.lower()+'.csv.provenance.json')).write_text(json.dumps(receipt,indent=2)+'\n')
    write_csv(MANIFESTS/'examinations.csv',all_rows,FIELDS+EXTRA+REVIEW_FIELDS)
    write_csv(MANIFESTS/'technical_selection.csv',technical_selection(all_rows),FIELDS+EXTRA)
    # Retain prior NBIA inventory as historical evidence, not current NIfTI download candidates.
    write_csv(MANIFESTS/'files.csv',[],['dataset','patient_id','exam_id','series_id','modality',
              'source_url','local_path','download_size_bytes','sha256','subset_access_verified'])
    candidates=select_candidates(all_rows)
    write_csv(MANIFESTS/'technical_candidates.csv',candidates,FIELDS+EXTRA+REVIEW_FIELDS)
    requests=requested_files(candidates)
    if requests: write_csv(MANIFESTS/'requested_files.csv',requests,list(requests[0]))
    result=audit(all_rows)
    (REPORTS/'metadata_audit.json').write_text(json.dumps(result,indent=2)+'\n')
    summary={cohort:{'records':len(rows),'unique_patients':len({r['patient_id'] for r in rows}),
                   'status_counts':dict(Counter(r['baseline_or_followup'] for r in rows)),
                   'labels_all_examinations':dict(Counter(r['label_harmonized'] for r in rows)),
                   'labels_preoperative':dict(Counter(r['label_harmonized'] for r in rows if r['baseline_or_followup']=='preoperative')),
                   'metadata_candidate_labels':dict(Counter(r['label_harmonized'] for r in rows if r['metadata_candidate']=='true')),
                   'eligible_examinations':sum(r['eligible']=='true' for r in rows)} for cohort,rows in by_cohort.items()}
    write_csv(REPORTS/'patient_exam_links.csv',
              [{k:r[k] for k in ('dataset','patient_id','exam_id','source_exam_id','baseline_or_followup')} for r in all_rows],
              ['dataset','patient_id','exam_id','source_exam_id','baseline_or_followup'])
    (REPORTS/'uploaded_metadata_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (META/'received_files.json').write_text(json.dumps(received,indent=2)+'\n')
    print(json.dumps(summary,indent=2))

if __name__=='__main__':main()
