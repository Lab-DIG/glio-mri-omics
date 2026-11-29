"""Evidence-driven tabular ingestion. Source mappings must be reviewed explicitly."""
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

COHORTS = ('UPENN-GBM', 'UTSW-Glioma', 'UCSF-PDGM')
FIELDS = ('dataset release patient_id exam_id baseline_or_followup primary_or_recurrent '
          'diagnosis_original grade_original classification_version label_harmonized '
          'label_mapping_version idh_status mgmt_status has_t1 has_t1ce has_t2 has_flair '
          'has_segmentation download_size_bytes eligible exclusion_reason source_url').split()
EXTRA = ['source_patient_id', 'source_exam_id', 'source_row', 'source_sha256', 'source_fields_json']


def read_csv(path, delimiter=','):
    with open(path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError('Missing or duplicate column headers')
        rows = list(reader)
        if any(None in r or None in r.values() for r in rows):
            raise ValueError('Malformed row width')
        return rows


def write_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def label(row, rules):
    key = tuple(row[k].strip().casefold() for k in
                ('diagnosis_original', 'grade_original', 'classification_version'))
    matches = [r for r in rules if tuple(str(r[k]).strip().casefold() for k in
               ('diagnosis_original', 'grade_original', 'classification_version')) == key]
    if len(matches) > 1:
        raise ValueError('Ambiguous label mapping')
    if not matches or matches[0]['label_harmonized'] not in ('GBM', 'historical_LGG'):
        return 'unknown'
    if not matches[0].get('evidence_url', '').strip():
        return 'unknown'
    # Grade alone never decides a label. Rules must include diagnosis and WHO version.
    if key[0] in ('', 'unknown') or key[2] in ('', 'unknown'):
        return 'unknown'
    if key[1] in ('4', 'iv') and 'astrocytoma' in key[0]:
        return 'unknown'
    if ('2021' in key[2] and 'glioblastoma' in key[0]
            and row.get('idh_status', '').strip().casefold() in ('mutated', 'mutant', 'idh-mutant')):
        return 'unknown'
    return matches[0]['label_harmonized']


def normalize(path, profile, rules):
    if profile['dataset'] not in COHORTS:
        raise ValueError('Only the three approved imaging cohorts may be ingested')
    if not profile.get('mapping_reviewed') or not profile.get('evidence_url'):
        raise ValueError('Source column mapping and evidence must be reviewed first')
    raw = read_csv(path, profile.get('delimiter', ','))
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    rows, seen = [], set()
    for index, source in enumerate(raw, 2):
        row = {k: 'unknown' for k in FIELDS}
        for target, column in profile['columns'].items():
            if column not in source:
                raise ValueError('Missing mapped source column: ' + column)
            row[target] = source[column].strip() or 'unknown'
        for target, value in profile.get('documented_constants', {}).items():
            if target not in profile.get('constant_evidence', {}):
                raise ValueError('Constant lacks evidence: ' + target)
            row[target] = str(value)
        for target, mapping in profile.get('value_maps', {}).items():
            row[target] = mapping.get(row.get(target, 'unknown'), row.get(target, 'unknown'))
        row['dataset'] = profile['dataset']
        row['release'] = profile['release']
        row['source_url'] = profile['source_url']
        for identifier in ('patient_id', 'exam_id'):
            if row[identifier] == 'unknown':
                raise ValueError('Explicit patient and examination identifiers required')
            row['source_' + identifier] = row[identifier]
            row[identifier] = profile['dataset'] + ':' + row[identifier]
        key = row['dataset'], row['exam_id']
        if key in seen:
            raise ValueError('Duplicate examination key: ' + str(key))
        seen.add(key)
        for k in ('has_t1', 'has_t1ce', 'has_t2', 'has_flair', 'has_segmentation'):
            row[k] = profile.get('value_maps', {}).get(k, {}).get(row[k], row[k]).lower()
            if row[k] not in ('true', 'false', 'unknown'):
                raise ValueError('Unmapped availability value: ' + k)
        row['label_harmonized'] = label(row, rules)
        row['label_mapping_version'] = profile['label_mapping_version']
        reasons = []
        if row['release'] in ('', 'unknown'): reasons.append('release_unverified')
        if row['label_harmonized'] == 'unknown': reasons.append('unresolved_diagnosis_mapping')
        if row['baseline_or_followup'] not in ('baseline', 'preoperative'): reasons.append('baseline_unverified')
        if row['primary_or_recurrent'] != 'primary': reasons.append('primary_unverified')
        if any(row[k] != 'true' for k in ('has_t1','has_t1ce','has_t2','has_flair')):
            reasons.append('structural_sequences_unverified_or_missing')
        row['eligible'] = str(not reasons).lower()
        row['exclusion_reason'] = ';'.join(reasons)
        row.update(source_row=str(index), source_sha256=digest,
                   source_fields_json=json.dumps(source, sort_keys=True))
        rows.append(row)
    return rows, {'sha256': digest, 'source_url': profile['source_url'],
                  'release': profile['release'], 'ingested_at': datetime.now(timezone.utc).isoformat(),
                  'retrieved_at': profile.get('retrieved_at', 'unknown'), 'rows': len(rows)}


def join_exact(left, right, keys):
    """Many-to-one join; reject duplicate right keys and unmatched examinations."""
    index = {}
    for row in right:
        key = tuple(row[k] for k in keys)
        if key in index: raise ValueError('Ambiguous clinical join: ' + str(key))
        index[key] = row
    joined = []
    for row in left:
        key = tuple(row[k] for k in keys)
        if key not in index: raise ValueError('Unmatched clinical join: ' + str(key))
        conflicts = [k for k in row.keys() & index[key].keys() if row[k] != index[key][k]]
        if conflicts: raise ValueError('Conflicting clinical fields: ' + ','.join(conflicts))
        joined.append({**row, **index[key]})
    return joined


def technical_selection(rows, per_cohort=5):
    if not 0 < per_cohort <= 5: raise ValueError('Technical limit is five per cohort')
    selected = []
    for cohort in COHORTS:
        pool = sorted((r for r in rows if r['dataset'] == cohort and r['eligible'] == 'true'),
                      key=lambda r: (r['patient_id'], r['exam_id']))
        groups = {}
        for r in pool:
            groups.setdefault((r['label_harmonized'], r['has_segmentation']), []).append(r)
        seen = set()
        while groups and len(seen) < per_cohort:
            for key in sorted(list(groups)):
                group = groups[key]
                r = group.pop(0)
                if r['patient_id'] not in seen:
                    selected.append(r); seen.add(r['patient_id'])
                if not group: del groups[key]
                if len(seen) == per_cohort: break
    return selected


def validate_splits(rows):
    patient_splits = {}
    for r in rows:
        if r['dataset'] not in COHORTS: raise ValueError('Held-out or unapproved cohort')
        key = r['dataset'], r['patient_id']
        if key in patient_splits and patient_splits[key] != r['split']:
            raise ValueError('Patient split leakage: ' + str(key))
        patient_splits[key] = r['split']


def audit(rows):
    result = {}
    for cohort in COHORTS:
        subset = [r for r in rows if r['dataset'] == cohort]
        patients = Counter(r['patient_id'] for r in subset)
        result[cohort] = {'examinations_ingested':len(subset), 'unique_patients':len(patients),
            'eligible_examinations':sum(r['eligible']=='true' for r in subset),
            'repeated_patient_ids':sorted(k for k,v in patients.items() if v>1),
            'labels':dict(Counter(r['label_harmonized'] for r in subset)),
            'unknown_counts':{k:sum(r.get(k,'unknown')=='unknown' for r in subset) for k in FIELDS}}
    return result
