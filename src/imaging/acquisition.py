"""Fail-closed selective acquisition planning. No network calls in dry-run."""
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

MODALITIES = {'t1', 't1ce', 't2', 'flair', 'segmentation'}


def plan(selected, files, config):
    blockers, chosen = [], []
    if config.get('stage') != 'technical': blockers.append('Only technical stage is enabled')
    patients = {(r['dataset'], r['patient_id']) for r in selected}
    counts = Counter(c for c, _ in patients)
    if not selected: blockers.append('No verified technical patients selected')
    if len(patients) != len(selected): blockers.append('Multiple examinations for a technical patient')
    if len(patients) > min(15, config['max_patients']): blockers.append('Patient limit exceeded')
    if any(n > min(5, config['max_patients_per_cohort']) for n in counts.values()):
        blockers.append('Per-cohort patient limit exceeded')
    keys = {(r['dataset'], r['patient_id'], r['exam_id']) for r in selected}
    for r in selected:
        if r['dataset'] not in config['cohorts']: blockers.append('Unapproved cohort')
        if r['eligible'] != 'true': blockers.append('Ineligible selected examination')
        if r.get('baseline_or_followup') not in ('baseline', 'preoperative'):
            blockers.append('Selected baseline status unverified')
        if r.get('primary_or_recurrent') != 'primary':
            blockers.append('Selected primary disease status unverified')
    paths, identities = set(), set()
    known_bytes, unknown_sizes = 0, 0
    for f in files:
        key = f['dataset'], f['patient_id'], f['exam_id']
        if key not in keys or f['modality'] not in MODALITIES: continue
        chosen.append(f)
        identity = key + (f['modality'],)
        if identity in identities: blockers.append('Ambiguous modality file assignment')
        identities.add(identity)
        p = Path(f['local_path'])
        if p.is_absolute() or '..' in p.parts or not p.parts: blockers.append('Unsafe local path')
        if not str(p).endswith(('.nii', '.nii.gz')):
            blockers.append('Only individual NIfTI files supported; archives require separate review')
        if str(p) in paths: blockers.append('Duplicate local path')
        paths.add(str(p))
        url = urlsplit(f['source_url'])
        if url.scheme != 'https' or not url.hostname or url.username or url.password or url.query:
            blockers.append('Require credential-free stable HTTPS source URL')
        cohort = config['cohorts'].get(f['dataset'], {})
        if not cohort.get('subset_access_verified') or f.get('subset_access_verified') != 'true':
            blockers.append('Selective subject access unverified; bulk transfer disabled')
        if not cohort.get('metadata_verified') or not cohort.get('license_verified'):
            blockers.append('Release metadata or access terms unverified')
        try:
            size = int(f['download_size_bytes'])
            if size <= 0: raise ValueError()
            known_bytes += size
        except (ValueError, TypeError):
            unknown_sizes += 1
    for key in keys:
        present = {f['modality'] for f in chosen if (f['dataset'],f['patient_id'],f['exam_id']) == key}
        if not {'t1','t1ce','t2','flair'} <= present: blockers.append('Required structural files missing')
        row = next(r for r in selected if (r['dataset'],r['patient_id'],r['exam_id']) == key)
        if row.get('has_segmentation') == 'true' and 'segmentation' not in present:
            blockers.append('Available tumor mask missing from file selection')
    if unknown_sizes: blockers.append('Unknown file sizes block transfer')
    if config['max_download_bytes'] <= 0 or known_bytes > config['max_download_bytes']:
        blockers.append('Compressed byte budget exceeded or invalid')
    return {'mode':'dry-run', 'patient_count':len(patients), 'file_count':len(chosen),
            'known_compressed_bytes':known_bytes, 'unknown_size_files':unknown_sizes,
            'extracted_bytes':'unknown', 'preprocessed_bytes':'unknown',
            'ready_for_transfer':not blockers, 'blockers':sorted(set(blockers)), 'selected_files':chosen}
