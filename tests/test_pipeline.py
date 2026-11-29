import csv
import json
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from imaging.metadata import normalize,join_exact,technical_selection,validate_splits,label,COHORTS
from imaging.acquisition import plan
from imaging.volumes import load_case,save_qc


def test_exact_join_rejects_missing_duplicate_and_conflicting_identifiers():
    with pytest.raises(ValueError,match='Unmatched'): join_exact([{'id':'01'}],[{'id':'1'}],['id'])
    with pytest.raises(ValueError,match='Ambiguous'): join_exact([], [{'id':'1'},{'id':'1'}], ['id'])
    with pytest.raises(ValueError,match='Conflicting'): join_exact([{'id':'1','grade':'2'}],[{'id':'1','grade':'4'}],['id'])


def test_no_grade_only_mapping_or_grade4_astrocytoma():
    r={'diagnosis_original':'Astrocytoma, IDH-mutant','grade_original':'4','classification_version':'WHO 2021'}
    assert label(r,[{**r,'label_harmonized':'GBM','evidence_url':'synthetic'}])=='unknown'
    r['diagnosis_original']='unknown'
    assert label(r,[{**r,'label_harmonized':'GBM'}])=='unknown'


def test_ingestion_retains_ids_source_fields_and_unknowns(tmp_path):
    path=tmp_path/'clinical.csv'
    path.write_text('id,exam,diagnosis,grade,who,extra\n001,001-a,Glioblastoma,4,WHO 2016,retain me\n')
    profile={'dataset':'UPENN-GBM','release':'synthetic','mapping_reviewed':True,
             'evidence_url':'synthetic fixture only','source_url':'synthetic fixture only',
             'columns':dict(zip(['patient_id','exam_id','diagnosis_original','grade_original','classification_version'],['id','exam','diagnosis','grade','who'])),
             'label_mapping_version':'synthetic'}
    rows,prov=normalize(path,profile,[])
    assert rows[0]['patient_id']=='UPENN-GBM:001'
    assert rows[0]['has_t1']=='unknown' and rows[0]['eligible']=='false'
    assert json.loads(rows[0]['source_fields_json'])['extra']=='retain me'
    assert len(prov['sha256'])==64
    profile['dataset']='TCGA-GBM'
    with pytest.raises(ValueError,match='approved'): normalize(path,profile,[])


def test_unreviewed_adapter_is_blocked(tmp_path):
    with pytest.raises(ValueError,match='reviewed'):
        normalize(tmp_path/'absent',{'dataset':'UCSF-PDGM','mapping_reviewed':False},[])


def test_duplicate_exam_rejected(tmp_path):
    path=tmp_path/'m.csv'; path.write_text('id,exam\n1,a\n1,a\n')
    p={'dataset':'UTSW-Glioma','release':'synthetic','mapping_reviewed':True,'evidence_url':'fixture',
       'source_url':'fixture','columns':{'patient_id':'id','exam_id':'exam'},'label_mapping_version':'fixture'}
    with pytest.raises(ValueError,match='Duplicate examination'): normalize(path,p,[])


def test_selection_unique_patient_and_coverage():
    rows=[]
    for cohort in COHORTS:
        for i in range(10):
            for exam in ('a','b'):
                rows.append({'dataset':cohort,'patient_id':f'{cohort}:{i}','exam_id':exam,
                             'eligible':'true','label_harmonized':'GBM' if i<5 else 'historical_LGG','has_segmentation':'true'})
    selected=technical_selection(rows)
    assert len(selected)==15 and len({r['patient_id'] for r in selected})==15
    assert len({r['label_harmonized'] for r in selected if r['dataset']=='UTSW-Glioma'})==2
    with pytest.raises(ValueError): technical_selection(rows,6)


def test_split_leakage_across_exams_rejected():
    with pytest.raises(ValueError,match='leakage'):
        validate_splits([{'dataset':'UCSF-PDGM','patient_id':'p','split':s} for s in ('train','validation')])


def acquisition_fixture():
    c={'stage':'technical','max_patients':15,'max_patients_per_cohort':5,'max_download_bytes':100,
       'cohorts':{'UPENN-GBM':{'subset_access_verified':True,'metadata_verified':True,'license_verified':True}}}
    row={'dataset':'UPENN-GBM','patient_id':'UPENN-GBM:01','exam_id':'a','eligible':'true',
         'baseline_or_followup':'baseline','primary_or_recurrent':'primary'}
    files=[{**row,'modality':m,'local_path':m+'.nii.gz','source_url':'https://example.org/'+m,
            'download_size_bytes':'20','subset_access_verified':'true'} for m in ('t1','t1ce','t2','flair')]
    return c,row,files


def test_dry_run_unknown_sizes_limits_and_subset_gate():
    c,r,f=acquisition_fixture()
    assert plan([r],f,c)['ready_for_transfer']
    f[0]['download_size_bytes']='unknown'
    result=plan([r],f,c)
    assert result['known_compressed_bytes']==60 and result['unknown_size_files']==1
    assert not result['ready_for_transfer']
    f[0]['download_size_bytes']='200'
    assert 'Compressed byte budget exceeded or invalid' in plan([r],f,c)['blockers']
    f[0]['download_size_bytes']='20'
    c['cohorts']['UPENN-GBM']['subset_access_verified']=False
    assert not plan([r],f,c)['ready_for_transfer']


def test_manifest_path_and_modality_ambiguity():
    c,r,f=acquisition_fixture()
    f[0]['local_path']='../../escape'
    assert 'Unsafe local path' in plan([r],f,c)['blockers']
    assert 'Ambiguous modality file assignment' in plan([r],f+f[:1],c)['blockers']


@pytest.fixture
def volumes(tmp_path):
    paths={}
    for i,m in enumerate(('t1','t1ce','t2','flair')):
        data=np.ones((8,9,10),dtype=np.float32)*(i+1)
        p=tmp_path/(m+'.nii.gz'); nib.save(nib.Nifti1Image(data,np.eye(4)),p); paths[m]=str(p)
    mask=np.zeros((8,9,10),dtype=np.int16); mask[3:5,3:5,3:5]=1
    p=tmp_path/'mask.nii.gz'; nib.save(nib.Nifti1Image(mask,np.eye(4)),p); paths['segmentation']=str(p)
    return paths


def test_loader_contract_and_overlay(volumes,tmp_path):
    x,mask,qc=load_case(volumes,[0,1])
    assert x.shape==(4,8,9,10) and x.dtype==np.float32 and np.isfinite(x).all()
    assert np.array_equal(x[:,0,0,0],[1,2,3,4])
    assert mask.dtype==np.int16 and set(np.unique(mask))=={0,1}
    assert qc['visual_review']=='pending' and qc['anatomical_alignment']=='unverified'
    save_qc(x,mask,tmp_path/'qc.png'); assert (tmp_path/'qc.png').stat().st_size>0


@pytest.mark.parametrize('failure',['nan','empty','affine','fractional_mask','unknown_labels','missing_modality','truncated'])
def test_loader_rejects_invalid_cases(volumes,failure):
    if failure=='unknown_labels':
        with pytest.raises(ValueError,match='semantics'): load_case(volumes)
        return
    if failure=='missing_modality':
        del volumes['t1']
    elif failure=='truncated':
        Path(volumes['t1']).write_bytes(b'not nifti')
    else:
        key='segmentation' if failure=='fractional_mask' else 't1'
        img=nib.load(volumes[key]); data=img.get_fdata(); affine=img.affine.copy()
        if failure=='nan': data[0,0,0]=np.nan
        if failure=='empty': data[:]=0
        if failure=='affine': affine[0,3]=10
        if failure=='fractional_mask': data[3,3,3]=1.5
        nib.save(nib.Nifti1Image(data,affine),volumes[key])
    with pytest.raises((ValueError,nib.filebasedimages.ImageFileError,EOFError,OSError)):
        load_case(volumes,[0,1])


def test_explicit_diagnosis_rule_requires_evidence_and_classification():
    r={'diagnosis_original':'Glioblastoma','grade_original':'4','classification_version':'WHO 2016'}
    rule={**r,'label_harmonized':'GBM','evidence_url':'synthetic fixture'}
    assert label(r,[rule])=='GBM'
    assert label(r,[{**rule,'evidence_url':''}])=='unknown'
    assert label({**r,'classification_version':'unknown'},[rule])=='unknown'


def test_download_rejects_followups_and_archives():
    c,r,f=acquisition_fixture()
    r['baseline_or_followup']='followup'
    f[0]['local_path']='bulk.zip'
    result=plan([r],f,c)
    assert not result['ready_for_transfer']
    assert 'Selected baseline status unverified' in result['blockers']
    assert any('archives' in b for b in result['blockers'])


def test_who2021_gbm_mutant_conflict_remains_unresolved():
    r={'diagnosis_original':'GLIOBLASTOMA','grade_original':'4','classification_version':'WHO 2021','idh_status':'mutated'}
    assert label(r,[{**r,'label_harmonized':'GBM','evidence_url':'fixture'}])=='unknown'


def test_explicit_status_and_missing_value_maps_preserve_source(tmp_path):
    path=tmp_path/'u.tsv'
    path.write_text('Subject ID\tOperation Status\tMGMT\tT1\nBT01\tPRE\tNA\tAvailable\n')
    p={'dataset':'UTSW-Glioma','release':'unknown','mapping_reviewed':True,'evidence_url':'fixture',
       'source_url':'fixture','delimiter':'\t','label_mapping_version':'fixture',
       'columns':{'patient_id':'Subject ID','exam_id':'Subject ID','baseline_or_followup':'Operation Status','mgmt_status':'MGMT','has_t1':'T1'},
       'value_maps':{'baseline_or_followup':{'PRE':'preoperative'},'mgmt_status':{'NA':'unknown'},'has_t1':{'Available':'true'}}}
    rows,_=normalize(path,p,[])
    r=rows[0]
    assert r['baseline_or_followup']=='preoperative' and r['mgmt_status']=='unknown'
    assert r['has_t1']=='true' and r['has_segmentation']=='unknown'
    assert json.loads(r['source_fields_json'])['MGMT']=='NA'
    assert r['eligible']=='false' and 'release_unverified' in r['exclusion_reason']


def test_nbia_study_join_and_series_inventory_do_not_infer_modalities():
    import importlib.util
    import pandas as pd
    path=Path(__file__).resolve().parents[1]/'scripts/audit_uploaded_metadata.py'
    spec=importlib.util.spec_from_file_location('uploaded_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    record={'Patient ID':'UPENN-GBM-00001','Study Instance UID':'study1','Series Instance UID':'series1',
            'Project':'UPENN-GBM','File Size':'100','Admitting Diagnosis Description':'',
            'Collection URI':'https://example.org','Series Description':'T1 POST'}
    exams,files=module.upenn_inventory(pd.DataFrame([record]),'a'*64,'fixture.xlsx')
    assert exams[0]['eligible']=='false' and exams[0]['diagnosis_original']=='unknown'
    assert files[0]['modality']=='unknown' and files[0]['download_size_bytes']=='unknown'
    assert files[0]['reported_series_size_bytes']=='100'
    assert json.loads(files[0]['source_fields_json'])['Series Description']=='T1 POST'
    with pytest.raises(ValueError,match='Duplicate NBIA series'):
        module.upenn_inventory(pd.DataFrame([record,record]),'a'*64,'fixture.xlsx')
    conflicting={**record,'Patient ID':'UPENN-GBM-00002','Series Instance UID':'series2'}
    with pytest.raises(ValueError,match='multiple patients'):
        module.upenn_inventory(pd.DataFrame([record,conflicting]),'a'*64,'fixture.xlsx')


def test_ucsf_followup_zero_padding_stays_in_same_patient():
    from imaging.clinical import ucsf_identity
    assert ucsf_identity('UCSF-PDGM-433')==('UCSF-PDGM-0433','preoperative')
    assert ucsf_identity('UCSF-PDGM-0433_FU007d')==('UCSF-PDGM-0433','followup')
    with pytest.raises(ValueError): ucsf_identity('UCSF-PDGM-0433_FU999d')


def test_upenn_baseline_uses_metadata_not_suffix():
    from imaging.clinical import upenn_identity
    assert upenn_identity('UPENN-GBM-00001_11','0')==('UPENN-GBM-00001','preoperative')
    assert upenn_identity('UPENN-GBM-00001_21','Not Available')==('UPENN-GBM-00001','unknown')
    assert upenn_identity('UPENN-GBM-00001_21','91')==('UPENN-GBM-00001','followup')


def test_ucsf_alias_collision_and_unmatched_followup_fail():
    from imaging.clinical import clinical_rows
    r={'ID':'UCSF-PDGM-433','Final pathologic diagnosis (WHO 2021)':'Glioblastoma, IDH-wildtype',
       'WHO CNS Grade':'4','IDH':'wildtype','MGMT status':'unknown'}
    with pytest.raises(ValueError,match='Duplicate canonical'):
        clinical_rows([r,{**r,'ID':'UCSF-PDGM-0433'}],'UCSF-PDGM','hash','fixture',[])
    with pytest.raises(ValueError,match='no linked baseline'):
        clinical_rows([{**r,'ID':'UCSF-PDGM-0433_FU007d'}],'UCSF-PDGM','hash','fixture',[])
    rows=clinical_rows([r,{**r,'ID':'UCSF-PDGM-0433_FU007d'}],'UCSF-PDGM','hash','fixture',[])
    assert rows[0]['patient_id']==rows[1]['patient_id']
    assert rows[0]['source_exam_id']=='UCSF-PDGM-433'
    with pytest.raises(ValueError,match='leakage'):
        validate_splits([{**rows[0],'split':'train'},{**rows[1],'split':'validation'}])


def test_upenn_availability_join_preserves_clinical_values_and_mask_provenance():
    from imaging.clinical import join_upenn_availability
    r={'dataset':'UPENN-GBM','source_exam_id':'UPENN-GBM-00001_11 ',
       'idh_status':'Wildtype','has_t1':'unknown','has_segmentation':'unknown',
       'source_fields_json':json.dumps({'IDH1':'Wildtype'})}
    a={'ID':'UPENN-GBM-00001_11','Structural imaging':'available',
       'Automatic Tumor Segmentation':'available','Corrected Tumor Segmentation':'not available',
       'IDH1':'available'}
    joined=join_upenn_availability([r],[a],'fixturehash')[0]
    assert joined['idh_status']=='Wildtype' and joined['has_segmentation']=='true'
    assert joined['has_t1']=='unknown'
    evidence=json.loads(joined['source_fields_json'])
    assert evidence['IDH1']=='Wildtype'
    assert evidence['_availability_evidence']['source_fields']['IDH1']=='available'
    assert evidence['_availability_evidence']['source_sha256']=='fixturehash'
    with pytest.raises(ValueError,match='Duplicate or empty'):
        join_upenn_availability([r],[a,a],'fixturehash')
    with pytest.raises(ValueError,match='do not match'):
        join_upenn_availability([r],[{**a,'ID':'UPENN-GBM-00002_11'}],'fixturehash')
    with pytest.raises(ValueError,match='Unrecognized availability'):
        join_upenn_availability([r],[{**a,'Automatic Tumor Segmentation':'maybe'}],'fixturehash')


def review_fixture(dataset='UPENN-GBM'):
    r={k:'unknown' for k in __import__('imaging.metadata',fromlist=['FIELDS']).FIELDS}
    r.update(dataset=dataset,patient_id=dataset+':01',exam_id=dataset+':01-a',
             baseline_or_followup='preoperative',idh_status='Wildtype',
             source_fields_json=json.dumps({'_availability_evidence':{'source_fields':{
                 'Structural imaging':'available','Automatic Tumor Segmentation':'available',
                 'Corrected Tumor Segmentation':'not available'}}}))
    return r


def test_documented_upenn_inclusion_does_not_overwrite_original_diagnosis():
    from imaging.review import review_rows
    r=review_rows([review_fixture()])[0]
    assert r['label_harmonized']=='GBM' and r['diagnosis_original']=='unknown'
    assert 'nature.com' in r['label_evidence'] and r['metadata_candidate']=='true'
    assert r['eligible']=='false' and 'technical_qc_pending' in r['exclusion_reason']
    r=review_rows([{**review_fixture(),'idh_status':'Mutated'}])[0]
    assert r['label_harmonized']=='unknown' and r['metadata_candidate']=='false'
    r=review_rows([{**review_fixture(),'baseline_or_followup':'followup'}])[0]
    assert r['metadata_candidate']=='false'


@pytest.mark.parametrize('diagnosis,grade,idh,codel,expected',[
 ('GLIOBLASTOMA','4','wild type','NA','GBM'),
 ('GLIOBLASTOMA','4','mutated','NA','unknown'),
 ('GLIOBLASTOMA','3','wild type','NA','unknown'),
 ('ASTROCYTOMA, NOS','4','mutated','non co-deleted','unknown'),
 ('ASTROCYTOMA, DIFFUSE','2','mutated','non co-deleted','historical_LGG'),
 ('OLIGODENDROGLIOMA GRADE 2','2','mutated','non co-deleted','unknown'),
 ('OLIGODENDROGLIOMA GRADE 2','2','mutated','co-deleted','historical_LGG'),
 ('OLIGOASTROCYTOMA','2','mutated','co-deleted','unknown'),
])
def test_utsw_historical_mapping_excludes_conflicting_or_ambiguous_cases(diagnosis,grade,idh,codel,expected):
    from imaging.review import review_rows
    r=review_fixture('UTSW-Glioma')
    r['source_fields_json']=json.dumps({'Tumor Type':diagnosis,'Tumor Grade':grade,'IDH':idh,
                                      '1p19Q CODEL':codel,'Manually Refined Segmentation':'No'})
    reviewed=review_rows([r])[0]
    assert reviewed['label_harmonized']==expected
    assert reviewed['has_segmentation']=='true' and reviewed['mask_provenance']=='automatic_only'
    assert reviewed['eligible']=='false'


def test_candidate_selection_limits_coverage_and_transfer_remains_blocked():
    from imaging.review import select_candidates,requested_files
    rows=[]
    for cohort in COHORTS:
        for i in range(12):
            r=review_fixture(cohort)
            r.update(patient_id=cohort+':'+str(i),exam_id=cohort+':'+str(i)+'a',source_patient_id=str(i),
                     metadata_candidate='true',eligible='false',has_segmentation='true',primary_or_recurrent='primary',
                     label_harmonized='GBM' if i<6 else 'historical_LGG',
                     mask_provenance='automatic_only' if i%2 else 'corrected_available')
            rows.append(r)
    selected=select_candidates(rows)
    assert len(selected)==15 and len({r['patient_id'] for r in selected})==15
    assert selected==select_candidates(list(reversed(rows)))
    for cohort in COHORTS:
        cohort_rows=[r for r in selected if r['dataset']==cohort]
        assert len(cohort_rows)==5 and len({r['label_harmonized'] for r in cohort_rows})==2
    with pytest.raises(ValueError): select_candidates(rows,6)
    requests=requested_files(selected)
    assert len(requests)==75 and all(r['source_url']=='unknown' for r in requests)
    c,_,_=acquisition_fixture()
    result=plan(selected,requests,c)
    assert not result['ready_for_transfer'] and result['unknown_size_files']==75
