#!/usr/bin/env python3
"""Generate synthetic fixtures only; never add them to cohort manifests."""
import json
import sys
from pathlib import Path
import numpy as np
import nibabel as nib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from imaging.volumes import load_case, save_qc

out=Path('outputs/qc/synthetic'); out.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(42)
shape=(32,40,36)
grid=np.indices(shape)
brain=sum(((grid[i]-shape[i]/2)/(shape[i]/2.5))**2 for i in range(3))<1
paths={}
for i,m in enumerate(('t1','t1ce','t2','flair')):
    data=np.where(brain,rng.normal(100+20*i,10,shape),0).astype(np.float32)
    p=out/(m+'.nii.gz'); nib.save(nib.Nifti1Image(data,np.eye(4)),p); paths[m]=str(p)
mask=np.zeros(shape,dtype=np.int16); mask[14:19,17:22,16:21]=1
p=out/'segmentation.nii.gz'; nib.save(nib.Nifti1Image(mask,np.eye(4)),p); paths['segmentation']=str(p)
x,mask,result=load_case(paths,[0,1])
save_qc(x,mask,out/'slices.png')
result.update(synthetic=True, clinical_linkage='not applicable: generated fixture',
              compressed_bytes=sum(Path(p).stat().st_size for p in paths.values()),
              tensor_bytes=x.nbytes, mask_bytes=mask.nbytes, gpu_measurement='not performed')
Path('reports').mkdir(parents=True, exist_ok=True)
Path('reports/synthetic_smoke.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items() if k!='volumes'},indent=2))
