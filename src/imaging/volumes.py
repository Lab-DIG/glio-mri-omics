"""CPU technical loader for already aligned processed structural NIfTI files."""
import time
from pathlib import Path
import numpy as np
import nibabel as nib

ORDER = ('t1', 't1ce', 't2', 'flair')


def volume(path, mask=False):
    image = nib.load(str(path))
    data = image.get_fdata(dtype=np.float32)  # Force decompression and full read.
    if data.ndim != 3 or min(data.shape) < 2: raise ValueError('Expected nontrivial 3D volume')
    if not np.isfinite(data).all(): raise ValueError('Nonfinite voxels')
    if not np.any(data): raise ValueError('Empty volume')
    if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3,:3])) < 1e-8:
        raise ValueError('Invalid affine')
    if any(s <= 0 or not np.isfinite(s) for s in image.header.get_zooms()[:3]):
        raise ValueError('Invalid voxel spacing')
    if mask and not np.array_equal(data, np.rint(data)): raise ValueError('Noninteger mask labels')
    canonical = nib.as_closest_canonical(image)
    data = canonical.get_fdata(dtype=np.float32)
    return canonical, data


def load_case(paths, allowed_mask_labels=None):
    """Return float32 [4,X,Y,Z], optional int16 mask, and technical QC record.

    No registration, skull stripping, resampling or population normalization.
    RAS canonical reorientation changes index order only. Geometry equality is
    checked, but anatomical alignment and coverage still require visual review.
    """
    start = time.perf_counter()
    images, arrays, info = [], [], {}
    for m in ORDER:
        if m not in paths: raise ValueError('Missing required modality: ' + m)
        image, data = volume(paths[m])
        images.append(image); arrays.append(data)
        info[m] = {'shape':list(image.shape),'spacing':list(map(float,image.header.get_zooms())),
                   'orientation':list(nib.aff2axcodes(image.affine)), 'affine':image.affine.tolist(),
                   'nonzero_voxels':int(np.count_nonzero(data)), 'bytes':Path(paths[m]).stat().st_size}
    reference = images[0]
    for image in images[1:]:
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0):
            raise ValueError('Sequence geometry mismatch; registration review required')
    mask = None
    if paths.get('segmentation'):
        image, data = volume(paths['segmentation'], mask=True)
        if image.shape != reference.shape or not np.allclose(image.affine, reference.affine, atol=1e-4, rtol=0):
            raise ValueError('Mask geometry mismatch')
        values = set(np.unique(data).tolist())
        if allowed_mask_labels is None: raise ValueError('Documented mask label semantics required')
        if not values <= set(allowed_mask_labels): raise ValueError('Unexpected mask labels')
        if min(values) < 0 or max(values) > 32767: raise ValueError('Unsupported mask integer range')
        mask = data.astype(np.int16)
    tensor = np.stack(arrays).astype(np.float32)
    return tensor, mask, {'volumes':info, 'tensor_shape':list(tensor.shape), 'modality_order':list(ORDER),
                          'elapsed_seconds':time.perf_counter()-start,
                          'visual_review':'pending', 'anatomical_alignment':'unverified',
                          'coverage':'unverified','preprocessing_version':'inspection-v0.1'}


def save_qc(tensor, mask, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(4,3,figsize=(9,12))
    center = [s//2 for s in tensor.shape[1:]]
    if mask is not None:
        locations = np.argwhere(mask > 0)
        if len(locations): center = np.median(locations,axis=0).astype(int).tolist()
    for row,m in enumerate(ORDER):
        for col,axis in enumerate((2,1,0)):
            a = axes[row,col]
            plane = np.take(tensor[row],center[axis],axis=axis).T
            a.imshow(plane,cmap='gray',origin='lower')
            if mask is not None:
                overlay = np.take(mask,center[axis],axis=axis).T
                a.imshow(np.ma.masked_where(overlay==0,overlay),cmap='autumn',alpha=.4,origin='lower',interpolation='nearest')
            a.set_title(m+' '+('axial','coronal','sagittal')[col]); a.axis('off')
    fig.suptitle('Technical slices — visual review pending')
    fig.tight_layout(); fig.savefig(output,dpi=120); plt.close(fig)
