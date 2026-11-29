#!/usr/bin/env python3
"""Run from the repository root; use --help for commands."""
import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from imaging.metadata import normalize, read_csv, write_csv, FIELDS, EXTRA, audit, technical_selection
from imaging.acquisition import plan


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    q=sub.add_parser('ingest')
    q.add_argument('--input',required=True); q.add_argument('--profile',required=True)
    q.add_argument('--rules',default='configs/label_mapping.csv'); q.add_argument('--output',required=True)
    q=sub.add_parser('audit'); q.add_argument('--input',default='data/manifests/examinations.csv')
    q=sub.add_parser('select'); q.add_argument('--input',default='data/manifests/examinations.csv')
    q.add_argument('--output',default='data/manifests/technical_selection.csv')
    q=sub.add_parser('download')
    q.add_argument('--selection',default='data/manifests/technical_selection.csv')
    q.add_argument('--files',default='data/manifests/files.csv')
    q.add_argument('--config',default='configs/acquisition.json')
    q.add_argument('--output',default='reports/download_plan.json')
    q.add_argument('--execute',action='store_true')
    q=sub.add_parser('qc'); q.add_argument('--case',required=True); q.add_argument('--output',required=True)
    args=p.parse_args()
    if args.command=='ingest':
        rows,provenance=normalize(args.input,json.loads(Path(args.profile).read_text()),read_csv(args.rules))
        write_csv(args.output,rows,FIELDS+EXTRA)
        Path(args.output+'.provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
    elif args.command=='audit': print(json.dumps(audit(read_csv(args.input)),indent=2))
    elif args.command=='select':
        rows=technical_selection(read_csv(args.input))
        write_csv(args.output,rows,FIELDS+EXTRA)
        print(json.dumps({'selected_patients':len(rows),'target':15,'status':'proposed; technical QC pending'}))
    elif args.command=='download':
        result=plan(read_csv(args.selection),read_csv(args.files),json.loads(Path(args.config).read_text()))
        Path(args.output).parent.mkdir(parents=True,exist_ok=True)
        Path(args.output).write_text(json.dumps(result,indent=2)+'\n')
        print(json.dumps({k:v for k,v in result.items() if k!='selected_files'},indent=2))
        if args.execute:
            raise ValueError('Transfer adapter disabled until official selective access and release terms are verified')
        return 2 if result['blockers'] else 0
    elif args.command=='qc':
        from imaging.volumes import load_case,save_qc
        case=json.loads(Path(args.case).read_text())
        tensor,mask,result=load_case(case['paths'],case.get('allowed_mask_labels'))
        output=Path(args.output); output.mkdir(parents=True,exist_ok=True)
        save_qc(tensor,mask,output/'slices.png')
        (output/'qc.json').write_text(json.dumps(result,indent=2)+'\n')
    return 0

if __name__=='__main__':
    try: sys.exit(main())
    except (ValueError,KeyError,OSError) as e:
        print('ERROR: '+str(e),file=sys.stderr); sys.exit(2)
