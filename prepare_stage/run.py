"""Prepare inputs without modifying historical data, runs or source projects."""
import argparse
import datetime
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from graph_stage.common import ROOT, RELATIONS, check, sha, write, read, run_root
from prepare_stage.vendor import workspace as upstream

REVISION = 'adni_labels_20261102'
REGISTRY = ROOT / 'bioco_comparison/vendor/adni_diagnosis_corrections.json'


def sources():
    files = [p for base in ['prepare_stage', 'scripts', 'config'] for p in (ROOT/base).rglob('*')
             if p.is_file() and p.suffix in {'.py', '.yaml', '.json', '.txt'} and '__pycache__' not in p.parts]
    files.extend([ROOT/'run_complete_linux.sh', REGISTRY])
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(files)}


def context(config, run_id=None):
    config = Path(config).resolve()
    c = yaml.safe_load(config.read_text(encoding='utf-8'))
    name = run_id or c['integration']['run_id']
    base = run_root(name).parent / '00_prepare'
    # Input paths are relative to this project, never to the old Linux root.
    cfg = json.loads(json.dumps(c)); cfg['project_root'] = str(ROOT)
    import re
    check(all(re.fullmatch(r'[A-Za-z0-9_]+', str(name)) for name in cfg['workspace']['cohorts']),
          'Invalid cohort directory name')
    for key in ['preprocessed_input_dir', 'source_knowledgebase_dir', 'prepared_input_dir']:
        if key in cfg['workspace']:
            cfg['workspace'][key] = str(upstream.resolve(ROOT, cfg['workspace'][key]))
    demo=Path(cfg['workspace'].get('prepared_input_dir','.'))/'demo_manifest.json'
    if demo.exists() and read(demo).get('demo_only'):cfg['workspace']['demo_only']=True
    for key, sub in [('export_dir', 'inputs'), ('knowledgebase_dir', 'knowledgebase'), ('hypergraph_dir', 'hypergraph')]:
        cfg['workspace'][key] = str(base/sub)
    cfg['workspace']['validation_report'] = str(base/'workspace_validation.json')
    cfg['data'] = {'relations': RELATIONS}
    if (base/'experiment.json').exists():
        check(read(base/'experiment.json')['config']==cfg, 'Changed Prepare configuration: use a NEW run ID')
    return base, cfg


def corrected_pheno(frame, cohort):
    frame = frame.copy(); frame['sample_id'] = frame.sample_id.astype(str)
    check(frame.sample_id.ne('').all() and not frame.sample_id.eq('nan').any() and not frame.sample_id.duplicated().any(),
          'Missing or duplicate sample identifiers')
    frame['diagnosis'] = frame.diagnosis.astype(str).str.strip().str.upper().replace({'CONTROL':'CN','NORMAL':'CN','CASE':'AD'})
    if cohort == 'ADNI':
        for rule in read(REGISTRY):
            mask = frame.sample_id.isin([rule['sample_id'], *rule.get('technical_replicate_sample_ids', [])])
            frame.loc[mask, 'diagnosis'] = rule['corrected_diagnosis']
        frame['diagnosis_revision'] = REVISION
    check(set(frame.diagnosis) <= {'CN','AD','MCI'}, 'Unrecognized diagnosis')
    keep = frame.diagnosis.isin(['CN','AD']).to_numpy()
    result = frame.loc[keep].copy()
    result['matrix_index'] = np.arange(len(result))
    return result, keep


def export(cfg, base):
    w = cfg['workspace']; out = Path(w['export_dir'])
    mode = w.get('input_mode', 'fixed')
    if mode == 'fixed':
        upstream.export_preprocessed_inputs(cfg, ROOT, overwrite=True)
        source = out
    else:
        check(mode == 'exported', 'workspace.input_mode must be fixed or exported')
        source = Path(w['prepared_input_dir'])
        out.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source/'common_probes.tsv', out/'common_probes.tsv')
    # Reuse only fixed preprocessing inputs, never trained artifacts or metrics.
    report = {'diagnosis_revision': REVISION, 'correction_registry_sha256': sha(REGISTRY), 'cohorts': {}}
    probes = upstream.read_common_probes(out/'common_probes.tsv')
    for cohort in w['cohorts']:
        src = source/cohort; dest = out/cohort; dest.mkdir(exist_ok=True)
        f = pd.read_csv(src/'pheno.csv', dtype={'sample_id':str, 'participant_id':str})
        if 'matrix_index' in f:
            check(f.matrix_index.tolist()==list(range(len(f))), 'Source matrix_index is not ordered: '+cohort)
        if 'keep_final_sample_qc' in f:
            check(f.keep_final_sample_qc.astype(str).str.lower().isin(['true','1','yes']).all(),
                  'Source contains samples failing final QC: '+cohort)
        corrected, keep = corrected_pheno(f, cohort)
        x = np.load(src/'beta_common.npy', mmap_mode='r')
        check(x.shape == (len(f), len(probes)), 'Input matrix/phenotype/probe mismatch: '+cohort)
        target = dest/'beta_common.pending.npy'
        y = np.lib.format.open_memmap(target, mode='w+', dtype=x.dtype, shape=(int(keep.sum()),len(probes)))
        selected = np.flatnonzero(keep)
        for start in range(0, len(selected), 32):
            block = np.asarray(x[selected[start:start+32]])
            check(np.isfinite(block).all(), 'Non-finite matrix: '+cohort)
            y[start:start+len(block)] = block
        y.flush(); del y, x
        target.replace(dest/'beta_common.npy')
        corrected.to_csv(dest/'pheno.csv', index=False)
        report['cohorts'][cohort] = {'n_samples':len(corrected), 'excluded_mci':int((~keep).sum())}
    write(out/'diagnosis_audit.json', report)
    write(out/'export_manifest.json', {**report, 'schema_version':'BioCo-complete-export-v1',
          'input_mode':mode, 'n_common_probes':len(probes), 'source':str(source)})
    return report


def input_hashes(cfg):
    w = cfg['workspace']; paths = [REGISTRY]
    if w.get('input_mode', 'fixed') == 'exported':
        source = Path(w['prepared_input_dir']); paths.append(source/'common_probes.tsv')
        if (source/'demo_manifest.json').exists():paths.append(source/'demo_manifest.json')
        for cohort in w['cohorts']:
            paths.extend([source/cohort/'beta_common.npy', source/cohort/'pheno.csv'])
    else:
        source = Path(w['preprocessed_input_dir']); paths.append(source/w.get('common_probes_file','common_probes.txt'))
        for values in w['cohorts'].values():
            paths.extend([source/values['matrix'], source/values['pheno']])
    paths.extend(p for p in Path(w['source_knowledgebase_dir']).iterdir() if p.is_file())
    return {str(p.resolve()):sha(p) for p in sorted(paths)}


def verify(base):
    base = Path(base).resolve()
    check(base.is_relative_to(ROOT/'results'), 'Prepared workspace must be inside project results')
    manifest = read(base/'acceptance.json')
    check(manifest['ok'] and manifest['diagnosis_revision']==REVISION, 'Prepare acceptance missing')
    check(manifest['code_sha256']==sources(), 'Prepare code changed: use a NEW run ID')
    for path, digest in manifest['files'].items():
        check(sha(base/path)==digest, 'Changed Prepare artifact: '+path)
    return manifest


def prepare(config, stage='all', overwrite=False, run_id=None):
    base, cfg = context(config, run_id)
    record = base/'experiment.json'
    if record.exists():
        frozen = read(record)
        check(frozen['config']==cfg and frozen['code_sha256']==sources(), 'Changed Prepare code/config: use a NEW run ID')
        check(frozen['input_sha256']==input_hashes(cfg), 'Changed inputs: use a NEW run ID')
    else:
        check(not base.parent.exists(), 'Use a NEW run ID')
        hashes = input_hashes(cfg)  # Fail before creating a run if inputs are absent.
        base.mkdir(parents=True)
        write(record, {'config':cfg, 'code_sha256':sources(), 'input_sha256':hashes,
                       'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()})
        for name in sources():
            target=base/'source_snapshot'/name; target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(ROOT/name,target)
    check(not (base.parent/'00_graph').exists() or not overwrite,
          'Prepare is frozen by a graph run: use a NEW run ID to rebuild')
    stages = ['export','knowledge','hypergraph','validate']
    for step in stages if stage=='all' else [stage]:
        for previous in stages[:stages.index(step)]:
            marker=base/'state'/f'{previous}.json'; check(marker.exists(), 'Run Prepare '+previous+' first')
            for path,digest in read(marker)['files'].items():
                check(sha(base/path)==digest, 'Changed Prepare artifact: '+path)
        marker=base/'state'/f'{step}.json'
        if marker.exists() and not overwrite:
            for path,digest in read(marker)['files'].items():
                check(sha(base/path)==digest, 'Changed Prepare artifact: '+path)
            print('Verified completed Prepare:',step,flush=True); continue
        # Invalidate downstream markers before changing this stage.
        for downstream in stages[stages.index(step):]:
            (base/'state'/f'{downstream}.json').unlink(missing_ok=True)
        (base/'acceptance.json').unlink(missing_ok=True)
        if step=='export': export(cfg,base)
        elif step=='knowledge': upstream.align_knowledgebase(cfg,ROOT,overwrite=True)
        elif step=='hypergraph': upstream.build_hypergraph(cfg,ROOT,overwrite=True)
        else:
            upstream.validate_workspace(cfg,ROOT)
            for cohort in cfg['workspace']['cohorts']:
                f=pd.read_csv(base/'inputs'/cohort/'pheno.csv',dtype={'sample_id':str})
                expected,keep=corrected_pheno(f,cohort)
                check(keep.all() and expected.diagnosis.equals(f.diagnosis), 'Diagnosis contract violated')
                if cohort=='ADNI': check(f.diagnosis_revision.eq(REVISION).all(), 'Wrong ADNI revision')
        folder={'export':'inputs','knowledge':'knowledgebase','hypergraph':'hypergraph'}.get(step)
        files=list((base/folder).glob('*')) if folder else [base/'workspace_validation.json']
        if folder=='inputs':files=[p for p in (base/folder).rglob('*') if p.is_file()]
        write(marker,{'files':{p.relative_to(base).as_posix():sha(p) for p in files if p.is_file()}})
        print('PASS Prepare:',step,flush=True)
        if step=='validate':
            all_files={}
            for s in stages:all_files.update(read(base/'state'/f'{s}.json')['files'])
            write(base/'acceptance.json',{'ok':True,'diagnosis_revision':REVISION,'demo_only':bool(cfg['workspace'].get('demo_only')),'files':all_files,'code_sha256':sources()})
    return base


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',required=True);p.add_argument('--run-id')
    p.add_argument('--stage',choices=['all','export','knowledge','hypergraph','validate'],default='all')
    p.add_argument('--overwrite',action='store_true');a=p.parse_args()
    print(prepare(a.config,a.stage,a.overwrite,a.run_id))


if __name__=='__main__':main()
