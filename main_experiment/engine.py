"""BioCo-GAT training and frozen evaluation; no comparison-model dispatch."""
import argparse, copy, importlib.metadata, json, platform, random, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace
from . import bootstrap
import joblib
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from data_io import load_data, plan
from utils import write_json, digest_file, classification_metrics, validation_selection
METHODS=['bioco_gat']
LABELS={'bioco_gat':'BioCo-GAT'}
METRICS=dict(ACC='accuracy',BAC='balanced_accuracy',SEN='sensitivity',SPE='specificity',MCC='mcc',F1_AD='f1_ad',AUC='roc_auc')
COHORTS=['GSE153712','ADNI','GSE144858']

def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def data_check(frame):
    if set(frame.cohort) not in [set(COHORTS),{'GSE153712','GSE144858'}]:
        raise ValueError('Expected GSE153712/GSE144858 with optional authorized ADNI')
    for cohort in frame.cohort.unique():
        if set(frame.loc[frame.cohort.eq(cohort), 'label']) != {0, 1}:
            raise ValueError(f'{cohort} requires both CN=0 and AD=1')
    # Prefer participant identity over sample identity; do not silently deduplicate.
    if 'participant_id' in frame:
        ids = frame['participant_id'].astype('string')
        if ids.isna().any() or ids.str.strip().eq('').any():
            raise ValueError('Missing participant_id')
        if frame.assign(_id=ids).duplicated(['cohort', '_id']).any():
            raise ValueError('Repeated visits/participants: select one visit before training')

def environment():
    versions = {}
    for name in ['numpy', 'pandas', 'scipy', 'scikit-learn', 'torch']:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return dict(python=sys.version, platform=platform.platform(), packages=versions,
                cuda_available=torch.cuda.is_available())

def initialize(args, frame, manifest):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    settings = {k: v for k, v in vars(args).items()
                if k not in ['command', 'methods', 'resume', 'continue_on_error', 'data', 'output', 'device']}
    spec = dict(schema_version=1, task='supervised_binary_classification_CN0_AD1',
        source='GSE153712', external=[co for co in ['ADNI','GSE144858'] if co in set(frame.cohort)], settings=settings,
        input_manifest=manifest, source_sha256=source_hashes(),
        historical_external_development=False,
        historical_external_note='Project author clarification (2026-11-05): BioCo-GAT did not use GSE144858 for historical selection and had no historical development exposure.',
        bioco_provenance_correction=dict(date='2026-11-05',basis='project_author_clarification',
            supersedes='Legacy hard-coded historical_external_development/use and input_manifest historical_selection assertions; immutable input manifests and historical run records retain their original bytes.'))
    path = out / 'experiment.json'
    if path.exists():
        if read_json(path) != spec:
            raise ValueError('Code/data/config mismatch: use a NEW run ID')
    else:
        if any(out.iterdir()):
            raise FileExistsError('Output directory is not empty and has no experiment manifest')
        write_json(path, spec)
        frame.to_csv(out / 'patient_inventory.csv', index=False)
        snapshot = out / 'source_snapshot'
        for rel in spec['source_sha256']:
            target = snapshot / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((bootstrap.ROOT / rel).read_bytes())
    # Environment can differ across optional dependency groups; preserve per invocation.
    logs = out / 'invocations'; logs.mkdir(exist_ok=True)
    write_json(logs / f'{time.time_ns()}.json', dict(command=vars(args), environment=environment()))
    return out

def split_keys(frame, seed):
    tr, va, _ = plan(frame, seed)
    if len(set(frame.iloc[tr].sample_key) & set(frame.iloc[va].sample_key)):
        raise ValueError('Train/validation overlap')
    return dict(train_keys=frame.iloc[tr].sample_key.tolist(),
                validation_keys=frame.iloc[va].sample_key.tolist())

def check_lock(folder, frame, seed):
    lock = read_json(folder / 'selection_lock.json')
    if lock['external_used_for_selection']:
        raise ValueError('External labels used for selection')
    for key, value in split_keys(frame, seed).items():
        if lock[key] != value:
            raise ValueError('Changed patient split')
    for name, expected in lock['artifacts'].items():
        if digest_file(folder / name) != expected:
            raise ValueError('Changed model artifact: ' + str(folder / name))
    return lock

def lock_model(folder, frame, seed, method, threshold, files, selection):
    write_json(folder / 'selection_lock.json', dict(method=method, seed=seed,
        threshold=threshold, external_used_for_selection=False, **split_keys(frame, seed),
        artifacts={name: digest_file(folder / name) for name in files}, selection=selection))

def fit_bioco(seed, frame, args, folder):
    # Execute the frozen native trainer, including OOF calibration and all losses.
    import train as native_train
    native = folder / 'native'
    settings = vars(native_train.parser().parse_args(['--output', str(native)]))
    for k in list(settings):
        if hasattr(args, k):
            settings[k] = getattr(args, k)
    settings.update(output=str(native), seeds=[seed], resume=(native / 'experiment.json').exists())
    native_train.run(SimpleNamespace(**settings))
    source = native / f'seed_{seed}' / 'model.joblib'
    target = folder / 'model.joblib'; target.write_bytes(source.read_bytes())
    native_lock = read_json(native / f'seed_{seed}' / 'selection_lock.json')
    lock_model(folder, frame, seed, 'bioco_gat', native_lock['threshold'], ['model.joblib'], native_lock)

def train_all(args, out, frame, x, names):
    failures = []
    for method in args.methods:
        for seed in args.seeds:
            folder = out / method / f'seed_{seed}'; folder.mkdir(parents=True, exist_ok=True)
            if (folder / 'selection_lock.json').exists():
                if not args.resume:
                    raise FileExistsError(f'{folder} already trained; use --resume')
                check_lock(folder, frame, seed); continue
            try:
                random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
                fit_bioco(seed, frame, args, folder)
                if (folder / 'failure.json').exists():
                    (folder / 'failure.json').unlink()
            except Exception as exc:
                write_json(folder / 'failure.json', dict(error=str(exc), traceback=traceback.format_exc()))
                failures.append(dict(method=method, seed=seed, error=str(exc)))
                if not args.continue_on_error:
                    raise
    return failures

def evaluate_all(args, out, frame, x, names):
    # Require all requested training selections to be locked before any external prediction.
    for method in args.methods:
        for seed in args.seeds:
            check_lock(out / method / f'seed_{seed}', frame, seed)
    for method in args.methods:
        for seed in args.seeds:
            folder = out / method / f'seed_{seed}'
            lock = check_lock(folder, frame, seed)
            bundle = joblib.load(folder / 'model.joblib')
            np.testing.assert_array_equal(bundle['region_names'], names)
            model = restore(bundle, folder, args.device)
            tr, va, _ = plan(frame, seed); parts = []; rows = []
            for phase, cohort, ids in [('source_train', 'GSE153712', tr), ('source_validation', 'GSE153712', va)] + [
                    ('external_test', co, np.flatnonzero(frame.cohort.eq(co))) for co in ['ADNI', 'GSE144858'] if frame.cohort.eq(co).any()]:
                p = predict_bundle(bundle, model, frame.iloc[ids], x[ids], args.device)
                one = frame.iloc[ids][['sample_key', 'entity_id', 'cohort', 'label']].copy()
                one['method'] = method; one['seed'] = seed; one['phase'] = phase
                one['probability_ad'] = p; one['source_threshold'] = lock['threshold']
                one['prediction_source_threshold'] = (p >= lock['threshold']).astype(int)
                one['prediction_fixed_05'] = (p >= .5).astype(int); parts.append(one)
                for policy, cut in [('source_validation', lock['threshold']), ('fixed_05', .5)]:
                    m = classification_metrics(one.label.to_numpy(), p, cut)
                    rows.append(dict(method=method, model_label=LABELS[method], seed=seed, phase=phase,
                        cohort=cohort, policy=policy, **m, **{k:m[v] for k,v in METRICS.items()}))
            pd.concat(parts).to_csv(folder / 'predictions.csv', index=False)
            pd.DataFrame(rows).to_csv(folder / 'metrics.csv', index=False)
            write_json(folder / 'evaluation_complete.json', dict(
                model_sha256=lock['artifacts']['model.joblib'],
                metrics_sha256=digest_file(folder / 'metrics.csv'),
                predictions_sha256=digest_file(folder / 'predictions.csv')))
            print(f'Evaluated {method} seed={seed}', flush=True)


def source_hashes():
    paths=list((bootstrap.ROOT/'main_experiment').glob('*.py'))
    paths += [p for p in (bootstrap.ROOT/'bioco_comparison/vendor').glob('*') if p.suffix in ['.py','.json']]
    return {p.relative_to(bootstrap.ROOT).as_posix():digest_file(p) for p in sorted(paths)}

def restore(bundle,folder,device):
    if bundle['method']!='bioco_gat': raise ValueError('Only BioCo-GAT checkpoints are supported')
    from evaluate import restore as native_restore
    return native_restore(bundle,device)

def predict_bundle(bundle,model,frame,x,device):
    from bioco_model import predict
    c=bundle['clinical']['pre'].transform(frame)
    return predict(model,bundle['pre'].transform(x,c),c,device)[0]

def parser():
    from train import parser as native_parser
    p=native_parser();p.description=__doc__
    p.add_argument('command',choices=['check','train','evaluate','report'])
    p.set_defaults(features=480)
    p.add_argument('--profile',choices=['formal','smoke'],default='formal')
    return p

def execute(args):
    args.methods=['bioco_gat'];args.continue_on_error=False
    args.data=str(Path(args.data).resolve());args.output=str(Path(args.output).resolve())
    if len(set(args.seeds))!=len(args.seeds) or not args.seeds:raise ValueError('Unique seeds required')
    args.device=('cuda' if torch.cuda.is_available() else 'cpu') if args.device=='auto' else args.device
    if args.device=='cuda' and not torch.cuda.is_available():raise ValueError('CUDA unavailable')
    frame,x,names,manifest=load_data(args.data);data_check(frame)
    if (manifest.get('demo_only') or manifest.get('synthetic_fixture')) and args.profile!='smoke':
        raise ValueError('Demo and synthetic inputs require --profile smoke')
    if args.command=='check':
        print(frame.groupby(['cohort','label']).size().to_string());return
    torch.set_num_threads(args.cpu_threads)
    # Command is excluded from immutable numerical settings by initialize().
    out=initialize(args,frame,manifest)
    with threadpool_limits(limits=args.cpu_threads):
        if args.command=='train':train_all(args,out,frame,x,names)
        elif args.command=='evaluate':evaluate_all(args,out,frame,x,names)
        elif args.command=='report':
            from .report import build
            build(out,args.seeds)

if __name__=='__main__':execute(parser().parse_args())
