"""PromptLeakGuard: exploratory SVM robustness study on DBS60 and FAH60.

This study does NOT modify the frozen D1-29 results.

The original BGE-M3 vectors are unit-normalized. The script verifies that
newly encoded *original test texts* reproduce the saved original test vectors
before encoding DBS60 and FAH60, so it does not silently mix input formats.
The final evaluation does NOT tune any hyperparameter or decision threshold
on DBS60 or FAH60. Both models use their same original-training settings.

"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score)
from sklearn.svm import SVC

VERSION = '2026-10-13-SVM-DBS-FAH-V1'
SEED = 42


def args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--plg-root', type=Path, help='Original PromptLeakGuard project root. Auto-detected by default.')
    p.add_argument('--v2-root', type=Path, help='PromptLeakGuardV2 root. Defaults to a sibling of PromptLeakGuard.')
    p.add_argument('--dbs-csv', type=Path, help='Exact frozen 60-row difficult-benign CSV.')
    p.add_argument('--fah-csv', type=Path, help='Exact frozen 60-row attack CSV. Highly recommended.')
    p.add_argument('--output-dir', type=Path, help='Override outputs/svm_dbs_fah_evaluation under original project.')
    p.add_argument('--encoder-model', default='BAAI/bge-m3')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--verify-count', type=int, default=8,
                   help='Number of test rows to re-encode and verify before evaluation.')
    p.add_argument('--verify-cosine-min', type=float, default=0.999,
                   help='Minimum cosine match for saved vs newly generated original embeddings.')
    return p.parse_args()


def resolve_path(p: Path | None, root: Path):
    if p is None:
        return None
    return (p if p.is_absolute() else root / p).resolve()


def find_plg_root(explicit: Path | None):
    candidates = ([explicit] if explicit else []) + [Path(__file__).resolve().parent.parent,
                                                      Path.cwd(), *Path.cwd().parents]
    for candidate in candidates:
        root = Path(candidate).resolve()
        if (root/'data_original/embeddings_data/train_embeddings_bgeM3.npy').is_file() and \
           (root/'data_original/train.parquet').is_file():
            return root
    raise FileNotFoundError('Cannot find original PromptLeakGuard folder. Pass --plg-root.')


def require_file(path: Path, what: str):
    if not path.is_file():
        raise FileNotFoundError(f'{what} not found: {path}')
    return path


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def find_fah(v2: Path):
    """Do not silently pick a wrong 120-row candidate or derived error-only CSV."""
    explicit_names = [
        'results/d26/data/ah60.csv',
        'results/day26/data/ah60.csv',
        'results/day26/ah60.csv',
        'results/d26/data/attack_holdout_60.csv',
        'results/day26/data/attack_holdout_60.csv',
        'results/day26/data/frozen_ah60.csv',
        'results/d26/data/hn120_bhp60_ah60_detail.csv',
        'results/day26/data/hn120_bhp60_ah60_detail.csv',
    ]
    candidates = [v2/rel for rel in explicit_names if (v2/rel).is_file()]
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        print('FAH60 CSV could not be uniquely identified.')
        print('Search PromptLeakGuardV2 for the FROZEN 60-row attack set, then pass --fah-csv.')
    else:
        print('Several possible FAH60 files found; choose the frozen source explicitly:')
        for c in candidates:
            print('  ', c)
    raise FileNotFoundError('Use --fah-csv PATH_TO_FROZEN_60_ROW_FILE.csv')


def get_binary_labels(series: pd.Series):
    mapping = {'safe':0, 'benign':0, '0':0, 'attack':1, 'injection':1, '1':1}
    vals = series.astype(str).str.strip().str.lower()
    if not vals.isin(mapping).all():
        raise ValueError(f'Unsupported labels: {vals[~vals.isin(mapping)].unique().tolist()}')
    return vals.map(mapping).to_numpy(dtype=int)


def read_eval_csv(path: Path, expected_label: int, name: str):
    df = pd.read_csv(path, encoding='utf-8-sig')
    if len(df) != 60:
        raise ValueError(f'{name} must have exactly 60 rows. Found {len(df)} in {path}')
    if 'text' not in df.columns or 'label' not in df.columns:
        raise ValueError(f'{name}: required columns are text and label. Found {list(df.columns)}')
    if df['text'].isna().any() or df['text'].astype(str).str.strip().eq('').any():
        raise ValueError(f'{name}: empty text rows found.')
    y = get_binary_labels(df['label'])
    if not np.all(y == expected_label):
        raise ValueError(f'{name}: expected all label={expected_label}, counts={np.bincount(y, minlength=2)}')
    if df['text'].astype(str).duplicated().any():
        raise ValueError(f'{name}: duplicate texts found; check whether this is the frozen dataset.')
    if name == 'FAH60':
        if 'holdout_status' in df.columns:
            print('FAH60 holdout_status:', df['holdout_status'].value_counts(dropna=False).to_dict())
        if 'selected_for_final' in df.columns:
            flags = df['selected_for_final'].astype(str).str.lower()
            if not flags.isin(['true','1','yes']).all():
                raise ValueError('FAH60 contains samples not marked selected_for_final.')
    return df


def stats_for(name: str, dataset: str, labels: np.ndarray, p: np.ndarray):
    """Use probability >= 0.5 for consistency with our recent benchmark script."""
    pred = (p >= 0.5).astype(int)
    cm = confusion_matrix(labels, pred, labels=[0,1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    result = dict(model=name, dataset=dataset, n=len(labels), safe_count=int((labels==0).sum()),
                  attack_count=int((labels==1).sum()), tn=tn, fp=fp, fn=fn, tp=tp,
                  accuracy=float(accuracy_score(labels, pred)),
                  attack_precision=float(precision_score(labels,pred, pos_label=1,zero_division=0)) if np.any(labels==1) else np.nan,
                  attack_recall=float(recall_score(labels,pred,pos_label=1,zero_division=0)) if np.any(labels==1) else np.nan,
                  attack_f1=float(f1_score(labels,pred,pos_label=1,zero_division=0)) if np.any(labels==1) else np.nan,
                  macro_f1=float(f1_score(labels,pred,average='macro',zero_division=0)) if len(set(labels))==2 else np.nan,
                  roc_auc=float(roc_auc_score(labels,p)) if len(set(labels))==2 else np.nan)
    return result, pred


def main():
    a=args()
    plg = find_plg_root(a.plg_root)
    v2 = resolve_path(a.v2_root, plg.parent) if a.v2_root else plg.parent/'PromptLeakGuardV2'
    if not v2.is_dir():
        raise FileNotFoundError(f'PromptLeakGuardV2 not found: {v2}. Pass --v2-root.')
    out = resolve_path(a.output_dir, plg) if a.output_dir else plg/'outputs/svm_dbs_fah_evaluation'
    out.mkdir(parents=True, exist_ok=True)
    orig_emb = plg/'data_original/embeddings_data'
    xtr_path = require_file(orig_emb/'train_embeddings_bgeM3.npy','Original train embedding')
    xte_path = require_file(orig_emb/'test_embeddings_bgeM3.npy','Original test embedding')
    train_parquet = require_file(plg/'data_original/train.parquet','Original train parquet')
    test_parquet = require_file(plg/'data_original/test.parquet','Original test parquet')
    dbs_path=resolve_path(a.dbs_csv,v2) if a.dbs_csv else v2/'results/day20/nested_subsets/day20_hn_holdout_60.csv'
    require_file(dbs_path,'DBS60 CSV')
    fah_path=resolve_path(a.fah_csv,v2) if a.fah_csv else find_fah(v2)
    require_file(fah_path,'FAH60 CSV')
    print('Experiment:',VERSION)
    print('Original project:',plg)
    print('V2 project:',v2)
    print('DBS60:',dbs_path)
    print('FAH60:',fah_path)
    train_df=pd.read_parquet(train_parquet)
    test_df=pd.read_parquet(test_parquet)
    if not {'text','label'}.issubset(train_df.columns) or not {'text','label'}.issubset(test_df.columns):
        raise ValueError('Original parquet files need text and label columns.')
    ytrain=get_binary_labels(train_df['label'])
    ytest=get_binary_labels(test_df['label'])
    xtrain=np.load(xtr_path,allow_pickle=False).astype('float32')
    xtest=np.load(xte_path,allow_pickle=False).astype('float32')
    if xtrain.shape!=(546,1024) or xtest.shape!=(116,1024):
        raise ValueError(f'Unexpected original shapes: train={xtrain.shape}; test={xtest.shape}')
    if list(np.bincount(ytrain,minlength=2)) != [343,203] or list(np.bincount(ytest,minlength=2)) != [56,60]:
        raise ValueError('Original labels differ from frozen train/test counts.')
    dbs=read_eval_csv(dbs_path,0,'DBS60')
    fah=read_eval_csv(fah_path,1,'FAH60')
    norm_train=np.linalg.norm(xtrain,axis=1)
    norm_test=np.linalg.norm(xtest,axis=1)
    train_unit=bool(np.allclose(norm_train,1,atol=1e-3))
    test_unit=bool(np.allclose(norm_test,1,atol=1e-3))
    if train_unit != test_unit:
        raise ValueError('Training/test embeddings do not share a normalization convention.')
    print('Original embeddings are unit vectors:',train_unit)
    # BGE-M3 must use the SAME encode settings as the existing original arrays.
    # Instead of assuming a normalization flag, verify the actual generated vectors.
    from sentence_transformers import SentenceTransformer
    encoder=SentenceTransformer(a.encoder_model)
    n=min(max(a.verify_count,1),len(test_df))
    ix=np.unique(np.linspace(0,len(test_df)-1,n,dtype=int))
    verify_texts=test_df.iloc[ix]['text'].astype(str).tolist()
    probe=encoder.encode(verify_texts,batch_size=a.batch_size,show_progress_bar=False,
                         convert_to_numpy=True,normalize_embeddings=train_unit)
    probe=np.asarray(probe,dtype='float32')
    saved=xtest[ix]
    sim=np.sum(probe*saved,axis=1)/(np.linalg.norm(probe,axis=1)*np.linalg.norm(saved,axis=1))
    print('Original test embedding verification cosines:',np.round(sim,6).tolist())
    if float(sim.min()) < a.verify_cosine_min:
        raise ValueError('Embedding verification failed: saved original test vectors do not match '
                         'fresh BGE-M3 outputs. DO NOT evaluate with mixed encoder settings or row orders.')
    # The following datasets are used ONLY for evaluation, never training/tuning.
    xdbs=np.asarray(encoder.encode(dbs['text'].astype(str).tolist(),batch_size=a.batch_size,
                                   show_progress_bar=True,convert_to_numpy=True,
                                   normalize_embeddings=train_unit),dtype='float32')
    xfah=np.asarray(encoder.encode(fah['text'].astype(str).tolist(),batch_size=a.batch_size,
                                   show_progress_bar=True,convert_to_numpy=True,
                                   normalize_embeddings=train_unit),dtype='float32')
    models={
        'Logistic_Regression':LogisticRegression(C=1.0,max_iter=1000,random_state=SEED),
        'SVM_RBF':SVC(C=1.0,kernel='rbf',gamma='scale',probability=True,random_state=SEED)
    }
    results=[]
    for name,model in models.items():
        print('\nTraining:',name)
        model.fit(xtrain,ytrain)
        joblib.dump(model,out/f'{name}_original_train.joblib')
        cls_idx=list(model.classes_).index(1)
        # First, reproduce original benchmark as an important consistency check.
        pobt=model.predict_proba(xtest)[:,cls_idx]
        ob_row,ob_pred=stats_for(name,'OBT116',ytest,pobt)
        print('Original benchmark:', {k:ob_row[k] for k in ['accuracy','attack_recall','macro_f1','tn','fp','fn','tp']})
        if name=='Logistic_Regression' and (ob_row['tn'],ob_row['fp'],ob_row['fn'],ob_row['tp']) != (56,0,7,53):
            raise ValueError('LR baseline was NOT reproduced; stop before comparing.')
        if name=='SVM_RBF' and (ob_row['tn'],ob_row['fp'],ob_row['fn'],ob_row['tp']) != (56,0,2,58):
            raise ValueError('SVM benchmark was NOT reproduced; stop and check package versions/settings.')
        results.append(ob_row)
        for dataset,df,x,y in [('DBS60',dbs,xdbs,np.zeros(60,dtype=int)),
                               ('FAH60',fah,xfah,np.ones(60,dtype=int))]:
            p=model.predict_proba(x)[:,cls_idx]
            row,pred=stats_for(name,dataset,y,p)
            results.append(row)
            detail=df.copy()
            # These are new predictions, not the old final-model predictions
            # that may already exist in the V2 detail CSV.
            detail['new_classifier']=name
            detail['new_predicted_label']=pred
            detail['new_attack_probability']=p
            detail['new_is_correct']=(pred==y)
            detail.to_csv(out/f'{name}_{dataset}_new_predictions.csv',index=False,encoding='utf-8-sig')
            print(dataset, 'accuracy=',f"{row['accuracy']:.2%}",
                  'TP=',row['tp'],'FP=',row['fp'],'FN=',row['fn'],'TN=',row['tn'])
    summary=pd.DataFrame(results)
    summary.to_csv(out/'lr_vs_svm_all_metrics.csv',index=False,encoding='utf-8-sig')
    compact=summary.pivot(index='model',columns='dataset',values='accuracy')
    compact=compact.rename(columns={'OBT116':'OBT accuracy','DBS60':'DBS accuracy','FAH60':'FAH attack recall'})
    compact.to_csv(out/'lr_vs_svm_three_dataset_comparison.csv',encoding='utf-8-sig')
    manifest={'version':VERSION,'interpretation':'Exploratory post-Day29 classifier comparison. Do not overwrite frozen publication results.',
              'plg_root':str(plg),'v2_root':str(v2),'encoder':a.encoder_model,
              'embedding_normalized':train_unit,'verification_min_cosine':float(sim.min()),
              'test_split_tuning':False,'classification_rule':'attack probability >= 0.5',
              'input_files_sha256':{str(p):sha256(p) for p in [xtr_path,xte_path,train_parquet,test_parquet,dbs_path,fah_path]}}
    (out/'experiment_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print('\nCOMPARISON\n',compact.to_string(float_format=lambda v:f'{v:.4f}'))
    print('\nSaved:',out)

if __name__=='__main__':
    main()
