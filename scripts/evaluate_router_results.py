"""Offline evaluation of a frozen router run. Run from repository root."""
import argparse, itertools, json, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from evaluate_baselines import load_validated, select_ids, summarize, paired_ci, pareto, METRICS


def chosen_outcome(d, order, choice, overhead=None):
    choice=np.asarray(choice)
    j=np.array([order.index(v) for v in choice]); i=np.arange(len(d))
    out=pd.DataFrame({m:d[[f'{col}_{v}' for v in order]].to_numpy(float)[i,j]
                      for m,col in [('accuracy','correct'), *[(m,m) for m in METRICS]]}, index=d.index)
    ov=overhead or {}
    # Same convention as router: estimated GPU idle energy during routing.
    out['energy_est_j']+=ov.get('energy_j',0)  # raw energy_j stays measured GPU inference only
    for m in ['e2e_s','ttft_s']: out[m]+=ov.get('latency_s',0)
    return out


def policy_choice(p, s, name, policy, knob):
    order=s['variants_cost_order']; prob=p[[f'p_{name}_{v}' for v in order]].to_numpy(np.float32 if name=='correctness' else float)
    if not np.isfinite(prob).all() or (prob < -1e-6).any() or (prob > 1+1e-6).any(): raise ValueError('Invalid probabilities')
    # For cheapest_label the exported probabilities are already cumulative.
    if policy=='threshold':
        ok=prob>=knob; idx=np.where(ok.any(1),ok.argmax(1),len(order)-1)
    elif policy=='utility':
        costs=np.array([s['train_costs'][v] for v in order]); idx=(prob-knob*costs/costs.max()).argmax(1)
    else: raise ValueError(policy)
    return np.array(order)[idx]


def run(root, run_dir, out):
    d=load_validated(root).sort_index(); s=json.loads((run_dir/'summary.json').read_text()); order=s['variants_cost_order']
    assert s['cost_metric']=='energy_est_j'
    p=pd.read_csv(run_dir/'predictions.csv').set_index('id'); test=select_ids(d,run_dir/'predictions.csv'); assert len(test)==s['n_test']
    # Reconstruct split from the inspected train_router.py protocol. Verify exact test order.
    import yaml
    cfg=yaml.safe_load((root/'configs/router.yaml').read_text()); rc=cfg['router']; seed=cfg['seed']
    tr,te=train_test_split(np.arange(len(d)),test_size=rc['test_size'],random_state=seed,stratify=d.dataset)
    fit,va=train_test_split(tr,test_size=rc['val_size'],random_state=seed,stratify=d.dataset.iloc[tr])
    assert list(d.index[te])==list(test.index), 'Split differs: obtain exact train/validation IDs from router owner.'
    assert (len(fit),len(va),len(tr))==(s['n_fit'],s['n_val'],s['n_train'])
    val=d.iloc[va]; names=sorted(d.dataset.unique()); out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'id':d.index,'split':np.select([d.index.isin(d.index[fit]),d.index.isin(d.index[va])],['fit','validation'],default='test')}).to_csv(out/'split_ids.csv',index=False)
    policies={f'always_{v}':chosen_outcome(test,order,[v]*len(test)) for v in order}
    policies['uniform_random_expected']=sum(policies.values())/len(order)
    c=test[[f'correct_{v}' for v in order]].to_numpy(bool); e=test[[f'energy_est_j_{v}' for v in order]].to_numpy(float)
    ix=np.where(c.any(1),np.where(c,e,np.inf).argmin(1),e.argmin(1)); policies['oracle_min_prompt_energy']=chosen_outcome(test,order,np.array(order)[ix])
    for v in order:
        ref=s['reference_test'][f'always_{v}']; o=policies[f'always_{v}']; assert np.isclose(o.accuracy.mean(),ref['accuracy']) and np.isclose(o.energy_est_j.mean(),ref['mean_energy_est_j'])
    task_rows=[]
    for combo in itertools.product(order,repeat=len(names)):
        mapping=dict(zip(names,combo)); vout=chosen_outcome(val,order,val.dataset.map(mapping)); tout=chosen_outcome(test,order,test.dataset.map(mapping))
        task_rows.append({'mapping':json.dumps(mapping,sort_keys=True),'val_accuracy':vout.accuracy.mean(),'val_energy':vout.energy_est_j.mean(),**tout.mean().to_dict()})
    tasks=pd.DataFrame(task_rows); tasks.to_csv(out/'task_policies_diagnostic.csv',index=False)
    for v in order:
        ref=s['reference_val'][f'always_{v}']; assert np.isclose(val[f'correct_{v}'].mean(),ref['accuracy']) and np.isclose(val[f'energy_est_j_{v}'].mean(),ref['mean_energy_est_j'])
    valref=val[f'correct_{order[-1]}'].mean()
    selected_task=[]
    for tol in sorted({x['tolerance'] for x in s['selected']}):
        eligible=tasks[tasks.val_accuracy>=valref-tol-1e-12]; met=not eligible.empty
        row=(eligible.sort_values(['val_energy','val_accuracy'],ascending=[True,False]) if met else tasks.sort_values(['val_accuracy','val_energy'],ascending=[False,True])).iloc[0]
        name=f'task_val_tol_{tol:g}'; policies[name]=chosen_outcome(test,order,test.dataset.map(json.loads(row.mapping))); selected_task.append({'policy':name,'tolerance':tol,'val_target_met':met,**row.to_dict()})
    pd.DataFrame(selected_task).to_csv(out/'task_selected.csv',index=False)
    # Validate every exported sweep point, not just the best point.
    sweep=pd.read_csv(run_dir/'operating_points.csv'); sweep_rows=[]
    for row in sweep.itertuples(index=False):
        choice=policy_choice(p,s,row.router,row.policy,row.knob); o=chosen_outcome(test,order,choice,s['overhead'][row.router]); means=o.mean().to_dict()
        if not (np.isclose(means['accuracy'],row.accuracy,atol=1e-8) and np.isclose(means['energy_est_j'],row.mean_energy_est_j,atol=1e-6)):
            raise ValueError(f'Sweep reconstruction mismatch: {row.router}, {row.policy}, {row.knob}')
        sweep_rows.append({'router':row.router,'policy':row.policy,'knob':row.knob,**means})
    points=pd.DataFrame(sweep_rows); points.to_csv(out/'router_sweep_verified.csv',index=False)
    selected_rows=[]; errors=[]; ci=[]; choices=pd.DataFrame(index=test.index)
    for row in s['selected']:
        name=f"router_{row['router']}_{row['policy']}_tol_{row['tolerance']:g}"
        choice=policy_choice(p,s,row['router'],row['policy'],row['knob']); o=chosen_outcome(test,order,choice,s['overhead'][row['router']]); ref=row['test']
        assert np.isclose(o.accuracy.mean(),ref['accuracy'],atol=1e-8) and np.isclose(o.energy_est_j.mean(),ref['mean_energy_est_j'],atol=1e-6),name
        policies[name]=o; choices[name]=choice
        selected_rows.append({'policy':name,'knob':row['knob'],'tolerance':row['tolerance'],'val_target_met':row['val_target_met'],**o.mean().to_dict(),**{f'frac_{v}':float(np.mean(choice==v)) for v in order}})
        for ds in ['all',*names]:
            mask=np.ones(len(test),bool) if ds=='all' else test.dataset.eq(ds).to_numpy(); a=o.accuracy.to_numpy(bool)
            errors.append({'policy':name,'dataset':ds,'n':int(mask.sum()),'unsolved':int((~c.any(1)&mask).sum()),'avoidable_failure':int((~a&c.any(1)&mask).sum()),'correct':int((a&mask).sum())})
        for base in ['always_fp16','always_int4',f"task_val_tol_{row['tolerance']:g}"]:
            for metric in ['accuracy','energy_est_j','e2e_s']:
                diff,lo,hi=paired_ci(o[metric],policies[base][metric],seed=42,n_boot=2000)
                ci.append({'policy':name,'baseline':base,'metric':metric,'difference':diff,'lo95':lo,'hi95':hi})
    selected=pd.DataFrame(selected_rows); selected.to_csv(out/'router_selected.csv',index=False)
    choices.to_csv(out/'router_choices.csv'); pd.DataFrame(errors).to_csv(out/'routing_errors.csv',index=False); pd.DataFrame(ci).to_csv(out/'paired_ci.csv',index=False)
    table=summarize(test,policies); table.to_csv(out/'evaluation_by_group.csv',index=False)
    table[table.group.str.startswith('mmlu/')].groupby('policy',as_index=False).accuracy.mean().rename(columns={'accuracy':'mmlu_subject_macro_accuracy'}).to_csv(out/'mmlu_macro.csv',index=False)
    diagnostics=[]
    for ds in names:
        mask=test.dataset.eq(ds)
        for v in order:
            q=test.loc[mask]; diagnostics.append({'dataset':ds,'variant':v,'n':len(q),'truncated':int(q[f'finish_reason_{v}'].eq('length').sum()),'parse_status_counts':json.dumps(q[f'parse_status_{v}'].value_counts().to_dict())})
    pd.DataFrame(diagnostics).to_csv(out/'response_diagnostics.csv',index=False)
    test['source_split']=test.meta.map(lambda m:m.get('source_split','unknown'))
    source=[]
    for (ds,split),q in test.groupby(['dataset','source_split']):
        for k,o in policies.items(): source.append({'dataset':ds,'source_split':split,'policy':k,'n':len(q),**o.loc[q.index].mean().to_dict()})
    pd.DataFrame(source).to_csv(out/'source_split_results.csv',index=False)
    full=table[table.group.eq('all')]; full.to_csv(out/'overall.csv',index=False)
    # Plot deterministic task rules evaluated on test as an explicitly hindsight diagnostic.
    for metric,label in [('energy_est_j','Energy per query (J)'),('e2e_s','End-to-end latency (s)')]:
        fig,ax=plt.subplots(figsize=(8,5));
        for (router,policy),g in points.groupby(['router','policy']):
            f=pareto(g,cost=metric); ax.plot(f[metric],100*f.accuracy,'.-',label=f'{router} / {policy}',alpha=.75)
        f=pareto(tasks,cost=metric); ax.plot(f[metric],100*f.accuracy,'--',color='gray',label='Task rules (test hindsight)')
        for row in full.itertuples(index=False):
            if row.policy.startswith('router_'): continue
            if row.policy.startswith('task_'): ax.scatter(getattr(row,metric),100*row.accuracy,marker='s',color='black',s=25); continue
            ax.scatter(getattr(row,metric),100*row.accuracy,marker='*' if row.policy.startswith('oracle') else 'o',s=70,label=row.policy)
        ax.scatter(selected[metric],100*selected.accuracy,marker='x',color='black',label='Validation-selected router points')
        ax.scatter([],[],marker='s',color='black',label='Validation-selected task rules')
        ax.set(xlabel=label,ylabel='Accuracy (%)',title=f'{run_dir.name} | held-out n={len(test)}'); ax.grid(alpha=.2); ax.legend(fontsize=7,loc='best'); fig.tight_layout()
        for ext in ['pdf','png']: fig.savefig(out/f'pareto_{metric}.{ext}',dpi=180)
        plt.close(fig)
    hashes={str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [root/'data/subsets.jsonl',*[root/'cache'/f'{v}.jsonl' for v in order],*[run_dir/x for x in ['predictions.csv','summary.json','operating_points.csv']],root/'configs/router.yaml']}
    (out/'inputs.json').write_text(json.dumps(hashes,indent=2)); print(full[['policy','accuracy','energy_est_j','e2e_s']].to_string(index=False)); print('Verified split, fixed references, sweep and selected points:',len(test),len(points),len(selected))

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',default='.'); ap.add_argument('--run',required=True); ap.add_argument('--out',required=True); a=ap.parse_args(); root=Path(a.root).resolve(); run(root,(root/a.run).resolve(),(root/a.out).resolve())
