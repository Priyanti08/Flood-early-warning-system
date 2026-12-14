"""Reproduce the manuscript's offline synthetic-data analysis.

This script does not read sensors, control gates, or validate flood forecasts.
It evaluates the deposited CSV; it does not reconstruct historical observations.
"""
from pathlib import Path
import argparse, hashlib, json, platform, shutil
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance
from scipy.optimize import brentq
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FEATURES = ['water_level_cm','rainfall_active','temperature_c','humidity_pct',
            'flow_rate_lpm','turbidity_ntu','soil_moisture_raw','pressure_hpa',
            'delta_water','delta_flow']
NAMES = ['Normal','Watch','Warning','Flood']
LABELS = ['Water level','Rain presence','Temperature','Humidity','Flow rate',
          'Turbidity feature','Soil moisture','Pressure','Water increment','Flow increment']
COMMIT = '3909df6819c1c7d46e897500653bb214279bb586'

def score(y, pred):
    return {'accuracy':float(accuracy_score(y,pred)),
            'balanced_accuracy':float(balanced_accuracy_score(y,pred)),
            'macro_f1':float(f1_score(y,pred,average='macro',zero_division=0)),
            'report':classification_report(y,pred,labels=[0,1,2,3],target_names=NAMES,output_dict=True,zero_division=0),
            'confusion_matrix':confusion_matrix(y,pred,labels=[0,1,2,3]).tolist()}

def make_model():
    return Pipeline([('scale',StandardScaler()),('rf',RandomForestClassifier(
        n_estimators=200,criterion='gini',max_depth=None,max_features='sqrt',
        bootstrap=True,random_state=42,n_jobs=1))])

def rating(C, width, crest, pond, opening):
    h1=pond-crest
    if h1<=0 or opening<=0:
        return 0.0
    h2=max(h1-opening,0.0)
    return C*width*(h1**1.5-h2**1.5)

def run(data_path, out):
    out.mkdir(parents=True,exist_ok=True)
    figs=out/'figures'; figs.mkdir(exist_ok=True)
    df=pd.read_csv(data_path)
    if df[FEATURES+['label']].isna().any().any():
        raise ValueError('Missing feature or target values must be handled explicitly.')
    if not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError('Non-finite features.')
    train_idx,test_idx=train_test_split(np.arange(len(df)),test_size=.2,
                                      random_state=42,stratify=df.label)
    Xtr,Xte=df.loc[train_idx,FEATURES],df.loc[test_idx,FEATURES]
    ytr,yte=df.loc[train_idx,'label'],df.loc[test_idx,'label']
    full=make_model().fit(Xtr,ytr)
    pred=full.predict(Xte)
    models={'RF ten features':score(yte,pred)}
    for title, cols in [('RF eight features',FEATURES[:8]),('RF water level only',FEATURES[:1])]:
        m=make_model().fit(Xtr[cols],ytr)
        models[title]=score(yte,m.predict(Xte[cols]))
    models['Majority class']=score(yte,np.repeat(int(ytr.mode().iloc[0]),len(yte)))
    stage_rule=np.digitize(Xte.water_level_cm.to_numpy(),[65,89,120],right=False)
    models['Demonstration stage rule']=score(yte,stage_rule)
    for title, cols in [('Logistic regression, level', FEATURES[:1]), ('Logistic regression, ten', FEATURES)]:
        lr = Pipeline([('scale', StandardScaler()), ('lr', LogisticRegression(max_iter=3000))])
        lr.fit(df.loc[train_idx,cols], df.loc[train_idx,'label'])
        models[title] = score(yte, lr.predict(df.loc[test_idx,cols]))
    perm=permutation_importance(full,Xte,yte,scoring='f1_macro',n_repeats=10,
                               random_state=42,n_jobs=1)
    mdi=full.named_steps['rf'].feature_importances_
    imp=pd.DataFrame({'feature':FEATURES,'label':LABELS,'mdi':mdi,
                      'permutation_macro_f1_decrease':perm.importances_mean,
                      'permutation_std':perm.importances_std})
    imp.to_csv(out/'feature_importance.csv',index=False)
    stats=df.groupby('label').agg(n=('label','size'),minimum_cm=('water_level_cm','min'),
                mean_cm=('water_level_cm','mean'),maximum_cm=('water_level_cm','max')).reset_index()
    stats['name']=NAMES
    stats.to_csv(out/'class_summary.csv',index=False)
    pd.DataFrame({'row_index':test_idx,'true_label':yte.to_numpy(),'predicted_label':pred}).to_csv(out/'test_predictions.csv',index=False)
    pd.DataFrame({'row_index':np.arange(len(df)),
                  'split':np.where(np.isin(np.arange(len(df)),train_idx),'train','test')}).to_csv(out/'split_membership.csv',index=False)

    # Five independent worked cells transcribed from the supplied rating-table photographs.
    cells=[
      ('Spillway','image(5).png',1.45,18.25,110.35,113.00,.10,6.40),
      ('Silt excluder','image(6).png',1.33,7.5,109.00,113.30,.05,1.55),
      ('Head regulator','image(7).png',1.33,6.1,111.25,113.00,.10,1.59),
      ('Undersluice above 1.25 m','image(8).png',1.33,18.25,110.85,113.00,1.50,63.80),
      ('Undersluice without silt excluder','image(9).png',1.45,18.25,109.00,113.30,.10,8.18),
    ]
    rating_results=[]
    for name,photo,C,width,crest,pond,opening,printed in cells:
        q=rating(C,width,crest,pond,opening)
        rating_results.append({'structure':name,'photo':photo,'coefficient':C,
            'width_m':width,'crest_m':crest,'pond_m':pond,'opening_m':opening,
            'printed_q_m3s':printed,'calculated_q_m3s':q})
    pd.DataFrame(rating_results).to_csv(out/'rating_table_checks.csv',index=False)

    # Explicit mathematical counterexample; not a reconstructed GLOF or an LSTM experiment.
    # t is hours, levels are illustrative centimetres. Initial tangent slope is 5 cm/h.
    t=np.linspace(0,6,601)
    truth=30+5*t+.8*t**3
    linear=30+5*t
    crossing=float(brentq(lambda z:30+5*z+.8*z**3-89,0,6))
    counter={'equation':'L(t)=30+5*t+0.8*t**3; t in hours; L in illustrative cm',
             'linear_equation':'Lhat(t)=30+5*t',
             'error_at_4_5_h_cm':float(.8*4.5**3),
             'actual_89_cm_crossing_h':crossing,'linear_89_cm_crossing_h':(89-30)/5,
             'timing_overestimate_h':(89-30)/5-crossing}
    pd.DataFrame({'t_hours':t,'illustrative_level_cm':truth,'initial_tangent_cm':linear}).to_csv(out/'forecast_counterexample.csv',index=False)
    results={'repository_commit':COMMIT,'dataset_sha256':hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
             'environment':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,
                            'scikit_learn':sklearn.__version__},
             'n_rows':len(df),'n_train':len(train_idx),'n_test':len(test_idx),
             'missing_values':int(df.isna().sum().sum()),'duplicate_rows':int(df.duplicated().sum()),
             'features':FEATURES,'split_seed':42,'forest_trees':200,
             'class_summary':stats.to_dict(orient='records'),'models':models,
             'feature_importance':imp.to_dict(orient='records'),'rating_checks':rating_results,
             'forecast_counterexample':counter,
             'scope':'Offline classification of supplied synthetic labels; no field validation or operational lead-time claim.'}
    (out/'results.json').write_text(json.dumps(results,indent=2),encoding='utf-8')

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
                         'axes.spines.right':False,'axes.labelsize':10,'savefig.dpi':240})
    colors=['#496e89','#a68427','#b96431','#784d76']
    fig,ax=plt.subplots(1,2,figsize=(10.5,3.4),gridspec_kw={'width_ratios':[1,1.4]})
    bars=ax[0].bar(NAMES,stats.n,color=colors,width=.6)
    for b,n in zip(bars,stats.n):ax[0].text(b.get_x()+b.get_width()/2,n+55,f'{n:,}\n({100*n/6000:.1f}%)',ha='center',va='bottom',fontsize=8)
    ax[0].set_ylim(0,4000); ax[0].set_ylabel('Synthetic records'); ax[0].set_title('(a) Class counts',loc='left',fontsize=11)
    for i,row in stats.iterrows():
        ax[1].plot([row.minimum_cm,row.maximum_cm],[i,i],lw=6,color=colors[i],alpha=.45,solid_capstyle='round')
        ax[1].plot(row.mean_cm,i,'o',color=colors[i])
    ax[1].set_yticks(range(4),NAMES); ax[1].invert_yaxis(); ax[1].set_xlabel('Synthetic water-level feature (cm)')
    ax[1].set_xlim(0,150); ax[1].set_title('(b) Range and mean by supplied label',loc='left',fontsize=11)
    fig.tight_layout(w_pad=2); fig.savefig(figs/'class_distribution.png'); plt.close(fig)

    cm=np.array(models['RF ten features']['confusion_matrix'])
    fig,ax=plt.subplots(figsize=(6.3,4.2))
    ax.imshow(cm,cmap='Blues',vmin=0,vmax=cm.max())
    for i in range(4):
      for j in range(4):ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=13)
    ax.set_xticks(range(4),NAMES);ax.set_yticks(range(4),NAMES)
    ax.set_xlabel('Predicted synthetic class');ax.set_ylabel('Supplied synthetic class')
    fig.tight_layout();fig.savefig(figs/'confusion_matrix.png');plt.close(fig)

    order=np.argsort(mdi)
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.0),sharey=True)
    ax[0].barh(np.array(LABELS)[order],mdi[order]*100,color='#496e89')
    ax[0].set_xlabel('Normalized impurity importance (%)')
    ax[0].set_title('(a) Training-set importance',loc='left',fontsize=11)
    ax[1].barh(np.array(LABELS)[order],perm.importances_mean[order],xerr=perm.importances_std[order],color='#78938a',capsize=2)
    ax[1].set_xlabel('Decrease in held-out macro F1')
    ax[1].set_title('(b) Permutation sensitivity',loc='left',fontsize=11)
    fig.tight_layout(w_pad=2);fig.savefig(figs/'feature_importance.png');plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.3,3.8))
    ax.plot(t,truth,color='#273e50',lw=2,label='Illustrative accelerating level')
    ax.plot(t,linear,color='#b96431',lw=2,ls='--',label='Initial constant-rate extrapolation')
    ax.axhline(89,color='#999999',ls=':',lw=1,label='Illustrative threshold 89 cm')
    ax.annotate('',xy=(4.5,30+5*4.5+.8*4.5**3),xytext=(4.5,30+5*4.5),arrowprops={'arrowstyle':'<->','color':'#784d76'})
    ax.text(4.6,88,'72.9 cm',fontsize=9,color='#784d76')
    ax.set_xlabel('Time from issue (hours)');ax.set_ylabel('Illustrative water level (cm)')
    ax.set_xlim(0,6);ax.legend(frameon=False,loc='upper left',fontsize=9)
    fig.tight_layout();fig.savefig(figs/'forecast_counterexample.png');plt.close(fig)

    fig,ax=plt.subplots(figsize=(8.3,3.6))
    a=np.linspace(0,2.5,101)
    for pond,color in [(113.3,'#496e89'),(114.3,'#78938a'),(115.3,'#b96431')]:
        ax.plot(a,[rating(1.45,18.25,109,pond,z) for z in a],label=f'Pond level {pond:.1f} m',lw=2,color=color)
    ax.set_xlabel('Gate opening above sill (m)');ax.set_ylabel('Calculated one-bay discharge (m³/s)')
    ax.legend(frameon=False,fontsize=9);ax.set_xlim(0,2.5)
    fig.tight_layout();fig.savefig(figs/'gate_rating.png');plt.close(fig)
    print(json.dumps({'metrics':{k:{'accuracy':v['accuracy'],'macro_f1':v['macro_f1']} for k,v in models.items()},
        'report':models['RF ten features']['report'],'mdi':imp.sort_values('mdi',ascending=False).to_dict(orient='records'),
        'rating_checks':rating_results,'counterexample':counter,'dataset_sha256':results['dataset_sha256']},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();run(args.data,args.out)
