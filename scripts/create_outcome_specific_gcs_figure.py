from pathlib import Path
import json, sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'.python_deps'))
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
r=json.loads((ROOT/'two_database_delirium_coma_results.json').read_text())
fig,axes=plt.subplots(1,3,figsize=(11.2,4.5))
spec=[('late_delirium','Delirium'),('late_coma','RASS-defined coma'),('late_abd','Composite brain dysfunction')]
labels=['MIMIC-IV','eICU','Pooled']
for ax,(outcome,title) in zip(axes,spec):
    rs=[r[f'{outcome}__MIMIC-IV'],r[f'{outcome}__eICU'],r[f'{outcome}__pooled']]
    y=np.arange(3)[::-1]; est=np.array([x['or'] for x in rs]); lo=np.array([x['low'] for x in rs]); hi=np.array([x['high'] for x in rs])
    ax.errorbar(est,y,xerr=[est-lo,hi-est],fmt='o',color='#2468A2',ecolor='#6E91AE',capsize=3,lw=1.4)
    ax.axvline(1,color='#555',ls='--',lw=1);ax.set_xscale('log');ax.set_yticks(y,labels);ax.set_title(title,fontweight='bold',fontsize=10)
    ax.set_xlabel('aOR per SD higher GCS',fontsize=8);ax.grid(axis='x',color='#ddd',lw=.6);ax.spines[['top','right','left']].set_visible(False)
    ax.set_xlim(.2,16 if outcome=='late_delirium' else 2);ticks=[.25,.5,1,2,4,8,16] if outcome=='late_delirium' else [.25,.5,1,2]
    ax.set_xticks(ticks);ax.set_xticklabels([str(x) for x in ticks],fontsize=8);ax.xaxis.set_minor_formatter(NullFormatter())
    for yy,x in zip(y,rs): ax.text(min(x['high']*1.05,ax.get_xlim()[1]*.72),yy,f"{x['or']:.2f} ({x['low']:.2f}–{x['high']:.2f})",fontsize=7,va='center')
fig.suptitle('Outcome-specific associations of early GCS across databases',x=.05,ha='left',fontweight='bold',fontsize=13)
fig.text(.05,.01,'Models adjust for age and sex. Pooled estimates include database and site-clustered inference. Delirium heterogeneity is driven by only seven eICU events.',fontsize=8,color='#444')
fig.tight_layout(rect=[0,.06,1,.92]);fig.savefig(ROOT/'figures'/'Figure_2_Outcome_Specific_GCS.png',dpi=300,bbox_inches='tight');fig.savefig(ROOT/'figures'/'Figure_2_Outcome_Specific_GCS.svg',bbox_inches='tight')
