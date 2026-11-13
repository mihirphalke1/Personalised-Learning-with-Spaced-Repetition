"""Draw the updated panel and who/what/when figure for the seed review."""
from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B = Path(__file__).resolve().parents[2]
O = B / 'results/seed_policy_20260926'
OLD = B / 'results/review_revision_20260925'
F = O / 'figures'
F.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,
                     'axes.spines.top':False,'axes.spines.right':False,
                     'axes.grid':True,'grid.alpha':.16,'figure.dpi':200,
                     'savefig.facecolor':'white'})
blue='#25618C'; orange='#B55E21'; gray='#646B73'
DEEP={'DKT','DKVMN','SAKT','AKT'}

summary=json.loads((O/'panel_summary.json').read_text())
panel=pd.read_csv(O/'panel_budgets.csv')
panel=panel[panel.budget==40]
seeds=pd.read_csv(O/'deep_seed_results.csv')
fig,axs=plt.subplots(3,1,figsize=(6,6.6))
for ax,family in zip(axs,['F1','F2','F3']):
    s=summary[family]
    ax.set_title(f'{family}: '+{'F1':'Stability and difficulty','F2':'BKT','F3':'ACT-R'}[family]
                 +f'\nρ = {s["rho"]:.3f}; without GMT = {s["without_gmt"]:.3f}',
                 fontsize=10,pad=12)
    q=panel[panel.family==family]
    for r in q.itertuples():
        if r.method in DEEP:
            others=seeds[(seeds.family==family)&(seeds.method==r.method)&(seeds.seed!=42)]
            ax.scatter(others.auc,others.retention,s=15,color=orange,alpha=.35,zorder=3)
        color=orange if r.method in DEEP else blue
        ax.errorbar(r.auc,r.retention,
                    yerr=[[r.retention-r.lo],[r.hi-r.retention]],
                    fmt='D' if r.method=='GMT-SRS' else 'o',ms=5,
                    color=color,lw=.8,capsize=2,zorder=4)
        offsets={'SM-2':(-10,9),'Leitner':(-17,15),'FSRS':(4,-16),
                 'KARL':(-8,-17),'HLR':(4,7),'GMT-SRS':(5,10),
                 'DKT':(5,8),'DKVMN':(6,-2),'SAKT':(6,-2),'AKT':(-20,12)}
        if family=='F3':offsets.update({'SM-2':(-30,-11),'Leitner':(-20,12),
                                       'FSRS':(6,14),'HLR':(7,-5),
                                       'GMT-SRS':(-24,-15)})
        ax.annotate(r.method,(r.auc,r.retention),xytext=offsets[r.method],
                    textcoords='offset points',fontsize=8)
    g=q[q.method=='GMT-SRS'].iloc[0]
    native=s['gmt_policy']['native']
    ax.plot([g.auc,g.auc],[g.retention,native],color=gray,lw=.8,ls=':')
    ax.scatter([g.auc],[native],s=35,marker='D',facecolor='white',
               edgecolor=gray,zorder=5)
    if family=='F1':ax.annotate('GMT native',(g.auc,native),xytext=(5,6),
                              textcoords='offset points',fontsize=8,color=gray)
    ax.set(xlabel='Held-out ASSISTments AUC',
           ylabel='Final simulated retention',xlim=(.51,.74))
    ax.margins(y=.30)
    ax.xaxis.label.set_fontsize(9);ax.yaxis.label.set_fontsize(9)
    ax.tick_params(labelsize=8)
fig.tight_layout(h_pad=1.5)
fig.savefig(F/'figure5.png',dpi=240)
plt.close(fig)

mechanism=pd.read_csv(OLD/'mechanism.csv')
fig,ax=plt.subplots(figsize=(10,5.91));x=np.arange(3);w=.23
for j,(c,label,color) in enumerate([
    ('coef_item_difficulty','Item recall prior',blue),
    ('coef_user_ability','Learner history',gray),
    ('coef_log_gap','Elapsed gap',orange)]):
    vals=mechanism[c].values
    ax.bar(x+(j-1)*w,vals,w,label=label,color=color)
    for xx,v in zip(x+(j-1)*w,vals):
        ax.text(xx,v+(.025 if v>=0 else -.025),f'{v:.2f}',ha='center',
                va='bottom' if v>=0 else 'top',fontsize=13)
ax.set(xticks=x,xticklabels=mechanism.dataset,
       ylabel='Standardized logistic coefficient',
       title='Who, what, and when in recall prediction')
ax.axhline(0,color=gray,lw=.7);ax.legend(frameon=False);ax.margins(y=.15)
fig.tight_layout();fig.savefig(F/'figure6.png',dpi=240);plt.close(fig)
print(F)
