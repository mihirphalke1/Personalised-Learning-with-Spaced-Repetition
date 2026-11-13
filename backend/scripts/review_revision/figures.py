"""Draw manuscript figures directly from the versioned review results."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
B=Path(__file__).resolve().parents[2];O=B/'results/review_revision_20260925';F=O/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'figure.dpi':200,'savefig.facecolor':'white'})
blue='#25618C';orange='#B55E21';gray='#646B73';deep=['DKT/DRL-SRS','DKVMN','SAKT','AKT'];display=lambda n:'DKT' if n=='DKT/DRL-SRS' else n

def save(fig,n):fig.savefig(F/f'figure{n}.png',dpi=240);plt.close(fig)
def box(ax,x,y,w,h,heading,body):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.012,rounding_size=0.015',facecolor='#F4F5F6',edgecolor='#9AA1A8',lw=.8))
 ax.text(x+w/2,y+h-.065,heading,ha='center',va='top',weight='bold',fontsize=17)
 ax.text(x+w/2,y+h/2-.035,body,ha='center',va='center',fontsize=15,linespacing=1.5)

s=json.loads((O/'panel_summary.json').read_text());m=json.loads((O/'anki_manifest.json').read_text());a=pd.read_csv(O/'anki_heldout_panel.csv');ab=pd.read_csv(O/'shortcut_ablation.csv');me=pd.read_csv(O/'mechanism.csv');p=pd.read_csv(O/'panel_budgets.csv');p=p[p.budget==40];co=pd.read_csv(O/'model_comparison.csv');bk=pd.read_csv(O/'anki_buckets.csv')
# Figure 1 describes the model families, without mixing an empirical correlation into a decay schematic.
fig,ax=plt.subplots(figsize=(12,6.75));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
for x,head,body in [(.025,'F1  Stability\nand difficulty','Continuous memory state\nExponential forgetting\n\nState changes\nafter each review'),(.355,'F2  Bayesian\nknowledge tracing','Discrete knowledge state\nGeometric decay by day\n\nLearning and\nforgetting transitions'),(.685,'F3  ACT-R','Multiple memory traces\nPower-law decay\n\nActivation sums\nearlier exposures')]:box(ax,x,.08,.29,.83,head,body)
fig.tight_layout();save(fig,1)
# Figure 2 distinguishes the three evidence streams explicitly.
fig,ax=plt.subplots(figsize=(12,4.98));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
box(ax,.025,.14,.29,.73,'Prediction\nand retention','10 methods\nASSISTments recall AUC\n3 simulated environments\n40 reviews per learner\n100 learners per method')
box(ax,.355,.14,.29,.73,'Real-log diagnostics',f'{m["n_reviews"]:,} Anki reviews\n{m["n_collections"]} collections\nChronological 80/20 split\n5 methods\nIncremental recall AUC (SC)')
box(ax,.685,.14,.29,.73,'Supporting analyses','Learner, item and time\nAcross 3 datasets\n\nThreshold-interval analysis\nPolicy and identification')
ax.text(.5,.04,'Prediction, simulated retention and observational diagnostics answer different questions.',ha='center',fontsize=14)
fig.tight_layout();save(fig,2)
# Figure 4 separates feature removal from incremental predictive information.
fig,axs=plt.subplots(1,2,figsize=(10,4.48));x=np.arange(len(ab));w=.34
axs[0].bar(x-w/2,ab.pred_drop_remove_whowhat,w,label='Remove learner and item',color=blue)
axs[0].bar(x+w/2,ab.pred_drop_remove_forget,w,label='Remove gap and first exposure',color=orange)
axs[0].set(xticks=x,xticklabels=ab.dataset,ylabel='Change in held-out AUC',title='Feature removal');axs[0].axhline(0,color=gray,lw=.6);axs[0].legend(fontsize=11)
a2=a.sort_values('auc',ascending=False);xx=np.arange(len(a2));axs[1].bar(xx,a2.SC,color=[gray if n=='DifficultyPrior' else blue for n in a2.method]);axs[1].set(xticks=xx,xticklabels=[n.replace('DifficultyPrior','Prior') for n in a2.method],ylabel='Incremental held-out AUC (SC)',title='Anki chronological test set');axs[1].axhline(0,color=gray,lw=.6)

fig.tight_layout();save(fig,4)
# Figure 5 retains all method labels and CIs without trendlines implying a fitted law.
fig,axs=plt.subplots(3,1,figsize=(6,6.6))
for ax,fam in zip(axs,['F1','F2','F3']):
 q=p[p.family==fam];ax.set_title(f'{fam}: '+{'F1':'Stability and difficulty','F2':'BKT','F3':'ACT-R'}[fam]+f'\nρ = {s[fam]["rho"]:.3f}; without GMT = {s[fam]["without_gmt"]:.3f}',fontsize=10,pad=12)
 for j,r in enumerate(q.itertuples()):
  color=orange if r.method in deep else blue;ax.errorbar(r.auc,r.retention,yerr=[[r.retention-r.lo],[r.hi-r.retention]],fmt='D' if r.method=='GMT-SRS' else 'o',ms=5,color=color,lw=.8,capsize=2)
  offsets={'SM-2':(-10,9),'Leitner':(-17,15),'FSRS':(4,-16),'KARL':(-8,-17),'HLR':(4,7),'GMT-SRS':(5,10),'DKT/DRL-SRS':(5,8),'DKVMN':(6,-2),'SAKT':(6,-2),'AKT':(-20,12)}
  if fam=='F3':offsets.update({'SM-2':(-36,-18),'Leitner':(-20,12),'FSRS':(6,16),'HLR':(7,-10),'GMT-SRS':(-36,-25)})
  ax.annotate(display(r.method),(r.auc,r.retention),xytext=offsets[r.method],textcoords='offset points',fontsize=8)
 ax.set(xlabel='Held-out ASSISTments AUC',ylabel='Final simulated retention',xlim=(.51,.74));ax.margins(y=.30)

 for item in [ax.xaxis.label,ax.yaxis.label]:item.set_fontsize(9)
 ax.tick_params(labelsize=8)
fig.tight_layout(h_pad=1.5);save(fig,5)
# Figure 6 avoids a causal reading of standardized associations.
fig,ax=plt.subplots(figsize=(10,5.91));x=np.arange(3);w=.23
for j,(c,label,color) in enumerate([('coef_item_difficulty','Item recall prior',blue),('coef_user_ability','Learner history',gray),('coef_log_gap','Elapsed gap',orange)]):
 vals=me[c].values;ax.bar(x+(j-1)*w,vals,w,label=label,color=color)
 for xx,v in zip(x+(j-1)*w,vals):ax.text(xx,v+(.025 if v>=0 else -.025),f'{v:.2f}',ha='center',va='bottom' if v>=0 else 'top',fontsize=13)
ax.set(xticks=x,xticklabels=me.dataset,ylabel='Standardized logistic coefficient',title='Conditional associations with recall');ax.axhline(0,color=gray,lw=.7);ax.legend(frameon=False);ax.margins(y=.15)
fig.tight_layout();save(fig,6)
# Figure 7 compares paired masks within each dataset; model variants are named in the caption.
fig,ax=plt.subplots(figsize=(10,6));x=np.arange(3);w=.32
for shift,c,label,color in [(-w/2,'memory_auc','Memory model',blue),(w/2,'prior_auc','Fixed item prior',orange)]:
 vals=co[c].values;ax.bar(x+shift,vals,w,label=label,color=color)
 for xx,v in zip(x+shift,vals):ax.text(xx,v+.008,f'{v:.3f}',ha='center')
ax.set(xticks=x,xticklabels=co.dataset,ylabel='Held-out recall AUC',ylim=(0,1),title='Memory models and fixed item priors');ax.legend(frameon=False)
fig.tight_layout();save(fig,7)
# Figure 8 displays only unadjusted bucket means; the adjusted statistic is named separately.
fig,ax=plt.subplots(figsize=(10,6.17));xx=np.arange(len(bk));ax.plot(xx,bk.recall,'o-',label='Observed recall',color=blue);ax.plot(xx,bk.prior_recall,'s-',label='Mean prior card recall',color=orange)
ax.set(xticks=xx,xticklabels=[f'{r.interval_bucket}\nn={r.n:,}' for r in bk.itertuples()],ylabel='Recall proportion',xlabel='Observed review interval',ylim=(0,1),title='Observed recall and card history across intervals');ax.legend(loc='lower right',frameon=False)

ax.text(.02,.45,f'Adjusted test-set residual correlation: {m["pooled"]["slope"]:.3f}\nNegative in {m["pooled"]["negative_slope_collections"]} of {m["pooled"]["n_scorable"]} scorable collections',transform=ax.transAxes,fontsize=13)
fig.tight_layout();save(fig,8)
# Figure 9 emphasizes that the prior is redundant with the state model by definition.
fig,ax=plt.subplots(figsize=(10,6.34))
for r in a.itertuples():
 ax.scatter(r.auc,r.SC,s=70,color=gray if r.method=='DifficultyPrior' else blue)
 ax.annotate(r.method.replace('DifficultyPrior','DifficultyPrior (redundant feature)'),(r.auc,r.SC),xytext=(-8,10) if r.method=='DifficultyPrior' else (8,10),ha='right' if r.method=='DifficultyPrior' else 'left',textcoords='offset points',fontsize=13)
ax.axhline(0,color=gray,lw=.8);ax.set(xlabel='Held-out prediction AUC',ylabel='Incremental held-out AUC (SC)',title=f'Anki: {m["pooled"]["n_test"]:,} held-out repeat reviews\nAcross-method Spearman ρ = {m["pooled"]["rho"]:+.2f}');ax.margins(x=.3,y=.35)
fig.tight_layout();save(fig,9)
print(F)
