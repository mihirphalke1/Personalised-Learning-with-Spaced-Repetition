"""Corrected figures with explicit empirical versus schematic scope."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
B=Path(__file__).resolve().parents[2];O=B/'results/figure_table_audit_20260926';P=B/'results/review_revision_20260925';F=O/'figures';F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':200,'savefig.facecolor':'white'})
blue='#25618C';orange='#B55E21';gray='#646B73'
def save(fig,n):fig.savefig(F/f'figure{n}.png',dpi=240,bbox_inches='tight');plt.close(fig)
# Restore the earlier memory/decay/spacing structure, with source-correct labels.
fig=plt.figure(figsize=(12,6.75));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
heads=['F1  Continuous stability\nand difficulty','F2  Bayesian\nknowledge tracing','F3  ACT-R\nactivation']
body=[('Memory state','Stability and difficulty\nOne state per item','Decay','Exponential retrievability','Review update','Explicit spacing bonus\nin stability growth'),('Memory state','Latent knowledge probability\nwith slip and guess','Decay','Geometric decay by day','Review update','Knowledge updated\nafter each response'),('Memory state','Multiple weighted traces\nfrom prior exposures','Decay','Power-law trace decay\nActivation sums traces','Review update','Each exposure adds a trace\nSpacing changes trace ages')]
for j in range(3):
 x=.025+j*.33;ax.add_patch(FancyBboxPatch((x,.03),.29,.93,boxstyle='round,pad=.01',facecolor='#F4F5F6',edgecolor='#9AA1A8',lw=.8));ax.text(x+.145,.925,heads[j],ha='center',va='top',weight='bold',fontsize=16)
 curve=fig.add_axes([x+.065,.61,.16,.145]);t=np.arange(31,dtype=float)
 if j==0:y=np.exp(-np.log(2)*t/5);curve.plot(t,y,c=blue,lw=1.5)
 elif j==1:y=.25+.65*.8*.92**t;curve.step(t,y,where='post',c=blue,lw=1.5)
 else:
  v=np.maximum(t,1/1440);activation=np.log(np.sum((v[:,None]+np.array([0,4,8]))**(-.5),axis=1));y=1/(1+np.exp(-(activation+.4)/.28));curve.plot(t,y,c=blue,lw=1.5)
 curve.set(xticks=[],yticks=[],xlabel='Elapsed time',ylabel='Retrievability');curve.xaxis.label.set_size(9);curve.yaxis.label.set_size(9);curve.spines[['left','bottom']].set_color('#BBC0C4')
 for yy,label,txt in zip([.55,.365,.21],body[j][::2],body[j][1::2]):ax.text(x+.145,yy,label,ha='center',va='top',weight='bold',fontsize=13);ax.text(x+.145,yy-.048,txt,ha='center',va='top',fontsize=12,linespacing=1.4)
ax.text(.5,-.025,'Illustrative decay profiles; curves are not fitted results or cross-family performance comparisons.',ha='center',va='bottom',fontsize=10,color=gray);save(fig,1)
# Retain the narrative overview while keeping the evidence streams separate.
fig,ax=plt.subplots(figsize=(12,5.8));ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
def box(x,y,w,h,head,txt):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.01',facecolor='#F4F5F6',edgecolor='#9AA1A8',lw=.8));ax.text(x+w/2,y+h-.04,head,ha='center',va='top',weight='bold',fontsize=14);ax.text(x+w/2,y+h/2-.035,txt,ha='center',va='center',fontsize=12,linespacing=1.4)
box(.015,.55,.29,.40,'Question','Does next-answer AUC rank\nthe retention produced by\na review decision?')
box(.355,.55,.29,.40,'Common item-choice test','10 methods; 3 memory environments\n40 daily reviews; 100 learners\nSame lowest-estimated-recall rule\n3 seeds per deep model')
box(.695,.55,.29,.40,'Observed panel result','ASSISTments AUC versus\nsimulated final retention\nρ = −0.818 in each family\nNegative in all 81 seed settings')
box(.015,.035,.29,.40,'Theory and features','Threshold-interval error identity\nDeterministic logging limit\nWho / what / when features\nTheory and item choice differ')
box(.355,.035,.29,.40,'Observational diagnostic','5.60 million Anki reviews\n70 collections; 5 methods\nState-conditioned AUC gain (SC)\nMeasures added prediction')
box(.695,.035,.29,.40,'Interpretation','AUC can be an inadequate surrogate\nin this cross-environment test\nSC depends on baseline and logger\nAlternative-policy retention untested')
for a,b in [((.31,.75),(.345,.75)),((.65,.75),(.685,.75))]:ax.add_patch(FancyArrowPatch(a,b,arrowstyle='->',mutation_scale=15,lw=1.1,color=gray))
ax.text(.5,.492,'Prediction, simulated retention, and real-log diagnostics answer different questions.',ha='center',va='center',fontsize=12,color=gray)
fig.tight_layout();save(fig,2)
# Synthetic chart makes its actual quality metric and comparison explicit.
fr=pd.read_csv(O/'theory_frontier_recomputed.csv');se=pd.read_csv(O/'theory_sensitivity_recomputed.csv');s=json.loads((O/'recomputed.json').read_text())['theory_recomputed']
fig,axs=plt.subplots(1,3,figsize=(15,4.5));a=axs[0];a.plot(fr.c_hat,fr.pred_auc,'o-',ms=3,color=blue);a.set(xlabel='Estimated forgetting slope',ylabel='Prediction AUC',title='Fixed prediction level; true scheduling level');a.tick_params(axis='y',labelcolor=blue);t=a.twinx();t.plot(fr.c_hat,fr.sched_quality,'s-',ms=3,color=orange);t.set_ylabel('Target-recall quality',color=orange);t.tick_params(axis='y',labelcolor=orange);a.axvline(s['c_true_mean'],color=gray,ls=':',lw=1)
a=axs[1];a.scatter(fr.pred_auc,fr.sched_quality,c=fr.c_hat,cmap='viridis',s=18);i=fr.pred_auc.idxmax();j=fr.sched_quality.idxmax();a.scatter(fr.loc[i,'pred_auc'],fr.loc[i,'sched_quality'],marker='*',s=150,color=orange,label='AUC maximum');a.scatter(fr.loc[j,'pred_auc'],fr.loc[j,'sched_quality'],marker='P',s=80,color=blue,label='Quality maximum');a.legend(fontsize=9);a.set(xlabel='Prediction AUC',ylabel='Target-recall quality',title=f'Quality gap at the two maxima = {s["scheduling_gap_oracle_vs_auc"]:.3f}')
a=axs[2];a.plot(se.var_ratio_level_over_slope,se.scheduling_gap,'o-',color=orange,ms=3);a.set(xlabel='Level / time-term variance ratio',ylabel='Quality gap',title='Sensitivity to level variation');a.set_xscale('log');a.set_xticks([.5,1,2,3],labels=['0.5','1','2','3']);a.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
fig.suptitle('Synthetic example: quality = 1 − mean absolute deviation from target recall',fontsize=13);fig.tight_layout();save(fig,3)
# Explicit arrays ensure labels and heights refer to the same rows.
ab=pd.read_csv(O/'shortcut_ablation.csv');a=pd.read_csv(P/'anki_heldout_panel.csv');a=a.sort_values('auc',ascending=False).reset_index(drop=True)
fig,axs=plt.subplots(1,2,figsize=(10,4.48));x=np.arange(len(ab));w=.34
axs[0].bar(x-w/2,ab.pred_drop_remove_whowhat.to_numpy(),w,label='Remove learner and item',color=blue);axs[0].bar(x+w/2,ab.pred_drop_remove_forget.to_numpy(),w,label='Remove gap and first exposure',color=orange);axs[0].set(xticks=x,xticklabels=ab.dataset.to_list(),ylabel='Change in held-out AUC',title='Feature removal');axs[0].axhline(0,color=gray,lw=.6);axs[0].legend(fontsize=10)
x=np.arange(len(a));axs[1].bar(x,a.SC.to_numpy(),color=[gray if n=='DifficultyPrior' else blue for n in a.method]);axs[1].set(xticks=x,xticklabels=[n.replace('DifficultyPrior','Prior') for n in a.method],ylabel='Incremental held-out AUC (SC)',title='Anki chronological test set');axs[1].axhline(0,color=gray,lw=.6);axs[1].annotate('SC = 0',(0,0),xytext=(0,.005),ha='center',fontsize=9,arrowprops={'arrowstyle':'->','color':gray})
fig.tight_layout();save(fig,4)
(F/'figure_data.json').write_text(json.dumps({'figure4_anki':a.to_dict('records'),'figure4_ablation':ab.to_dict('records'),'schematic_figure1':'Illustrative curves from implemented decay forms; no fitted empirical statistics.'},indent=2))
print(F)
