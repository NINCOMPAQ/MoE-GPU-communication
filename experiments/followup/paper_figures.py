"""Compact paper figures computed from committed full-model measurements."""
import json,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/results/followup'
plt.rcParams.update({'font.size':7,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
blue='#2463A0';orange='#D78128';grey='#65717C';green='#23856D'
def read(n):
 d=json.loads((OUT/f'{n}.json').read_text());assert d['status']=='complete' and all(r['verified'] for r in d['results']);return d['results']
def save(fig,name):
 fig.tight_layout();fig.savefig(OUT/f'paper-{name}.pdf',bbox_inches='tight');plt.close(fig)
shape=[(1,128),(1,1024),(2,1024)];runs=[read(f'full-placement-{i}') for i in range(4)]
fig,ax=plt.subplots(figsize=(3.3,2.2));meds=[]
for off,ii,label,col in [(-.18,(0,3),'Default [2,3,4,5]',grey),(.18,(1,2),'Selected [4,7,6,5]',blue)]:
 vals=[[r['tokens_s']/1000 for i in ii for r in runs[i] if (r['batch_per_rank'],r['sequence_length'])==s] for s in shape];med=[st.median(v) for v in vals];meds.append(med)
 ax.bar(np.arange(3)+off,med,.36,label=label,color=col)
 for j,v in enumerate(vals):ax.scatter(j+off+np.linspace(-.05,.05,6),v,s=5,c='white',edgecolors='black',lw=.4,zorder=3)
for j in range(3):ax.text(j,meds[1][j]+.4,f'+{100*(meds[1][j]/meds[0][j]-1):.1f}%',ha='center',weight='bold',color=blue)
ax.set(xticks=range(3),xticklabels=['1 × 128','1 × 1,024','2 × 1,024'],xlabel='Batch/GPU × sequence length',ylabel='Prompt throughput (k tokens/s)',ylim=(0,11.7));ax.legend(frameon=False,loc='upper left',fontsize=6);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);save(fig,'placement')
rows=read('full-ablation');rows=[r for r in rows if r['cache_state']=='repeated_input'];ref={(r['trial'],r['batch_per_rank'],r['sequence_length']):r['tokens_s'] for r in rows if r['method']=='nccl'}
fig,ax=plt.subplots(figsize=(3.3,2.2));labels=['Topology, cached','Topology, endpoint','Topology, fenced','Birkhoff, cached','Birkhoff, endpoint','Birkhoff, fenced'];methods=['topology_cached','topology_endpoint','topology_fenced','birkhoff_cached','birkhoff_endpoint','birkhoff_fenced']
vals=[st.geometric_mean([r['tokens_s']/ref[r['trial'],r['batch_per_rank'],r['sequence_length']] for r in rows if r['method']==m]) for m in methods]
ax.barh(range(6),vals,color=[blue]*3+[orange]*3);ax.invert_yaxis();ax.set(yticks=range(6),yticklabels=labels,xlim=(0,1.15),xlabel='Throughput / same-placement NCCL');ax.axvline(1,ls='--',c='black',lw=1)
for j,v in enumerate(vals):ax.text(v+.01,j,f'{v:.3f}',va='center',bbox=dict(facecolor='white',edgecolor='none',pad=1))
ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);save(fig,'schedulers')
rows=[r for r in read('full-adaptive-batches') if r['cache_state']=='repeated_input'];shape=[(1,128),(1,512),(1,1024),(2,512),(2,1024),(4,512)]
fig,ax=plt.subplots(figsize=(3.3,2.2))
for off,m,label,c in [(-1.5,'nccl','NCCL',blue),(-.5,'nccl_fastmeta','Contiguous metadata',green),(.5,'topology_cached','Topology + cache',orange),(1.5,'birkhoff_cached','Birkhoff + cache',grey)]:
 vals=[st.median([r['tokens_s']/1000 for r in rows if r['method']==m and (r['batch_per_rank'],r['sequence_length'])==s]) for s in shape];ax.bar(np.arange(6)+off*.19,vals,.19,label=label,color=c)
ax.set(xticks=range(6),xticklabels=['1 × 128','1 × 512','1 × 1,024','2 × 512','2 × 1,024','4 × 512'],xlabel='Batch/GPU × sequence length',ylabel='Prompt throughput (k tokens/s)',ylim=(0,6.8));ax.tick_params(axis='x',labelsize=5.5);ax.legend(ncol=2,frameon=False,fontsize=6,loc='upper left');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);save(fig,'adaptive')
print('Built three compact manuscript figures.')
