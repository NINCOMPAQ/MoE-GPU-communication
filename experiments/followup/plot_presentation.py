"""Reproducible professor-facing plots from completed pretrained measurements."""
import csv,hashlib,json,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'experiments/results/followup';OUT=ROOT/'experiments/results/presentation';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,'svg.fonttype':'none'})
BLUE='#2463A0';ORANGE='#D78128';GREEN='#23856D';GREY='#65717C'
sourcefiles=[]
def read(name):
 p=SRC/name;sourcefiles.append(p);return json.loads(p.read_text())
def gmean(x):return st.geometric_mean(x)
def save(fig,name,pages):
 for ext in ('png','pdf','svg'):fig.savefig(OUT/f'{name}.{ext}',dpi=200,bbox_inches='tight')
 svg=OUT/f'{name}.svg';svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
 pages.savefig(fig,bbox_inches='tight');plt.close(fig)
with PdfPages(OUT/'professor-results.pdf') as pages:
 # Placement: repeated fresh processes in ABBA order, individual input trials shown.
 placement=[read(f'full-placement-{i}.json') for i in range(4)]
 assert all(d['status']=='complete' and all(r['verified'] for r in d['results']) for d in placement)
 fig,ax=plt.subplots(figsize=(10.5,6.2));fig.subplots_adjust(bottom=.24,top=.82)
 shapes=[(1,128),(1,1024),(2,1024)];x=np.arange(3);width=.34
 gains=[]
 for offset,indices,label,color in [(-width/2,(0,3),'Default placement [2,3,4,5]',GREY),(width/2,(1,2),'Selected placement [4,7,6,5]',BLUE)]:
  vals=[[r['tokens_s']/1000 for i in indices for r in placement[i]['results'] if (r['batch_per_rank'],r['sequence_length'])==shape] for shape in shapes]
  med=[st.median(v) for v in vals];gains.append(med)
  ax.bar(x+offset,med,width,color=color,label=label,zorder=2)
  for j,v in enumerate(vals):
   ax.scatter(j+offset+np.linspace(-.055,.055,len(v)),v,s=17,c='white',edgecolors='#263442',linewidths=.6,zorder=3)
 for j in range(3):ax.text(j,gains[1][j]+.48,f'+{100*(gains[1][j]/gains[0][j]-1):.1f}%',ha='center',weight='bold',color=BLUE,fontsize=14)
 ax.set(xticks=x,xticklabels=['Batch 1 × 128 tokens','Batch 1 × 1,024 tokens','Batch 2 × 1,024 tokens'],ylabel='Aggregate prompt throughput (thousand tokens/s)',ylim=(0,11.5))
 ax.grid(axis='y',alpha=.18,zorder=0);ax.set_axisbelow(True);ax.legend(loc='upper left',frameon=False,fontsize=10)
 fig.suptitle('GPU placement improves full-model throughput',x=.125,ha='left',fontsize=17,weight='bold',y=.97)
 fig.text(.125,.895,'Pretrained Mixtral 8×7B • identical NCCL backend • four V100 GPUs',fontsize=11,color=GREY)
 fig.text(.125,.06,'Bars: median of six input-trial conditions per placement and shape; dots: individual conditions.\nTwo processes per placement in A–B–B–A order; each condition is the median of three timed calls.\nShared host; repeated conditions are not independent-day statistical replication.',fontsize=9,color=GREY)
 save(fig,'01-placement-gain',pages)
 # Mechanism ablation: matched ratios, not ratios of unrelated aggregate medians.
 d=read('full-ablation.json');rows=[r for r in d['results'] if r['cache_state']=='repeated_input'];ref={(r['trial'],r['batch_per_rank'],r['sequence_length']):r['tokens_s'] for r in rows if r['method']=='nccl'}
 fig,ax=plt.subplots(figsize=(10.5,6.2));fig.subplots_adjust(left=.26,bottom=.23,top=.81,right=.9)
 methods=['topology_cached','topology_endpoint','topology_fenced','birkhoff_cached','birkhoff_endpoint','birkhoff_fenced']
 labels=['Topology: cached plans','Topology: endpoint ordering','Topology: global stage barriers','Birkhoff: cached plans','Birkhoff: endpoint ordering','Birkhoff: global stage barriers']
 values=[]
 for m in methods:
  rs=[r for r in rows if r['method']==m];assert len(rs)==18 and all(r['verified'] for r in rs)
  values.append(gmean([r['tokens_s']/ref[r['trial'],r['batch_per_rank'],r['sequence_length']] for r in rs]))
 ax.barh(np.arange(6),values,color=[BLUE]*3+[ORANGE]*3,height=.65);ax.invert_yaxis();ax.set(yticks=np.arange(6),yticklabels=labels,xlim=(0,1.13),xlabel='Full-model throughput / same-placement NCCL (higher is better)')
 ax.axvline(1,color='#263442',ls='--',lw=1.3);ax.text(1.01,5.6,'NCCL = 1',fontsize=10)
 for j,v in enumerate(values):ax.text(v+.012,j,f'{v:.3f}×',va='center',fontsize=11,bbox=dict(facecolor='white',edgecolor='none',pad=1.5))
 ax.grid(axis='x',alpha=.18);ax.set_axisbelow(True)
 fig.suptitle('Removing barriers helps, but NCCL remains faster',x=.08,ha='left',fontsize=17,weight='bold',y=.97)
 fig.text(.08,.895,'Same selected placement [4,7,6,5] • full pretrained inference • no expert computation omitted',fontsize=11,color=GREY)
 fig.text(.08,.06,'Geometric mean of 18 matched throughput ratios: six batch/sequence shapes × three input trials.\nThree timed calls per condition after verified warmup. Cached comparisons use repeated inputs;\ncold-cache diagnostics are separate. Endpoint ordering permits global stages to overlap.',fontsize=9,color=GREY)
 save(fig,'02-scheduler-ablations',pages)
 # Real shared-capacity inference, do not compare it against a non-matched idle run.
 d=read('full-adaptive-batches.json');rows=[r for r in d['results'] if r['cache_state']=='repeated_input'];shapes=[(1,128),(1,512),(1,1024),(2,512),(2,1024),(4,512)]
 assert d['status']=='complete' and all(r['verified'] for r in rows)
 fig,ax=plt.subplots(figsize=(10.5,6.2));fig.subplots_adjust(bottom=.27,top=.81)
 labels=['1 × 128','1 × 512','1 × 1,024','2 × 512','2 × 1,024','4 × 512'];x=np.arange(6);width=.19
 for offset,m,label,color in [(-1.5,'nccl','NCCL baseline',BLUE),(-.5,'nccl_fastmeta','Contiguous metadata gather',GREEN),(.5,'topology_cached','Topology + cache',ORANGE),(1.5,'birkhoff_cached','Birkhoff + cache',GREY)]:
  vals=[[r['tokens_s']/1000 for r in rows if r['method']==m and (r['batch_per_rank'],r['sequence_length'])==shape] for shape in shapes];assert all(len(v)==3 for v in vals)
  ax.bar(x+offset*width,[st.median(v) for v in vals],width,label=label,color=color)
 ax.set(xticks=x,xticklabels=labels,xlabel='Batch per GPU × tokens per sequence',ylabel='Aggregate prompt throughput (thousand tokens/s)',ylim=(0,6.5));ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True);ax.legend(frameon=False,ncol=2,fontsize=10,loc='upper left')
 fig.suptitle('Capacity-aware placement runs full Mixtral under contention',x=.125,ha='left',fontsize=16,weight='bold',y=.97)
 fig.text(.125,.895,'GPUs [2,5,6,7] • all eight pretrained experts • original top-2 router • FP16',fontsize=11,color=GREY)
 fig.text(.125,.06,'Bars: median across three input trials, each with three timed calls. All methods share expert ownership.\nOne expert/layer on constrained rank; three/two/two rotate across other ranks. Static admission, not\nlive migration. Metadata change is effectively tied with NCCL (0.9999× geometric mean across 18 inputs).',fontsize=9,color=GREY)
 save(fig,'03-shared-capacity',pages)
manifest={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sourcefiles}
(OUT/'source-sha256.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Created three PNG/PDF/SVG figures and a combined three-page PDF.')
