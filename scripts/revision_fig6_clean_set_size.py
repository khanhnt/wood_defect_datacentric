import csv, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family":"serif","font.serif":["DejaVu Serif"],"mathtext.fontset":"dejavuserif","font.size":8,
 "axes.labelsize":8,"xtick.labelsize":7.5,"ytick.labelsize":7.5,"legend.fontsize":7.5,"pdf.fonttype":42,"axes.linewidth":0.6,"legend.frameon":False})
TW=372/72.27
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
RD=ROOT/'results'/'revision_discoverai'
(RD/'figures_v2').mkdir(exist_ok=True)
R=[x for x in csv.DictReader(open(RD/'step12_figure_ready.csv')) if x['scope']=='all_pairs' and x['dataset']=='vsb_rarefirst']
def ser(eps,alpha,col):
    rr=sorted([x for x in R if float(x['eps'])==eps and float(x['alpha'])==alpha],key=lambda x:int(x['n']))
    return np.array([int(x['n']) for x in rr]),np.array([float(x[col]) for x in rr])
fig,(a,b)=plt.subplots(1,2,figsize=(TW,2.45))
EC={0.0:"#08306b",0.01:"#2171b5",0.02:"#6baed6",0.05:"#9ecae1"}
for e in [0.0,0.01,0.02,0.05]:
    n,emp=ser(e,0.01,'empirical_mean'); _,th=ser(e,0.01,'theory_mean')
    a.plot(n,emp,'o',ms=3.2,color=EC[e],label=f"$\\epsilon={e:g}$")
    a.plot(n,th,'-',lw=0.9,color=EC[e])
a.set_xscale('log'); a.set_yscale('log'); a.set_xticks([25,75,150,300,996]); a.set_xticklabels(['25','75','150','300','996'])
a.set_xlabel("Clean boards used for selection, $n$"); a.set_ylabel("Mean held-out false-alarm rate")
a.set_title("(a) Mean rate; line: $k/(n+1)$",fontsize=8)
a.legend(loc="lower left",ncol=2,handletextpad=0.3,columnspacing=0.8)
a.grid(alpha=0.25,lw=0.4,which='both'); [a.spines[s].set_visible(False) for s in ('top','right')]
AC={0.01:"#B2182B",0.02:"#EF8A62",0.05:"#67A9CF"}
for al in [0.01,0.02,0.05]:
    n,emp=ser(0.0,al,'empirical_p_exceed_alpha'); _,bb=ser(0.0,al,'theory_realised_p_exceed_alpha'); _,pac=ser(0.0,al,'theory_p_exceed_alpha')
    bb=np.clip(bb,1e-5,None); pac=np.clip(pac,1e-5,None)
    k=emp>0
    b.plot(n[k],emp[k],'o',ms=3.2,color=AC[al]); b.plot(n,bb,'-',lw=0.9,color=AC[al]); b.plot(n,pac,':',lw=0.9,color=AC[al])
b.axhline(0.05,color='0.4',lw=0.7,ls='--'); b.text(28,0.058,"5%",fontsize=8,color='0.35')
b.axvline(75,color='0.6',lw=0.6); b.text(78,1.15e-4,"75",fontsize=8,color='0.4')
b.set_xscale('log'); b.set_yscale('log'); b.set_ylim(1e-4,1.3); b.set_xticks([25,75,150,300,996]); b.set_xticklabels(['25','75','150','300','996'])
b.set_xlabel("Clean boards used for selection, $n$"); b.set_ylabel("P(held-out rate $>\\alpha$), strict rule")
b.set_title("(b) Tail probability at $\\epsilon=0$",fontsize=8)
hs=[Line2D([0],[0],color=AC[al],marker='o',ms=3,lw=0,label=f"$\\alpha={al*100:g}\\%$") for al in AC]+[
    Line2D([0],[0],color='0.3',lw=0.9,label="beta-binomial (batch)"),Line2D([0],[0],color='0.3',lw=0.9,ls=':',label="latent rate (Prop. 3)")]
b.legend(handles=hs,loc="lower left",ncol=1,handletextpad=0.4)
b.grid(alpha=0.25,lw=0.4,which='both'); [b.spines[s].set_visible(False) for s in ('top','right')]
fig.tight_layout(w_pad=1.6)
fig.savefig(RD/"figures_v2"/"fig6_clean_set_size.pdf",bbox_inches="tight",pad_inches=0.02)
