"""Typeset the paper's reported observations. No checkpoints or evaluation data required."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

out = Path(__file__).resolve().parents[1] / 'figures'
out.mkdir(exist_ok=True)
blue, orange, green, gray, red = '#14618a','#c8501b','#057459','#536779','#a72a34'
plt.rcParams.update({'font.size':9, 'axes.titlesize':10,'axes.titleweight':'bold','axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':gray,'axes.labelcolor':gray,'text.color':'#172d43',
 'legend.fontsize':8,'legend.frameon':False,'axes.axisbelow':True,'grid.alpha':.22})
def panels(n,height=3.6):
    f, axes=plt.subplots(1,n,figsize=(12,height),layout='constrained')
    for ax in axes:
        ax.grid(axis='y')
    return f,axes
def save(n):
    plt.savefig(out/f'fig{n}.png',dpi=250,bbox_inches='tight')
    plt.close()
def group(ax,labels,x1,x2,key1,key2,lim,fmt='.1f'):
    x=np.arange(len(labels))
    for off,values,color,key in [(-.19,x1,blue,key1),(.19,x2,orange,key2)]:
        bars=ax.bar(x+off,values,.36,color=color,label=key)
        ax.bar_label(bars,labels=[format(v,fmt) for v in values],padding=3,fontsize=7.5)
    ax.set_xticks(x,labels,fontsize=8)
    ax.set_ylim(0,lim)
    ax.legend(loc='upper center',ncol=2,columnspacing=1,handlelength=1.2)

f,(a,b,c)=panels(3)
a.set_title('A   Forced depth · 16 probes')
a.plot(range(4),[2.990437,2.21175,2.62549,3.340364],'o-',color=blue,label='NLL')
a.set_xticks(range(4),['2','4','8','12'])
a.set(xlabel='Ticks',ylabel='Negative log-likelihood',ylim=(1.9,4))
r=a.twinx()
r.plot(range(4),[3,5,4,2],'s--',color=orange,label='Correct')
r.set(yticks=[0,2,4,6,8],ylim=(0,8),ylabel='Correct out of 16')
a.legend(loc='upper left')
r.legend(loc='upper right')
b.set_title('B   Active regions · 351M')
v=[13,16,16.0259,17.75,18.9725,21.25]
b.bar_label(b.bar(range(6),v,color=blue),fmt='%.2f',padding=3,fontsize=8)
b.set_xticks(range(6),['Min','P50','Mean','P90','P99','Max'],fontsize=8)
b.set(ylabel='Regions per token, averaged over ticks',ylim=(0,25))
c.set_title('C   Threshold sensitivity · 32 regions')
group(c,['0%','5%','15%'],[0,.00074,.01713],[.23033,.02806,.00396],'Baseline cost','Shift at Δθ = 0.25',.29,'.5f')
c.set(xlabel='Training steps with relaxed threshold',ylabel='Change in cross-entropy')
save(1)

f,(a,b)=panels(2,3.8)
a.set_title('A   Cortex v3.3 language runs')
x=[39.295005,83.306955,351.068747]
y=[40.29,43.825475834521626,46.42762633731835]
projection = y[0] + (y[1]-y[0])*np.log(x[2]/x[0])/np.log(x[1]/x[0])
a.set_xscale('log')
a.plot(x,y,'o-',color=blue,label='Observed')
a.plot(x[1:],[y[1],projection],'--',color=gray,label='Projection from first two points')
a.scatter(x[-1],projection,marker='x',color=gray)
a.text(351,51.15,f'{projection:.2f}%   ·   gap {projection-y[2]:.2f} pp',ha='center',fontsize=8)
for n,val,t in zip(x,y,['0.4B','2B','7B']):
    a.text(n*1.22 if t=='2B' else n,val-.7,f'{val:.2f}% ({t})',ha='center',va='top',fontsize=8)
a.set(xlabel='Parameters, log scale (training tokens in parentheses)',ylabel='Six-task mean (%)',ylim=(38,53),xlim=(25,1010))
a.set_xticks([*x,1000],['39M','83M','351M','1B'])
a.legend(loc='upper left')
b.set_title('B   Models near 39M parameters')
group(b,['Cortex v3.3\n400M tokens','Stacked DP\n400M tokens','ModernGPT\n400M tokens','ModernGPT\n1.2B tokens'],[40.29,40.15,42.36,44.13],[13.2,16.09,20.4,23.27],'Six-task mean','LAMBADA',55,'.2f')
b.set_ylabel('Accuracy (%)')
save(2)

f,(a,b,c)=panels(3,3.5)
a.set_title('A   Variation across seeds')
for i,v in enumerate([[13.7,0,100,.29],[12.5,0,6.15,.10],[64.1,100,100,44.34]]):
    a.bar(np.arange(4)+.24*(i-1),v,.23,color=[blue,orange,green][i],label='ABC'[i])
a.set_xticks(range(4),['Flight','Witness','Reference','Analogy'],fontsize=8)
a.set(ylabel='Strict pass rate (%)',ylim=(0,125))
a.set_yticks(range(0,101,20))
a.legend(ncol=3,loc='upper center')
b.set_title('B   Five ticks · fifth hop')
for values,lab,style,col in [([1,114,181,210],'A','o-',blue),([211,200,0,0],'B','s--',orange),([1,0,0,0],'C','^:',green)]:
    b.plot([2.4,4,9.6,16],values,style,color=col,label=lab)
b.set(xticks=[2.4,4,9.6,16],xlabel='Training steps (thousands)',ylabel='Graphs passed / 256',ylim=(-10,270))
b.legend(ncol=3,loc='upper center')
c.set_title('C   Four ticks · shared checkpoint')
c.plot([4,9.6,16],[224,0,1],'o--',color=orange,label='Fresh')
c.plot([4,9.6,16],[224,1,235],'s-',color=green,label='Replay')
c.scatter([16],[130],color=blue,marker='*',s=100)
c.annotate('Hop 5 · 130',(16,130),xytext=(-2,-18),textcoords='offset points',ha='right')
c.set(xticks=[4,9.6,16],xlabel='Training steps (thousands)',ylabel='Fourth-hop passes / 256',ylim=(-10,290))
c.legend(loc='upper center',ncol=2)
save(3)

# The table and graphic share one typeset list of reported results.
rows=[line.split('|')[1:-1] for line in (out.parent/'paper.md').read_text().splitlines() if line.startswith('| ') and line.split('|')[1].strip().isdigit()]
assert len(rows)==18
f,a=plt.subplots(figsize=(11,5.65),layout='constrained')
y=np.arange(18)[::-1]
for j,col,off,label in [(2,orange,.19,'Standard'),(3,blue,-.19,'Transfer')]:
    a.barh(y+off,[float(row[j]) for row in rows],.36,color=col,label='Symbolic · '+label)
    subset=[(float(row[4].split('/')[j-2]),k+off) for k,row in zip(y,rows) if '/' in row[4]]
    a.scatter(*zip(*subset),marker='D' if j==2 else 'o',s=20,edgecolors='black',facecolors='black' if j==2 else 'white',zorder=5,clip_on=False,label='Visual · '+label)
a.set_yticks(y,[f'{i:02d}  {r[1].strip()}' for i,r in enumerate(rows,1)])
a.set(xlim=(0,100),ylim=(-.7,17.7),xlabel='Paired accuracy (%)',xticks=range(0,101,20))
a.axvline(95,ls='--',lw=1,color=green)
a.text(1.085,1.02,'First 95%\nvalidation step',transform=a.transAxes,ha='center',fontsize=8)
for k,row in zip(y,rows):
    stable=int(row[0])<=7
    a.text(1.085,k,row[5].strip(),transform=a.get_yaxis_transform(),color=green if stable else gray,weight='bold' if stable else 'normal',ha='center',va='center')
a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=4)
save(4)

f,(a,b)=panels(2,3.6)
a.set_title('A   Paths across tokens')
a.set(xlim=(-.6,2.55),ylim=(-.4,5.3))
a.axis('off')
for top,label,color in [(4,'Stacked · distinct layers',blue),(1.25,'Cortex · shared updates',orange)]:
    a.text(-.52,top+.67,label,color=color,weight='bold')
    for i in range(3):
        for j in [0,1]:
            t=['Layer 2','Layer 1'][j] if top==4 else ['Read 2–4','Write 1'][j]
            a.text(i,top-j,t,ha='center',va='center',bbox=dict(boxstyle='round,pad=.38',fc='white',ec=color))
            if i<2 and (top==4 or j):
                a.annotate('',(i+.73,top-j),(i+.27,top-j),arrowprops=dict(arrowstyle='->',color=color))
        a.annotate('',(i,top-.26),(i,top-.74),arrowprops=dict(arrowstyle='->',color=color))
for i,name in enumerate(['Token t − 1','Token t','Token t + 1']):a.text(i,-.32,name,ha='center',color=gray)
b.set_title('B   Validation cross-entropy at 1,024 tokens')
v=[3.4198,3.413,3.362,3.2619,3.1867,3.1416]
b.scatter(v,range(6),color=[orange,orange,gray,gray,blue,blue],s=40)
b.set_yticks(range(6),['Cortex','Cortex dense','DP, 1 write','DP, 4 writes','Stacked DP','ModernGPT'])
b.set(xlim=(3.1,3.51),ylim=(5.6,-.6))
for i,val in enumerate(v):b.text(val+.012,i,f'{val:.4f}',va='center')
save(5)

f,(a,b,c)=panels(3,3.55)
a.set_title('A   Extra ticks · fourth hop')
group(a,['v3.3\n4→5','v3.3\n4→6','Pure v2\n3→4','Pure v2\n3→5'],[8,6,68,41],[3010,1171,241,265],'Corrected','Spoiled',3800,'d')
a.set_ylabel('Changes / 13,824 responses')
b.set_title('B   Binding · 83M at 2B tokens')
group(b,['Short statements','Full questions'],[.164,.039],[1.338,.889],'Response s','Bias b',1.7,'.3f')
b.set_ylabel('Median log-probability margin')
c.set_title('C   Transfer controls')
group(c,['Small vs paired\ncycles','Swap vs return\n(witness)'],[60.9375,100],[0,0],'Single condition','Control',128)
c.set_ylabel('Pass rate (%)')
c.set_yticks(range(0,101,20))
save(6)
