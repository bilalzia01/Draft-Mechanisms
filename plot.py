"""Draw the full paper's eight simulation figures from generated results."""
import argparse
import csv
import json
import os
import tempfile
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'draft-mechanisms-mpl'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

COLORS={'mmu':'#1764a0','ordinal':'#27806b','full':'#ba415a','free':'#30343b',
        'nba_2019_2026':'#d48721','nba_2027':'#8b66ad','mlb':'#d48721','nhl':'#d48721'}
LABELS={'mmu':'MMU','ordinal':'Ordinal upper bound','full':'Full-information upper bound',
        'free':'Unconstrained accuracy','nba_2019_2026':'NBA 2019-2026 lottery',
        'nba_2027':'NBA 2027 lottery','mlb':'Simplified MLB lottery','nhl':'Simplified NHL lottery'}
plt.rcParams.update({'font.family':'serif','mathtext.fontset':'dejavuserif','font.size':12,
                     'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})


def read(path):
    result=json.loads(path.read_text())
    if not result.get('complete'):
        raise ValueError(f'Incomplete simulation: {path}')
    return result


def line(ax,x,rows,name,bands):
    y=np.array([r['mean'] for r in rows])
    if bands and all('ci95' in r for r in rows):
        interval=np.array([r['ci95'] for r in rows])
        ax.fill_between(x,interval[:,0],interval[:,1],color=COLORS[name],alpha=.10)
    extra=dict(marker='o',markersize=3.6,markerfacecolor='white',markevery=max(1,len(x)//10),
               zorder=8,path_effects=[pe.Stroke(linewidth=3.5,foreground='white'),pe.Normal()]) if name=='free' else {}
    handle,=ax.plot(x,y,color=COLORS[name],lw=2.5 if name=='mmu' else 2.1,
                   ls=':' if name=='free' else '-',label=LABELS[name],**extra)
    return handle


def comparison(result,bands):
    intro='k' not in result
    single=result['setting']=='single-pick'
    maximum=1 if intro else .5
    fig,ax=plt.subplots(figsize=(10,7.2))
    title=('NBA: introduction comparison' if intro else
           result['league'].upper()+(': single pick' if single else ': full draft'))
    fig.suptitle(title,fontsize=17,y=.975)
    subtitle=(f'{result["n"]} teams; {result["games_per_team"]} games per team' if intro else
              f'{result["n"]} teams; {result["k"]} games per pair ({result["games_per_team"]} per team)')
    ax.set_title(subtitle,fontsize=12,pad=16)
    handles={};values=[]
    for name in ('full','ordinal','mmu'):
        if name not in result['curves']:continue
        rows=result['curves'][name]
        x=np.array([r['kappa'] for r in rows])
        handles[name]=line(ax,x,rows,name,bands)
        values.extend(r['mean'] for r in rows)
    if 'free' in result:
        handles['free']=line(ax,np.linspace(0,maximum,101),[result['free']]*101,'free',False)
        values.append(result['free']['mean'])
    for index,(name,row) in enumerate(result['lotteries'].items()):
        y=row['score']['mean'];cutoff=row['ic']['cutoff'];values.append(y)
        handles[name],=ax.plot([0,min(cutoff,maximum)],[y,y],ls='--',color=COLORS[name],lw=2.1)
        if cutoff<=maximum:
            ax.plot([cutoff,maximum],[y,y],ls='-',color=COLORS[name],lw=2.1)
            ax.plot(cutoff,y,'o',color=COLORS[name],ms=4.5)
            right=not single or cutoff>.4
            ax.annotate(rf'Tanking-proof from $\kappa={cutoff:.4f}$',xy=(cutoff,y),
                        xytext=(-7 if right else 7,-13),textcoords='offset points',
                        ha='right' if right else 'left',va='top',fontsize=9,color=COLORS[name],
                        bbox=dict(facecolor='white',alpha=.95,edgecolor='none',pad=1.5))
        else:
            ax.text(.97,.10,'Lottery is not tanking-proof in this range\n'+
                    rf'Cutoff: $\kappa={cutoff:.4f}$',transform=ax.transAxes,
                    ha='right',fontsize=9,color=COLORS[name])
        if intro:
            gain=100*row['gain_at_cutoff']['mean']
            ax.annotate(f'MMU gain at cutoff: {gain:.1f} pp',xy=(.61,.29-index*.075),
                        xycoords='axes fraction',color=COLORS[name],fontsize=10)
    low,high=min(values),max(values);span=high-low
    ax.set(xlim=(0,maximum),ylim=(0 if single else max(0,low-.08*span-.008),min(1.03,high+.1*span+.015)),
           xlabel=r'Value of a win relative to the first pick, $\kappa$',
           ylabel='Probability of selecting the weakest team' if single else 'Weighted expected draft value (pick 1 = 1)')
    ax.grid(axis='y',alpha=.15)
    order=[name for name in ['mmu','ordinal','full',*result['lotteries'],'free'] if name in handles]
    fig.legend([handles[name] for name in order],[LABELS[name] for name in order],
               ncol=2,loc='lower center',bbox_to_anchor=(.5,.065),frameon=False,
               columnspacing=2.5,handlelength=3.2,fontsize=11)
    fig.text(.5,.027,'Lottery curves: dashed = not tanking-proof; solid = tanking-proof.',ha='center',fontsize=9,color='.3')
    fig.subplots_adjust(left=.13,right=.96,top=.85,bottom=.31)
    return fig


def season_plot(result,bands):
    rows=result['curves'];x=np.array([r['k'] for r in rows])
    fig,ax=plt.subplots(figsize=(10,7.2))
    fig.suptitle('Single-pick accuracy versus games per pair',fontsize=17,y=.975)
    ax.set_title(rf'30 teams; fixed $\kappa={result["kappa"]:.5f}$',fontsize=12,pad=16)
    handles={}
    for name in ('free','full','ordinal','mmu'):
        handles[name]=line(ax,x,[r[name] for r in rows],name,bands)
    for name in rows[0]['lotteries']:
        if any(r['lotteries'][name]['ic']['cutoff']<=result['kappa'] for r in rows):
            raise ValueError('A season-length lottery changed its tanking-proofness status')
        handles[name],=ax.plot(x,[r['lotteries'][name]['score']['mean'] for r in rows],
                              color=COLORS[name],ls='--',lw=2.1)
    ax.set(xlim=(x[0],x[-1] if len(x)>1 else x[0]+1),ylim=(0,1),
           xlabel=r'Games per pair, $k$',ylabel='Probability of selecting the weakest team')
    ax.set_xticks([k for k in [1,3,5,10,15,20] if x[0]<=k<=x[-1]])
    ax.grid(axis='y',alpha=.15)
    order=['mmu','ordinal','full',*rows[0]['lotteries'],'free']
    fig.legend([handles[n] for n in order],[LABELS[n] for n in order],loc='lower center',
               bbox_to_anchor=(.5,.055),ncol=2,frameon=False,fontsize=11,handlelength=3.2)
    fig.text(.5,.022,'Both simplified NBA lotteries are not tanking-proof throughout the displayed range.',ha='center',fontsize=9,color='.3')
    fig.subplots_adjust(left=.13,right=.96,top=.85,bottom=.31)
    return fig


def write_table(path,result):
    rows=[]
    if 'kappa' in result and 'curves' in result and isinstance(result['curves'],list):
        for row in result['curves']:
            for name in ('mmu','ordinal','full','free'):
                rows.append([row['k'],name,row[name]['mean']])
            for name,value in row['lotteries'].items():
                rows.append([row['k'],name,value['score']['mean']])
    else:
        for name,curve in result['curves'].items():
            rows.extend([row['kappa'],name,row['mean']] for row in curve)
        for name,value in result['lotteries'].items():
            rows.append(['constant',name,value['score']['mean']])
        if 'free' in result:
            rows.append(['constant','free',result['free']['mean']])
    with path.open('w',newline='') as handle:
        writer=csv.writer(handle);writer.writerow(['x','series','mean']);writer.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('build/recomputed'))
    parser.add_argument('--output',type=Path,default=Path('build/figures'))
    parser.add_argument('--bands',action='store_true',help='Show approximate pointwise simulation intervals.')
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=True)
    specs=[('mmu-nba-rules-population',args.results/'nba-introduction.json'),
           ('nba-single-pick-kappa',args.results/'nba/single-pick.json'),
           ('single-pick-accuracy-by-k',args.results/'season-length/results.json'),
           ('nba-full-draft-kappa',args.results/'nba/full-draft.json')]
    specs += [(f'{league}-{setting}',args.results/league/f'{setting}.json')
              for league in ('mlb','nhl') for setting in ('single-pick','full-draft')]
    rendered=[]
    with PdfPages(args.output/'all-simulation-figures.pdf') as book:
        for name,path in specs:
            if not path.exists():continue
            result=read(path)
            fig=season_plot(result,args.bands) if name=='single-pick-accuracy-by-k' else comparison(result,args.bands)
            for ext in ('pdf','png','svg'):
                fig.savefig(args.output/(name+'.'+ext),dpi=180)
            book.savefig(fig);plt.close(fig)
            write_table(args.output/(name+'.csv'),result)
            rendered.append(name)
    if not rendered:raise ValueError('No completed results to plot')
    print('Rendered',len(rendered),'figures in',args.output)


if __name__=='__main__':
    main()
