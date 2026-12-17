"""Inspect archived five-city heads and material shares. No simulator required."""
import csv
import json
from pathlib import Path
import struct
import tarfile

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D


ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / 'archive/water_a1'
PREFIX = ROOT / 'results/GENFP_WATER_A1_V2_2026-12-13'
COLORS = {'W1': '#687b8e', 'M': '#af6305', 'E24': '#006e6c'}
RED, BLUE, INK = '#be3643', '#295bb5', '#172f42'


def load():
    cases, matches = {}, 0
    with tarfile.open(ARCHIVE/'A1_V2_TRAJECTORIES.tar.gz') as current, tarfile.open(ARCHIVE/'A1_TRAJECTORIES.tar.gz') as previous:
        seal = json.load(current.extractfile('sealed.json'))
        for city in seal['cities']:
            case = json.load(current.extractfile(f'out/{city}_cpu.json'))
            old = json.load(previous.extractfile(f'out/{city}.json'))['runs']
            assert case['history'] == [r for r in old if r['method'] in ('np','fsnet','unit','fixed')]
            for r in case['runs']:
                if r['method'] != 'W1':
                    continue
                ref, = [o for o in old if o['method']=='probe' and o['seed']==r['seed']]
                for a,b in zip(r['path'],ref['path'],strict=True):
                    for key, value in b.items():
                        if key in ('service','t'):
                            assert a[key]==value
                            continue
                        x,y = (a[key],value) if key=='material' else ([a[key]],[value])
                        assert struct.pack(f'!{len(x)}d',*x) == struct.pack(f'!{len(x)}d',*y)
                        matches += len(x)
            cases[city] = case
    print(matches, 'FP64 entries match the previous archive bit for bit')
    return cases


def incident(case, edges, nodes, focus):
    rows = []
    for i, (a,b) in enumerate(edges):
        if focus not in (a,b):
            continue
        j = a+b-focus
        for r in case['runs']+case['history']:
            for p in r['path']:
                h = p.get('head')
                rows.append(dict(city=case['city'], node_id=nodes[focus]['node_id'], neighbor=nodes[j]['node_id'],
                                 edge_index=i, method=r['method'], seed=r['seed'], t=p['t'],
                                 share_pct=100*p['material'][i], node_head_m=h[focus] if h else None,
                                 neighbor_head_m=h[j] if h else None, drop_to_node_m=h[j]-h[focus] if h else None,
                                 margin_m=h[focus]-nodes[focus]['required_m'] if h else None))
    return rows


def plot_city(ax, case, nodes, edges, focus, counts):
    xy = [n['xy'] for n in nodes]
    ax.add_collection(LineCollection([[xy[i],xy[j]] for i,j in edges], colors='#afbdc9', linewidths=1.1))
    ax.scatter(*zip(*xy), s=7, color='#8799a8', zorder=2)
    for n,point,count in zip(nodes,xy,counts,strict=True):
        if n['reservoir']:
            ax.scatter(*point, marker='s', s=52, c=BLUE, edgecolor='white', zorder=4)
        if count:
            ax.scatter(*point, s=90 if count==2 else 42, facecolor=RED if count==2 else 'white',
                       edgecolor='white' if count==2 else RED, linewidth=1.6, zorder=3+count)
    offset={'modena': (-27,-15), 'pescara': (24,19), 'hanoi': (-2,-19)}[case['city']]
    ax.annotate('#'+nodes[focus]['node_id'], xy[focus], xytext=offset, textcoords='offset points',
                ha='center', va='center', color=RED, fontsize=11, weight='bold', zorder=6,
                arrowprops=dict(arrowstyle='-', color=RED, lw=1, shrinkB=5),
                bbox=dict(fc='white',ec='none',alpha=.85,pad=1))
    ax.set_aspect('equal', adjustable='datalim')
    ax.margins(.10)
    ax.axis('off')


def main():
    cases = load()
    mpl.rcParams.update({'font.family':'DejaVu Sans', 'font.size':10, 'text.color':INK,
                         'axes.labelcolor':INK, 'xtick.color':INK,'ytick.color':INK})
    fig, axs = plt.subplots(3, 3, figsize=(13.4,9.3), gridspec_kw={'height_ratios':[1.32,1,.85]})
    fig.subplots_adjust(left=.078, right=.977, top=.835, bottom=.093, hspace=.32, wspace=.23)
    fig.text(.035,.952,'Where does service fall short?', fontsize=20, weight='bold')
    fig.text(.035,.913,'A1-v2   /   Nominal operation   /   Both E24 seeds miss the same critical user in each network.',fontsize=12)
    rows = []
    for col, name in enumerate(('modena','pescara','hanoi')):
        case = cases[name]
        nodes,edges = case['network']['nodes'],case['network']['edges']
        runs = [r for r in case['runs'] if r['method']=='E24']
        gaps = [[n['required_m']-v if not n['reservoir'] else -float('inf')
                 for n,v in zip(nodes,r['path'][-1]['head'],strict=True)] for r in runs]
        focus, = {g.index(max(g)) for g in gaps}
        counts = [sum(v>1e-4 for v in pair) for pair in zip(*gaps)]
        assert counts[focus]==2
        rows.extend(incident(case,edges,nodes,focus))
        geo, deficit, signal = axs[:,col]
        plot_city(geo,case,nodes,edges,focus,counts)
        geo.set_title(f'{name.capitalize()}   /   {len(edges)} pipes', weight='bold', color=INK, fontsize=13, pad=8)
        for r in case['runs']:
            style = dict(color=COLORS[r['method']],ls='--' if r['seed'] else '-',lw=2 if r['method']=='E24' else 1.55)
            deficit.plot(range(1,16),[p['nom_max_deficit'] for p in r['path'][1:]],**style)
            if r['method']=='E24':
                signal.plot(range(1,15),[p['g'][1] for p in r['path'][1:15]],**style)
                signal.plot([15],[r['path'][15]['g'][1]],marker='o' if not r['seed'] else '^',
                            mfc='white',mec=COLORS['E24'],ms=6)
        deficit.set_yscale('log')
        deficit.set_ylim(.02,100)
        deficit.set_yticks([.1,1,10,100],['0.1','1','10','100'])
        signal.set_ylim(-1.05,.05)
        signal.set_yticks([-1,-.75,-.5,-.25,0])
        for ax in (signal, deficit):
            ax.set_axisbelow(True)
            ax.grid(axis='y',color='#dce5e9',linewidth=.8)
            ax.spines[:].set_visible(False)
            ax.set_xlim(.85,15.35)
            ax.set_xticks([1,5,10,15],['T1','T5','T10','T15'])
            ax.tick_params(which='both',length=0,pad=5)
    axs[1,0].set_ylabel('Max deficit (m, log scale)',labelpad=10)
    axs[2,0].set_ylabel('E24 critical margin signal',labelpad=10)
    keys = [Line2D([],[],marker=m,ls='',ms=7,mfc=c,mec=ec,label=label) for m,c,ec,label in
            [('s',BLUE,BLUE,'Reservoir'),('o',RED,RED,'Below at T15, both E24 seeds'),('o','white',RED,'One seed')]]
    keys += [Line2D([],[],lw=2,color=c,label=m) for m,c in COLORS.items()]
    keys += [Line2D([],[],ls=ls,color=INK,label=label) for ls,label in [('-','Seed 0'),('--','Seed 1')]]
    fig.legend(handles=keys,loc='upper center',bbox_to_anchor=(.5,.906),frameon=False,ncol=8,columnspacing=1.5)
    fig.text(.078,.023,'Source: EPANET coordinates and frozen A1-v2 trajectories. The critical signal is negative under pressure deficit. Open markers at T15 are post-delivery readings.',fontsize=9,color='#485c6c')
    fig.savefig(str(PREFIX)+'_MAP.png',dpi=155)
    with Path(str(PREFIX)+'_INCIDENT.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
