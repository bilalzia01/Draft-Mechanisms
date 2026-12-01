"""League-specific inputs and rank-lottery benchmarks for the balanced model."""
from collections import Counter
from functools import lru_cache
import itertools
import numpy as np
from scipy.optimize import linprog

MLB_WEIGHTS = np.array([16.5,16.5,16.5,13.25,10,7.5,5.5,3.9,2.7,1.8,1.4,1.1,.9,.76,.62,.48,.36,.23])
NHL_WEIGHTS = np.array([185,135,115,95,85,75,65,60,50,35,30,25,20,15,5,5])

def weighted_lottery(weights, draws, n):
    """Exact finite-state probability calculation, evaluated in float64.

    Select `draws` distinct seeds sequentially with fixed relative weights;
    remaining seeds retain their original order. No Monte Carlo lottery noise.
    """
    weights = np.asarray(weights, float); m = len(weights)
    if not 0 <= draws <= m <= n or np.any(weights<=0): raise ValueError('Invalid lottery')
    result = np.zeros((n,n)); states = {0:1.}
    for slot in range(draws):
        nxt = {}
        for mask, prob in states.items():
            available = [i for i in range(m) if not mask & (1<<i)]
            total = weights[available].sum()
            for i in available:
                p=prob*weights[i]/total
                result[i,slot]+=p;key=mask | (1<<i)
                nxt[key]=nxt.get(key,0.)+p
        states=nxt
    for mask,prob in states.items():
        remaining=[i for i in range(m) if not mask & (1<<i)]
        result[remaining,np.arange(draws,m)]+=prob
    result[m:,m:]=np.eye(n-m)
    return result

def nhl_order(first, second):
    """Two NHL draws, ten-slot limit and positions locked by draw one.

    Seeds/positions are zero-based. Official 2025 procedural PDF, pages9–13.
    If seed1 receives pick1 by default it still participates in draw two.
    """
    if first == second or not 0 <= first < 16 or not 0 <= second < 16:
        raise ValueError('Two distinct lottery seeds required')
    locked = {max(0, first-10):first}
    if first >= 11: locked[0]=0
    if second not in locked.values():
        slot=max(1,second-10)
        while slot in locked: slot+=1
        locked[slot]=second
    rest=iter(i for i in range(16) if i not in locked.values())
    return [locked[i] if i in locked else next(rest) for i in range(16)]

@lru_cache(maxsize=1)
def nhl_matrix():
    result=np.zeros((32,32));w=NHL_WEIGHTS
    for a,b in itertools.permutations(range(16),2):
        p=w[a]/w.sum()*w[b]/(w.sum()-w[a])
        result[nhl_order(a,b),np.arange(16)]+=p
    result[16:,16:]=np.eye(16)
    return result

def early_games(games, limit):
    """Keep a game only while BOTH teams have fewer than limit prior games."""
    counts=Counter();selected=[]
    for game in sorted(games,key=lambda g:(g['date'],g['id'])):
        h,a=game['home'],game['away']
        if counts[h]<limit and counts[a]<limit:selected.append(game)
        counts[h]+=1;counts[a]+=1
    return selected

def _witness(n,k,counts,category,t):
    schedule = (np.asarray(k, int) if np.ndim(k) else
                int(k)*(np.ones((n,n), int)-np.eye(n, dtype=int)))
    totals = schedule.sum(axis=1)
    if not np.all(totals == totals[0]):
        raise ValueError('The cutoff calculation requires a regular schedule')
    lower,tied,above,higher=counts;maximum=int(totals[0])
    opponent={-1:(0,t-1),0:(t,t),1:(t+1,t+1),2:(t+2,t+2),3:(t+3,maximum)}[category]
    ranges=[(t,t),opponent]+[(0,t-1)]*lower+[(t,t)]*tied+[(t+1,t+1)]*above+[(t+2,maximum)]*higher
    if any(a<0 or b>maximum or a>b for a,b in ranges):return None
    if not sum(a for a,b in ranges)<=schedule.sum()//2<=sum(b for a,b in ranges):return None
    pairs=list(itertools.combinations(range(n),2));A=np.zeros((n,len(pairs)));offset=np.zeros(n);bounds=[]
    for col,(i,j) in enumerate(pairs):
        A[i,col]=1;A[j,col]=-1;offset[j]+=schedule[i,j]
        bounds.append((0,int(schedule[i,j])-int(i==0 and j==1)))
    lo,hi=np.array(ranges).T
    fit=linprog(np.zeros(len(pairs)),A_ub=np.vstack([A,-A]),b_ub=np.r_[hi-offset,offset-lo],bounds=bounds,method='highs')
    if not fit.success:return None
    x=np.rint(fit.x).astype(int)
    if np.max(abs(x-fit.x))>1e-7:raise AssertionError('Nonintegral network flow')
    X=np.zeros((n,n),int)
    for a,(i,j) in zip(x,pairs):X[i,j]=a;X[j,i]=schedule[i,j]-a
    records=X.sum(axis=1)
    assert np.all(records>=lo) and np.all(records<=hi) and X[1,0]>=1
    return X

def ic_cutoff(seed_values,k):
    """Worst one-game losing gain, with an attaining physical outcome.

    Enumerate every possible ordering/tie transition relative to the changed
    team's record. Search candidates from largest gain down, discarding a
    candidate only after testing physical feasibility at EVERY win total.
    Flow feasibility is integral; probabilities/cutoff are float64, not a
    rational dual certificate. A tolerance of 2e-12 checks attainment.
    """
    q=np.asarray(seed_values,float);n=len(q);cum=np.r_[0,np.cumsum(q)];candidates=[]
    for lower in range(n-1):
        for tied in range(n-1-lower):
            for above in range(n-1-lower-tied):
                higher=n-2-lower-tied-above
                for d in (-1,0,1,2,3):
                    start=lower+int(d<0);size=1+tied+int(d==0)
                    start2=lower+tied+int(d<=1);size2=1+above+int(d==2)
                    gain=(cum[start+size]-cum[start])/size-(cum[start2+size2]-cum[start2])/size2
                    candidates.append((float(gain),(lower,tied,above,higher),d))
    candidates.sort(reverse=True,key=lambda c:c[0])
    maximum=int(np.asarray(k).sum(axis=1)[0]) if np.ndim(k) else k*(n-1)
    # Middle records are most often feasible; this ordering changes speed only.
    records_to_try=sorted(range(maximum),key=lambda t:abs(t-maximum/2))
    rejected=0
    for gain,counts,d in candidates:
        for t in records_to_try:
            X=_witness(n,k,counts,d,t)
            if X is None:continue
            before=X.sum(1);after=before.copy();after[0]+=1;after[1]-=1
            def val(w):
                start=np.sum(w<w[0]);size=np.sum(w==w[0]);return q[start:start+size].mean()
            actual=val(before)-val(after)
            if abs(gain-actual)>2e-12:raise AssertionError('IC witness mismatch')
            return {'cutoff':max(0.,gain),'unrestricted_rank_upper_bound':candidates[0][0],
                    'rejected_larger_candidates':rejected,'records_loss':before.tolist(),'records_win':after.tolist(),
                    'head_to_head_loss':X.tolist(),'draft_gain_from_loss':float(actual),
                    'scope':'Fixed rank approximation with tied-slot averaging; float64 cutoff with integral physical witness, not actual multi-season league rules.'}
        rejected+=1
    raise AssertionError('No feasible transition')

@lru_cache(maxsize=1)
def nba_2019_matrix():
    """Fixed untied lottery seeds: draw four; remaining picks in seed order."""
    weights=np.array([140,140,140,125,105,90,75,60,45,30,20,15,10,5],float)
    result=np.zeros((30,30))
    for chosen in itertools.permutations(range(14),4):
        probability=1.;remaining=weights.sum()
        for i in chosen:
            probability*=weights[i]/remaining;remaining-=weights[i]
        order=list(chosen)+[i for i in range(14) if i not in chosen]
        result[order,np.arange(14)]+=probability
    result[14:,14:]=np.eye(16)
    return result


@lru_cache(maxsize=1)
def nba_2027_matrix():
    """3-2-1 class DP, no history restrictions, relegated-team pick-12 floor.

    Whole-league rank proxy: 3 relegated, 7 other non-Play-In, 4 lower
    Play-In, 2 upper Play-In losers. It does not simulate conferences.
    """
    counts=(3,7,4,2);weights=np.array([2,3,2,1])
    states={counts:1.};category=np.zeros((4,16))
    for position in range(16):
        nxt={}
        for remaining,prob in states.items():
            masses=np.array(remaining)*weights
            if remaining[0]>0 and remaining[0]==12-position:
                masses[:]=0;masses[0]=1
            for j in range(4):
                if masses[j]==0:continue
                p=prob*masses[j]/masses.sum()
                category[j,position]+=p
                after=list(remaining);after[j]-=1;after=tuple(after)
                nxt[after]=nxt.get(after,0.)+p
        states=nxt
    result=np.zeros((30,30));start=0
    for j,count in enumerate(counts):
        result[start:start+count,:16]=category[j]/count;start+=count
    result[16:,16:]=np.eye(14)
    return result



def matrices(league):
    if league == 'nba':
        return {'nba_2019_2026': nba_2019_matrix(), 'nba_2027': nba_2027_matrix()}
    if league == 'mlb':
        return {'mlb': weighted_lottery(MLB_WEIGHTS, 6, 30)}
    if league == 'nhl':
        return {'nhl': nhl_matrix()}
    raise ValueError(league)


def pick_values(league):
    import csv
    from pathlib import Path
    with (Path(__file__).resolve().parent/'data/pick-values.csv').open() as handle:
        rows = [r for r in csv.DictReader(handle) if r['league'] == league]
    rows.sort(key=lambda r: int(r['pick']))
    return np.array([float(r['normalized_value']) for r in rows])
