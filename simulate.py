"""Reproduce the numerical comparisons in From Ranks to Records."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.special import expit
from bounds import pattern_masks, pattern_levels, donor_values, coordinate_bounds, weighted_bound
from calibrate import calibrate_league
from lotteries import matrices, pick_values, ic_cutoff
from mechanisms import mmu_sorted, tie_values

ROOT = Path(__file__).resolve().parent
PRIMARY_KAPPA = 197304 / 4242386
SETTINGS = {'nba': (30, 3, 2026092903), 'mlb': (30, 6, 2026112511),
            'nhl': (32, 3, 2026112512)}
def schedule_template() -> np.ndarray:
    schedule = np.zeros((30, 30), dtype=np.int16)
    for i in range(30):
        conference_i, within_i = divmod(i, 15)
        division_i, slot_i = divmod(within_i, 5)
        for j in range(i + 1, 30):
            conference_j, within_j = divmod(j, 15)
            division_j, slot_j = divmod(within_j, 5)
            if conference_i != conference_j:
                meetings = 2
            elif division_i == division_j:
                meetings = 4
            else:
                difference = (slot_j - slot_i) % 5 if division_i < division_j else (slot_i - slot_j) % 5
                meetings = 4 if difference in (0, 1, 2) else 3
            schedule[i, j] = schedule[j, i] = meetings
    return schedule


def sample_records(log_strengths, schedule, seed):
    logs, schedule = (np.asarray(log_strengths), np.asarray(schedule))
    if logs.ndim != 2 or schedule.shape != (logs.shape[1], logs.shape[1]) or (not np.all(np.isfinite(logs))) or np.any(schedule < 0) or np.any(schedule != schedule.astype(int)) or np.any(np.diag(schedule)) or np.any(schedule != schedule.T):
        raise ValueError('invalid strengths or schedule')
    rng = np.random.default_rng(seed)
    records = np.zeros(logs.shape, dtype=np.int16)
    for i in range(logs.shape[1]):
        for j in range(i + 1, logs.shape[1]):
            meetings = int(schedule[i, j])
            wins = rng.binomial(meetings, expit(logs[:, i] - logs[:, j])).astype(np.int16)
            records[:, i] += wins
            records[:, j] += meetings - wins
    return records


def estimate(values):
    values = np.asarray(values, float)
    mean = float(values.mean())
    se = float(values.std(ddof=1)/np.sqrt(len(values)))
    return {'mean': mean, 'se': se, 'ci95': [mean-1.96*se, mean+1.96*se]}


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2)+'\n')
    temporary.replace(path)


def kappa_grid(league, setting, quick=False):
    if quick:
        return np.array([0, .005, .01, .02, .05, .1, .2, .5])
    if league == 'nba' and setting == 'single-pick':
        base = np.r_[0, 1e-5, 2e-5, 5e-5, .0001, .0002, .0005, .001, .005,
                     np.linspace(0, .2, 101), np.arange(.21, .501, .01), 1/3,
                     16/135, 221/3256, .5]
    elif league == 'nba':
        base = np.r_[np.linspace(0, .2, 101), .0001, .0002, .0005, .001,
                     .003, .005, .007, .009, .04451203, .04650779,
                     np.arange(.21, .501, .01), .5]
    else:
        base = np.r_[np.linspace(0, .1, 101), np.arange(.105, .251, .005),
                     np.arange(.275, .501, .025)]
    return np.unique(np.round(base, 14))


def ordinal_grid(base, virtual):
    """Include the single-pick allocation's exact piecewise-linear knots."""
    denominators = (virtual[:, 1:]*np.arange(1, virtual.shape[1])
                    - np.cumsum(virtual, axis=1)[:, :-1])
    positive = np.unique(denominators[denominators > 0])
    knots = 1/positive
    return np.unique(np.r_[base, knots[knots <= max(base)]])


def league_draws(league, calibration, draws, bound_draws, output):
    n, k, seed = SETTINGS[league]
    folder = output/league
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder/'records.npy').exists():
        rng = np.random.default_rng(seed)
        logs = rng.normal(0, calibration['tau'], (draws, n))
        if league == 'nba':
            schedule = k*(np.ones((n,n), int)-np.eye(n, dtype=int))
            records = sample_records(logs, schedule, seed+1)
        else:
            records = np.zeros((draws,n), np.int16)
            for i in range(n):
                for j in range(i+1,n):
                    wins = rng.binomial(k, expit(logs[:,i]-logs[:,j]))
                    records[:,i] += wins
                    records[:,j] += k-wins
        np.save(folder/'log-strengths.npy', logs)
        np.save(folder/'records.npy', records)
    logs = np.load(folder/'log-strengths.npy', mmap_mode='r')
    records = np.load(folder/'records.npy', mmap_mode='r')
    if logs.shape != (draws,n) or records.shape != logs.shape:
        raise ValueError('Cached draws have incompatible dimensions')
    donor_path = folder/'bound-log-strengths.npy'
    if not donor_path.exists():
        offset = 3 if league == 'nba' else 100
        donor_logs = np.sort(np.random.default_rng(seed+offset).normal(
            0, calibration['tau'], (bound_draws,n)), axis=1)
        np.save(donor_path, donor_logs)
    return logs, records, np.load(donor_path, mmap_mode='r')


def ordinal_records(records, k, path, unit_sources=None):
    if path.exists():
        with np.load(path) as data:
            return data['levels'][data['inverse']]
    _, masks, inverse = pattern_masks(records)
    levels, report = pattern_levels(masks, records.shape[1], k,
                                    {} if unit_sources is None else unit_sources)
    np.savez_compressed(path, masks=masks, levels=levels, inverse=inverse)
    print('Ordinal geometry:', report, flush=True)
    return levels[inverse]


def capped_bound(values, free):
    donor = estimate(values)
    band = [min(donor['mean']+sign*2.2414*donor['se'],
                free['mean']+sign*2.2414*free['se']) for sign in (-1,1)]
    return {'mean': min(donor['mean'], free['mean']), 'ci95': band, 'donor': donor}


def bound_profiles(logs, values, b, k, grid, folder, single):
    folder.mkdir(parents=True, exist_ok=True)
    pieces = []
    for start in range(0, len(logs), 128):
        stop = min(start+128, len(logs))
        path = folder/f'{start:05d}-{stop:05d}.npy'
        if path.exists():
            piece = np.load(path)
        else:
            batch = np.asarray(logs[start:stop])
            piece = (donor_values(batch, k, grid) if single else
                     weighted_bound(coordinate_bounds(batch, values, k, grid), values, b))
            np.save(path, piece)
        if piece.shape != (stop-start, len(grid)):
            raise ValueError('Cached bound chunk has incompatible dimensions')
        pieces.append(piece)
        if start % 1024 == 0:
            print(folder.name, f'{stop}/{len(logs)} profiles', flush=True)
    return np.concatenate(pieces)


def balanced_comparison(league, setting, calibration, logs, records, donors, output, quick):
    destination = output/league/f'{setting}.json'
    if destination.exists() and json.loads(destination.read_text()).get('complete'):
        return
    n,k,seed = SETTINGS[league]
    single = setting == 'single-pick'
    v = np.r_[1.,np.zeros(n-1)] if single else pick_values(league)
    b = v.copy() if single else np.exp(-np.arange(n)/5)
    b /= b.sum()
    grid = kappa_grid(league, setting, quick)
    order = np.argsort(records, axis=1, kind='stable')
    ordered = np.take_along_axis(records, order, axis=1)
    true_ranks = np.argsort(np.argsort(logs, axis=1), axis=1)
    weights = b[np.take_along_axis(true_ranks, order, axis=1)]
    virtual = ordinal_records(records, k, output/league/'ordinal-geometry.npz')
    if not np.array_equal(np.diff(virtual, axis=1)==0, np.diff(ordered, axis=1)==0):
        raise AssertionError('Ordinal calculation changed a tie')
    free_allocation = tie_values(ordered,v)
    score = lambda u: estimate(np.sum(u*weights, axis=1))
    result = {'league':league, 'setting':setting, 'n':n, 'k':k,
              'games_per_team':k*(n-1), 'draws':len(logs), 'bound_draws':len(donors),
              'calibration':calibration, 'v':v.tolist(), 'b':b.tolist(),
              'free':score(free_allocation), 'lotteries':{},
              'curves':{'mmu':[], 'ordinal':[], 'full':[]},
              'scope':'Balanced neutral binary-win seasons; fixed league-rank lottery approximations.',
              'uncertainty':'Pointwise simulation error conditional on calibration and pick values.'}
    for name,matrix in matrices(league).items():
        q = matrix@v
        cutoff = ic_cutoff(q,k)
        result['lotteries'][name] = {'score':score(tie_values(ordered,q)), 'ic':cutoff,
                                     'seed_expected_values':q.tolist()}
        print(league, setting, name, 'tanking-proofness cutoff', cutoff['cutoff'], flush=True)
    saturation = {}
    for name, levels in [('mmu',ordered),('ordinal',virtual)]:
        gaps = np.diff(levels, axis=1)
        drops = -np.diff(free_allocation, axis=1)
        saturation[name] = float(np.max(np.divide(drops,gaps,out=np.zeros_like(drops),where=gaps>0)))
    result['sample_saturation'] = saturation
    if destination.exists():
        previous = json.loads(destination.read_text())
        result['curves'] = previous['curves']
    for name,levels in [('mmu',ordered),('ordinal',virtual)]:
        curve_grid = (ordinal_grid(grid,virtual) if league=='nba' and single
                      and name=='ordinal' and not quick else grid)
        for index,kap in enumerate(curve_grid):
            if index < len(result['curves'][name]):
                continue
            allocation = free_allocation if kap >= saturation[name] else mmu_sorted(levels,v,float(kap))
            error = float(np.max(abs(allocation.sum(1)-v.sum())))
            if error > 1e-10:
                raise AssertionError('MMU allocation lost draft value')
            result['curves'][name].append({'kappa':float(kap), **score(allocation)})
            if index%20 == 0:
                save(destination,result)
                print(league,setting,name,index+1,'/',len(curve_grid),flush=True)
    save(destination,result)
    profiles = bound_profiles(donors,v,b,k,grid,output/league/(setting+'-bound-chunks'),single)
    result['curves']['full'] = [dict(kappa=float(kap), **capped_bound(profiles[:,j], result['free']))
                               for j,kap in enumerate(grid)]
    result['complete'] = True
    save(destination,result)


def introduction(calibration, logs, output, quick):
    path = output/'nba-introduction.json'
    if path.exists() and json.loads(path.read_text()).get('complete'):
        return
    records = sample_records(logs, schedule_template(), SETTINGS['nba'][2]+2)
    weakest = np.argmin(logs,axis=1)
    ordered = np.sort(records,axis=1)
    position = np.sum(records < records[np.arange(len(records)),weakest,None],axis=1)
    result = {'league':'nba', 'setting':'single-pick', 'n':30, 'games_per_team':82,
              'draws':len(logs), 'calibration':calibration,
              'curves':{'mmu':[]}, 'lotteries':{},
              'scope':'Introduction only: fixed 82-game schedule approximation, two to four games per pair.'}
    for name,matrix in matrices('nba').items():
        q=matrix[:,0]
        cutoff=ic_cutoff(q,schedule_template())
        # The largest unrestricted rank change can violate the total season
        # budget. Check the established feasible 82-game cutoffs instead.
        expected = {'nba_2019_2026':16/135, 'nba_2027':221/3256}[name]
        if abs(cutoff['cutoff']-expected) > 2e-12:
            raise AssertionError('Introduction cutoff changed from its exact reference')
        kap=cutoff['cutoff']
        scores=rank_scores(records,weakest,q)
        gain=target_scores(ordered,position,kap)-scores
        result['lotteries'][name]={'score':estimate(scores),'ic':cutoff,
                                  'gain_at_cutoff':estimate(gain)}
    grid=np.unique(np.r_[kappa_grid('nba','single-pick',quick),
                         np.arange(.51,1.001,.01),
                         [r['ic']['cutoff'] for r in result['lotteries'].values()]])
    for kap in grid:
        result['curves']['mmu'].append(dict(kappa=float(kap), **estimate(target_scores(ordered,position,kap))))
    result['complete']=True
    save(path,result)


def season_length(calibration, logs, donors, output, max_k):
    folder=output/'season-length'; folder.mkdir(parents=True,exist_ok=True)
    path=folder/'results.json'
    if path.exists() and json.loads(path.read_text()).get('complete'):
        return
    record_path=folder/'nested-records.npy'
    records=(np.load(record_path,mmap_mode='r') if record_path.exists() else
             nested_records(logs,max_k,SETTINGS['nba'][2]+1,2026112507,record_path))
    weakest=np.argmin(logs,axis=1)
    kappas=np.array([PRIMARY_KAPPA,197304/4432599,.05])
    result={'n':30,'draws':len(logs),'bound_draws':len(donors),'kappa':PRIMARY_KAPPA,
            'kappa_exact':'98652/2121193','calibration':calibration,'curves':[]}
    if path.exists():result=json.loads(path.read_text())
    sources={}
    for k in range(1,max_k+1):
        if k<=len(result['curves']):continue
        w=records[k-1]; ordered=np.sort(w,axis=1)
        virtual=ordinal_records(w,k,folder/f'ordinal-k-{k:02d}.npz',sources)
        pos=np.sum(w < w[np.arange(len(w)),weakest,None],axis=1)
        free=estimate(tie_values(ordered,np.r_[1.,np.zeros(29)])[np.arange(len(w)),pos])
        row={'k':k,'free':free,'lotteries':{},'sensitivity':[]}
        for name,matrix in matrices('nba').items():
            q=matrix[:,0];cutoff=ic_cutoff(q,k)
            row['lotteries'][name]={'score':estimate(rank_scores(w,weakest,q)), 'ic':cutoff}
        profiles=bound_profiles(donors,np.r_[1.,np.zeros(29)],np.r_[1.,np.zeros(29)],
                                k,kappas,folder/f'bound-k-{k:02d}',True)
        for j,kap in enumerate(kappas):
            row['sensitivity'].append({'kappa':float(kap),
                'mmu':estimate(target_scores(ordered,pos,kap)),
                'ordinal':estimate(target_scores(virtual,pos,kap)),
                'full':capped_bound(profiles[:,j],free)})
        row.update({name:row['sensitivity'][0][name] for name in ('mmu','ordinal','full')})
        result['curves'].append(row);save(path,result)
        print('Season length',k,'complete',flush=True)
    result['complete']=True;save(path,result)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('build/recomputed'))
    parser.add_argument('--calibration',type=Path)
    parser.add_argument('--only',choices=['all','nba','mlb','nhl','intro','length'],default='all')
    parser.add_argument('--draws',type=int,default=300000)
    parser.add_argument('--bound-draws','--h2h-draws',dest='bound_draws',type=int,default=10000)
    parser.add_argument('--max-k',type=int,default=20)
    parser.add_argument('--quick',action='store_true',help='Use 2,000 seasons, 32 bound profiles and a sparse kappa grid.')
    args=parser.parse_args()
    if args.quick:args.draws,args.bound_draws=2000,32
    if args.draws<2 or args.bound_draws<2 or not 1<=args.max_k<=20:
        parser.error('At least two draws and 1 <= max-k <= 20 are required')
    args.output.mkdir(parents=True,exist_ok=True)
    inputs={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(ROOT.glob('*.py'))+sorted(ROOT.glob('*.c'))+sorted((ROOT/'data').glob('*')) if p.is_file()}
    settings={'draws':args.draws,'bound_draws':args.bound_draws,'max_k':args.max_k,
              'quick':args.quick,'inputs':inputs}
    if args.calibration:settings['calibration_sha256']=hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    manifest=args.output/'run-settings.json'
    if manifest.exists() and json.loads(manifest.read_text())!=settings:
        raise ValueError('Use a fresh output directory after changing code, inputs or run settings')
    save(manifest,settings)
    cpath=args.output/'calibration.json'
    calibration=json.loads(args.calibration.read_text()) if args.calibration else (
        json.loads(cpath.read_text()) if cpath.exists() else {})
    leagues=('nba','mlb','nhl') if args.only=='all' else (('nba',) if args.only in ('intro','length') else (args.only,))
    for league in leagues:
        if league not in calibration:
            print('Fitting',league,flush=True)
            calibration[league]=calibrate_league(league)
            save(cpath,calibration)
        logs,records,donors=league_draws(league,calibration[league],args.draws,args.bound_draws,args.output)
        if args.only in ('all',league):
            for setting in ('single-pick','full-draft'):
                balanced_comparison(league,setting,calibration[league],logs,records,donors,args.output,args.quick)
        if league=='nba':
            if args.only in ('all','intro'):introduction(calibration[league],logs,args.output,args.quick)
            if args.only in ('all','length'):season_length(calibration[league],logs,donors,args.output,args.max_k)
    save(cpath,calibration)
    print('Finished',args.only,'in',args.output,flush=True)


def target_scores(ordered,positions,kappa):
    ordered=np.asarray(ordered,float)
    # A common shift in win totals has no effect on a single-pick lottery.
    shifted=ordered-ordered[:,:1]
    levels=np.min((1+kappa*np.cumsum(shifted,axis=1))/np.arange(1,ordered.shape[1]+1),axis=1)
    return np.maximum(levels-kappa*shifted[np.arange(len(ordered)),positions],0)


def rank_scores(records,targets,seed_values):
    target=records[np.arange(len(records)),targets]
    start=(records<target[:,None]).sum(axis=1)
    size=(records==target[:,None]).sum(axis=1)
    cum=np.r_[0,np.cumsum(seed_values)]
    return (cum[start+size]-cum[start])/size

def nested_records(logs, max_k, base_seed, extra_seed, destination=None):
    """Nest seasons while exactly reproducing the saved three-game sampler.

    Conditional on each pair's original three-game binomial count, sample a
    uniformly ordered first and second game. Append independent games after
    game three. Every k marginal is the correct balanced season distribution.
    """
    logs = np.asarray(logs)
    draws, n = logs.shape
    shape = (max_k, draws, n)
    records = (np.zeros(shape, dtype=np.int16) if destination is None else
               np.lib.format.open_memmap(destination, mode='w+', dtype=np.int16, shape=shape))
    records[:] = 0
    anchor = np.random.default_rng(base_seed)
    extra = np.random.default_rng(extra_seed)
    for i in range(n):
        for j in range(i + 1, n):
            p = expit(logs[:, i] - logs[:, j])
            three = anchor.binomial(3, p).astype(np.int16)
            first = (extra.random(draws) < three / 3).astype(np.int16)
            second = first + (extra.random(draws) < (three - first) / 2)
            count = three.copy()
            for k in range(1, max_k + 1):
                if k == 1:
                    wins = first
                elif k == 2:
                    wins = second
                elif k == 3:
                    wins = three
                else:
                    count += extra.random(draws) < p
                    wins = count
                records[k - 1, :, i] += wins
                records[k - 1, :, j] += k - wins
        if destination is not None and i % 5 == 0:
            print(f'Nested season generation: team {i + 1}/{n}', flush=True)
    if destination is not None:
        records.flush()
    return records


if __name__=='__main__':
    main()

