"""Independent rational replay. Run with the R146 and R145 run directories, in that order."""
import sys, csv, json, hashlib
from collections import defaultdict, Counter
from itertools import combinations as choose
from math import comb
from fractions import Fraction as Q
from pathlib import Path
assert __debug__
root, prev = map(Path,sys.argv[1:])
src=Path(__file__).resolve().parent
def load(p): return json.loads(p.read_bytes())
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(x): return json.loads(json.dumps(x,default=str))
def rows(file):
    with (root/(file+'.csv')).open(newline='') as f:
        yield from csv.DictReader(f)
def check(row,**kw):
    assert row.keys()==kw.keys(), (row.keys()^kw.keys())
    for k,v in kw.items():
        expected=norm(v)
        found=json.loads(row[k]) if isinstance(expected,(list,dict)) else row[k]
        if isinstance(expected,int):found=int(found)
        assert found==expected,(k,found,expected,row.get('pool'))
frozen=load(src/'frozen.json')
assert sha(src/'frozen.json')=='179636676be1386d3b3a44209777f5eb56216488da81644a4e2a44cf7f56a86f'
assert all(sha(src/f)==h for f,h in frozen.items())
result=load(root/'results.json')
receipt=load(root/'status.json')
job=load(root/'job.json')
assert receipt['state']=='completed' and receipt['return_code']==0 and receipt['round']==job['round']=='round-146'
assert receipt['identity']=='8890443' and receipt['pid']==15783
assert receipt['started_at_utc']==job['launch_mark_utc']=='2026-12-12T23:59:08+00:00'
assert receipt['program']==job['program'] and Path(receipt['program']).name=='column_design.py' and job['args']==[]
assert sha(root/'results.json')==receipt['result_sha256']=='246b45a11605890cbd3a35458f830b5b00eb00a3db4c18744e00a0a3b99c5678'
assert result['program_sha256']==frozen['column_design.py']
proof=result['proof_files_sha256']
assert len(proof)==18 and all(sha(root/f)==h for f,h in proof.items())
assert all(sha(root/f)==sha(src/f) for f in set(frozen).intersection(proof)|{'frozen.json'})
assert load(root/'checkpoint.json')==dict(phase='complete',sha256={f:h for f,h in proof.items() if f!='checkpoint.json'})
cfg=load(root/'design.json')
assert sha(prev/'verification.json')==cfg['previous_verification_sha256']
assert sha(prev/'results.json')==load(prev/'verification.json')['result_sha256']==cfg['previous_result_sha256']
assert result['physical_measurements']==0 and result['elapsed_seconds']<cfg['time_limit_seconds']==120
assert result['status']=='completed_pending_review' and result['scope_controls']==2 and result['large_controls']==1
m,X,L,eps=[Q(cfg['geometry'][key]) for key in ['m','X','L','epsilon']]
assert 0<m<=1 and X*X*(1+m*m)==L*L and 2*eps/(m*X)**2==Q(load(root/'exposure.json')['radius_unit'])==Q(2,9)
assert cfg['k']==[0,1,2,3] and cfg['u']==[0,'1/2',1] and not cfg['physical_validation']
assert (root/'run.log').read_text().splitlines()==[f'{phase} {i}' for i,phase in enumerate(['sealed','controls','even8','even10','odd11','holes','asym','offset','large'],6)]+['complete 17']
stats=Counter()
counts=Counter()
half=Q(1,2)
def mask(S):return sum(2**i for i in S)
def axes(spec):
    if 'nodes' in spec:return tuple(map(Q,spec['nodes']))
    n=spec['intervals']
    return tuple(Q(2*i,n)-1 for i in range(n+1) if i not in spec.get('remove',[]))
# Infer the three coefficients from the interpolated middle residual, not the production weights.
def quad(x,w,t):
    l,i,h=t
    a,b,c=x[l],x[i],x[h]
    bridge=(b-a)/(c-a)
    C=((1-bridge)*w[l]+bridge*w[h]+w[i])/((b-a)*(c-b))
    slope=(w[l]-(-w[i]))/(a-b)-C*(a+b)
    intercept=-w[i]-b*(C*b+slope)
    assert all(intercept+x[j]*(slope+C*x[j])==sg*w[j] for j,sg in zip(t,[1,-1,1]))
    return C,intercept,slope
def angles(x,u,box=Q(1)):
    w=[box+u*abs(v)**3 for v in x]
    return w,{t:quad(x,w,t) for t in choose(range(len(x)),3)}
def controls():
    ct=load(root/'controls.json')
    one,two=cfg['controls']
    x=axes(one)
    w,T=angles(x,Q(16))
    C,t=min((v[0],t) for t,v in T.items())
    _,a,b=T[t]
    assert all(abs(C*z*z+a+b*z)<=wi for z,wi in zip(x,w))
    assert ct['excess_variation']==norm(dict(best=(C,t),extremes=min((T[0,i,4][0],i) for i in (1,2,3))))
    assert C==16 and t==(1,2,3) and ct['excess_variation']['extremes']==['18',2]
    x=axes(two)
    assert two['axial_T']==0 and two['u']==1
    y=ct['quadratic_axis']
    sol={}
    for name,box,u in [('axis',half,0),('edge',half,1),('joint',Q(1),1)]:
        w,T=angles(x,u,box)
        t=min(T,key=lambda t:T[t][0])
        C,a,b=sol[name]=T[t]
        assert all(abs(C*z*z+a+b*z)<=wi for z,wi in zip(x,w))
        assert y[name]==norm(dict(triple=t,value=C,intercept=a,slope=b))
    D,p,q=sol['axis']
    B,a,b=sol['edge']
    assert B+D==Q(y['separate'])==Q(1427,315)<sol['joint'][0]==Q(953,210)
    assert len(y['raw'])==4
    for z,row in zip(x,y['raw']):
        zz,g,d,center,edge=map(Q,row)
        assert zz==z and abs(d)<=abs(z) and g==-D*z*z and center==g-p-q*z
        assert edge==g+(B+D+d)*z*z+a+b*z and max(abs(center),abs(edge))<=half
        assert d*z*z==min(half,max(-half,B*z*z+a+b*z))-(B*z*z+a+b*z)
    return dict(oversized_u=[16,18],quadratic_axis=[str(B+D),str(sol['joint'][0])])
scope=controls()
# Third row of inverse Gram from minors. No residual projection.
def ols(x,w,S,k):
    worst,record,tested=None,None,0
    for level in range(k+1):
        for loss in choose(S,level):
            U=set(S).difference(loss)
            p,q,r,s,t=[sum(x[i]**j for i in U) for j in range(5)]
            a,b,c=q*s-r*r,q*r-p*s,p*r-q*q
            den=a*r+b*s+c*t
            assert den>0
            weights={i:(a+b*x[i]+c*x[i]**2)/den for i in U}
            assert [sum(v*x[i]**j for i,v in weights.items()) for j in range(3)]==[0,0,1]
            value=sum(w[i]*abs(v) for i,v in weights.items())
            if worst is None or value>worst:worst,record=value,loss
            tested+=1
    assert tested==sum(comb(len(S),j) for j in range(k+1))
    return worst,record,tested

def spaced(n,b):
    # Choose the closest rank explicitly. A tie is resolved by the lower rank.
    return tuple(min(range(n),key=lambda j:abs(j*(b-1)-i*(n-1))) for i in range(b))
def index_table(file,fields):
    out={}
    for row in rows(file):
        key=tuple(row[f] for f in fields.split())
        assert key not in out
        out[key]=row
    return out
cases=index_table('designs','pool u k')
ends=index_table('endpoints','pool u k role i j')
pairs=index_table('pairs','pool u k role lost d')
def raw(x,w,u,k,name,S,role,deleted,B):
    U=sorted(set(S)-set(deleted))
    # Large full pools use the proven median rule. Other active triples use all combinations.
    if len(U)>20:
        assert U==list(range(U[0],U[-1]+1))
        I=(U[0],U[len(U)//2],U[-1])
    else:
        I=min(choose(U,3),key=lambda t:quad(x,w,t)[0])
    C,a,b=quad(x,w,I)
    assert C==B
    for d in range(k//2+1):
        e=k-2*d
        flag=deleted[:e]
        bad=[[],[]]
        transcript=[]
        for i in S:
            z=x[i]
            Y=a+z*(b+z*C)
            if i in deleted:
                g=-Y*half if not u else Q(0)
                delta=Q(0)
            else:
                assert abs(Y)<=w[i]
                excess=max(0,abs(Y)-1)*(1 if Y>=0 else -1)
                delta=Q(-excess,z*z) if z else Q(0)
                g=-(Y-excess)*half
            assert abs(delta)<=u*abs(z)
            if not u:assert g==-Y*half
            v=[g+(C+delta)*(sg*z)**2+(a+b*z)*sg**2 for sg in [-1,0,1]]
            obs=None if i in flag else ([Q(0)]*3 if i not in deleted else [vp*(1 if i in deleted[e+d:] else -1) for vp in v])
            if obs is not None:
                for wid,s in enumerate((1,-1)):
                    if max(abs(y-s*f) for y,f in zip(obs,v))>half:bad[wid].append(i)
            transcript.append([i,g,delta,v,obs])
            stats['column_pairs']+=1
        assert len(flag)==e and all(len(f)<=d for f in bad)
        assert set(bad[0])<=set(deleted[e:e+d]) and set(bad[1])<=set(deleted[e+d:])
        digest=hashlib.sha256(json.dumps(transcript,separators=(',',':'),default=str).encode()).hexdigest()
        key=(name,str(u),str(k),role,json.dumps(deleted,separators=(',',':')),str(d))
        check(pairs.pop(key),pool=name,u=u,k=k,role=role,lost=deleted,e=e,d=d,active=I,C=C,a=a,b=b,
              flag=flag,bad_plus=bad[0],bad_minus=bad[1],raw_values=len(S)*3,world_sha256=digest)
        counts['raw_pairs']+=1
        stats['hidden_world_pairs' if d else 'flag_only_pairs']+=1
def endpoints(name,u,k,S,role,B,cost):
    maximum=Q(0)
    for i in range(k+1):
        for j in range(k+1-i):
            q=k+1-i-j
            l,h=S[i],S[-1-j]
            mid=S[i+1:len(S)-j-1]
            rank=sorted(mid,key=lambda m:cost(l,m,h))
            y=rank[q-1]
            loss=(*S[:i],*rank[:q-1],*S[len(S)-j:])
            value=cost(l,y,h)
            survivors=sorted(set(S)-set(loss))
            assert len(loss)==k and survivors[0]==l and survivors[-1]==h
            assert value==min(cost(l,m,h) for m in survivors[1:-1])
            key=(name,str(u),str(k),role,str(i),str(j))
            check(ends.pop(key),pool=name,u=u,k=k,role=role,i=i,j=j,need=q,left=l,right=h,
                  value=value,middle=y,removed=loss)
            counts['order_records']+=1
            maximum=max(maximum,value)
    assert maximum==B
def tension(U,k,B,cost):
    constraints={}
    for i in range(k+1):
        for j in range(k+1-i):
            a,b=U[i],U[-j-1]
            valid={p for p in U if a<p<b and cost(a,p,b)<=B}
            assert valid==set(range(min(valid),max(valid)+1))
            constraints[i,j]=valid
    def valid(S):
        return all(len(g&S)+i+j>=k+1 for (i,j),g in constraints.items())
    # Choose lexicographically smallest bit mask among all feasible center sets.
    V=next({j for j in U if p>>j&1} for p in range(1<<len(U)) if valid({j for j in U if p>>j&1}))
    assert len(V)==k+1
    tight=sorted((i,j) for (i,j),g in constraints.items() if len(g&V)+i+j==k+1)
    chain=[]
    chosen=set()
    for i,j in tight:
        if chain and j>=chain[-1][1]:continue
        A=constraints[i,j]&V
        if chain:
            l,h=chain[-1]
            assert l<i and h>j and len((constraints[l,h]&V)&A)>=max(0,k+1-i-h)
            assert len(A-chosen)<=h-j
        chosen|=A
        chain.append((i,j))
    assert chosen==V
    keep=sorted(V.union(U[:k+1],U[-k-1:]))
    return dict(tight=tight,chain=chain,keep=keep,centers=sorted(V))
def primary(spec):
    name=spec['name']
    x=axes(spec)
    n=len(x)
    U=tuple(range(n))
    assert tuple(sorted(set(x)))==x and min(x)>=-1 and max(x)<=1
    subsets={m:tuple(i for i in U if (m>>i)&1) for m in range(2**n)}
    ledger=iter(rows('masks_'+name))
    for u in map(Q,cfg['u']):
        w,T=angles(x,u)
        cost=lambda i,j,l:T[i,j,l][0]
        scores=sorted(set(v[0] for v in T.values()))
        ords={v:i for i,v in enumerate(scores)}
        by={t:ords[v[0]] for t,v in T.items()}
        # For every clean subset, verify primal feasibility at the least contrast upper bound.
        clean={}
        for m,S in subsets.items():
            if len(S)<3:continue
            t=min(choose(S,3),key=by.get)
            clean[m]=by[t]
            c,a,b=T[t]
            assert all(abs(x[i]*(x[i]*c+b)+a)<=w[i] for i in S)
            stats['clean_strip_witnesses']+=1
        for k in cfg['k']:
            robust={}
            for m,S in subsets.items():
                if len(S)<k+3:continue
                val=max(clean[m^mask(removed)] for removed in choose(S,k))
                stats['explicit_deletions']+=comb(len(S),k)
                robust[S]=val
                row=next(ledger)
                # Confirm first maximizing pair and its order statistic without generator routine.
                ties=[]
                for i in range(k+1):
                    for j in range(k+1-i):
                        l,h=S[i],S[-j-1]
                        sub=[by[l,t,h] for t in S if l<t<h]
                        assert sum(v<=val for v in sub)>k-i-j
                        if sum(v<val for v in sub)<=k-i-j:ties.append((i,j))
                ii,jj=min(ties)
                check(row,pool=name,u=u,k=k,mask=m,worst=scores[val],left_drop=ii,right_drop=jj)
            B=scores[robust[U]]
            assert B==scores[min(robust.values())]
            opt=[S for S,r in robust.items() if scores[r]==B]
            b=min(map(len,opt))
            # The rightmost completion for each fixed pair of tails follows by exchange.
            # Verify it by selecting the colexically largest minimum-size interior via full enumeration.
            best={}
            for S in opt:
                key=S if len(S)<2*k+2 else S[:k+1]+S[-k-1:]
                if key not in best or (len(S),-mask(S))<(len(best[key]),-mask(best[key])):
                    best[key]=S
            plan=min(best.values(),key=lambda S:(len(S),S))
            assert len(plan)==b<=min(n,3*(k+1))
            trial_counts=[sum(comb(n,j) for j in range(k+3,2*k+2)),comb(n,2*k+2)]
            cert=tension(U,k,B,cost)
            assert scores[robust[tuple(cert['keep'])]]==B
            g=[scores[r] for S,r in robust.items() if len(S)==b]
            uniform=spaced(n,b)
            vals=[scores[r] for S,r in robust.items() if len(S)==b-1]
            assert len(g)==comb(n,b) and (min(vals)>B if vals else b==k+3)
            ls,which,num=ols(x,w,plan,k)
            assert ls>=B
            force=[]
            if not u and 'intervals' in spec and not spec['remove']:
                N=n-1
                assert B==Q(N*N,2*((N-k)**2//4))
                if not (N-k)%2:
                    H=(N-k)//2
                    force=sorted({a+i*H for i in range(3) for a in range(k+1)})
                    assert tuple(force)==plan and all(set(force)<=set(S) for S in opt)
            active=[]
            for role,S in [('full',U),('minimum',plan)]:
                endpoints(name,u,k,S,role,B,cost)
                lost=[r for r in choose(S,k) if scores[clean[mask(S)-mask(r)]]==B]
                active.append(len(lost))
                for deleted in lost:raw(x,w,u,k,name,S,role,deleted,B)
            check(cases.pop((name,str(u),str(k))),pool=name,u=u,k=k,full_size=n,worst=B,min_size=b,chosen=plan,
                  smaller_best=min(vals) if vals else 'infinite',same_budget=len(g),tied=g.count(B),random_mean=sum(g)/len(g),
                  random_worst=max(g),uniform_indices=uniform,uniform=scores[robust[uniform]],OLS_flagged=ls,OLS_loss=which,
                  OLS_tested=num,finite_masks=len(robust),unbounded_masks=2**n-len(robust),tight_chain=cert,
                  tail_trials=trial_counts,feasible_candidates=len(best),forced=force,active_masks=active)
            counts.update(dict(primary=1,finite=len(robust),unbounded=2**n-len(robust),primary_OLS=num,
                primary_equal_cost_designs=len(g),primary_OLS_ties=int(ls==B),primary_uniform_ties=int(scores[robust[uniform]]==B),
                primary_strict_compression=int(b<n)))
            stats['all_equal_budget_ties']+=g.count(B)
            stats['bound_saturated']+=int(b==3*(k+1))
            stats['smaller_infinite']+=int(not vals)
            stats['constructive_larger_than_minimum']+=int(b<len(cert['keep']))
    assert next(ledger,None) is None
for spec in cfg['pools']:primary(spec)
assert not cases
def large():
    spec=cfg['large_raster']
    x=axes(spec)
    w=[Q(1)]*len(x)
    s=load(root/'large.json')
    n,k,u=len(x),4,Q(0)
    assert spec==dict(intervals=1024,k=k,u=0)
    H=(n-k-1)//2
    sites=tuple(range(n))
    # All other full-grid deletions produce a strictly wider survivor span with both median distances >=H.
    B=Q((n-1)**2,2*H**2)
    cost=lambda a,b,c:Q((n-1)**2,2*(b-a)*(c-b))
    forced=set()
    strict=[]
    for left in range(k+1):
        r=left+2*H
        assert [j for j in range(left+1,r) if cost(left,j,r)<=B]==[left+H]
        forced.update([left,left+H,r])
        strict.append(sites[:left]+sites[r+1:])
    chosen=tuple(sorted(forced))
    assert len(chosen)==15 and len(sites)==1025
    even=spaced(n,len(chosen))
    def spectrum(S):
        rates={}
        for drop in choose(S,k):
            stay=sorted(set(S).difference(drop))
            rates[drop]=min(cost(*t) for t in choose(stay,3))
        return rates
    rates=spectrum(chosen)
    assert max(rates.values())==B and len(rates)==1365
    at=[D for D,c in rates.items() if c==B]
    evenly=max(spectrum(even).values())
    ls,removed,num=ols(x,w,chosen,k)
    for role,S,losses in [('full',sites,strict),('minimum',chosen,at)]:
        endpoints('large',u,k,S,role,B,cost)
        for drop in losses:raw(x,w,u,k,'large',S,role,drop,B)
    assert s==norm(dict(N=n-1,k=k,u=u,radius=B,selected=chosen,listed_cases=[len(strict),len(at)],equal_rank=even,equal_rank_loss=evenly,
                        OLS_flagged=ls,OLS_loss=removed,OLS_tested=num,same_budget_subsets_enumerated=False,
                        certificate='forced unique triples on every endpoint split'))
    return dict(forced=chosen,full_size=n,unmarked_or_flagged=B,flagged_OLS=ls,uniform=evenly,comparison_factor=evenly/B,
                min_plan_losses=len(rates),ols_count=num,raw_readings=3*len(chosen),reference_unit=Q(2,9))
big=large()
assert not pairs and not ends and counts==result['counts']
print(json.dumps(dict(round=146,verification_status='completed',result_sha256=sha(root/'results.json'),
    independent_verifier_sha256=sha(Path(__file__)),proof_files_sha256=proof,
    frozen_sha256=sha(src/'frozen.json'),previous_verification_sha256=sha(prev/'verification.json'),
    reconstructed=counts,additional_checks=stats,large=big,controls=scope,
    method='Exact strip feasibility and chord interpolation, direct loss combinations, exhaustive plans per tail, Gram minors and raw signed worlds. No generator import.',
    independent_physical_measurements=0),indent=2,default=str))
