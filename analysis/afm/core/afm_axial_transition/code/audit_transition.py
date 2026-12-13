"""R147 independent rational audit. Supply R147 and R146 output folders in that order."""
import sys,csv,json,hashlib
from pathlib import Path
from fractions import Fraction as Q
from itertools import combinations,product
from collections import Counter
from math import prod
from functools import lru_cache
if not __debug__: raise RuntimeError('assertions required')
root,prior=map(Path,sys.argv[1:])
src=Path(__file__).resolve().parent
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def js(f):return json.loads(f.read_bytes())
def canon(x):return json.loads(json.dumps(x,default=str))
def read(name):
    with (root/(name+'.csv')).open(newline='') as g:yield from csv.DictReader(g)
def check(row,**wanted):
    assert row.keys()==wanted.keys(),(row.keys()^wanted.keys())
    for k,v in wanted.items():
        actual=json.loads(row[k]) if isinstance(v,(list,tuple,dict)) else row[k]
        ex=canon(v) if isinstance(v,(list,tuple,dict)) else str(v)
        assert actual==ex,(row.get('case'),k,actual,ex)
seal=js(src/'frozen.json')
assert sha(src/'frozen.json')=='24e221cf531158fef387be2132f453d169b634bdcd50ec309498a7c43441dff2'
assert all(sha(src/n)==h for n,h in seal.items())
st,job,run,cfg,cp,exp=[js(root/(n+'.json')) for n in ('status','job','results','design','checkpoint','exposure')]
assert st['state']=='completed' and st['return_code']==0 and st['round']==job['round']=='round-147'
assert st['pid']==17484 and st['identity']=='9598411' and job['args']==[]
assert st['started_at_utc']==job['launch_mark_utc']=='2026-12-13T01:57:07+00:00'
assert st['program']==job['program'] and Path(st['program']).name=='axial_transition.py'
assert sha(root/'results.json')==st['result_sha256']=='df933801b49f08380555853754581d66f1f5ea1c57d7af50967a66a2c1f8b27a'
assert run['program_sha256']==seal['axial_transition.py'] and run['elapsed_seconds']<cfg['time_limit_seconds']==120
proof=run['proof_files_sha256']
assert len(proof)==12 and all(sha(root/n)==h for n,h in proof.items())
assert cp==dict(phase='complete',sha256={n:h for n,h in proof.items() if n!='checkpoint.json'})
assert all(sha(root/n)==sha(src/n) for n in set(proof)&set(seal)|{'frozen.json'})
assert cfg['previous_result_sha256']==sha(prior/'results.json')==js(prior/'verification.json')['result_sha256']
assert cfg['previous_verification_sha256']==sha(prior/'verification.json')
assert run['status']=='completed_pending_review' and run['round']==147 and run['physical_measurements']==0
assert not any(exp[n] for n in ['physical_validation','independent_instruments','independent_specimens',
                             'independent_laboratories','old_scans_rescored','physical_measurements'])
z0=Q(0)
half=Q(1,2)
data=Counter()
extra=Counter()
def dot(a,b):return sum(i*j for i,j in zip(a,b,strict=True))
def gram_solve(rows):
    # Solve the full raw normal system by LDL^T. Quadratic terms first, six nuisance terms last.
    n=len(rows[0])
    cols=list(zip(*rows))
    L=[[z0]*n for _ in range(n)]
    D=[]
    for j in range(n):
        L[j][j]=Q(1)
        g=[L[j][i]*D[i] for i in range(j)]
        D.append(dot(cols[j],cols[j])-dot(L[j][:j],g))
        assert D[j]>0
        for i in range(j+1,n):
            L[i][j]=(dot(cols[j],cols[i])-dot(L[i][:j],g))/D[j]
    b=[]
    for j in range(n):
        b.append(Q(int(j==0))-dot(b,L[j][:j]))
    w=[f/d for f,d in zip(b,D)]
    for i in range(n-1,-1,-1):
        w[i]-=sum(L[j][i]*w[j] for j in range(i+1,n))
    weights=[dot(row,w) for row in rows]
    assert [dot(v,weights) for v in cols]==[1]+[0]*(n-1)
    return weights
@lru_cache(None)
def normal(x,i=-1,j=-1):
    n=len(x)
    raw=[(m,k) for m in (-1,0,1) for k in range(n) if i<0 or k in (0,n-1,i if m==0 else j)]
    rows=[]
    for m,k in raw:
        a,b=x[k],m*x[k]
        rows.append([b*b,a*b,a*a]+[a**p*int(m==h) for h in (1,0,-1) for p in (0,1)])
    return dict(zip(raw,gram_solve(rows)))
def minor(x,t):
    # A determinant and its minors on [1,z,z^2].
    i,j,k=t
    a,b,c=[x[d] for d in t]
    det=(b-a)*(c*c-a*a)-(c-a)*(b*b-a*a)
    assert det>0
    return {i:(c-b)/det,j:(a-c)/det,k:(b-a)/det}
def price(x,u,wt):
    raw=sum(map(abs,wt.values()))/2
    pert=sum(abs(q)*abs(x[j])**3*u for (m,j),q in wt.items() if m)
    cubic=sum(x[j]**3*q for (m,j),q in wt.items())
    return raw,pert,cubic
def setup(x,u):
    n=len(x)
    triples={}
    for t in combinations(range(n),3):
        m=minor(x,t)
        ca=sum(map(abs,m.values()))/2
        eb=ca+sum(u*abs(x[k])**3*abs(v) for k,v in m.items())
        triples[t]=(ca,eb,m)
    extra['common_triples']+=len(triples)
    free=min(a+b for a,b,_ in triples.values())
    inner=range(1,n-1)
    cent={i:triples[0,i,n-1][0] for i in inner}
    edge={i:triples[0,i,n-1][1] for i in inner}
    lines={}
    for i,j in product(inner,repeat=2):
        a=triples[0,i,n-1][2]
        b=triples[0,j,n-1][2]
        weights={(m,t):-q if m==0 else q/2 for m in (-1,0,1) for t,q in (a if m==0 else b).items()}
        r,v,c=price(x,u,weights)
        assert r+v==cent[i]+edge[j] and c==x[j]-x[i]
        lines[i,j]=(r+v,abs(c))
    extra['contrast_lines']+=len(lines)
    return cent,edge,lines,free
def envelope(lines):
    # For each line intersect every half-line, including singleton intersections.
    intervals={}
    for p,(a,b) in lines.items():
        low,high=z0,None
        for c,d in lines.values():
            if b==d and a>c:break
            if b<d:low=max(low,(a-c)/(d-b))
            if b>d:
                q=(c-a)/(b-d)
                high=q if high is None else min(q,high)
            if high is not None and high<low:break
        else:intervals[p]=(low,high)
    extra['touching_lines']+=len(intervals)
    extra['singleton_lines']+=sum(l==r for l,r in intervals.values())
    stops=sorted({a for l,r in intervals.values() for a in (l,r) if a is not None})
    graph=[]
    for t in stops:
        winners=sorted(p for p,(l,r) in intervals.items() if t>=l and (r is None or t<=r))
        v,=set(lines[p][0]+lines[p][1]*t for p in winners)
        right=[p for p in winners if intervals[p][1]!=t]
        slope,=set(lines[p][1] for p in right)
        if graph:
            a,b,m,_,_=graph[-1]
            assert m>slope and b+m*(t-a)==v
        graph.append([t,v,slope,min(right),winners])
    assert stops[0]==0 and graph[-1][2]==0
    return graph
def tilt(x,A,B,T):
    slopes={-T,T,z0}
    for i,j in combinations(A,2):
        for c in [(A[j]-A[i])/(x[j]-x[i]),(B[i]-B[j])/(x[j]-x[i])]:
            if abs(c)<=T:slopes.add(c)
    values={c:min(A[i]-c*x[i] for i in A)+min(B[i]+c*x[i] for i in B) for c in slopes}
    V=max(values.values())
    winners=sorted(c for c,v in values.items() if v==V)
    b=min(winners,key=abs)
    a=V-min(B[i]+b*x[i] for i in B)
    return V,b,a,winners[0],winners[-1]
def D_bounds(x,u):
    l,r=x[0],x[-1]
    W=r-l
    ends=[u*(abs(t)**3-abs(s)**3-3*abs(s)*s*(t-s))/W**2 for s,t in [(l,r),(r,l)]]
    a,d=(-l,r) if abs(l)>=abs(r) else (r,-l)
    diff=(a+d)**3 if d<0 else (a-d)*(a*a+4*a*d+d*d)
    assert abs(ends[0]-ends[1])*W**2==u*diff
    return max(ends)
def raw_world(x,u,axis,C,p,q,weights):
    world=[]
    for j,z in enumerate(x):
        center=axis[j]
        E=center+p+q*z+C*z*z
        d=((half-E) if E>half else (-half-E) if E< -half else z0)/(z*z or Q(1))
        assert abs(d)<=u*abs(z)
        vec=[]
        for m in (-1,0,1):
            signal=center+(C+d)*(m*z)**2
            all_in=signal+int(m!=0)*(p+q*z)
            assert abs(all_in)<=half
            for sg in (-1,1):
                err=-sg*all_in
                assert abs(err)<=half and sg*signal+sg*int(m!=0)*(p+q*z)+err==0
            vec.append(all_in)
        world.append([center,d,vec])
    # Check the polar identity, including the surface term with its sign.
    observed=sum(v*world[j][2][sg+1] for (sg,j),v in weights.items())
    err,dev,cub=price(x,u,weights)
    actual_bias=sum(v*world[j][1]*(sg*x[j])**2 for (sg,j),v in weights.items())
    actual_axis=sum(v*axis[j] for (sg,j),v in weights.items())
    assert observed==err and actual_bias==-dev and actual_axis==err+dev-C
    return world
def conversion(V,u,T):
    converted=[]
    for geom in cfg['geometries']:
        m,e,L,X=(Q(geom[h]) for h in ('m','epsilon','L','X'))
        assert L**2/(1+m*m)==X**2 and X>0 and 0<m<=1
        unit=2*e/(m*X)**2
        converted.append([u*unit/X,12*e*T/X**3,V*unit])
    return converted
cases,probes,pairs,limits=[read(s) for s in ['cases','probes','pairs','limit']]
def verify_point(idx,x,u,T,A,B,lines,tc):
    rr=next(pairs)
    V,b,a,lo,hi=tilt(x,A,B,T)
    assert V==min(c+d*T for c,d in lines.values()) and abs(b)==min(T,tc)
    active=sorted(p for p,(c,d) in lines.items() if c+d*T==V)
    i,j=active[0]
    W=normal(x,i,j)
    assert len(W)==9
    cost,dv,cub=price(x,u,W)
    assert V==cost+dv+T*abs(cub)
    l,r=x[0],x[-1]
    ends=(l,r)
    H=[a+b*z for z in x]
    K=[V-f for f in H]
    top=D_bounds(x,u)
    assert min(H)>0 and min(K)>top
    for t in A:
        dt=u*sum(q*abs(x[h])**3 for h,q in minor(x,(0,t,len(x)-1)).items())
        assert 0<=dt<=top<=B[t]-A[t]/2 and H[t]<=A[t] and K[t]<=B[t]
    record=[]
    if b:
        direction=1 if b>0 else -1
        left,right=sorted(direction*z for z in ends)
        dist,m,n=max((direction*(x[t]-x[s]),s,t) for s in A for t in A if H[s]==A[s] and K[t]==B[t])
        s,t=direction*x[m],direction*x[n]
        assert dist>0 and abs(left)>abs(right) and s+t>left+right
        hm,hn=B[m]/A[m],B[n]/A[n]
        assert abs(b)*(1+hn)*(t-s)<=A[m]*(hm-hn)
        v1,v2=(s-left)*abs(b)/A[m],(right-t)*abs(b)/A[n]
        assert v1<=Q(13,18) and v2<=Q(17,36)
        record=[direction,m,n,v1,v2]
    axis=[-half+(z-l)*(r-z)*(a+b*z) for z in x]
    # Determine edge nuisance independently from two endpoint contacts.
    yl,yr=[1+u*abs(z)**3-V*z*z for z in ends]
    q=(yr-yl)/(r-l)
    p=yl-q*l
    assert abs(6*b)<=6*T
    if len(x)>=4:
        for j0 in range(len(x)-3):
            nodes=range(j0,j0+4)
            div3=sum(axis[j]/prod([x[j]-x[k] for k in nodes if k!=j]) for j in nodes)
            assert div3==-b
            extra['cubic_differences']+=1
    world=raw_world(x,u,axis,V,p,q,W)
    key=data['signed_pairs']
    check(rr,id=key,T=T,radius=V,axis=i,edge=j,active=active,tilt_lo=lo,tilt_hi=hi,a=a,b=b,
          raw_weights=[(m,h,f) for (m,h),f in W.items()],saturated_fit_bound=cost+dv+abs(cub)*T,
          edge_affine=[p,q],noise=cost,transverse=dv,axial_penalty=abs(cub)*T,H_min=min(H),K_min=min(K),
          D_max=top,tilt_record=record,positive_world=world,physical=conversion(V,u,T),case=idx)
    data.update(dict(signed_pairs=1,original_readings_per_sign=3*len(x),nonzero_tilt=int(b!=0),
                tilt_positive=int(b>0),tilt_negative=int(b<0),unit_conversions=len(cfg['geometries'])))
    return key,V,i!=j
def generate():
    spec=cfg['irregular']
    values=tuple(map(Q,spec['nodes']))
    subs=[tuple(z for i,z in enumerate(values) if m>>i&1) for m in range(2**len(values)) if m.bit_count()>=3]
    assert len(subs)==219
    for sites in sorted(subs,key=lambda s:(len(s),s)):
        for u in map(Q,spec['u']):yield 'irregular',sites,u
    for power in cfg['endpoint_limit']['h_inverse_powers']:
        y=Q(1,2**power)
        for u in map(Q,cfg['endpoint_limit']['u']):
            yield 'endpoint_limit',(z0,y,1-y-u*y,Q(1)),u
    yield 'ordered',tuple(map(Q,cfg['ordered']['nodes'])),Q(1)
logs=['sealed 6','outside 7']
max_gain={}
groups=Counter()
controls=[]
graphs=[]
details=Counter()
for category,sites,u in generate():
    for sense in (1,-1):
        idx=data['analytic_pools']
        x=tuple(sorted(sense*t for t in sites))
        n=len(x)
        A,B,lines,free=setup(x,u)
        graph=envelope(lines)
        start=graph[0][1]
        tc=graph[-1][0]
        assert free==graph[-1][1] and (tc>0)==(start<free)
        assert start==min(A.values())+min(B.values())
        ub=3*u*max(A.values())
        assert tc<=ub
        assert not (u==0 or all(a==-b for a,b in zip(x,reversed(x)))) or tc==0
        low_median=(len(x)-1)//2
        rank=lines[low_median,low_median][0]
        full=normal(x)
        err,dev,ax=price(x,u,full)
        assert ax==0
        ols=err+dev
        wt=[-full[0,i] for i in range(n)]
        assert all(full[m,i]==wt[i]/2 for m in [-1,1] for i in range(n))
        assert min(ols,rank)>=free
        check(next(cases),case=idx,group=category,orientation=sense,nodes=x,u=u,readings=n*3,
              uncapped=free,zero_cap=start,critical=tc,critical_upper=ub,uniform9=rank,OLS_all=ols,
              OLS_contrast=wt,graph=graph)
        sig=(start,free,tc,[s[:3] for s in graph],ols)
        if sense==1:previous=sig
        else:assert previous==sig
        gain=(free-start)/free
        assert 0<=gain<=u/(2+2*u)
        if category not in max_gain or gain>max_gain[category]['fraction']:
            max_gain[category]=dict(case=idx,nodes=x,u=u,fraction=gain)
        if category=='endpoint_limit':
            h=sites[1]
            check(next(limits),case=idx,h=h,u=u,scaled_critical=h*tc,limit_critical=1-1/(1+u),
                 scaled_uncapped=h*free,limit_uncapped=2,scaled_zero=h*start,limit_zero=2-u/(1+u),
                 fractional_gain=gain,supremum=(1-1/(1+u))/2)
        if sites==tuple(map(Q,cfg['exposed_control']['nodes'])) and u==1:
            controls.append(idx)
            old=js(prior/'controls.json')['quadratic_axis']
            assert start==Q(old['separate'])==Q(1427,315) and free==Q(old['joint']['value'])==Q(953,210)
            assert tc==Q(10,63)
        if len(graph)>2:graphs.append(dict(case=idx,knots=[s[0] for s in graph]))
        slots=[z0,tc/2,tc,tc*2,Q(1)]
        audit={}
        for T in sorted(set(slots)|{s[0] for s in graph}):
            audit[T]=verify_point(idx,x,u,T,A,B,lines,tc)
        for label,T in zip(cfg['check_T'],slots,strict=True):
            key,V,split=audit[T]
            assert (V<free)==(T<tc) and V<=ols
            check(next(probes),case=idx,label=label,T=T,witness=key,sharp=V,gain=(free-V)/free,improves=int(T<tc),
                saturated9_OLS=V,full_OLS=ols,false_zero_cap_excludes_endpoint=int(V>start),endpoint_gap=V-start,
                active_uses_distinct_nodes=int(split))
            data.update(dict(labelled_slots=1,gain_slots=int(T<tc),wrong_zero_cap_misses=int(V>start),full_OLS_tie_slots=int(V==ols)))
        data.update(dict(positive_transition=int(tc>0),full_OLS_matches_uncapped=int(ols==free),
            rank_uniform_matches_uncapped=int(rank==free),switches=len(graph)-1,
            multiple_switches=int(len(graph)>2),ordered_multiple_switches=int(category=='ordered' and len(graph)>2),
            analytic_pools=1,reflection_pairs=int(sense==-1)))
        if n==3:extra['three_site_labels']+=1
        if tc>0:details[category]+=1
        if n>3 and free==ols:extra['full_ties_nonminimal']+=1
        if idx%200==199:logs.append(f"checked {idx+1} {data['signed_pairs']}")
        groups[category]+=1
for g in (cases,probes,pairs,limits):assert next(g,None) is None
assert logs+['complete 11']==(root/'run.log').read_text().splitlines()
assert data==run['counts'] and groups==run['groups'] and controls==run['exposed_four_site_cases']
assert run['scope_control']==1 and run['ordered_diagnostic_both_multiple']==(data['ordered_multiple_switches']==2)
assert data['analytic_pools']==1332 and data['labelled_slots']==6660 and sum(groups.values())==1332
# Independent out-of-scope lower pair and upper on the three inner sites.
out=cfg['outside_control']
x=tuple(map(Q,out['nodes']))
u=Q(out['u'])
T=Q(out['T'])
g=[4*y**4-5*y**2+half for y in x]
weights={(m,j+1):v for (m,j),v in normal(x[1:-1]).items()}
noise,dev,slope=price(x,u,weights)
axis_lip=96*Q(cfg['geometries'][0]['L'])/Q(cfg['geometries'][0]['X'])
cost=[]
for i,j in product(range(1,4),repeat=2):
    er,de,cu=price(x,u,normal(x,i,j))
    cost.append(er+de+T*abs(cu))
assert slope==0 and axis_lip==6*T and noise+dev==16<min(cost)==18
world=raw_world(x,u,g,noise+dev,Q(-1),Q(0),weights)
assert canon(dict(forced=min(cost),sharp=noise+dev,axial_Lip=axis_lip,weights=[(m,j,v) for (m,j),v in weights.items()],
          noise=noise,bias=dev,positive_world=world))==js(root/'outside.json')
print(json.dumps(dict(round=147,verification_status='completed',result_sha256=sha(root/'results.json'),
    proof_files_sha256=proof,independent_verifier_sha256=sha(Path(__file__)),frozen_sha256=sha(src/'frozen.json'),
    previous_verification_sha256=sha(prior/'verification.json'),counts=data,extra=extra,groups=groups,
    positive_by_group=details,exposed_four_site_cases=controls,sharpness_control=[16,18],
    multi_switches=graphs,peak_relative_gain_within_cases=max_gain,independent_measurements=0,
    method='Exact raw normal equations via LDL, minor weights, half-line intersections, tilt vertices and signed surface checks. No generator import.'),
    indent=2,default=str))
