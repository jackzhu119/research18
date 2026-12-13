"""R147. Exact axial regularity transition for matched AFM columns. No observation files."""
from pathlib import Path
from itertools import combinations,product
from fractions import Fraction as F
from functools import lru_cache
from collections import Counter
import csv,hashlib,json,shutil,signal,sys,time

BASE=Path(__file__).resolve().parent
cfg=json.loads((BASE/'design.json').read_bytes())
Z=F(0)
one=F(1)
half=F(1,2)
where={}
outputs=[]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def compact(x):return json.dumps(x,separators=(',',':'),default=str,allow_nan=False)
def dump(file,obj,register=True):
    tmp=OUT/('.'+file+'.part')
    tmp.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')
    tmp.replace(OUT/file)
    if register:outputs.append(file)
def save(file,rows):
    assert rows
    tmp=OUT/('.'+file+'.part')
    with tmp.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:compact(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})
    tmp.replace(OUT/file)
    outputs.append(file)
def checkpoint(label):
    dump('checkpoint.json',dict(phase=label,sha256={f:sha(OUT/f) for f in outputs}),False)
    print(label,len(outputs),flush=True)
def upper(i,j,A,B,x):
    return A[i]+B[j],abs(x[i]-x[j])
def derive(x,u):
    assert tuple(sorted(set(x)))==x and -1<=x[0]<x[-1]<=1 and len(x)>=3
    l,r=x[0],x[-1]
    W=r-l
    phi=[abs(y)**3 for y in x]
    L=[((r-y)*phi[0]+(y-l)*phi[-1])/W for y in x]
    P=[(y-l)*(r-y) for y in x]
    inner=range(1,len(x)-1)
    A={i:1/P[i] for i in inner}
    B={i:(1+u*(phi[i]+L[i]))/P[i] for i in inner}
    D={i:u*(L[i]-phi[i])/P[i] for i in inner}
    line={ij:upper(*ij,A,B,x) for ij in product(inner,repeat=2)}
    free=min(A[i]+B[i] for i in inner)
    critical=max([Z]+[(free-c)/d for c,d in line.values() if d])
    start=min(A.values())+min(B.values())
    return inner,phi,L,P,A,B,D,line,free,start,critical
def lower_graph(line):
    # At a tie retain the smallest slope for continuation to the right.
    graph=[]
    T=Z
    while True:
        V,d,p=min((c+T*s,s,p) for p,(c,s) in line.items())
        winners=[q for q,(c,m) in line.items() if c+m*T==V]
        graph.append([T,V,d,p,winners])
        if d==0:break
        step=min((c+T*m-V)/(d-m) for c,m in line.values() if m<d)
        assert step>0 and len(graph)<=len(line)
        T+=step
    return graph
def triple(x,i):
    l,s,r=x[0],x[i],x[-1]
    return {0:1/((r-l)*(s-l)),i:-1/((s-l)*(r-s)),len(x)-1:1/((r-s)*(r-l))}
def dot(a,b):return sum(i*j for i,j in zip(a,b,strict=True))
def raw_weights(x,i,j):
    axial,edge=triple(x,i),triple(x,j)
    w=[]
    for row,col in product((-1,0,1),range(len(x))):
        c=edge.get(col,Z)/2 if row else -axial.get(col,Z)
        if c:w.append((row,col,c))
    # Six row nuisances and three common quadratic monomials.
    assert len(w)==9
    for row in (-1,0,1):
        for d in (0,1):assert sum(v*x[h]**d for k,h,v in w if k==row)==0
    for d in (0,1,2):
        assert sum(v*k**d*x[h]**2 for k,h,v in w)==int(d==2)
    for col in range(len(x)):
        assert sum(v*k for k,h,v in w if h==col)==0
    return w
@lru_cache(None)
def fit_nine(x,i,j):
    # Solve the transpose of the raw saturated design, using six separate row coefficients.
    sites=[(sg,h) for sg in (-1,0,1) for h in [0,j if sg else i,len(x)-1]]
    rows=[]
    for sg,k in sites:
        z=x[k]
        rows.append([z**p*int(sg==g) for g in (-1,0,1) for p in (0,1)]+[z*z,sg*z*z,(sg*z)**2])
    eq=[list(col)+[F(int(idx==8))] for idx,col in enumerate(zip(*rows))]
    for k in range(9):
        t=next(jj for jj in range(k,9) if eq[jj][k])
        eq[k],eq[t]=eq[t],eq[k]
        pivot=eq[k][k]
        eq[k]=[c/pivot for c in eq[k]]
        for jj in range(9):
            if jj==k or not eq[jj][k]:continue
            scale=eq[jj][k]
            eq[jj]=[a-scale*b for a,b in zip(eq[jj],eq[k])]
    return [(g,h,line[-1]) for (g,h),line in zip(sites,eq)]
def ls_full(x,u):
    # Fit a quadratic in the matched edge means minus center, equivalent to complete raw-row OLS.
    n=len(x)
    t=sum(x)/n
    q=sum(y*y for y in x)/n
    slope=sum((y-t)*(y*y-q) for y in x)/sum((y-t)**2 for y in x)
    resid=[y*y-q-slope*(y-t) for y in x]
    a=[v/dot(resid,resid) for v in resid]
    assert sum(a)==dot(x,a)==0 and sum(v*y*y for y,v in zip(x,a))==1
    return sum(abs(v)*(1+u*abs(y)**3) for y,v in zip(x,a)),a
def dimensions(T,u,V):
    conv=[]
    for m,X,L,e in GEOM:
        A=2*e/m**2
        M=u*A/X**3
        G=6*m*m*A*T/X**3
        c=A*V/X**2
        assert (m*m+1)*X**2==L**2 and 0<m<=1 and e>0
        assert M*X**3/A==u and G*X**3/(12*e)==T and c*(m*X)**2/(2*e)==V
        conv.append([M,G,c])
    return conv
def clip(v):
    return min(half,max(-half,v))
def pair(x,u,C,axis,alpha,beta,w):
    raw=[]
    for col,y in enumerate(x):
        center=axis[col]
        nominal=center+C*y*y+alpha+beta*y
        delta=(clip(nominal)-nominal)/(y*y) if y else Z
        assert abs(delta)<=u*abs(y)
        values=[center+(C+delta)*(j*y)**2+abs(j)*(alpha+beta*y) for j in (-1,0,1)]
        assert max(map(abs,values))<=half
        for signed in (1,-1):
            err=[-signed*v for v in values]
            assert max(map(abs,err))<=half and all(eta+signed*v==0 for eta,v in zip(err,values))
        raw.append([center,delta,values])
    # Pre-error values at the selected nine saturate the raw noise support.
    pre=sum(coef*raw[col][2][row+1] for row,col,coef in w)
    noise=sum(abs(coef) for row,col,coef in w)/2
    transverse_term=sum(coef*raw[col][1]*(row*x[col])**2 for row,col,coef in w)
    bias=sum(abs(coef)*u*abs(x[col])**3 for row,col,coef in w if row)
    axial=sum(coef*axis[col] for row,col,coef in w)
    assert pre==noise and transverse_term==-bias and pre==C+transverse_term+axial
    return raw,noise,bias,axial
def lower(x,u,T,Q,slot):
    inner,phi,L,P,A,B,D,line,free,start,critical=Q
    V,(i,j)=min((c+d*T,p) for p,(c,d) in line.items())
    active=[p for p,(c,d) in line.items() if c+d*T==V]
    # Intersect all supporting-line inequalities for the tilt.
    low,high=-T,T
    for (h,k),(c,d) in line.items():
        if h<k:low=max(low,(V-c)/d)
        elif k<h:high=min(high,(c-V)/d)
        else: assert V<=c
    assert low<=high
    b=min(high,max(low,Z))
    a=min(A[h]-b*x[h] for h in inner)
    assert V==a+min(B[h]+b*x[h] for h in inner)
    assert abs(b)==min(critical,T)
    H=[a+b*y for y in x]
    K=[V-v for v in H]
    l,r=x[0],x[-1]
    W=r-l
    chord_slope=(phi[-1]-phi[0])/W
    dmax=u*max(chord_slope-3*l*abs(l),3*r*abs(r)-chord_slope)/W
    assert all(0<=D[h]<=dmax and (B[h]-dmax)*P[h]>=half for h in inner)
    assert all(H[h]<=A[h] and K[h]<=B[h] for h in inner)
    assert min(H)>0 and min(K)>dmax
    cert=[]
    if b:
        # Choose the active pair of greatest slope toward increasing absolute tilt.
        orient=1 if b>0 else -1
        sep,h,k=max((orient*(x[k]-x[h]),h,k) for h,k in product(inner,repeat=2)
                    if A[h]==H[h] and B[k]==K[k])
        assert sep>0
        left,right=sorted((orient*l,orient*r))
        s,t=orient*x[h],orient*x[k]
        assert abs(left)>abs(right) and s+t>left+right and A[k]>A[h] and B[h]>B[k]
        assert abs(b)*(s-left)/A[h]<=F(13,18) and abs(b)*(right-t)/A[k]<=F(17,36)
        cert=[orient,h,k,abs(b)*(s-left)/A[h],abs(b)*(right-t)/A[k]]
    axis=[P[h]*H[h]-half for h in range(len(x))]
    alpha=1+u*(phi[0]-chord_slope*l)+V*l*r
    beta=u*chord_slope-V*(l+r)
    assert all(axis[h]+V*x[h]**2+alpha+beta*x[h]==half+u*L[h]-P[h]*K[h] for h in range(len(x)))
    w=raw_weights(x,i,j)
    ols9=fit_nine(x,i,j)
    assert ols9==w
    normal_cost=sum(abs(v)*(half+abs(sg)*u*abs(x[k])**3) for sg,k,v in ols9)
    normal_cost+=T*abs(sum(v*x[k]**3 for sg,k,v in ols9))
    assert normal_cost==V
    raw,noise,bias,axial=pair(x,u,V,axis,alpha,beta,w)
    assert axial==-T*abs(x[i]-x[j]) and noise+bias-axial==V
    assert start<=V<=free and (V<free)==(T<critical)
    assert (V==start)==(T==0 or critical==0)
    assert 0<=(free-V)/free<=u/(2+2*u)
    return dict(id=slot,T=T,radius=V,axis=i,edge=j,active=active,tilt_lo=low,tilt_hi=high,a=a,b=b,
           raw_weights=w,saturated_fit_bound=normal_cost,edge_affine=[alpha,beta],noise=noise,transverse=bias,axial_penalty=-axial,
           H_min=min(H),K_min=min(K),D_max=dmax,tilt_record=cert,positive_world=raw,physical=dimensions(T,u,V))
def population():
    s=cfg['irregular']
    grid=tuple(map(F,s['nodes']))
    for n in range(s['all_subsets_at_least'],len(grid)+1):
        for site in combinations(grid,n):
            for u in map(F,s['u']):
                yield 'irregular',site,u,Z
    s=cfg['endpoint_limit']
    for power in s['h_inverse_powers']:
        h=F(1,2**power)
        for u in map(F,s['u']):
            yield 'endpoint_limit',(Z,h,1-(1+u)*h,one),u,h
    s=cfg['ordered']
    yield 'ordered',tuple(map(F,s['nodes'])),F(s['u']),Z

def outside():
    ex=cfg['outside_control']
    x=tuple(map(F,ex['nodes']))
    u,T=F(ex['u']),F(ex['T'])
    inner,phi,L,P,A,B,D,line,free,start,critical=derive(x,u)
    forced=min(c+d*T for c,d in line.values())
    assert free==forced==18
    m,X,rad,e=GEOM[ex['geometry']]
    assert 96*rad/X<=6*T
    axis=[half-5*y*y+4*y**4 for y in x]
    small=x[1:-1]
    inner_weights=[(row,col+1,v) for row,col,v in raw_weights(small,1,1)]
    bound=derive(small,u)[-3]
    raw,noise,bias,axial=pair(x,u,bound,axis,-one,Z,inner_weights)
    assert axial==0 and bound==noise+bias==16
    dump('outside.json',dict(forced=forced,sharp=bound,axial_Lip=96*rad/X,weights=inner_weights,
           noise=noise,bias=bias,positive_world=raw))
def sweep():
    stats=Counter()
    subtypes=Counter()
    ledger=[]
    probes=[]
    witnesses=[]
    controls=[]
    limit=[]
    reflected={}
    prior=cfg['exposed_control']
    for group,site,u,h in population():
        for orient in cfg[group]['orientations']:
            idx=len(ledger)
            where.update(stage=group,index=idx,orientation=orient,nodes=site,u=u)
            x=tuple(sorted(orient*y for y in site))
            Q=derive(x,u)
            inner,phi,L,P,A,B,D,line,free,start,critical=Q
            graph=lower_graph(line)
            n=len(x)
            rho=min(x[1]-x[0],x[-1]-x[-2])
            upper_critical=3*u/(rho*(x[-1]-x[0]-rho))
            assert graph[0][1]==start and graph[-1][:3]==[critical,free,0]
            assert critical<=upper_critical and start<=free and ((start==free)==(critical==0))
            if u==0 or all(y==-t for y,t in zip(x,reversed(x))):assert critical==0
            if critical:stats['positive_transition']+=1
            if len(graph)>=3:stats['multiple_switches']+=1
            uniform=A[(n-1)//2]+B[(n-1)//2]
            ols,alpha=ls_full(x,u)
            assert uniform>=free and ols>=free
            stats['full_OLS_matches_uncapped']+=int(ols==free)
            stats['rank_uniform_matches_uncapped']+=int(uniform==free)
            stats['switches']+=len(graph)-1
            stats['ordered_multiple_switches']+=int(group=='ordered' and len(graph)>=3)
            stats['analytic_pools']+=1
            subtypes[group]+=1
            base=dict(case=idx,group=group,orientation=orient,nodes=x,u=u,readings=3*n,uncapped=free,zero_cap=start,
                      critical=critical,critical_upper=upper_critical,uniform9=uniform,OLS_all=ols,OLS_contrast=alpha,
                      graph=graph)
            ledger.append(base)
            if site==tuple(map(F,prior['nodes'])) and u==prior['u']:
                assert [start,free,critical]==[F(prior[k]) for k in ('R0','Rfree','critical')]
                controls.append(idx)
            if group=='endpoint_limit':
                assert rho==h and critical>0
                limit.append(dict(case=idx,h=h,u=u,scaled_critical=h*critical,limit_critical=u/(1+u),
                      scaled_uncapped=h*free,limit_uncapped=2,scaled_zero=h*start,limit_zero=1+1/(1+u),
                      fractional_gain=(free-start)/free,supremum=u/(2+2*u)))
            # Keep every planned label. Identical T values and graph junctions share the raw record.
            slots=[Z,critical/2,critical,2*critical,one]
            cache={}
            for T in sorted(set(slots+[entry[0] for entry in graph])):
                where.update(T=T)
                item=lower(x,u,T,Q,len(witnesses))
                assert item['radius']<=ols
                item['case']=idx
                witnesses.append(item)
                cache[T]=item
                stats['signed_pairs']+=1
                stats['original_readings_per_sign']+=3*n
                stats['nonzero_tilt']+=int(item['b']!=0)
                stats['tilt_positive']+=int(item['b']>0)
                stats['tilt_negative']+=int(item['b']<0)
                stats['unit_conversions']+=len(GEOM)
            for h1,h2 in zip(graph,graph[1:]):
                assert h1[2]>h2[2]>=0 and h2[0]>h1[0]
                assert h2[1]-h1[1]==(h2[0]-h1[0])*h1[2]
            for vertex in graph:
                assert [cache[vertex[0]]['radius'],cache[vertex[0]]['active']]==[vertex[1],vertex[4]]
            for label,T in zip(cfg['check_T'],slots,strict=True):
                record=cache[T]
                V=record['radius']
                probes.append(dict(case=idx,label=label,T=T,witness=record['id'],sharp=V,
                     gain=(free-V)/free,improves=int(V<free),saturated9_OLS=record["saturated_fit_bound"],full_OLS=ols,
                     false_zero_cap_excludes_endpoint=int(start<V),endpoint_gap=V-start,
                     active_uses_distinct_nodes=int(record['axis']!=record['edge'])))
                stats['labelled_slots']+=1
                stats['gain_slots']+=int(V<free)
                stats['wrong_zero_cap_misses']+=int(start<V)
                stats['full_OLS_tie_slots']+=int(ols==V)
            signature=(start,free,critical,ols,[(q[0],q[1],q[2]) for q in graph])
            if orient==1:reflected=signature
            else:
                assert orient==-1 and reflected==signature
                stats['reflection_pairs']+=1
            if len(ledger)%200==0:print('checked',len(ledger),len(witnesses),flush=True)
    counts=cfg['counts']
    for group in ('irregular','endpoint_limit','ordered'):assert subtypes[group]==counts[group]
    assert len(ledger)==counts['all'] and len(probes)==counts['slots']
    assert len(controls)==2 and len(limit)==16
    assert stats['tilt_positive']==stats['tilt_negative']>0
    where.clear()
    where.update(stage='write')
    save('cases.csv',ledger)
    save('probes.csv',probes)
    save('pairs.csv',witnesses)
    save('limit.csv',limit)
    checkpoint('complete')
    return stats,subtypes,controls
def main():
    global GEOM
    start=time.monotonic()
    where.update(stage='seal')
    for f,h in json.loads((BASE/'frozen.json').read_bytes()).items():
        assert sha(BASE/f)==h
    for f in ['design.json','protocol.md','theory.md','data_citations.csv','frozen.json']:
        shutil.copyfile(BASE/f,OUT/f)
        outputs.append(f)
    GEOM=[tuple(F(g[j]) for j in ('m','X','L','epsilon')) for g in cfg['geometries']]
    dump('exposure.json',dict(public_only=True,physical_measurements=0,physical_validation=False,
         independent_instruments=0,independent_laboratories=0,independent_specimens=0,old_scans_rescored=0,
         inputs='Exact analytic grids and adversarial pairs. R143 to R146 model and R146 four site counterexample previously exposed.',
         units='C times 2 epsilon divided by (m X)^2. Analytic constants are not sensor calibrations.',
         interpretation='Deterministic worst case for a target under shared geometry. Repeated slots are not statistical trials.'))
    checkpoint('sealed')
    where.update(stage='outside')
    outside()
    checkpoint('outside')
    stats,groups,controls=sweep()
    outputs.append('checkpoint.json')
    dump('results.json',dict(round=147,status='completed_pending_review',physical_measurements=0,
        program_sha256=sha(Path(__file__)),proof_files_sha256={f:sha(OUT/f) for f in outputs},
        counts=stats,groups=groups,exposed_four_site_cases=controls,scope_control=1,
        ordered_diagnostic_both_multiple=stats['ordered_multiple_switches']==2,elapsed_seconds=time.monotonic()-start),False)
def timeout(*_):raise TimeoutError('fixed 120 second wall budget')
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise RuntimeError('use assertions and a fresh output directory')
    OUT=Path(sys.argv[-1])
    assert OUT.is_dir() and not (OUT/'results.json').exists() and not (OUT/'failure.json').exists()
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(cfg['time_limit_seconds'])
    try:main()
    except BaseException as exc:
        signal.alarm(0)
        dump('failure.json',dict(error=type(exc).__name__,reason=str(exc),where=where,
            verified_part_hashes={f:sha(OUT/f) for f in outputs if (OUT/f).exists()}),False)
        raise
    finally:signal.alarm(0)
