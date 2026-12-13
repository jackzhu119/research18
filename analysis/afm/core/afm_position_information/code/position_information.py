"""R149. Displaced sample, sharp closures and location-only codes. Python standard library."""
import hashlib,sys,time,json,signal,shutil
from pathlib import Path
from fractions import Fraction as Q
from functools import lru_cache
from itertools import product,combinations
from collections import Counter

src=Path(__file__).resolve().parent
cfg=json.loads((src/'design.json').read_bytes())
Z,U,H=Q(0),Q(1),Q(1,2)
m,X,L,eps,rho=[Q(cfg['geometry'][k]) for k in ('m','X','L','epsilon','rho')]
scale=2*eps/(m*X)**2
n=cfg['tiles']
grid=tuple(i*rho/n for i in range(n+1))
counts=Counter()
files={}
state={}
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def encode(obj):return json.dumps(obj,default=str,separators=(',',':'),allow_nan=False)
def save(name,obj,log=True):
    p=out/(name+'.part')
    p.write_text(json.dumps(obj,indent=2,default=str,allow_nan=False)+'\n')
    p.replace(out/name)
    if log:files[name]=sha(out/name)
def seal(phase):
    save('checkpoint.json',dict(phase=phase,counts=counts,files=files),False)
    print(phase,dict(counts),flush=True)
def sign(z):return int(z>0)-int(z<0)
def records():
    P=cfg['proportional']
    for u,k in product(map(Q,P['u']),map(Q,P['kappa'])):
        yield dict(name='proportional',u=u,T=u/2,V=u/2,H=k*(1+u),D=k*u,kappa=k,
                   retains=k<=1,rule='increasing' if k<=1 else 'decreasing')
    for name,u,T,V,A,D,retains,rule in cfg['general']:
        yield dict(name=name,u=Q(u),T=Q(T),V=Q(V),H=Q(A),D=Q(D),kappa=None,retains=retains,rule=rule)
def rad(t,p):
    r=abs(t)
    u=p['u']
    return 2+u+((1+u)*r*r+u*r**3)/(2*(1-r*r))+(p['T']+p['V'])*r/2
def shift(t,p):return (p['H']*t*t+p['D']*t)/(2*(1-t*t))
def sites(s):
    return [(j,x) for j in (-1,0,1) for x in (-U,s if j==1 else Z,U)]
def dot(w,t):return sum((a*b for a,b in zip(w,t,strict=True)),Z)
def data(p,a):
    return [Z]*6+[-a*p['D'],-a*p['H'],a*p['D']]
def basis(j,x):
    return [x*x,j*x*x,j*j*x*x]+[v if j==r else Z for r in (-1,0,1) for v in (U,x)]
@lru_cache(None)
def inverse(s):
    M=[basis(j,x)+[Q(k==i) for k in range(9)] for i,(j,x) in enumerate(sites(s))]
    for k in range(9):
        pivot=next(i for i in range(k,9) if M[i][k])
        M[k],M[pivot]=M[pivot],M[k]
        M[k]=[v/M[k][k] for v in M[k]]
        for i in range(9):
            if i!=k:M[i]=[v-M[i][k]*r for v,r in zip(M[i],M[k])]
    return [line[9:] for line in M]
def solve(s,y):return [dot(row,y) for row in inverse(s)]
def center(s,y):
    def contrast(i):return (y[i]+y[i+2])/2-y[i+1]
    return contrast(0)/2-contrast(3)+(contrast(6)+s*(y[8]-y[6])/2)/(2*(1-s*s))
def soft(t,d):
    if abs(t)>=d:return abs(t)
    return (3*d+6*t*t/d-t**4/d**3)/8
def make_world(p,y,s,side,power):
    d=(1-abs(s))/(1<<power)
    st=sites(s)
    a=inverse(s)[2]
    T,V,u=p['T'],p['V'],p['u']
    cubic=-side*sign(s)*T
    slope=-side*sign(s)*V
    w={-U:-side*u,U:-side*u,Z:Z,s:side*u*abs(s)}
    assert w[Z]==0
    g=[cubic*x**3 for j,x in st]
    linear=[slope*j*x*soft(x-s,d) for j,x in st]
    wedge=[w[x]*(j*x)**2 for j,x in st]
    noise=[-H*side*sign(t) for t in a]
    parts=[-side*dot(a,v) for v in (noise,wedge,g,linear)]
    gap=3*d*V*abs(s)/(16*(1-s*s))
    assert parts==[Q(3,2)+H/(1-s*s),u*H*(1+(1+abs(s)**3)/(1-s*s)),T*abs(s)/2,V*abs(s)/2-gap]
    assert sum(parts)+gap==rad(s,p)
    right=[z-h-q-v-e for z,h,q,v,e in zip(y,g,linear,wedge,noise,strict=True)]
    theta=solve(s,right)
    c=center(s,y)
    assert c==dot(a,y)==solve(s,y)[2] and theta[2]==c+side*(rad(s,p)-gap)
    assert 0<d<=1-abs(s) and all(abs(t)<=H for t in noise)
    for idx,(j,x) in enumerate(st):
        assert abs(w[x])<=u*abs(x) and X**2*x**2*(1+(j*m)**2)<=L**2
        base=dot(theta,basis(j,x))
        assert 2*eps*(base+g[idx]+linear[idx]+wedge[idx]+noise[idx])==2*eps*y[idx]
    counts['raw_checks']+=9
    counts['unattained_worlds']+=int(bool(gap))
    return dict(s=s,side=side,power=power,delta=d,cubic=cubic,soft_multiplier=slope,
                adjustments=sorted(w.items()),parts=parts,noise=noise,theta=theta,center=c,
                limit=c+side*rad(s,p),gap=gap,physical_C=scale*theta[2])
def check_model(p):
    # Positive-side test for the final cell. General controls have u=0.
    if p['kappa'] is not None:
        assert p['T']+p['V']==p['u'] and p['H']==p['kappa']*(1+p['u']) and p['D']==p['kappa']*p['u']
        assert all(shift(s,p)==p['kappa']*(rad(s,p)-rad(Z,p)) for s in grid)
        ok=p['kappa']<=1
    else:
        assert p['u']==0
        a=p['T']+p['V']
        def deriv(s):return a*(1-s*s)**2+2*(1-p['H'])*s-p['D']*(1+s*s)
        if p['name'] in ('contact_up','interior','steep'):
            assert p['H']>=1 and a==1 and deriv(rho)<=0
            if p['name']=='interior':assert deriv(Q(1,4))==0
            if p['name']=='contact_up':assert deriv(rho)==0
            if p['name']=='steep':assert deriv(Z)<0
            ok=deriv(rho)==0
        else:
            assert a==p['H']==0 and 0<p['D']<1 and deriv(Z)<0<=deriv(rho)
            ok=deriv(rho)>0
    assert ok==p['retains']
def cell(p,l,r):
    assert 0<=l<r<=rho
    def q(x):return rad(x,p)-shift(x,p)
    cand=[l,r]
    if p['rule']=='turn at 1/4' and l<Q(1,4)<r:cand.append(Q(1,4))
    a=max(cand,key=q)
    P=rad(r,p)+shift(r,p)
    F=(P+q(a))/2
    assert rad(r,p)<=F<=P
    return a,P,F
def raw_pairs(i,p,write):
    for s,ds,k in product(map(Q,cfg['world_offsets']),cfg['signed_data'],cfg['smoothing_powers']):
        y=data(p,ds)
        worlds=[make_world(p,y,s,side,k) for side in (-1,1)]
        assert worlds[1]['limit']-worlds[0]['limit']==2*rad(s,p)
        assert worlds[1]['gap']==worlds[0]['gap']
        # Translate a closure so its left end is zero using a free v^2 shift.
        move=-worlds[0]['limit']
        moved=[value+move*(j*x)**2 for value,(j,x) in zip(y,sites(s))]
        assert center(s,moved)==rad(s,p)
        write(dict(kind='point',model=i,Y=y,worlds=worlds,nominal=center(Z,y),
                   nominal_required=rad(s,p)+abs(center(Z,y)-center(s,y)),translate=move,
                   zero_attained=not bool(p['V']*s),positive_margin=False))
        counts['main_world_pairs']+=1
def cells(i,p,write):
    matrix={}
    for j,k in combinations(range(n+1),2):
        l,r=grid[j],grid[k]
        a,P,F=cell(p,l,r)
        y=data(p,1)
        worlds=[make_world(p,y,a,-1,24),make_world(p,y,r,1,24)]
        assert worlds[1]['limit']-worlds[0]['limit']==2*F
        assert worlds[1]['limit']-center(Z,y)==P
        assert worlds[1]['theta'][2]-worlds[0]['theta'][2]==2*F-sum(x['gap'] for x in worlds)
        write(dict(kind='span',model=i,tiles=[j,k],left=l,right=r,Y=y,low_site=a,
                   P=P,max_Q=rad(a,p)-shift(a,p),radius=F,worlds=worlds,physical_radius=scale*F))
        matrix[j,k]=F
        counts['cell_world_pairs']+=1
        counts['interior_maxima']+=int(l<a<r and F>(P+max(rad(t,p)-shift(t,p) for t in (l,r)))/2)
    return matrix
def partitions(i=0,blocks=()):
    # Each block is a bitmask of elementary position tiles in a single message.
    if i==n:
        yield blocks
        return
    for k,block in enumerate(blocks):
        yield from partitions(i+1,blocks[:k]+(block|(1<<i),)+blocks[k+1:])
    yield from partitions(i+1,blocks+(1<<i,))
def grid_frontier(p,values,patterns):
    scores={}
    summary=Counter()
    winners=Counter()
    digest=hashlib.sha256()
    for sizes,indices,contig in patterns:
        if p['kappa'] is None and not contig:continue
        cost=max(values[x] for x in indices)
        digest.update((encode([sizes,cost])+'\n').encode())
        for name in (['all','contiguous'] if contig else ['all']):
            key=name+str(len(sizes))
            summary[key]+=1
            if key not in scores or scores[key][0]>cost:
                scores[key]=(cost,sizes)
                winners[key]=1
            elif scores[key][0]==cost:winners[key]+=1
    # Check exact minima by greedy span extension at every distinct matrix value.
    greedy=[]
    for val in sorted(set(values.values())):
        ends=[0]
        while ends[-1]!=n:
            j=ends[-1]
            nxt=[k for k in range(j+1,n+1) if values[j,k]<=val]
            if not nxt:break
            ends.append(max(nxt))
        greedy.append([val,ends])
    for K in range(1,n+1):
        predicted=min(v for v,E in greedy if E[-1]==n and len(E)<=K+1)
        assert scores['all'+str(K)][0]==predicted==scores['contiguous'+str(K)][0]
    assert sum(summary['contiguous'+str(k)] for k in range(1,n+1))==1<<(n-1)
    scanned=sum(summary['all'+str(k)] for k in range(1,n+1))
    assert scanned==(4140 if p['kappa'] is not None else 128)
    counts['tested_tile_partitions']+=scanned
    return dict(scanned=scanned,counts=summary,optima=scores,tie_counts=winners,greedy=greedy,sha256=digest.hexdigest())
def inverse_site(p,target):
    r0=rad(Z,p)
    a,b=Z,rho
    for _ in range(cfg['bracket_steps']):
        h=(a+b)/2
        v=rad(h,p)-r0
        if v<=target:a=h
        if v>=target:b=h
    assert rad(a,p)-r0<=target<=rad(b,p)-r0 and b-a<=rho/2**cfg['bracket_steps']
    return a,b
def plan(i,p,K,M,summary):
    assert n%K==0
    oracle=rad(rho,p)
    grid_best=summary['optima']['contiguous'+str(K)][0]
    step=n//K
    uniform=max(M[j,j+step] for j in range(0,n,step))
    nominal=oracle+shift(rho,p)
    assert oracle<=grid_best<=uniform<=nominal
    rec=dict(model=i,K=K,oracle=oracle,grid_best=grid_best,uniform=uniform,
             nominal_honest=nominal,nominal_assumed=rad(Z,p),finite_oracle=p['retains'])
    k=p['kappa']
    counts['design']+=1
    if k is None:
        rec['scope']='grid optimum only'
        return rec
    r0=rad(Z,p)
    xm=oracle-r0
    q=(k-1)/(k+1) if k>1 else Z
    optimum=r0+xm/(1-q**K)
    cuts=[xm*(1-q**j)/(1-q**K) if k>1 else j*xm/K for j in range(K+1)]
    base=[j*xm/K for j in range(K+1)]
    def rate(x,y):return r0+((1+k)*y+(1-k)*(x if k>1 else y))/2
    costs=[rate(x,y) for x,y in zip(cuts,cuts[1:])]
    regular=max(rate(x,y) for x,y in zip(base,base[1:]))
    assert K==len(costs) and max(costs)==optimum and optimum<=grid_best
    assert (optimum<regular and optimum<uniform)==(k>1 and K>1)
    if k>1:
        assert len(set(costs))==1
        excess=optimum-oracle
        assert q**K==excess/(xm+excess)<q**(K-1)
    else:assert regular==uniform==oracle==optimum
    brackets=[inverse_site(p,v) for v in cuts[1:-1]]
    assert all(y<z for (_,y),(z,_) in zip(brackets,brackets[1:]))
    counts['strict_over_both']+=int(optimum<uniform and optimum<regular)
    rec.update(scope='all location codes',q=q,optimum=optimum,x_cuts=cuts,
               site_brackets=brackets,cell_radii=costs,equal_radius=regular,physical_optimum=scale*optimum,
               bits=(K-1).bit_length(),least_labels_at_this_radius=K if k>1 else 1)
    return rec

def failures():
    # Exact pairs without smoothness costs. The second family explicitly removes the V restriction.
    examples=[]
    for k in cfg['scale_powers']:
        h=Q(1,1<<k)
        D=1/h**2
        y=[Z]*6+[-D,Z,D]
        a,b=solve(Z,y),solve(h,y)
        assert a[2]==0 and b[2]==D*h/(2*(1-h*h))
        for s,w in [(Z,a),(h,b)]:assert [dot(basis(j,x),w) for j,x in sites(s)]==y
        examples.append(dict(kind='unknown_location',power=k,positions=[Z,h],data=y,theta=[a,b]))
        null=solve(h,[D*j*x**3 for j,x in sites(h)])
        assert null[2]==D*h/2
        assert all(dot(basis(j,x),null)-D*j*x**3==0 for j,x in sites(h))
        examples.append(dict(kind='no_mixed_cap',power=k,location=h,theta=null,extra_v_z2=-D,opposite='negate',data=[Z]*9))
    counts['nonfinite_controls']=len(examples)
    return examples
def run():
    start=time.monotonic()
    state.update(phase='start')
    sealdata=json.loads((src/'frozen.json').read_bytes())
    assert all(sha(src/k)==v for k,v in sealdata.items())
    assert X*X*(1+m*m)==L*L and scale==Q(2,9) and n==8
    for name in ('frozen.json','protocol.md','theory.md','data_citations.csv','design.json'):
        shutil.copyfile(src/name,out/name)
        files[name]=sha(out/name)
    save('exposure.json',dict(public_only=True,physical_validation=False,physical_measurements=0,
         independent_specimens=0,independent_instruments=0,independent_laboratories=0,old_scans_rescored=0,
         prior='R143 through R148 exposed theory. Digital worlds only. No sample-level inference.',
         evidence='Analytic envelopes of bounded observed contrasts, no selected physical readings. No raw input.',
         unit=scale))
    models=list(records())
    save('models.json',models)
    save('counterexamples.json',failures())
    patterns=[]
    for blocks in partitions():
        spans=[((x&-x).bit_length()-1,x.bit_length()) for x in blocks]
        patterns.append((blocks,spans,all(x.bit_count()==j-i for x,(i,j) in zip(blocks,spans))))
    assert len(patterns)==4140 and len(set(t[0] for t in patterns))==4140
    seal('preliminaries')
    for i,p in enumerate(models):
        state.update(phase='model',model=i)
        group='proportional' if p['kappa'] is not None else 'general'
        check_model(p)
        counts[group]+=1
        key='worlds_%02d.jsonl'%i
        with (out/(key+'.part')).open('x') as f:
            def write(r):f.write(encode(r)+'\n')
            raw_pairs(i,p,write)
            M=cells(i,p,write)
        (out/(key+'.part')).replace(out/key)
        files[key]=sha(out/key)
        counts['cells']+=len(M)
        tab=grid_frontier(p,M,patterns)
        plans=[plan(i,p,K,M,tab) for K in cfg['code_sizes']]
        save('design_%02d.json'%i,dict(model=i,table=tab,plans=plans))
        seal('model_%02d'%i)
    assert all(counts[k]==v for k,v in cfg['labels'].items())
    assert counts['raw_checks']==9*2*(counts['main_world_pairs']+counts['cell_world_pairs'])
    assert counts['interior_maxima']>0
    state.update(phase='finish')
    seal('complete')
    files['checkpoint.json']=sha(out/'checkpoint.json')
    save('results.json',dict(round=149,status='completed_pending_review',physical_measurements=0,
           program_sha256=sha(Path(__file__)),elapsed_seconds=time.monotonic()-start,
           proof_files_sha256=files,counts=counts,unit=scale),False)
def timeout(*_):raise TimeoutError('preset wall limit')
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise RuntimeError('supply one fresh run directory, assertions enabled')
    out=Path(sys.argv[1])
    assert out.is_dir() and not any((out/n).exists() for n in ('failure.json','results.json','checkpoint.json'))
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(cfg['time_limit_seconds'])
    try:run()
    except BaseException as exc:
        signal.alarm(0)
        save('failure.json',dict(state=state,kind=type(exc).__name__,error=str(exc),counts=counts,files=files),False)
        raise
    finally:signal.alarm(0)
