"""Audit R142 without calling the generator or importing its code.
python verify_transverse.py RUN ATTEMPT [PRIOR_RUN]
Local receipt and historical hashes are cross-checked when available.
Prints the report to stdout. Does not write to the evidence directories.
"""
import csv, json, sys, hashlib
from collections import Counter
from pathlib import Path
from functools import lru_cache
from datetime import datetime
from fractions import Fraction as Q
from itertools import combinations, product
import sympy as S

assert __debug__ and len(sys.argv) in (3,4)
D=Path(__file__).resolve().parent
R,A=map(Path,sys.argv[1:3])
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p):
    return json.loads(p.read_bytes())
def files(base,table):
    for f,h in table.items():
        assert sha(base/f)==h,f
def table(name):
    with (R/(name+'.csv')).open(newline='') as f:
        yield from csv.DictReader(f)
def vector(row,name):
    return tuple(map(Q,json.loads(row[name])))
def exact(values):
    return tuple(map(Q,values))
def dot(w,r):
    return sum(a*b for a,b in zip(w,r,strict=True))
def sgn(x):
    return 1 if x>0 else -1 if x<0 else 0
def record(d,*fields):
    return tuple(Q(d[x]) for x in fields)
Z=get(R/'results.json')
C=get(R/'design.json')
def param(key):
    return exact(C[key])
def receipts():
    assert sha(R/'results.json')=='52f815226f8f2d038fee3490f9d6ddbaa1ab5cd9e2defa03ccd311059b83ca64'
    assert sha(D/'frozen.json')==sha(R/'frozen.json')=='c3e31b2c9c18e81be21b1160082a63fe0a8fb09b814faf058cb6047c2eb766f3'
    assert sha(D/'transverse.py')==Z['program_sha256']=='285a3b4af29931e927125ddeaabaf892c89e90aca75f1139025d185d9066894c'
    files(D,get(D/'frozen.json'))
    files(R,Z['proof_files_sha256'])
    ck=get(R/'checkpoint.json')
    assert ck['phase']=='complete' and len(ck['hashes'])==16
    assert Z['proof_files_sha256']==dict(ck['hashes'],**{'checkpoint.json':sha(R/'checkpoint.json')})
    for n in ('theory.md','design.json','protocol.md','data_citations.csv','frozen.json'):
        assert sha(D/n)==sha(R/n)
    rec=get(D/'recovery.json')
    assert sha(A/'frozen.json')==rec['previous_freeze']
    files(A,rec['portable_attempt_files'])
    files(A,get(A/'frozen.json'))
    files(A,get(A/'checkpoint.json')['hashes'])
    assert sha(A/'identities.json')==sha(R/'identities.json')==sha(D/'algebra_checkpoint.json')
    assert get(A/'checkpoint.json')['phase']=='algebra' and not (A/'results.json').exists()
    for n in ('protocol.md','theory.md','design.json','data_citations.csv','replay.md'):
        assert sha(A/n)==sha(D/n)
    prior=get(A/'first_status.json')
    assert (prior['state'],prior['pid'],prior['identity'],prior['return_code'])==('failed',13522,'5254807',1)
    assert get(A/'failure.json')['error_type']=='AssertionError'
    assert 'line 164' in (A/'first_log.txt').read_text()
    orig=A/'original'
    if orig.exists():
        assert sha(orig/'manifest.json')==rec['saved_snapshot_manifest']
        files(orig,get(orig/'manifest.json'))
        for p in (orig/'run').iterdir():
            assert sha(p)==sha(A/'worker-original'/p.name)
    if len(sys.argv)==4:
        p=Path(sys.argv[3])
        assert C['previous_round_result_sha256']==sha(p/'results.json')
        assert C['previous_verification_sha256']==sha(p/'verification.json')
    if (R/'status.json').exists():
        st=get(R/'status.json')
        job=get(R/'job.json')
        assert (st['round'],st['state'],st['return_code'],st['pid'],st['identity'])==('round-142','completed',0,13778,'5973923')
        assert st['program']==job['program'] and Path(st['program']).name=='transverse.py'
        assert job['args']==['--resume-algebra'] and job['round']==st['round']
        assert st['result_sha256']==sha(R/'results.json')
        assert (R/'run.log').read_text().splitlines()==['sealed 6','resumed algebra checkpoint '+sha(A/'identities.json'),'algebra 7','dictionary 10','complete 16']
        elapsed=[(datetime.fromisoformat(s['ended_at_utc'])-datetime.fromisoformat(s['started_at_utc'])).total_seconds() for s in [prior,st]]
        assert elapsed==[1,4] and sum(elapsed)<C['time_limit_seconds']==120
    assert 0<Z['elapsed_seconds']<120 and Z['round']==C['round']==142
    assert Z['physical_measurements']==0 and Z['status']=='completed_pending_review'
    E=get(R/'exposure.json')
    assert E['public_only'] and not E['independent_physical_validation']
    assert all(E[k]==0 for k in ['prior_scans_rescored','new_acquisitions','independent_specimens','independent_laboratories','independent_instruments'])

def algebra():
    # Clear only denominators strictly positive on the sector.
    z,v,g,m,r,e,M,u,y,x,L=S.symbols('z v g m r e M u y x L',real=True)
    D0=z**4+z**2+1
    k=1+g-3*g*z**2*(1+z**2)/(2*D0)
    a=1+g-k
    W=k*z*z
    value=4*W*v-4*W+2*W**2+1-4*v+2*v**2
    radius=M*r+4*e/(m*r)**2
    quartic=y*y-m*m*x*x*(L*L-x*x)/(L*L-r*r)
    bump=(1-u*u)**3
    identities=dict(at_origin=k.subs(z,0)-(1+g),at_edge=k.subs(z,1)-1,
        growth_slack=2*D0*(g*z-a)-g*z*(1-z)**2*(2+z+2*z*z),
        growth_positive=2*D0*a-3*g*z*z*(1+z*z),
        interior_cap=D0*(1-W.subs(g,2))-(z-1)**2*(z+1)**2,
        convex_below=W-((2-g)*z*z+g*(1-(1-z**2)**2/D0))/2,
        convex_above=2*D0*(z*z-W)-g*z*z*(z*z+2)*(z*z-1),
        disk_slack=(2-v)*(1+m*m*v)-1-m*m-(1-v)*((1-m*m)+m*m*v),
        reading=value+1-2*(v+W-1)**2,
        upper_box_factor=1-value-2*(W+v)*(2-W-v),
        derivative=S.diff(radius,r)-M+8*e/(m*m*r**3),
        convex_span=S.diff(radius,r,2)-24*e/(m*m*r**4),
        equal_arc_world=S.diff(quartic,y,2)-2,
        bump_at_minus_one=S.diff(bump,u,2).subs(u,-1),
        bump_at_plus_one=S.diff(bump,u,2).subs(u,1))
    assert {n:str(S.cancel(val)) for n,val in identities.items()}==get(R/'identities.json')==dict.fromkeys(identities,'0')
    assert len(identities)==Z['exact_identities']==15
    for n in range(3):
        assert all(S.diff(bump,u,n).subs(u,t)==0 for t in (-1,1))
    assert S.cancel(k-((2-g)/2+3*g/(2*D0)))==0
    # Below: k>=0, 0<=g<=2. W<=1 on z<=1 or at g=2.
    # Above: W<=z^2 on z>=1. For g<2 we then have r=X and
    # the disk inequality with 0<m<=1 gives z^2<=2-v. Hence
    # 0<=v+W<=2 holds on every allowed trace, independent of the probe grid.
    for bound in (0,1,2):
        assert S.simplify(value.subs(v,bound-W))==[1,-1,1][bound]
    assert S.expand(quartic.subs({y:0,x:L}))==0
    assert S.cancel(quartic.subs({x:r,y:m*r}))==0

def positions(slopes,rows):
    return [(i,j,x,x*s) for i,s in enumerate(slopes) for j,x in enumerate(rows[i])]
@lru_cache(None)
def second(nodes):
    # Solve polynomial moments in the native coordinate.
    return exact(S.Matrix([[v**k for v in nodes] for k in range(3)]).LUsolve(S.Matrix([0,0,1])))
def dual(slopes,rows):
    return tuple(si*wj for si,xs in zip(second(slopes),rows) for wj in second(xs))

@lru_cache(None)
def rawfit(slopes,xs):
    pts=positions(slopes,(xs,)*3)
    A0=S.Matrix([[int(i==k)*t for k in range(3) for t in (1,x)]+[y*y,x*y,x*x] for i,j,x,y in pts])
    assert A0.det()!=0
    # Full normal equations. Target is column 6 in this ordering.
    e=S.eye(9)[:,6]
    w=exact(A0*((A0.T*A0).inv(method='DM')*e))
    assert w==dual(slopes,(xs,)*3)
    return w
def finite(slopes,rows):
    # The saturated quadratic contrast is forced. Independently test its
    # annihilation of the two freely varying longitudinal functions.
    w=dual(slopes,rows)
    buckets={}
    for a,(i,j,x,y) in zip(w,positions(slopes,rows)):
        b=buckets.setdefault(x,[0,0])
        b[0]+=a
        b[1]+=a*y
    return all(val==[0,0] for val in buckets.values())

def hidden(row,ss,sets):
    i0,j0=json.loads(row['impulse'])
    a,b,c=vector(row,'Q')
    u,v=vector(row,'selected_row_affine')
    g=vector(row,'G')
    l0,l1=vector(row,'y_factor')
    scale=Q(row['divide_by'])
    assert scale==c!=0 and c==dual(ss,sets)[3*i0+j0]
    assert sets[i0][j0]!=0 and sum(sets[i0][j0] in xs for xs in sets)<3
    assert len(g)==len(set().union(*sets))
    for i,j,x,y in positions(ss,sets):
        perturbation=sum(t*x**n for n,t in enumerate(g))*(l0+l1*y)
        raw=a*x*x+b*x*y+c*y*y+int(i==i0)*(u+v*x)
        assert raw==perturbation==int((i,j)==(i0,j0))
        assert (raw-perturbation)/scale==0
    assert c/scale==1

def matched(row,ss,xs,M,eps):
    pts=positions(ss,(xs,)*3)
    w=rawfit(ss,xs)
    assert w==vector(row,'weights')
    d=vector(row,'delta')
    # Columnwise envelope obtained after eliminating longitudinal height/tilt.
    coeff=[sum(w[k]*y*y for k,(i,j,x,y) in enumerate(pts) if j==l) for l in range(3)]
    assert sum(coeff)==1 and len(d)==3
    bias=M*sum(abs(c*x) for c,x in zip(coeff,xs))
    noise=eps*sum(map(abs,w))
    target=noise+bias
    assert record(row,'noise','bias','radius')==(noise,bias,target)
    assert all(t==-sgn(c)*M*abs(x) for t,x,c in zip(d,xs,coeff))
    # Explicit distinct positive radii for the C2 extension away from zero.
    for x in xs:
        if x:
            rad=min(abs(x-t) for t in set(xs)|{0} if x!=t)/3
            assert rad>0 and rad<abs(x)
            assert all(abs(x-t)>2*rad for t in xs if x!=t)
    a,b,c,*nuisance=vector(row,'quadratic_and_rows')
    assert len(nuisance)==6 and c==target
    raw=[a*x*x+b*x*y+c*y*y+nuisance[2*i]+x*nuisance[2*i+1] for i,j,x,y in pts]
    extra=[d[j]*y*y for i,j,x,y in pts]
    pre=vector(row,'pre_error')
    assert dot(w,raw)==target and dot(w,extra)==-bias and dot(w,pre)==noise
    for t in [-1,1]:
        err=[-t*eps*sgn(f) for f in w]
        assert tuple(-t*e for e in err)==pre
        assert all(t*(z+q)+e==0 for z,q,e in zip(raw,extra,err,strict=True))
    return target
def geometry():
    assert C['dictionary_rows']==C['dictionary_columns_per_row']==3
    grid=param('dictionary_x_over_X')
    assert grid==param('dictionary_slopes_over_m')==exact(['-1','-1/2',0,'1/2',1])
    triples=list(combinations(range(5),3))
    nodes=list(combinations(grid,3))
    lookup=get(R/'dictionary.json')
    assert list(map(tuple,lookup['ordered_triplets']))==triples
    assert lookup['by_tau']==Z['dictionary']
    invalid=iter(table('unmatched'))
    valid=iter(table('matched'))
    scores={t:{} for t in param('tau')}
    bad=0
    for si,ss in zip(triples,nodes):
        for ids in product(range(10),repeat=3):
            sets=tuple(nodes[j] for j in ids)
            classification=finite(ss,sets)
            assert classification==(len(set(ids))==1)
            if not classification:
                row=next(invalid)
                assert tuple(json.loads(row['slopes']))==si and tuple(json.loads(row['triplet_ids']))==ids
                hidden(row,ss,sets)
                bad+=1
                continue
            for t in scores:
                row=next(valid)
                assert tuple(json.loads(row['slopes']))==si and record(row,'triplet_id','tau')==(ids[0],t)
                scores[t][si,ids[0]]=matched(row,ss,sets[0],8*t,Q(1))
    assert next(invalid,None) is next(valid,None) is None
    assert Z['geometry_counts']==dict(total=10000,matched=100,unmatched=bad) and bad==9900
    for rec,t in zip(Z['dictionary'],scores,strict=True):
        cells=scores[t]
        assert len(cells)==rec['finite']==100 and rec['unbounded']==bad
        best=min(cells.values())
        bound=4+8*t if t<=1 else Q(12*S.integer_nthroot(t.numerator,3)[0]**2)
        assert record(rec,'tau','minimum','all_design_bound')==(t,best,bound)
        assert best>=bound
        assert rec['minimizers']==[[list(k[0]),k[1]] for k,val in cells.items() if val==best]
    return dict(layouts=10000,unbounded=bad,matched_per_ratio=100,matched_certificates=500,
        grid_minima=list(map(lambda a:str(min(a.values())),scores.values())))

def model(m,e,h,M,s,x):
    # Rebuild using c-k rather than computing the rational k formula directly.
    z=abs(x)/h
    R0=4*e/(m*h)**2+M*h
    loss=3*M*h*z**2*(1+z*z)/(2*(z**4+z*z+1))
    k=R0-loss
    assert 0<=loss<=M*abs(x) and k>=0
    v=(s/m)**2
    w=(x*m)**2*k/(4*e)
    assert 0<=w+v<=2
    intercept=e*(1+2*v*(v-2))
    pre=e*(2*(w+v-1)**2-1)
    surf=k*(x*s)**2+2*e*w*(w-2)
    assert abs(pre)<=e and pre==surf+intercept
    return k,w,surf,intercept,pre

def scale():
    cases=table('physical_cases')
    probes=table('sector_probes')
    spans=table('matched_spans')
    decisions=table('decision_controls')
    miss=table('single_shifts')
    c=Counter()
    ext=0
    choices=product(*(param(name) for name in ['m','projected_edge_span_X','error_eps','tau']))
    for index,(m,X,e,t) in enumerate(choices):
        rec=next(cases)
        assert record(rec,'case','m','X','eps','tau')==(index,m,X,e,t)
        L2,M,h,r=record(rec,'L_squared','M','h','radius')
        assert 0<m<=1 and L2==(1+m*m)*X*X and M>=0 and M*m*m*X**3==8*e*t
        assert 0<h<=X and r==4*e/(m*h)**2+M*h
        derivative=M-8*e/(m*m*h**3)
        assert (derivative==0 if t>=1 else derivative<0) and (h==X)==(t<=1)
        if t>=1:
            assert m*m*r**3==27*e*M*M
        wide=4*e/(m*X)**2+M*X
        assert Q(rec['widest'])==wide>=r and (wide==r)==(t<=1)
        c['widest_ties']+=wide==r
        ss=(-m,Q(0),m)
        xs=(-h,Q(0),h)
        pts=positions(ss,(xs,)*3)
        assert (vector(rec,'slope_order'),vector(rec,'knot_order'))==(ss,xs)
        raw=tuple(model(m,e,h,M,ss[i],x)[4] for i,j,x,y in pts)
        w=rawfit(ss,xs)
        assert vector(rec,'weights')==w and raw==vector(rec,'extremal_plus_raw')
        assert dot(w,raw)==e*sum(map(abs,w))==r-M*h and all(abs(z)==e for z in raw)
        c['cases']+=1
        for q,z in product(param('probe_s_over_m'),param('probe_x_over_X')):
            row=next(probes)
            s,x=q*m,z*X
            assert record(row,'case','s','x')==(index,s,x)
            ok=(x*x+(s*x)**2<=L2)
            assert row['eligible']==str(ok)
            names=('half_yy','w','H','intercept','pre_error')
            if ok:
                assert record(row,*names)==model(m,e,h,M,s,x)
                c['eligible']+=1
                ext+=abs(x)>X
            else:
                assert all(row[f]=='' for f in names)
            c['probes']+=1
        for ratio in param('stencil_ratios_x_over_X'):
            row=next(spans)
            assert record(row,'case','ratio')==(index,ratio)
            z=X*ratio
            rad=matched(row,ss,(-z,0*z,z),M,e)
            assert rad==4*e/(m*z)**2+M*z>=r and (rad==r)==(h==z)
            c['exact_spans']+=1
        for n in C['decision_centers_in_radii']:
            row=next(decisions)
            assert record(row,'case','shift')==(index,n)
            Y=vector(row,'readings')
            assert dot(w,Y)==r*n
            for d in (-1,1):
                for k,(i,j,x,y) in enumerate(pts):
                    _,_,surface,offset,_=model(m,e,h,M,ss[i],x)
                    assert Y[k]==n*r*y*y==n*r*y*y+d*(surface+offset)-d*raw[k]
            a,b=record(row,'lo','hi')
            assert (a,b)==((n-1)*r,(n+1)*r)
            assert row['decision']==('withhold' if a<=0<=b else 'negative' if b<0 else 'positive')
            c['translated_world_pairs']+=1
            c['refusal']+=a<=0<=b
        for d in param('single_positive_center_row_shift_over_X'):
            row=next(miss)
            assert record(row,'case','shift')==(index,d)
            sets=(xs,(-h,Q(0),h+X*d),xs)
            assert 0<h+X*d<h and not finite(ss,sets)
            hidden(row,ss,sets)
            c['unmatched_shifts']+=1
        p,u,v=record(rec,'quadratic_only_equal_arc','equal_arc_hidden_x2','equal_arc_hidden_x4')
        assert rec['equal_arc_local']=='unbounded'
        # Raw second differences on the individual half-spans.
        assert p==2*e*(1/(X*X)+1/L2)/(m*m)
        for s in ss:
            for x2 in (Q(0),L2/(1+s*s)):
                assert x2*(s*s+u+v*x2)==0
        c['equal_arc_unbounded']+=1
        w0,w1=record(rec,'mismatch_hidden_c','permitted_change_at_h')
        assert w0==2*r>M*h==w1
        assert all(w0*y*y*(1-(x/h)**2)==0 for i,j,x,y in pts)
        c['bound_violations']+=1
    assert all(next(it,None) is None for it in [cases,probes,spans,decisions,miss])
    assert c==Z['physical_scale_cases'] and ext>0
    assert [c[k] for k in ['cases','probes','exact_spans','translated_world_pairs','unmatched_shifts']]==[60,6300,300,300,180]
    neg=get(R/'outside.json')
    m=Q(C['outside_sector_control_m'])
    assert neg['x']=='L' and record(neg,'m','tau','s','w','normalized_pre_error')==(m,0,0,1+m*m,2*m**4-1)
    assert 2*m**4-1>1
    return dict(**c,outside_disk=c['probes']-c['eligible'],in_disk_longer_than_X=ext,
        equality_refusals=120,wide_witness_exceeds_unit=str(2*m**4-1))

if __name__=='__main__':
    receipts()
    algebra()
    grid=geometry()
    scales=scale()
    print(json.dumps(dict(verification_status='completed',round=142,result_sha256=sha(R/'results.json'),
        proof_files_sha256=Z['proof_files_sha256'],independent_verifier_sha256=sha(Path(__file__)),
        freeze_sha256=sha(D/'frozen.json'),first_failure_kept=True,identity_count=15,
        grid=grid,scales=scales,physical_validation=False),indent=2))
