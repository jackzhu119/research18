"""R142. A transverse second derivative with an anchored modulus. No scan inputs."""
import csv
from fractions import Fraction as F
import hashlib
import itertools as it
from functools import lru_cache
import json
import math
from pathlib import Path
import shutil
import signal
import sys
import time

import sympy as S

BASE=Path(__file__).resolve().parent
C=json.loads((BASE/'design.json').read_text())
ONE=F(1)
ZERO=F(0)
FILES=[]
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def enc(x):
    return json.dumps(x,ensure_ascii=False,allow_nan=False,default=str,separators=(',',':'))
def dump(n,x,proof=True):
    p=OUT/('.'+n+'.tmp')
    p.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,default=str,indent=2)+'\n')
    p.replace(OUT/n)
    if proof:
        FILES.append(n)
def save(n,data):
    assert data
    temp=OUT/('.'+n+'.tmp')
    with temp.open('w',newline='') as f:
        writer=csv.DictWriter(f,list(data[0]))
        writer.writeheader()
        for row in data:
            writer.writerow({k:enc(v) if isinstance(v,(list,tuple,dict)) else v for k,v in row.items()})
    temp.replace(OUT/n)
    FILES.append(n)
def progress(phase):
    dump('checkpoint.json',dict(phase=phase,hashes={f:sha(OUT/f) for f in FILES}),False)
    print(phase,len(FILES),flush=True)
def qs(key):
    return [F(t) for t in C[key]]
def sign(v):
    return (v>0)-(v<0)
def ip(a,b):
    return sum((x*y for x,y in zip(a,b,strict=True)),ZERO)
def norm(a):
    return sum(map(abs,a),ZERO)
def cube_root(t):
    def integer(n):
        i=0
        while i**3<n:
            i+=1
        assert i**3==n
        return i
    return F(integer(t.numerator),integer(t.denominator))
def poly(coefs,x):
    v=ZERO
    for a in reversed(coefs):
        v=v*x+a
    return v

@lru_cache(None)
def cardinal(nodes,i):
    v=[ONE]
    for k,x in enumerate(nodes):
        if k==i:
            continue
        v=[(a-x*b)/(nodes[i]-x) for a,b in zip([ZERO]+v,v+[ZERO])]
    assert all(poly(v,y)==int(k==i) for k,y in enumerate(nodes))
    return tuple(v)
def lead(nodes):
    return [cardinal(tuple(nodes),i)[-1] for i in range(len(nodes))]
def weights(slopes,sets):
    return [b*a for b,xs in zip(lead(slopes),sets,strict=True) for a in lead(xs)]
def design(slopes,sets):
    return [[x*x,s*x*x,s*s*x*x]+[v if l==i else ZERO for l in range(3) for v in [ONE,x]]
            for i,(s,xs) in enumerate(zip(slopes,sets,strict=True)) for x in xs]
def fit_matrix(slopes,sets):
    A=S.Matrix(design(slopes,sets))
    inv=A.inv(method='DM')
    assert inv*A==S.eye(9)
    inv=[[F(x) for x in row] for row in inv.tolist()]
    assert inv[2]==weights(slopes,sets)
    return inv

def identities():
    z,v,g,u,m,x,s,y,p,q,e,h,L,M=S.symbols('z v g u m x s y p q e h L M', real=True)
    D=1+z**2+z**4
    K=1-g/2+3*g/(2*D)
    W=z**2*K
    f=4*(v*W-W+W**2/2)+2*(1-v)**2-1
    R=4*e/(m**2*h**2)+M*h
    checks={
        'at_origin':K.subs(z,0)-(1+g),
        'at_edge':K.subs(z,1)-1,
        'growth_slack':2*D*(g*z-(1+g-K))-g*z*(z-1)**2*(2*z**2+z+2),
        'growth_positive':2*D*(1+g-K)-3*g*(z*z+z**4),
        'interior_cap':D*(1-W.subs(g,2))-(z*z-1)**2,
        'convex_below':2*D*(1-W)-(2-g)*D*(1-z*z)-g*(1-z*z)**2,
        'convex_above':2*D*(z**2-W)-g*z*z*(z*z-1)*(z*z+2),
        'disk_slack':(2-v)*(1+m**2*v)-(1+m**2)-(1-v)*(1-m**2*(1-v)),
        'reading':f-(2*(W+v-1)**2-1),
        'upper_box_factor':1-f-2*(2-W-v)*(W+v),
        'derivative':S.diff(R,h)*m**2*h**3-(M*m**2*h**3-8*e),
        'convex_span':S.diff(R,h,2)*m**2*h**4-24*e,
        'equal_arc_world':S.diff(y**2-m*m*x*x*(L*L-x*x)/(L*L-h*h),y,2)/2-1,
        'bump_at_minus_one':S.diff((1-u*u)**3,u,2).subs(u,-1),
        'bump_at_plus_one':S.diff((1-u*u)**3,u,2).subs(u,1),
    }
    proof={k:str(S.cancel(b)) for k,b in checks.items()}
    assert all(v0=='0' for v0 in proof.values())
    dump('identities.json',proof)
    return len(proof)

def hidden_unmatched(slopes,sets):
    """Subtract an unrestricted height-linear-in-y reading impulse from a quadratic fit."""
    loc=sorted(set(it.chain.from_iterable(sets)))
    X=next(t for t in loc if t and sum(t in ts for ts in sets)<3)
    incident=[i for i,xs in enumerate(sets) if X in xs]
    i=incident[0]
    j=sets[i].index(X)
    G=cardinal(tuple(loc),loc.index(X))
    if len(incident)==1:
        intercept,linear=ONE,ZERO
    else:
        y2=slopes[incident[1]]*X
        linear=1/(slopes[i]*X-y2)
        intercept=-y2*linear
    U=cardinal(tuple(sets[i]),j)
    Q=tuple(U[-1]*z for z in cardinal(tuple(slopes),i))
    cj=Q[2]
    assert cj!=0
    for k,(s,ts) in enumerate(zip(slopes,sets,strict=True)):
        angular=poly(Q,s)
        for l,x in enumerate(ts):
            nuisance=U[0]+U[1]*x if i==k else ZERO
            spur=poly(G,x)*(intercept+linear*s*x)
            assert spur==int(i==k and j==l)
            assert angular*x*x+nuisance==spur
    # H=(Q(x,y)-G(x)*(intercept+linear*y))/cj. The affine row terms are divided by cj too.
    return dict(impulse=[i,j],Q=Q,selected_row_affine=U[:2],G=G,y_factor=[intercept,linear],divide_by=cj)

def matched(slopes,xs,M,eps,inv):
    sets=[xs]*3
    ax=lead(xs)
    bs=lead(slopes)
    w=weights(slopes,sets)
    err=eps*norm(w)
    bias=M*sum(abs(a)*abs(x)**3 for a,x in zip(ax,xs))
    assert err==eps*norm(ax)*norm(bs)
    delta=[-M*abs(x)*sign(a) for a,x in zip(ax,xs)]
    q=[d*(s*x)**2 for s in slopes for d,x in zip(delta,xs)]
    rhs=[eps*sign(u)-d for u,d in zip(w,q)]
    coef=[ip(row,rhs) for row in inv]
    assert coef[2]==err+bias
    A=design(slopes,sets)
    pre=[ip(row,coef)+d for row,d in zip(A,q)]
    assert all(abs(v)==eps and u*v>0 for v,u in zip(pre,w))
    # pre includes the local perturbation q. Only the quadratic plus row terms
    # reproduce the target coefficient under the contrast.
    assert ip(w,q)==-bias
    assert ip(w,pre)==err==coef[2]-bias
    assert ip(w,[p-d for p,d in zip(pre,q,strict=True)])==coef[2]
    assert all(abs(d)<=M*abs(x) for d,x in zip(delta,xs))
    # Opposite errors give zero observations. Opposite surfaces attain the other endpoint.
    return dict(noise=err,bias=bias,radius=coef[2],weights=w,delta=delta,quadratic_and_rows=coef,pre_error=pre)

def dictionary():
    slopes=qs('dictionary_slopes_over_m')
    nodes=qs('dictionary_x_over_X')
    assert len(slopes)==len(nodes)==5 and C['dictionary_rows']==C['dictionary_columns_per_row']==3
    I=list(it.combinations(range(5),3))
    triplets=[tuple(nodes[k] for k in v) for v in I]
    failed=[]
    ok=[]
    for ii in I:
        abc=tuple(slopes[i] for i in ii)
        for indices in it.product(range(len(I)),repeat=3):
            sets=tuple(triplets[i] for i in indices)
            if len(set(indices))!=1:
                cert=hidden_unmatched(abc,sets)
                failed.append(dict(slopes=ii,triplet_ids=indices,**cert))
                continue
            inv=fit_matrix(abc,sets)
            for tau in qs('tau'):
                cert=matched(abc,sets[0],8*tau,ONE,inv)
                ok.append(dict(slopes=ii,triplet_id=indices[0],tau=tau,**cert))
    assert len(failed)==9900 and len(ok)==500
    save('unmatched.csv',failed)
    save('matched.csv',ok)
    summary=[]
    for tau in qs('tau'):
        trial=[r for r in ok if r['tau']==tau]
        best=min(r['radius'] for r in trial)
        opt=4+8*tau if tau<=1 else 12*cube_root(tau)**2
        assert len(trial)==100 and best>=opt
        summary.append(dict(tau=tau,finite=len(trial),unbounded=len(failed),minimum=best,all_design_bound=opt,
                      minimizers=[[r['slopes'],r['triplet_id']] for r in trial if r['radius']==best]))
    dump('dictionary.json',dict(ordered_triplets=I,by_tau=summary))
    return summary
def witness(m,X,eps,M,h,s,x):
    B=4*eps/(m*m*h*h)
    g=M*h/B
    assert 0<=g<=2
    z2=(x/h)**2
    k=B*(1-g/2+3*g/(2*(1+z2+z2*z2)))
    w=m*m*x*x*k/(4*eps)
    v=s*s/(m*m)
    c=B+M*h
    assert ZERO<=c-k<=M*abs(x)
    if z2>1 and g<2:
        assert h==X and w<=z2<=(1+m*m)/(1+m*m*v)<=2-v
    else:
        assert w<=1
    Fxy=k*(x*s)**2 + 4*eps*(w*w/2-w)
    offset=eps*(2*(1-v)**2-1)
    pre=Fxy+offset
    assert 0<=w<=2-v and pre==eps*(2*(w+v-1)**2-1)
    assert abs(pre)<=eps
    return k,w,Fxy,offset,pre

def physical():
    records=[]
    probes=[]
    aligned=[]
    translated=[]
    failures=[]
    for cid,(m,X,eps,tau) in enumerate(it.product(qs('m'),qs('projected_edge_span_X'),qs('error_eps'),qs('tau'))):
        L2=(1+m*m)*X*X
        M=8*eps*tau/(m*m*X**3)
        h=X if tau<=1 else X/cube_root(tau)
        R=4*eps/(m*m*h*h)+M*h
        B=4*eps/(m*m*X*X)
        assert 0<h<=X and R==B*(1+2*tau if tau<=1 else 3*cube_root(tau)**2)
        if tau>1:
            assert R**3==27*eps*M*M/(m*m)
        slopes=(-m,ZERO,m)
        knots=(-h,ZERO,h)
        W=weights(slopes,[knots]*3)
        raw=[]
        for s in slopes:
            for x in knots:
                k,ww,f,intercept,value=witness(m,X,eps,M,h,s,x)
                assert abs(value)==eps
                raw.append(value)
        assert (ip(W,raw)==R-M*h and ip(W,raw)==eps*norm(W))
        # The hidden smooth surface has noiseless stencil value R-M*h, with exactly M*h bias.
        for shift in C['decision_centers_in_radii']:
            q=R*shift
            data=[q*(x*s)**2 for s in slopes for x in knots]
            for direction in (-1,1):
                for i,(s,x) in enumerate(it.product(slopes,knots)):
                    k,w,Fxy,offset,pre=witness(m,X,eps,M,h,s,x)
                    shifted=(q+direction*k)*(s*x)**2 + direction*4*eps*(w*w/2-w)
                    opposite=-direction*raw[i]
                    assert abs(opposite)<=eps and shifted+direction*offset+opposite==data[i]
            center=ip(W,data)
            assert center==q
            decision='positive' if center-R>0 else 'negative' if center+R<0 else 'withhold'
            assert (decision=='withhold')==(abs(shift)<=1)
            translated.append(dict(case=cid,shift=shift,readings=data,lo=center-R,hi=center+R,decision=decision))
        widest=None
        for ratio in qs('stencil_ratios_x_over_X'):
            t=X*ratio
            sites=(-t,ZERO,t)
            inv=fit_matrix(slopes,[sites]*3)
            cert=matched(slopes,sites,M,eps,inv)
            assert cert['radius']==4*eps/(m*m*t*t)+M*t
            assert (cert['radius']==R)==(t==h)
            assert cert['radius']>=R
            if t==X:
                widest=cert['radius']
            aligned.append(dict(case=cid,ratio=ratio,**cert))
        assert widest==B+M*X
        # R141 equal physical lengths. Squared coordinates suffice even for irrational L.
        P2=2*eps*(2*(1+m*m)/(m*m)-1)/L2
        assert B-P2==2*eps/L2
        coeff_x2=-m*m*L2/(L2-X*X)
        coeff_x4=m*m/(L2-X*X)
        for s in slopes:
            for x2 in (L2/(1+s*s),ZERO,L2/(1+s*s)):
                assert s*s*x2+coeff_x2*x2+coeff_x4*x2*x2==0
        # Explicit violation of the local smoothness assumption on the matched array.
        for s in slopes:
            for x in knots:
                assert 2*R*(x*s)**2*(1-x*x/(h*h))==0
        assert 2*R>M*h
        records.append(dict(case=cid,m=m,X=X,L_squared=L2,eps=eps,tau=tau,M=M,h=h,radius=R,
                   widest=widest,quadratic_only_equal_arc=P2,equal_arc_local='unbounded',
                   equal_arc_hidden_x2=coeff_x2,equal_arc_hidden_x4=coeff_x4,
                   slope_order=slopes,knot_order=knots,weights=W,extremal_plus_raw=raw,
                   mismatch_hidden_c=2*R,permitted_change_at_h=M*h))
        for sratio,xratio in it.product(qs('probe_s_over_m'),qs('probe_x_over_X')):
            s,x=sratio*m,xratio*X
            eligible=x*x*(1+s*s)<=L2
            values=witness(m,X,eps,M,h,s,x) if eligible else ['']*5
            probes.append(dict(case=cid,s=s,x=x,eligible=eligible,half_yy=values[0],w=values[1],
                               H=values[2],intercept=values[3],pre_error=values[4]))
        for shift in qs('single_positive_center_row_shift_over_X'):
            changed=(-h,ZERO,h+shift*X)
            assert 0<changed[2]<h
            assert h<=X and h*h*(1+m*m)<=L2
            cert=hidden_unmatched(slopes,[knots,changed,knots])
            failures.append(dict(case=cid,shift=shift,**cert))
    assert len(records)==60 and len(probes)==6300 and len(aligned)==300 and len(translated)==300 and len(failures)==180
    save('physical_cases.csv',records)
    save('sector_probes.csv',probes)
    save('matched_spans.csv',aligned)
    save('decision_controls.csv',translated)
    save('single_shifts.csv',failures)
    mm=F(C['outside_sector_control_m'])
    w=1+mm**2
    val=2*(w-1)**2-1
    assert mm>1 and val>1
    dump('outside.json',dict(m=mm,tau=0,s=0,x='L',w=w,normalized_pre_error=val,
        conclusion='this analytic witness fails outside its assumptions'))
    return dict(cases=len(records),widest_ties=sum(r['radius']==r['widest'] for r in records),
             probes=len(probes),eligible=sum(r['eligible'] for r in probes),
             exact_spans=len(aligned),translated_world_pairs=len(translated),
             refusal=sum(r['decision']=='withhold' for r in translated),unmatched_shifts=len(failures),
             equal_arc_unbounded=len(records),bound_violations=len(records))

def limit(*args):
    raise TimeoutError("predeclared wall budget")
def main():
    start=time.monotonic()
    sealed=json.loads((BASE/'frozen.json').read_text())
    assert all(sha(BASE/k)==v for k,v in sealed.items())
    for f in ['protocol.md','design.json','theory.md','data_citations.csv','frozen.json']:
        shutil.copyfile(BASE/f,OUT/f)
        FILES.append(f)
    dump('exposure.json',dict(public_only=True,origin='analytic surfaces, exact models and digital controls',
          prior_scans_rescored=0,new_acquisitions=0,independent_physical_validation=False,
          independent_specimens=0,independent_laboratories=0,independent_instruments=0,
          assumptions='anchored second derivative growth and exact geometry, individual absolute height bounds',
          units='length and height in arbitrary consistent units, no instrument parameters inferred'))
    progress('sealed')
    if sys.argv[1:-1]==['--resume-algebra']:
        cached=BASE/'algebra_checkpoint.json'
        assert sha(cached)=='124b828310908ef38118e3d3333013fe5f83b5249dcca9adc3f99ce71bdefa9f'
        proof=json.loads(cached.read_bytes())
        algebra=len(proof)
        assert algebra==15 and set(proof.values())=={'0'}
        shutil.copyfile(cached,OUT/'identities.json')
        FILES.append('identities.json')
        print('resumed algebra checkpoint',sha(cached),flush=True)
    else:
        algebra=identities()
    progress('algebra')
    summary=dictionary()
    progress('dictionary')
    trials=physical()
    progress('complete')
    FILES.append('checkpoint.json')
    dump('results.json',dict(round=142,status='completed_pending_review',physical_measurements=0,
        exact_identities=algebra,geometry_counts=dict(total=10000,matched=100,unmatched=9900),
        dictionary=summary,physical_scale_cases=trials,program_sha256=sha(Path(__file__)),
        proof_files_sha256={n:sha(OUT/n) for n in FILES},sympy_version=S.__version__,
        elapsed_seconds=time.monotonic()-start),False)

if __name__=='__main__':
    if not __debug__ or len(sys.argv)<2 or sys.argv[1:-1] not in ([],['--resume-algebra']):
        raise RuntimeError("optional --resume-algebra then empty output directory, assertions required")
    OUT=Path(sys.argv[-1])
    assert OUT.is_dir() and not (OUT/'results.json').exists()
    signal.signal(signal.SIGALRM,limit)
    signal.alarm(C['time_limit_seconds'])
    try:
        main()
    except BaseException as e:
        signal.alarm(0)
        dump('failure.json',dict(error_type=type(e).__name__,message=str(e),preserved=FILES),False)
        raise
    finally:
        signal.alarm(0)
