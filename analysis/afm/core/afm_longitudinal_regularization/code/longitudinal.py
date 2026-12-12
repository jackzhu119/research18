"""R143. Exact conditional design under one additional longitudinal restriction."""
from fractions import Fraction as F
from itertools import combinations,product
from functools import lru_cache
from pathlib import Path
import math, csv, hashlib, json, signal, sys, time, shutil
import sympy as sp

D0=Path(__file__).resolve().parent
C=json.loads((D0/'design.json').read_text())
Z=F(0)
O=F(1)
def qs(x):return tuple(map(F,x))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sgn(z):return int(z>0)-int(z<0)
def sym(h):return (-h,Z,h)
def dot(a,b):return sum((x*y for x,y in zip(a,b,strict=True)),Z)
def norm(w):return sum(map(abs,w),Z)
def enc(x):return json.dumps(x,default=str,ensure_ascii=False,allow_nan=False,separators=(',',':'))
FILES=[]
LOC={}
def here(**kw):
    LOC.clear()
    LOC.update(kw)
def dump(name,v,keep=True):
    tmp=OUT/('.'+name+'.tmp')
    tmp.write_text(json.dumps(v,default=str,indent=2,allow_nan=False)+'\n')
    tmp.replace(OUT/name)
    if keep: FILES.append(name)
def progress(phase):
    dump('checkpoint.json',dict(phase=phase,sha256={f:sha(OUT/f) for f in FILES}),False)
    print(phase,len(FILES),flush=True)
def save(name,rows):
    assert rows
    tmp=OUT/('.'+name+'.tmp')
    with tmp.open('w',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        for rec in rows:
            w.writerow({k:enc(v) if isinstance(v,(tuple,list,dict)) else v for k,v in rec.items()})
    tmp.replace(OUT/name)
    FILES.append(name)
def root3(t):
    # A rational enclosure of a cube root. Perfect cubes remain exact.
    assert t>0
    a,ak=sp.integer_nthroot(t.numerator,3)
    b,bk=sp.integer_nthroot(t.denominator,3)
    if ak and bk:
        r=F(int(a),int(b))
        assert r**3==t
        return r,r
    B=1<<C['root_bound_bits']
    v=int(sp.integer_nthroot((t.numerator*B**3)//t.denominator,3)[0])
    l,r=F(v,B),F(v+1,B)
    assert l**3<t<r**3
    return l,r
def cube(t):
    l,r=root3(t)
    assert l==r
    return l

def identities():
    # u is the half-span. The left support endpoint is at 0 for this check.
    t,u,z,m,A,p,q,s,e,B,d,M,H,X,L=sp.symbols('t u z m A p q s e B d M H X L',positive=True)
    skew=z*z-1
    med=u*z
    mean=u*(1+skew/3)
    left=t**2/(2*u**2*(1+skew))
    mad=mean-med+2*sp.integrate(left,(t,0,med))
    P=lambda a:3*a*a-2*a**3
    span=A/p**2+A/q**2+M*p+d*(q-p)
    alt=A/(p**2-t**2)+A/q**2+M*(p**3+t**3)/(p**2-t**2)+d*(q-(p**3-t**3)/(p**2-t**2))
    E=lambda x,B,d: B*x**2-d*x**3
    var=E(t,A/p**2+d*p,d)
    F1=1-2*s/(p+t)
    F2=(p-s)**2/(p**2-t**2)
    T=(1-s/q)**2
    expr={
        'median_left':left.subs(t,med)-sp.Rational(1,2),
        'mad':3*mad/u-1-(z-1)**2,
        'skew_credit':skew**2-4*(z-1)**2-(z-1)**3*(z+3),
        'noise_credit':1/(1-e**2)-1-e**2-e**4/(1-e**2),
        'convex_transfer':2*(q-p)/p**3-(1/p**2-1/q**2)-(q-p)**2*(2*q+p)/(p**3*q**2),
        'span_p':sp.diff(span,p)-M+d+2*A/p**3,
        'span_q':sp.diff(span,q)-d+2*A/q**3,
        'strict':sp.diff(span,p,2)-6*A/p**4,
        'contact':var.subs(t,p)-A,
        'interior':var.subs(d,2*A/p**3)-A*P(t/p),
        'fold':P(2-z)-P(z)-4*(z-1)**3,
        'fold_join':sp.diff(P(z),z).subs(z,1),
        'fold_origin':sp.diff(P(z),z).subs(z,0),
        'fold_second':sp.diff(P(2-z)-P(z),z,2).subs(z,1),
        'axis_smooth':sp.diff(var,t,3)+6*d,
        'eleven_survival':sp.integrate(F1,(s,0,t))+sp.integrate(F2,(s,t,p))-(p**3-t**3)/(3*(p**2-t**2)),
        'axial_survival':sp.integrate(T,(s,0,q))-q/3,
        'order_left':T-F1-2*s*(q-p-t)/(q*(p+t))-s**2/q**2,
        'order_right':sp.diff((p-s)/(q-s),s)+(q-p)/(q-s)**2,
        'gain':(alt-span)*(p**2-t**2)-t**2*(A/p**2+(M-d)*p+(M+d)*t),
        'quartic':(m*m*X**2-m*m*X**2*(L**2-X**2)/(L**2-X**2))
    }
    out={k:str(sp.cancel(v)) for k,v in expr.items()}
    assert all(v=='0' for v in out.values()),out
    dump('identities.json',out)
    return len(expr)

def triples(g):
    m,X,L,e=g
    edge=tuple(X*r for r in qs(C['edge_grid_over_X']))
    axial=(-L,-X,-X/2,Z,X/2,X,L)
    assert C['axial_grid']==['-L','-X','-X/2','0','X/2','X','L']
    assert X**2*(1+m*m)==L*L and 0<m<=1 and e>0
    return list(combinations(edge,3)),list(combinations(axial,3))
@lru_cache(None)
def lam(nodes):
    return tuple(1/math.prod(t-u for u in nodes if t!=u) for t in nodes)
def points(m,rows):
    return tuple((i,j,x,s*x) for i,(s,tr) in enumerate(zip(sym(m),rows,strict=True)) for j,x in enumerate(tr))
def weights(m,rows):
    return tuple(t*u for t,tr in zip(lam(sym(m)),rows) for u in lam(tr))
@lru_cache(None)
def inv9(m,edge,axis):
    rows=(edge,axis,edge)
    P=points(m,rows)
    A=sp.Matrix([[x*x,x*y,y*y]+[u*int(k==i) for k in range(3) for u in [O,x]] for i,j,x,y in P])
    inv=A.inv(method='DM')
    assert inv*A==sp.eye(9)
    B=tuple(qs(row) for row in inv.tolist())
    # Unique all-column square fit, hence the OLS solution.
    assert B[2]==weights(m,rows)
    return P,B

def invisible(m,rows):
    # y times a cardinal on the union isolates a single nonzero edge value.
    T=sorted(set(rows[0])^set(rows[2]))
    t=next(u for u in T if u)
    i=0 if t in rows[0] else 2
    j=rows[i].index(t)
    s=sym(m)[i]
    roots=sorted(set().union(*rows)-{t})
    multiplier=1/(s*t*math.prod(t-u for u in roots))
    x1,x2=sorted(set(rows[i])-{t})
    a=lam(rows[i])[j]
    lin=(a*x1*x2,-a*(x1+x2))
    r1,r2=sorted(set(sym(m))-{s})
    c=a*lam(sym(m))[i]
    assert c==weights(m,rows)[3*i+j]!=0
    for k,l,x,y in points(m,rows):
        H=c*(y-r1*x)*(y-r2*x)
        impulse=y*multiplier*math.prod(x-u for u in roots)
        assert impulse==int((k,l)==(i,j))
        assert (H+int(k==i)*(lin[0]+lin[1]*x)-impulse)/c==0
    return dict(i=i,j=j,roots=roots,multiplier=multiplier,lin=lin,other_slopes=[r1,r2],divide=c)

def cdf_polynomial(T,t):
    a,b,c=T
    if t<a:return Z,Z,Z
    if t>c:return Z,Z,O
    if t<b:
        v=1/((c-a)*(b-a))
        return v,-2*a*v,v*a*a
    v=1/((c-a)*(c-b))
    return -v,2*c*v,O-v*c*c
def root_boxes(a,b,c):
    if not a:
        if b:yield -c/b,-c/b
        return
    t=b*b-4*a*c
    if t<0:return
    q=math.isqrt(t.numerator*t.denominator)
    if q*q==t.numerator*t.denominator:
        l=h=F(q,t.denominator)
    else:
        f=1<<C['root_bound_bits']
        q=math.isqrt((t.numerator*f*f)//t.denominator)
        l,h=F(q,f),F(q+1,f)
        assert l*l<t<h*h
    for sign in [-1,1]:
        yield tuple(sorted([(-b+sign*k)/(2*a) for k in (l,h)]))
def transport(E,J,X):
    # Interval endpoints are rational. Uncertain root cells are charged
    # their entire lengths in the upper bound, since both CDFs are in [0,1].
    knots=sorted(set(E+J))
    seg=[]
    lo=err=Z
    for left,right in zip(knots,knots[1:]):
        t=(left+right)/2
        coeff=[u-v for u,v in zip(cdf_polynomial(E,t),cdf_polynomial(J,t))]
        a,b,c=coeff
        poly=lambda x: a*x**3/3+b*x**2/2+c*x
        boxes=[(max(left,l),min(right,r)) for l,r in root_boxes(a,b,c) if l<right and r>left]
        pts=sorted({left,right,*[z for box in boxes for z in box]})
        for u,v in zip(pts,pts[1:]):
            unknown=any(l<v and r>u for l,r in boxes)
            delta=poly(v)-poly(u)
            if unknown:err+=v-u
            else:
                z=(u+v)/2
                assert sgn(delta)==sgn(a*z*z+b*z+c)
            lo+=abs(delta)
            seg.append((u,v,sgn(delta),int(unknown)))
    assert 0<=err<=X*F(C['max_transport_gap_over_X'])
    # Primitive with unit third derivative on each signed piece.
    vals={x:sum((z*(max(x-u,Z)**3-max(x-v,Z)**3)/6 for u,v,z,_ in seg),Z) for x in knots}
    contrasts=[dot(lam(T),[vals[x] for x in T]) for T in [E,J]]
    assert 2*(contrasts[1]-contrasts[0])==lo
    return lo,lo+err,seg,vals

def skew(T):
    a,b,c=T
    u=(c-a)/2
    return u,(b-(a+c)/2)/u
def shape(m,X,edge,axis):
    P,inv=inv9(m,edge,axis)
    u,e=skew(edge)
    v,f=skew(axis)
    W,U,seg,V=transport(edge,axis,X)
    K=sum(abs(a)*abs(x)**3 for a,x in zip(lam(edge),edge))
    assert K>=dot(lam(edge),tuple(abs(x)**3 for x in edge))>=u
    q=max(u,v-u*e*e/4)
    assert 0<=q-u<=3*U
    noise=1/(u*u*(1-e*e))+1/(v*v*(1-f*f))
    assert noise==norm(inv[2])*m*m/2
    assert noise-1/u**2-1/q**2>=e*e/(2*u*u)
    return P,inv,W,U,K,seg,V,u,q
def spans(g,pair):
    m,X,L,eps=g
    A=2*eps/m**2
    S=2*A/X**3
    D,M=(k*S for k in pair)
    G=6*m*m*D
    d=min(D,max(S,M/2))
    p=X if M-d<=S else cube(2*A/(M-d))
    q=L if d<=2*A/L**3 else cube(2*A/d)
    beta=A/p**2+(M-d)*p
    alpha=A/q**2+d*q
    R=alpha+beta
    assert Z<p<=X<=L and p<=q<=L and (D-d)*(q-p)==0
    for length,cap,rate in [(p,X,M-d),(q,L,d)]:
        der=rate-2*A/length**3
        assert der<=0 and der*(length-cap)==0
    assert R==A*(1/p**2+1/q**2)+M*p+D*(q-p)
    if M<=2*S:
        matched=(2*A/X**2+M*X,)*2
    else:
        matched=tuple(3*M*j/2 for j in root3(4*A/M))
    equal=A*(1/X**2+1/L**2)+M*X+D*(L-X)
    assert R<=equal and R<=matched[1]
    return dict(A=A,S=S,M=M,D=D,G=G,p=p,q=q,d=d,alpha=alpha,beta=beta,R=R,
                matched=matched,equal=equal,beats_both=R<min(equal,matched[0]))
def certificate(g,s,E,J,data):
    m,X,L,eps=g
    P,inv,W,U,K,_,V,u,q=data
    Y=inv[2]
    M,G=s['M'],s['G']
    A,D=s['A'],s['D']
    noise=eps*norm(Y)
    lo=noise+M*K+3*D*W
    hi=noise+M*K+3*D*U
    assert s['R']<=A*(1/u**2+1/q**2)+M*u+D*(q-u)<=hi
    assert Z<=hi-lo<=3*D*X*F(C['max_transport_gap_over_X'])
    offsets=[-M*sgn(a)*abs(x) for a,x in zip(lam(E),E)]
    assert all(abs(k)<=M*abs(x) for k,x in zip(offsets,E))
    perturb=[G*V[x]+offsets[j]*y*y for i,j,x,y in P]
    assert dot(Y,perturb)==noise-lo
    rhs=[eps*sgn(w)-k for w,k in zip(Y,perturb)]
    theta=[dot(r,rhs) for r in inv]
    a,b,c,*rows=theta
    assert c==lo
    for (i,j,x,y),extra,w in zip(P,perturb,Y):
        z=a*x*x+b*x*y+c*y*y+rows[2*i]+rows[2*i+1]*x+extra
        assert z==sgn(w)*eps
        assert all(t*z-t*sgn(w)*eps==0 for t in [-1,1])
    return dict(lo=lo,hi=hi,theta=theta)
def triangular(A,rate,span,cap,r):
    assert 0<=r<=cap and rate*span**3<=2*A
    if r<=span:
        value=(A/span**2+rate*span)*r*r-rate*r**3
    else:
        assert rate*span**3==2*A
        z=(r/span)%2
        t=min(z,2-z)
        value=A*t*t*(3-2*t)
        assert value>=(A/span**2+rate*span)*r**2-rate*r**3
    assert Z<=value<=A
    return value
def dense(g,s,idx):
    m,X,L,e=g
    A,M,D,G,p,q,d,al,be,R=[s[k] for k in ('A','M','D','G','p','q','d','alpha','beta','R')]
    if be>=0:
        assert 6*d*m*m<=G
        n=C['probe_divisions_per_half_trace']
        assert n==32
        rows=[]
        for slope in sym(m):
            cap=X if slope else L
            sites=[i*cap/n for i in range(-n,n+1)]+list(sym(p if slope else q))
            for j,x in enumerate(sites):
                r=abs(x)
                f=triangular(A,d,q,L,r)
                if p==X:
                    k=R-M*r
                else:
                    assert M>=d
                    edge=triangular(A,M-d,p,L,r)
                    k=(edge+f)/(r*r) if r else R
                assert abs(k-R)<=M*r
                h=-m*m*f+k*(x*slope)**2
                offset=-e if slope else e
                assert abs(h+offset)<=e
                if j>=2*n+1:assert abs(h+offset)==e
                rows.append(dict(case=idx,slope=slope,slot=j,x=x,axis_F=f,k=k,pre=h+offset))
        assert len(rows)==204
        return 'all_three_traces',rows,[]
    assert p==X
    if q==p:
        return 'open',[],[]
    assert d==D and M+D>0
    t=min((q-p)/2,-be/(2*(M+D)))
    alternatives=[]
    for tag,b in [('proposed',t),('order_boundary',q-p),('repeat_zero',Z)]:
        assert 0<=b<p and p+b<=q
        denom=p*p-b*b
        noise=A/denom+A/(q*q)
        trans=M*(p**3+b**3)/denom
        axial=D*(q-(p**3-b**3)/denom)
        assert axial>=0
        bound=noise+trans+axial
        assert (bound-R)*denom==b*b*(be+(M+D)*b)
        if tag=='proposed':assert Z<b and bound<R
        if tag=='repeat_zero':assert bound==R
        # Compute all eleven raw weights. g'''=G sign(F_edge-F_axis)
        # means g''=G|x| up to constants for this ordered pair.
        P=[]
        for slope in sym(m):
            xs=(-p,-b,b,p) if slope else sym(q)
            coeff=[1/(4*m*m*denom),-1/(4*m*m*denom),-1/(4*m*m*denom),1/(4*m*m*denom)] if slope else [-z/(m*m) for z in lam(sym(q))]
            assert sum(coeff)==dot(coeff,xs)==0
            P.extend((slope,x,x*slope,a) for x,a in zip(xs,coeff))
        w=[z[3] for z in P]
        assert len(w)==11 and eps_norm(w,e)==noise
        for powers,T in [((2,0),Z),((1,1),Z),((0,2),O)]:
            assert sum(a*x**powers[0]*y**powers[1] for _,x,y,a in P)==T
        # g''=G|x| gives the negative signed bias on this contrast.
        assert sum(a*G*abs(x)**3/6 for _,x,y,a in P)==-axial
        assert sum(abs(a)*M*abs(x)*y*y for _,x,y,a in P)==trans
        alternatives.append(dict(case=idx,name=tag,t=b,upper=bound,change=bound-R,weights=w))
    return 'eleven_strict',[],alternatives
def eps_norm(w,e):
    return e*norm(w)
def audit_geometries(grids):
    missing=[]
    finite=[]
    shapes={}
    for gi,g in enumerate(grids):
        m,X,L,e=g
        edges,centers=triples(g)
        assert len(edges)==10 and len(centers)==35
        for i,j,k in product(range(10),range(35),range(10)):
            here(phase='geometry',scale=gi,ids=[i,j,k])
            E,J,H=edges[i],centers[j],edges[k]
            if i!=k:
                missing.append(dict(scale=gi,left=i,axis=j,right=k,**invisible(m,(E,J,H))))
            else:
                data=shape(m,X,E,J)
                P,inv,W,U,K,seg,_,u,q=data
                shapes[gi,i,j]=data
                finite.append(dict(scale=gi,edge=i,axis=j,E=E,J=J,weights=inv[2],
                                   Wlo=W,Whi=U,segments=seg,C=K,replacement=[u,q]))
    assert len(missing)==6300 and len(finite)==700
    save('unbounded.csv',missing)
    save('transport.csv',finite)
    progress('geometry')
    return shapes

def execute(grids,regimes,shapes):
    designs=[]
    opt=[]
    decision=[]
    shifts=[]
    traces=[]
    extra=[]
    comparisons=[]
    for idx,(gi,ri) in enumerate(product(range(len(grids)),range(len(regimes)))):
        here(phase='optimum',case=idx)
        g=grids[gi]
        m,X,L,e=g
        s=spans(g,regimes[ri])
        p,q,R=s['p'],s['q'],s['R']
        E,J=sym(p),sym(q)
        data=shape(m,X,E,J)
        P,inv,W,U,*_=data
        assert 3*W==3*U==q-p
        raw=certificate(g,s,E,J,data)
        assert R==raw['lo']==raw['hi']
        tags,probe,alt=dense(g,s,idx)
        traces.extend(probe)
        extra.extend(alt)
        opt.append(dict(case=idx,scale=gi,regime=ri,**s,dense=tags,weights=inv[2],theta=raw['theta']))
        for shift in C['estimator_values_in_radii']:
            Y=[shift*R*y*y for i,j,x,y in P]
            center=dot(inv[2],Y)
            assert center==shift*R
            # Each q0*y² translates the two extremal worlds and leaves g'' unchanged.
            for direction in (-1,1):
                for k,(i,j,x,y) in enumerate(P):
                    w=inv[2][k]
                    value=shift*R*y*y+direction*e*sgn(w)
                    assert value-direction*e*sgn(w)==Y[k]
            a,b=center-R,center+R
            verdict='withhold' if a<=0<=b else ('negative' if b<0 else 'positive')
            assert (verdict=='withhold')==(abs(shift)<=1)
            decision.append(dict(case=idx,shift=shift,lo=a,hi=b,verdict=verdict))
        for frac in qs(C['shift_fractions_of_X']):
            here(phase='shift',case=idx,fraction=frac)
            J1=(-q,Z,q-frac*X)
            H=(-p,Z,p-frac*X)
            assert H[2]>0 and J1[2]>0
            dat=shape(m,X,E,J1)
            cert=certificate(g,s,E,J1,dat)
            hidden=invisible(m,(E,J,H))
            shifts.append(dict(case=idx,shift=-frac*X,axis=J1,edge=H,segments=dat[5],
                lower=cert['lo'],upper=cert['hi'],theta=cert['theta'],edge_unit_world=hidden))
        # At equal physical lengths the quartic has c=1 and value zero
        # at all sites. Its axial second derivative variation rate scales.
        c4=m*m/(L*L-X*X)
        for i,j,x,y in points(m,(sym(X),sym(L),sym(X))):
            assert y*y-c4*x*x*(L*L-x*x)==0
        assert 24*c4*L>0
        edges,centers=triples(g)
        trials=[]
        for i,j in product(range(10),range(35)):
            here(phase='rates',case=idx,edge=i,axis=j)
            cert=certificate(g,s,edges[i],centers[j],shapes[gi,i,j])
            trials.append((cert['lo'],cert['hi']))
            designs.append(dict(case=idx,edge=i,axis=j,**cert))
        lower,upper=zip(*trials)
        assert R<=min(upper) and len(trials)==350
        comparisons.append(dict(case=idx,best_grid=[min(lower),min(upper)],
           conditional_mean=[sum(lower,Z)/350,sum(upper,Z)/350],
           unconditional_mean='unbounded',unbounded_per_scale=3150,
           equal_arc_without_G='unbounded',unit_world_required_G=24*c4*L))
    assert len(opt)==len(comparisons)==32 and len(designs)==11200
    assert len(shifts)==96 and len(decision)==160
    assert len(traces)==204*sum(r['dense']=='all_three_traces' for r in opt)
    assert len(extra)==3*sum(r['dense']=='eleven_strict' for r in opt)
    save('optimum.csv',opt)
    save('grid_cases.csv',designs)
    save('comparisons.csv',comparisons)
    save('shifts.csv',shifts)
    save('decision.csv',decision)
    save('traces.csv',traces)
    save('eleven.csv',extra)
    progress('certificates')
    strict=sum(r['beats_both'] for r in opt)
    return dict(physical_measurements=0,dimensioned_models=len(opt),masks=7000,
        matched_edges=700,unbounded_edges=6300,finite_rate_cases=len(designs),
        beats_both=strict,strict_prediction_supported=bool(strict),
        translated_sign_controls=len(decision),withheld=sum(r['verdict']=='withhold' for r in decision),
        two_shift_controls_per_row=len(shifts),trace_points=len(traces),eleven_controls=len(extra),
        extra_readings_by_case={k:[r['case'] for r in opt if r['dense']==k] for k in ['all_three_traces','eleven_strict','open']})

def main():
    started=time.monotonic()
    here(phase='seal')
    sealed=json.loads((D0/'frozen.json').read_bytes())
    for f,v in sealed.items():assert sha(D0/f)==v,f
    for name in ['protocol.md','design.json','theory.md','data_citations.csv','frozen.json']:
        shutil.copyfile(D0/name,OUT/name)
        FILES.append(name)
    dump('exposure.json',dict(public_only=True,source=C['input_type'],existing_scans_rescored=0,
        prior_hashes_only=True,independent_specimens=0,independent_instruments=0,
        independent_laboratories=0,physical_truth=False,acquisitions=0,
        units='height and lateral length in consistent abstract units',
        assumptions='known positions, fixed three rows, separate raw height box, specified M and G'))
    progress('sealed')
    here(phase='algebra')
    number=identities()
    progress('algebra')
    grids=list(map(qs,C['geometries']))
    regimes=list(map(qs,C['regimes']))
    assert len(grids)==2 and len(set(regimes))==16
    shapes=audit_geometries(grids)
    details=execute(grids,regimes,shapes)
    progress('complete')
    FILES.append('checkpoint.json')
    dump('results.json',dict(round=143,status='completed_pending_review',program_sha256=sha(Path(__file__)),
        proof_files_sha256={f:sha(OUT/f) for f in FILES},algebra=number,
        sympy_version=sp.__version__,elapsed_seconds=time.monotonic()-started,**details),False)
def timeout(*args):
    raise TimeoutError('declared wall limit')
if __name__=='__main__':
    if not __debug__ or len(sys.argv)!=2:raise RuntimeError('assertions and one fresh output directory required')
    OUT=Path(sys.argv[-1])
    assert OUT.is_dir() and not (OUT/'results.json').exists()
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(C['wall_seconds'])
    try:
        main()
    except BaseException as error:
        signal.alarm(0)
        dump('failure.json',dict(kind=type(error).__name__,message=str(error),location=LOC,closed=FILES),False)
        raise
    finally:
        signal.alarm(0)
