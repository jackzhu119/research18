"""R150. Certified costs for a signed lateral coordinate. Standard library only."""
from fractions import Fraction as F
from collections import Counter
from itertools import product
from math import comb, lcm
from pathlib import Path
import json, time, signal, sys, hashlib, shutil

src=Path(__file__).resolve().parent
cfg=json.loads((src/'design.json').read_bytes())
rho=F(cfg['rho'])
zero=F(0)
geom=cfg['geometry']
m,X,disk,eps=(F(geom[k]) for k in ('m','X','L','epsilon'))
unit=2*eps/(m*X)**2
state={}
counts=Counter()
proof={}

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def save(name,record,track=True):
    tmp=out/(name+'.part')
    tmp.write_text(json.dumps(record,indent=1,default=str,allow_nan=False)+'\n')
    tmp.replace(out/name)
    if track:
        proof[name]=sha(out/name)

def checkpoint(label):
    save('checkpoint.json',dict(phase=label,counts=counts,files=proof),False)
    print(label,dict(counts),flush=True)

def a(s):
    return s*s/(2*(1-s*s))

def b(s):
    return s/(2*(1-s*s))

def translated(coef,x):
    return [sum(coef[j]*comb(j,i)*x**(j-i) for j in range(i,len(coef)))
            for i in range(len(coef))]

def bernstein(coef,x,y):
    n=len(coef)-1
    t=translated(coef,x)
    return [sum(t[i]*(y-x)**i*F(comb(j,i),comb(n,i)) for i in range(j+1))
            for j in range(n+1)]

class Model:
    def __init__(self,row):
        self.name=row[0]
        self.u,self.T,self.V,self.H,self.D=map(F,row[1:6])
        self.j,self.peak,self.inc=row[6],F(row[7]),row[8]
        self.B=self.T+self.V-self.u
        assert zero<=self.u<=1 and min(self.T,self.V,self.H,self.D)>=0
        assert zero<=self.peak<=rho
        self.oracle=self.R(rho)
        self.floor=self.oracle+self.D*b(rho)
        self.exact=self.inc or self.D==0
        # Integer coefficients of a scaled numerator for inverse comparisons.
        self.poly={}
        for folded in [False,True]:
            h=zero if folded else self.H
            c=[2*(2+self.u),self.T+self.V+self.D,1+self.u+h,-self.B]
            den=lcm(*(v.denominator for v in c))
            self.poly[folded]=(den,*(int(v*den) for v in c))

    def R(self,r):
        r=abs(r)
        return 2+self.u+((1+self.u)*r*r+self.u*r**3)/(2*(1-r*r))+(self.T+self.V)*r/2

    def P(self,r):
        return self.R(r)+self.H*a(r)+self.D*b(r)

    def Q(self,r):
        return self.R(r)-self.H*a(r)-self.D*b(r)

    def L(self,r):
        return self.Q(r)+2*self.D*b(r)

    def folded(self,r):
        return self.R(r)+self.D*b(r)

    def pair(self,s,t):
        return (self.R(s)+self.R(t)+self.H*abs(a(s)-a(t))+self.D*abs(b(s)-b(t)))/2

    def signs(self):
        def deriv(H,D):
            return [self.B+self.u-D,2*(1+self.u-H),self.u-D-2*self.B,zero,self.B]
        pi=deriv(self.H,self.D)
        piL=deriv(self.H,-self.D)
        rows=[]
        for x,y,orientation in [(zero,self.peak,1),(self.peak,rho,-1)]:
            if x==y:
                continue
            v=bernstein(pi,x,y)
            assert all(orientation*c>=0 for c in v)
            rows.append([x,y,orientation,v])
        lv=bernstein(piL,zero,rho)
        if self.inc:
            assert min(lv)>=0
        else:
            assert sum(h*rho**i for i,h in enumerate(piL))<0
        trans=translated(pi,rho)
        j=next((i+1 for i,h in enumerate(trans) if h),0)
        denom=2*(1-rho*rho)**2
        c=(-1)**j*trans[j-1]/(j*denom) if j else zero
        A=translated(deriv(-self.H,-self.D),rho)[0]/denom
        assert j<=3 and A>0 and (j if c>0 else 0)==self.j
        if self.j==1:
            assert 0<c<A
        if j==3:
            assert self.D==self.u+self.B*(1+3*rho*rho)
            assert 1+self.u-self.H==self.B*rho*(3+rho*rho)
            assert trans[2]==-3*self.B*(1-rho*rho)
        if self.j:
            n0='infinite'
            s0='infinite'
        else:
            assert self.peak==rho and self.exact
            n0=1
            s0=1+int(self.D>0)
        return dict(Pi=pi,PiL=piL,bernstein_Q=rows,bernstein_L=lv,Pi_at_end=trans,
                    order=j,leading_coefficient=c,P_derivative=A,divergent_order=self.j,
                    leading_multiplier=(2 if self.D>0 else 1) if self.j else None,exact_precision=dict(N=n0,S=s0))

    def pair_witness(self,s,t):
        # Direct three-site Lagrange interpolation on the displaced row.
        rows=[]
        for h,d in product((-1,1),repeat=2):
            y=[-d*self.D,-h*self.H,d*self.D]
            def value(x):
                return (y[0]/(2*(1+x))-y[1]/(1-x*x)+y[2]/(2*(1-x)))/2
            x1,x2=value(s),value(t)
            assert x1==(h*self.H+s*d*self.D)/(2*(1-s*s))
            assert x2==(h*self.H+t*d*self.D)/(2*(1-t*t))
            rows.append([(abs(x1-x2)+self.R(s)+self.R(t))/2,h,d,x1,x2])
        winner=max(rows)
        cost=self.pair(s,t)
        assert cost==winner[0]
        small,big=sorted([abs(s),abs(t)])
        assert cost*2==self.P(big)+(self.L(small) if s*t<0 else self.Q(small))
        return dict(s=s,t=t,radius=cost,physical_radius=unit*cost,
                    corner=winner[1:3],centers=winner[3:5],endpoints_open=[bool(self.V*r) for r in (s,t)])

    def inverse(self,target,bits,folded=False):
        fun=self.folded if folded else self.P
        assert fun(zero)<=target
        if target>=fun(rho):
            return [rho,rho]
        d,c0,c1,c2,c3=self.poly[folded]
        q=1<<bits
        hi=int(q*rho)
        lo=0
        assert F(hi,q)==rho
        den=target.denominator
        shift=den*c0-2*target.numerator*d
        while hi-lo>1:
            x=(hi+lo)//2
            val=shift*(q*q-x*x)*q+den*x*(c1*q*q+c2*x*q+c3*x*x)
            if val==0:
                lo=hi=x
            elif val<0:
                lo=x
            else:
                hi=x
        low,high=F(lo,q),F(hi,q)
        assert fun(low)<=target<=fun(high) and high-low<=F(1,q)
        return [low,high]

    def greedy_pass(self,start,lam,bits,optimistic):
        moves=[]
        s=start
        while s<rho:
            if len(moves)>=cfg['max_intervals']:
                return dict(count=None,reason='iteration_limit',moves=moves)
            maximizer=max(s,self.peak)
            target=2*lam-self.Q(maximizer)
            assert self.P(maximizer)<=target
            lo,hi=self.inverse(target,bits)
            r=hi if optimistic else lo
            moves.append([s,maximizer,lo,hi])
            if r<=s:
                return dict(count=None,reason='rounding_stall',moves=moves)
            s=r
        return dict(count=len(moves),moves=moves)

    def continuum(self,k):
        bits=k+cfg['guard_bits']
        eta=F(1,2**k)
        lam=self.oracle+eta
        start=self.inverse(lam,bits,True)
        paths={}
        for family,bracket in [('N',[zero,zero]),('n',start)]:
            state.update(exponent=k,pass_family=family)
            paths[family]=[self.greedy_pass(bracket[1],lam,bits,True),
                           self.greedy_pass(bracket[0],lam,bits,False)]
        bounds={j:[v['count'] for v in passes] for j,passes in paths.items()}
        if all(t is not None for x in bounds.values() for t in x):
            (i,j),(r,s)=bounds['N'],bounds['n']
            assert 1<=i<=j and 0<=r<=s<=j and r<=i
            signed=[i+r,j+s if self.exact else 2*j]
            assert signed[0]<=signed[1]
            if self.D==0:
                assert r==s==0 and signed==[i,j]
            if self.inc:
                assert i<=s+1
            if not self.j:
                assert signed==[1+int(lam<self.floor)]*2
            if signed[0]==signed[1]:
                counts['continuum_exact']+=1
        else:
            signed=None
        counts['continuum']+=1
        return dict(k=k,eta=eta,limit=lam,dyadic_bits=bits,tail_start=start,paths=paths,
                    one_side=bounds['N'],tail=bounds['n'],signed=signed)
def partitions(n):
    def visit(bit,blocks):
        if bit==(1<<n):
            yield blocks
            return
        for i,x in enumerate(blocks):
            yield from visit(bit*2,blocks[:i]+(x|bit,)+blocks[i+1:])
        yield from visit(bit*2,blocks+(bit,))
    return list(visit(1,()))

def codes(n):
    patterns=partitions(n)
    assert len(set(patterns))==len(patterns)
    if n%2!=1:
        raise ValueError('odd grid expected')
    mid=n//2
    left=(1<<mid)-1
    choices=[]
    for part in patterns:
        assert sum(part)==(1<<n)-1
        labels=['free']
        if all((block+(block&-block)).bit_count()==1 for block in part):
            labels.append('contiguous')
        if all(int(format(block,'0%db'%n)[::-1],2)==block for block in part):
            labels.append('magnitude')
        if all((block & left) in (0,block) for block in part):
            labels.append('separate')
        choices.append((part,labels))
    return choices

def cost_table(mat):
    n=len(mat)
    table={0:zero}
    for block in range(1,1<<n):
        i=(block&-block).bit_length()-1
        rest=block^(1<<i)
        table[block]=max(table[rest],max(mat[i][j] for j in range(i,n) if block>>j&1))
    return table

def uniform(k,n):
    bins=[0]*k
    for i in range(n):
        bins[min(k-1,i*k//(n-1))]|=1<<i
    return tuple(b for b in bins if b)

def best_grid(model,catalog,positive):
    side=cfg['grid']['steps_per_side']
    n=2*side+1
    pts=[rho*i/side for i in range(-side,side+1)]
    entries=[model.pair_witness(a,b) for i,a in enumerate(pts) for b in pts[i:]]
    J=[[model.pair(a,b) for b in pts] for a in pts]
    tab=cost_table(J)
    assert J[0][-1]==model.floor>=model.oracle
    kinds=['free','contiguous','magnitude','separate']
    best={j:{} for j in kinds}
    tested=Counter()
    for part,labels in catalog:
        k=len(part)
        candidate=(max(tab[x] for x in part),part)
        for j in labels:
            tested[j]+=1
            if k not in best[j] or candidate<best[j][k]:
                best[j][k]=candidate
    assert tested['contiguous']==2**(n-1) and tested['magnitude']==len(positive)
    table=[]
    for k in cfg['grid']['budgets']:
        opt={j:min((v for q,v in best[j].items() if q<=k),default=None) for j in kinds}
        part=uniform(k,n)
        opt['uniform']=(max(tab[t] for t in part),part)
        assert len(part)<=k
        value=opt['free'][0]
        assert all(value<=v[0] for v in opt.values() if v is not None)
        assert (opt['separate'] is None)==(k==1)
        assert value>=model.oracle and opt['magnitude'][0]>=model.floor
        if k>=side+1:
            assert opt['magnitude'][0]==model.floor
        if model.D==0:
            assert opt['magnitude'][0]==value
        assert opt['contiguous'][0]<=opt['uniform'][0]
        counts['strict_vs_contiguous']+=int(value<opt['contiguous'][0])
        counts['strict_vs_magnitude']+=int(value<opt['magnitude'][0])
        counts['strict_vs_uniform']+=int(value<opt['uniform'][0])
        counts['budget_labels']+=1
        table.append(dict(k=k,optimal=opt))
    assert table[-1]['optimal']['free'][0]==model.oracle
    radii=pts[side:]
    one=cost_table([row[side:] for row in J[side:]])
    def greedy(ss,lam):
        todo=list(ss)
        answer=[]
        while todo:
            vmax=max(model.Q(s) for s in todo)
            prefix=[s for s in todo if model.P(s)+vmax<=2*lam]
            assert prefix and prefix==todo[:len(prefix)]
            assert max(model.pair(x,y) for x in prefix for y in prefix)<=lam
            answer.append(prefix)
            todo=todo[len(prefix):]
        return answer
    checks=[]
    for val in sorted(set(row['radius'] for row in entries if row['radius']>=model.oracle)):
        outer=[t for t in radii if model.folded(t)>val]
        bitmask=sum(1<<i for i,t in enumerate(radii) if t in outer)
        def exhaustive(mask):
            return min(sum(bool(x&mask) for x in part) for part in positive
                       if max(one[x&mask] for x in part)<=val)
        N=exhaustive((1<<len(radii))-1)
        n_tail=exhaustive(bitmask)
        g,tail=greedy(radii,val),greedy(outer,val)
        assert len(g)==N and len(tail)==n_tail
        S=min(k for k,v in best['free'].items() if v[0]<=val)
        assert N+n_tail<=S<=2*N
        if model.exact:
            assert S==N+n_tail
        if model.D==0:
            assert S==N
        checks.append(dict(radius=val,N=N,n=n_tail,S=S,greedy=g,outer=tail))
    counts.update(signed_partitions=len(catalog),positive_partitions=len(positive),
                  pair_costs=len(entries),thresholds=len(checks))
    return dict(grid=pts,pairs=entries,compared=tested,budgets=table,decisions=checks)

def extra_control(model):
    cfg0=cfg['special_control']
    assert model.name==cfg0['model']
    lam=F(cfg0['lambda'])
    w=model.pair_witness(F(cfg0['smaller']),F(cfg0['larger']))
    assert model.peak==0 and model.P(rho)+model.Q(zero)==2*lam
    assert model.floor<lam<w['radius'] and not model.exact
    counts['off_grid']+=1
    return dict(limit=lam,one_label_each_side=lam,largest_same_magnitude=model.floor,
                pair=w,strict_excess=w['radius']-lam,N=1,n=0,S=2)

def run():
    start=time.monotonic()
    state.update(phase='preflight')
    seal=json.loads((src/'frozen.json').read_bytes())
    assert set(seal)=={'design.json','protocol.md','theory.md','replay.md',
                       'data_citations.csv',Path(__file__).name}
    assert all(sha(src/k)==s for k,s in seal.items())
    assert cfg['round']==150 and X*X*(1+m*m)==disk*disk and unit==F(2,9)
    prior=Path(sys.argv[1]) if len(sys.argv)==3 else out.parent/'round-149'
    predecessor={n:sha(prior/f) for n,f in (('result','results.json'),('verification','verification.json'),
                                             ('theory','theory.md'))}
    assert all(cfg['previous_'+k+'_sha256']==v for k,v in predecessor.items())
    prev=json.loads((prior/'verification.json').read_bytes())
    assert prev['verification_status']=='completed' and prev['result_sha256']==predecessor['result']
    for n in ('frozen.json','protocol.md','theory.md','design.json','data_citations.csv','replay.md'):
        shutil.copyfile(src/n,out/n)
        proof[n]=sha(out/n)
    save('exposure.json',dict(public_only=True,previous_hashes=predecessor,
          source='Verified conditional theorem R149. Exact analytic controls only.',
          physical_measurements=0,independent_specimens=0,independent_instruments=0,
          independent_laboratories=0,independent_calibration=False,physical_validation=False,
          prior_scans_rescored=0,raw_inputs=0,technical_repetitions=0,unit=unit))
    side=cfg['grid']['steps_per_side']
    catalog=codes(2*side+1)
    positive=partitions(side+1)
    assert len(catalog)==cfg['grid']['partitions'] and len(positive)==cfg['grid']['one_side_partitions']
    assert len(cfg['models'])==8 and len({row[0] for row in cfg['models']})==8
    checkpoint('sealed')
    summary=[]
    for row in cfg['models']:
        model=Model(row)
        state.clear()
        state.update(model=model.name,phase='derivatives')
        signs=model.signs()
        state.update(phase='grid')
        pairs=best_grid(model,catalog,positive)
        extra=extra_control(model) if model.name==cfg['special_control']['model'] else None
        state.update(phase='continuum')
        continuum=[model.continuum(k) for k in cfg['excess_binary_exponents']]
        resolved=[c for c in continuum if c['signed'] is not None]
        assert all(v['signed'][0]<=w['signed'][1] for v,w in zip(resolved,resolved[1:]))
        record=dict(name=model.name,oracle=model.oracle,magnitude_floor=model.floor,
                    zero_excess=signs['exact_precision'],order=model.j,exact_rule=model.exact,
                    signed_counts=[c['signed'] for c in continuum],one_side=[c['one_side'] for c in continuum])
        save(model.name+'.json',dict(summary=record,parameters=row,derivatives=signs,
                                     grid=pairs,continuum=continuum,extra=extra))
        summary.append(record)
        counts['models']+=1
        checkpoint(model.name)
    assert counts['models']==8 and counts['budget_labels']==72 and counts['off_grid']==1
    assert counts['continuum']==40 and counts['pair_costs']==360
    assert counts['signed_partitions']==8*21147 and counts['positive_partitions']==8*52
    state.update(phase='finish')
    checkpoint('complete')
    proof['checkpoint.json']=sha(out/'checkpoint.json')
    save('results.json',dict(round=150,status='completed_pending_review',physical_measurements=0,
        elapsed_seconds=time.monotonic()-start,program_sha256=sha(Path(__file__)),
        proof_files_sha256=proof,counts=counts,prior_sha256=predecessor,unit=unit,summary=summary),False)

def alarm(*args):
    raise TimeoutError('preset wall limit')

if __name__=='__main__':
    if not __debug__ or len(sys.argv) not in (2,3):
        raise RuntimeError('use assertions, optional predecessor and fresh output directory')
    out=Path(sys.argv[-1]).resolve()
    assert out.is_dir() and not any((out/n).exists() for n in ('checkpoint.json','failure.json','results.json'))
    signal.signal(signal.SIGALRM,alarm)
    signal.alarm(cfg['wall_seconds'])
    try:
        run()
    except BaseException as exc:
        signal.alarm(0)
        save('failure.json',dict(state=state,kind=type(exc).__name__,error=str(exc),
                                 counts=counts,files=proof,planned=cfg),False)
        raise
    finally:
        signal.alarm(0)
