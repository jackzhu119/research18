"""Two cells reached by the interrupted R142 attempt. No other layout is scored.
Pass the corrected transverse.py as the sole argument. Requires SymPy.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import sympy as S

ROOT = Path(__file__).resolve().parent
def load(label, script):
    spec = importlib.util.spec_from_file_location(label, script)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def audit():
    assert __debug__
    new = Path(sys.argv[1]).resolve()
    prior = ROOT / 'transverse.py'
    assert sha(prior)=='edf89811a2d9223b81e2512eb8eb98c47f9dceb8315a5ea23746ad71128495a1'
    assert sha(new.parent / 'design.json') == sha(ROOT / 'design.json')
    old, fixed = load('old',prior), load('fixed',new)
    # Use raw coordinates and solve the adjoint system directly with the
    # target first. Local perturbation values are specified independently.
    nodes = (-S.Integer(1), -S.Rational(1,2), S.Integer(0))
    pts = [(i,x,s*x) for i,s in enumerate(nodes) for x in nodes]
    A = S.Matrix([[y*y, x*x, x*y] +
         [term if k==i else 0 for k in range(3) for term in (1,x)] for i,x,y in pts])
    w = A.T.LUsolve(S.eye(9)[:,0])
    raw = w.applyfunc(S.sign)
    assert A.rank()==9 and w.dot(raw)==64
    out = []
    for M in (0,1):
        delta=[-M, S.Rational(M,2), 0]
        q = S.Matrix([delta[j%3]*y*y for j,(_,x,y) in enumerate(pts)])
        solution = A.LUsolve(raw-q)
        c = solution[0]
        assert c==64+S.Rational(5*M,2)
        assert w.dot(q)==-S.Rational(5*M,2) and A*solution+q==raw
        assert w.dot(raw-q)==c and w.dot(raw)==c+w.dot(q)
        failed = False
        for script in (old,fixed):
            xs=tuple(script.qs("dictionary_x_over_X")[:3])
            ss=tuple(script.qs("dictionary_slopes_over_m")[:3])
            assert xs==ss==nodes
            inv = script.fit_matrix(ss,[xs]*3)
            try:
                cert=script.matched(ss,xs,script.F(M),script.ONE,inv)
            except AssertionError as err:
                tb=err.__traceback__
                while tb.tb_next:
                    tb=tb.tb_next
                assert script is old and M==1 and tb.tb_lineno==164
                loc=tb.tb_frame.f_locals
                assert loc['coef'][2]==c and S.Matrix(loc['pre'])==raw and S.Matrix(loc['q'])==q
                assert S.Matrix(loc['w'])==w
                failed=True
                continue
            assert S.Matrix(cert['pre_error'])==raw and S.Matrix(cert['weights'])==w
            p=cert['quadratic_and_rows']
            assert S.Matrix([p[2],p[0],p[1],*p[3:]])==solution
            assert cert['radius']==c and cert['noise']==64 and cert['bias']==-w.dot(q)
        assert failed==bool(M)
        out.append(dict(M=M,tau=str(S.Rational(M,8)),old_failed=failed,
            corrected_passed=True,weighted_pre=str(w.dot(raw)),weighted_change=str(w.dot(q)),
            c=str(c),opposite_zero_readings=True))
    return dict(old_sha256=sha(prior),new_sha256=sha(new),matrix_rank=9,
        nodes=list(map(str,nodes)),weights=list(map(str,w)),cases=out)
if __name__=='__main__':
    print(json.dumps(audit(),indent=2))
