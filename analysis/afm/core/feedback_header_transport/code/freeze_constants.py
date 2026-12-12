"""Use only exposed C47 calibration summaries and header values. No target-dependent choices."""
from pathlib import Path
import csv,sys,hashlib,json,statistics
import re
from igor2.binarywave import load
def fit(path,folder):
 t=Path(path);roster=json.loads(Path(__file__).with_name('public_index.json').read_text())
 assert hashlib.sha256(t.read_bytes()).hexdigest()=='79186d6de9d82f7d3922387a98b2ccda2ffbeefbc80e32caf3bdda29cd668dc2'
 with t.open() as f:rows=[r for r in csv.DictReader(f) if r['dataset']=='cypher' and r['unit']=='C47']
 assert len(rows)==48
 stats=[]
 for r in roster:
  if r['split']!='development':continue
  assert r['specimen']=='C47'
  x=Path(folder)/str(r['id'])
  assert hashlib.sha256(x.read_bytes()).hexdigest()==r['sha256']
  note=load(str(x))['wave']['note'].decode('latin1')
  val=lambda key:float(re.search('(?:^|\r)'+key+': *([^\r]+)',note)[1])
  sample_hz=val('Sample Rate')
  sp=val('ZPiezoSens')/val('AmpInvOLS')
  G=val('IntegralGain')
  select=[v for v in rows if int(v['scan'])==r['id']]
  assert len(select)==4
  g,p,solo=(statistics.median(float(q[key]) for q in select) for key in ('I_gain_pixel','P_gain','pure_I_gain_pixel'))
  stats.append(dict(id=r['id'],gain=g,instant=p,scale=sp,gain_set=G,sample_hz=sample_hz,ratio=g*sample_hz/G/sp,uncorrected=solo*sample_hz/G,delay=-p/g/sample_hz))
 assert len(stats)==12
 return dict(development='C47',files=stats,calibration={k:statistics.median(v[k] for v in stats) for k in ('ratio','uncorrected','delay')},fixed_ratio=-100.,selection='C47-based rounded value, no assertion of a firmware constant')
if __name__=='__main__':
 a=fit(*sys.argv[1:]);print(a['calibration'])
 Path(__file__).with_name('frozen_constants.json').write_text(json.dumps(a,indent=2)+'\n')
