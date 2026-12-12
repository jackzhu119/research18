from raster_readers import *
import phase_model as model
INDEX='a50728c574f981614a801477dc5259d833db22aa352cb23f10c9272102aaec19'
def summary(rows):
 d=dict(files=len(rows))
 keys=['zero','fixed','trainshift','shared_upper','row_upper','phase','ceiling','phase_gap','gain_zero','gain_fixed','gain_trainshift','gain_shared_upper','gain_row_upper','zero_rms_slope','phase_rms_slope']
 for k in keys:
  a=np.array([r[k] for r in rows])
  d[k+'_median']=float(np.median(a))
  if k.startswith('gain_'):
   d[k+'_positive']=int(sum(a>0));d[k+'_zero']=int(sum(a==0))
   d[k+'_min_abs']=float(min(abs(a)))
 return d
def dataset(mirror,rec):
 p=mirror/str(rec['id']);assert sha(p)==rec['sha256']
 z={s:d['other' if rec['vendor']=='asylum_pair' else 'primary'] for s,e,d in signals(p.read_bytes(),rec)}
 return z[1],z[-1],rec['size_um']*1000/rec['x']
def run(mirror,out,index,loader,source):
 out.mkdir(exist_ok=True);idx=HERE/'public_index.json';assert sha(idx)==index
 shutil.copyfile(HERE/'protocol.md',out/'protocol.md')
 ctrl=model.controls();tic=time.monotonic();scans=[];folds=[];groups=defaultdict(list)
 for rec in read(idx):
  x,y,dx=loader(mirror,rec);assert x.shape==y.shape==(rec['y'],rec['x'])
  f,z=model.scan(x,y,dx)
  item={k:rec[k] for k in ['id','vendor','mode','specimen','x','y']}
  row=dict(**item,**z);scans.append(row)
  folds.extend([dict(**item,**r) for r in f]);groups[row['vendor'],row['mode'],row['specimen']].append(row)
  emit(out/'checkpoint.json',dict(files=len(scans),id=rec['id']))
 rows=[dict(vendor=k[0],mode=k[1],specimen=k[2],**summary(v)) for k,v in sorted(groups.items())]
 for nm,a in [('folds',folds),('scans',scans),('groups',rows)]:csvout(out/(nm+'.csv'),a)
 emit(out/'results.json',dict(protocol_sha256=sha(out/'protocol.md'),index_sha256=index,model_sha256=sha(Path(model.__file__)),program_sha256=sha(Path(source)),controls=ctrl,files=len(scans),rowpairs=sum(x['y'] for x in scans),slope_edges=sum(x['y']*(x['x']-1) for x in scans),summary={v:summary([q for q in scans if q['vendor']==v]) for v in sorted({q['vendor'] for q in scans})},elapsed_s=time.monotonic()-tic))
if __name__=='__main__':run(*map(Path,sys.argv[1:]),INDEX,dataset,__file__)
