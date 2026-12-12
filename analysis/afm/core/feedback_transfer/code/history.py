"""Check certificates for all rounds and every deduplicated primary record; do not re-fit past studies."""
from sources import *
from collections import Counter
def audit(root,zip_path,manifest,output):
 assert sha(zip_path)==RAW and sha(manifest)==MANIFEST
 entry=read(manifest)
 assert entry['archive_sha256']==RAW
 records=entry['entries'];extra=entry['duplicate_curve_or_map_files']
 assert len({r['sha256'] for r in records})==len(records)==2395 and len(extra)==3
 with zipfile.ZipFile(zip_path) as z:
  for r in records+extra: assert hashlib.sha256(z.read(r['path'])).hexdigest()==r['sha256']
  assert {n for n in z.namelist() if n.lower().endswith(('.flt','.dat'))}=={r['path'] for r in records+extra}
 rows=[]
 for i in range(1,130):
  d=root/f'round-{i:02d}'
  rec=dict(round=i,state='unverified' if i in (1,2) else 'paused',program='',result_sha256='',review_sha256='',program_sha256='',program_seal='absent',archived_verification='absent',results_keys=0)
  if (d/'status.json').exists():
   st=read(d/'status.json')
   assert st['state']=='completed' and st['return_code']==0 and st['result_sha256']==sha(d/'results.json')
   assert (d/'review.md').stat().st_size>0
   s=read(d/'results.json'); p=Path(st['program']);h=sha(p)
   seal=s.get('program_sha256') or s.get('script_sha256')
   rec.update(state='completed',program=p.stem,result_sha256=st['result_sha256'],review_sha256=sha(d/'review.md'),program_sha256=h,
       program_seal=('matches' if h==seal else 'differs') if seal else 'absent',results_keys=len(s))
   if (d/'archive_receipt.json').exists():
    a=read(d/'archive_receipt.json')
    rh=a.get('result_sha256') or a.get('results_sha256')
    vh=a.get('verification_sha256')
    if rh and vh:rec.update(archived_verification='matches' if rh==st['result_sha256'] and vh==sha(d/'verification.json') else 'differs')
  else: assert i in (1,2,54)
  rows.append(rec)
 csvwrite(output/'history.csv',rows)
 c=root/'round-06'/'orientation-corrected'
 assert sha(c/'results.json')==read(c/'status.json')['result_sha256']=='04b27a892623fc905bebb331060fb1d742e90154e917d7883c2f6593639e1e37'
 return dict(results=Counter(r['state'] for r in rows),program_seals=Counter(r['program_seal'] for r in rows if r['program']),
     archived_verifications=Counter(r['archived_verification'] for r in rows if r['program']),distinct_raw=Counter(r['kind'] for r in records),duplicate_exports=len(extra),R06_corrected=True)
