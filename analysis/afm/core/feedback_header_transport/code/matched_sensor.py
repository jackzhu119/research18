"""Secondary within-file direction-matched summaries. No claim of topographic ground truth."""
import csv,sys,statistics
from pathlib import Path
from collections import defaultdict
def matched(d):
 with (d/'directions.csv').open() as f:r=list(csv.DictReader(f))
 lookup={(x['id'],x['direction'],x['target']):x for x in r}
 z=defaultdict(list)
 for (i,s,t),a in lookup.items():
  if t!='ZSensor':continue
  h=lookup[i,s,'Height']
  metric=lambda q:(float(q['sse_physics'])/float(q['yy']))**.5
  z[i].append((metric(h),metric(a)))
 H,S=zip(*[(statistics.mean(h),statistics.mean(s)) for h,s in map(lambda x:zip(*x),z.values())])
 return dict(paired_directions=sum(len(v) for v in z.values()),paired_files=len(z),height_lower=sum(h<s for h,s in zip(H,S)),median_height=statistics.median(H),median_zsensor=statistics.median(S))
if __name__=='__main__':print(matched(Path(sys.argv[1])))
