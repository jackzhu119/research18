"""Secondary readout for the exact co-recorded rows only."""
from collections import Counter,defaultdict
from pathlib import Path
import sys,csv
def read(path):
 with path.open() as f:return list(csv.DictReader(f))
def matched(folder):
 sources={q['id']:q['vendor'] for q in read(folder/'scans.csv')}
 D={(q['id'],q['s'],q['label']):q for q in read(folder/'directions.csv')}
 totals=defaultdict(Counter)
 for (i,s,k),z in D.items():
  if k!='other':continue
  h=D[i,s,'primary'];assert int(h['rows'])==int(z['rows'])
  v=totals['drive' if sources[i]=='drive' else 'ibw']
  v.update(dict(rows=int(h['rows']),primary=int(h['correct_pixel']),other=int(z['correct_pixel'])))
 return dict(totals)
if __name__=='__main__':print(matched(Path(sys.argv[1])))
