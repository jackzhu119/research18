"""Retrieve the deposited AFM files into an explicit local directory, or verify an existing mirror."""
import sys, json, re, hashlib
from pathlib import Path
from lxml.html import fromstring
import httpx

def retrieve(index,dest):
    dest.mkdir(parents=True,exist_ok=True)
    urls={}
    with httpx.Client(timeout=90,follow_redirects=True) as c:
        for item in json.loads(index.read_text()):
            k=re.fullmatch(r'10\.57703/ce-([a-z0-9]+)',item['doi'])[1]
            i=int(item['id'])
            p=dest/str(i)
            def check(data):
                if len(data)!=item['bytes'] or hashlib.sha256(data).hexdigest()!=item['sha256']:
                    raise ValueError('Check deposition SHA-256 for id '+str(i))
            if p.exists():
                check(p.read_bytes())
                continue
            if k not in urls:
                page=c.get('https://contact.engineering/go/'+k)
                page.raise_for_status()
                info=json.loads(fromstring(page.content).xpath('//script[@id="object"]')[0].text)
                urls[k]={v['id']:v['datafile']['file'] for v in info['topography_set'] if v.get('datafile')}
            url=urls[k][i]
            if not url.startswith('https://s3.bwsfs.uni-freiburg.de/'):raise ValueError('Check DOI storage provider')
            r=c.get(url)
            if r.status_code!=200:raise ValueError((i,r.status_code))
            check(r.content)
            with p.open('xb') as out:out.write(r.content)
    print('Verified',len(json.loads(index.read_text())),'deposited files')
if __name__=='__main__':
    retrieve(Path(sys.argv[2]) if len(sys.argv)>2 else Path(__file__).with_name('public_index.json'),Path(sys.argv[1]))
