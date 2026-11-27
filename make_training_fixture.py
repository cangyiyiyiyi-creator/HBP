"""Make labeled dummy cases to exercise software, never a scientific dataset."""
from pathlib import Path
import argparse,json
import numpy as np
from inputs import synthetic,sha

def main():
 q=argparse.ArgumentParser(description=__doc__);q.add_argument('--output',required=True);a=q.parse_args()
 p=Path(a.output);p.mkdir(parents=True,exist_ok=False);records=[]
 for j,region in enumerate(('ncp','yrd','yinchuan_helan')):
  for split,year in [('train','2022'),('dev','2024')]:
   d=synthetic(20261117+j+(0 if split=='train' else 100))
   d['miss']=1-d['keep'];d['y']=np.full_like(d['keep'],.2)
   d['y'][d['keep'].astype(bool)]=d['observed'][d['keep'].astype(bool)]
   f=p/f'{split}_{region}.npz'
   with f.open('xb') as stream:np.savez_compressed(stream,**d)
   records.append(dict(file=f.name,sha256=sha(f),split=split,region=region,date=year+'-01-01',donor=year+'-01-05'))
 (p/'cases.json').write_text(json.dumps(dict(synthetic_only=True,records=records),indent=2)+'\n')
 print('Created six dummy cases; not measured satellite data.',flush=True)
if __name__=='__main__':main()
