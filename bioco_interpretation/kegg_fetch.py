"""Download public pathway annotations only; no patient data is transmitted."""
from pathlib import Path
import requests,time,json,hashlib,datetime
root=Path(__file__).resolve().parent/'kegg_analysis'/'cache';root.mkdir(parents=True,exist_ok=True)
sources={'pathways.tsv':'https://rest.kegg.jp/list/pathway/hsa',
         'gene_pathway.tsv':'https://rest.kegg.jp/link/pathway/hsa',
         'genes.tsv':'https://rest.kegg.jp/list/hsa',
         'release.txt':'https://rest.kegg.jp/info/kegg'}
meta={}
for name,url in sources.items():
    p=root/name
    if not p.exists():
        r=requests.get(url,timeout=90);r.raise_for_status();p.write_bytes(r.content);time.sleep(.5)
    meta[name]={'url':url,'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'bytes':p.stat().st_size}
(root/'sources.json').write_text(json.dumps({'retrieved_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'files':meta},indent=2))
print(json.dumps(meta,indent=2))
