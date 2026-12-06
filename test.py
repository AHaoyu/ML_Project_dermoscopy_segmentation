import argparse,json,time
from pathlib import Path
import torch
from dataset import loader
from engine import evaluate,write_json,write_csv
from val import load,digest

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',required=True); p.add_argument('--checkpoint',required=True); p.add_argument('--validation',required=True); p.add_argument('--out',required=True); a=p.parse_args(); out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
    v=json.loads(Path(a.validation).read_text()); assert v['checkpoint_sha256']==digest(a.checkpoint),'Threshold does not belong to this checkpoint'; t=v['threshold']
    d,m,l,c=load(a.checkpoint); dl=loader(a.root,'test',c['size'],c['batch']); scores,meters=evaluate(m,dl,l,d,(t,),out/'predictions'); write_csv(out/'per_image.csv',meters[t].rows)
    # Separate batch=1 model-only latency benchmark (no loading, disk I/O or overlays).
    x=torch.zeros(1,3,c['size'],c['size'],device=d); sync=lambda: torch.cuda.synchronize() if d.type=='cuda' else None
    if d.type=='cuda': torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode(),torch.autocast(device_type=d.type,enabled=d.type=='cuda'):
        for _ in range(5): m(x)
        sync(); start=time.perf_counter()
        for _ in range(20): m(x)
        sync(); ms=(time.perf_counter()-start)*1000/20
    report=dict(threshold=t,**scores[t],parameters=sum(p.numel() for p in m.parameters()),model_latency_ms=ms,device=torch.cuda.get_device_name(d) if d.type=='cuda' else 'CPU',peak_cuda_allocated_mb=torch.cuda.max_memory_allocated()/1024**2 if d.type=='cuda' else None)
    write_json(out/'test_metrics.json',report); print(json.dumps(report,indent=2))
