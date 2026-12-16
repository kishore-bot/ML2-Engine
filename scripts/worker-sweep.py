"""Host A/B for the bounded caller wait. Both builds use the same kernels."""
import argparse
import json
import statistics
from compare import run

p = argparse.ArgumentParser()
for name in ("model","before","after"):
    p.add_argument("--"+name, required=True)
a=p.parse_args()
a.threads,a.context,a.batch,a.tokens=2,256,1,16
a.prompt="The board voted to"
rows=[]
variants=[("before",4096),("after",4096),("after",0)]
for i in range(6):
    for name,spin in variants[i%3:]+variants[:i%3]:
        a.ml2=getattr(a,name)
        a.spin=spin
        rows.append(dict(run(a,"both"),variant=name+str(spin)))
assert len({(r['sha256'],r['generated'],r['prompt_tokens']) for r in rows})==1
medians={k:{metric:statistics.median(r[metric] for r in rows if r['variant']==k)
            for metric in ('after_first_tps','voluntary_switches','cpu_ms','wall_ms')}
         for k in sorted({r['variant'] for r in rows})}
print(json.dumps(dict(medians=medians,trials=rows),indent=2))
