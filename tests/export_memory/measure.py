#!/usr/bin/env python3
"""Linux fresh-process RSS or heaptrack runs for matched exporter probes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def main():
    p = argparse.ArgumentParser()
    for name in ('baseline', 'candidate', 'baseline-libs', 'candidate-libs', 'output'):
        p.add_argument('--'+name, required=True)
    p.add_argument('--sizes', nargs='+', type=int, default=[512,1024,2048])
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--heaptrack')
    args = p.parse_args()
    root=Path(args.output).resolve();root.mkdir(parents=True,exist_ok=True)
    (root/'config.json').write_text(json.dumps(vars(args),indent=2)+'\n')
    records=[]
    for size in args.sizes:
        for mask in ('unmasked', 'gaussian'):
            for repeat in range(args.repeats):
                modes=[('baseline',args.baseline,args.baseline_libs),('candidate',args.candidate,args.candidate_libs)]
                if repeat%2: modes.reverse()
                for label,binary,libraries in modes:
                    folder=root/f'{size}-{mask}-{repeat}-{label}';folder.mkdir(exist_ok=False)
                    command=[binary,str(folder),'11',mask,'1',str(size),str(size),'0']
                    if args.heaptrack:
                        command=[args.heaptrack,'--record-only','--output',str(folder/'heaptrack')]+command
                    env=dict(os.environ,LD_LIBRARY_PATH=libraries,OMP_NUM_THREADS='1')
                    start=time.monotonic()
                    with (folder/'process.log').open('w') as log:
                        child=subprocess.Popen(command,env=env,stdout=log,stderr=subprocess.STDOUT)
                        _,status,usage=os.wait4(child.pid,0)
                        child.returncode=os.waitstatus_to_exitcode(status)
                    ok=child.returncode==0 and json.loads((folder/'result.json').read_text())=={'exported':True}
                    record=dict(size=size,mask=mask,repeat=repeat,mode=label,exit=child.returncode,
                                passed=ok,peak_rss_kib=usage.ru_maxrss,seconds=time.monotonic()-start,
                                command=command,libraries=libraries)
                    records.append(record)
                    (root/'runs.json').write_text(json.dumps(records,indent=2)+'\n')
                    print(json.dumps(record),flush=True)
                    if not ok: raise RuntimeError('Export failed: '+str(folder))
    paths=[args.baseline,args.candidate,str(Path(args.baseline_libs)/'libassimp.so'),str(Path(args.candidate_libs)/'libassimp.so')]
    (root/'provenance.json').write_text(json.dumps({path:hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths},indent=2)+'\n')


if __name__=='__main__': main()
