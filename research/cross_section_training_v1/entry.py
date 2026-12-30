"""Spawn-safe study entry; preparation never starts training."""
from pathlib import Path
import argparse,json,sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/"benchmark"))
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--prepare",action="store_true");g.add_argument("--execute",action="store_true");g.add_argument("--preflight",action="store_true")
    p.add_argument("--config");p.add_argument("--notice");p.add_argument("--resume");a=p.parse_args()
    if a.prepare:
        from research.cross_section_training_v1.prepare import prepare
        r=prepare()
    else:
        from research.cross_section_training_v1.training import load_prepared,preflight,execute
        r=preflight(load_prepared(a.config)) if a.preflight else execute(a.config,a.notice,a.resume)
    print(json.dumps(r),flush=True)
if __name__=="__main__":main()
