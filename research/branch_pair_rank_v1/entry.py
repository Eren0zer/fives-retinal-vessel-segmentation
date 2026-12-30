"""Minimal spawn entry; ML imports are inside guarded main."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--prepare',action='store_true');g.add_argument('--execute',action='store_true');g.add_argument('--preflight',action='store_true')
 p.add_argument('--config');p.add_argument('--notice');a=p.parse_args()
 from research.branch_pair_rank_v1.training import prepare,execute,preflight,load_prepared
 if a.prepare:r=prepare()
 elif a.preflight:r=preflight(load_prepared(a.config))
 else:r=execute(a.config,a.notice)
 print(json.dumps(r),flush=True)
if __name__=='__main__':main()
