"""Stdlib Windows spawn entry for full-series preparation/preflight/execution."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main():
 p=argparse.ArgumentParser()
 g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--prepare',action='store_true');g.add_argument('--preflight',action='store_true');g.add_argument('--execute',action='store_true')
 p.add_argument('--config');p.add_argument('--notice');args=p.parse_args()
 from research.branch_interval_full_v2.training import prepare,load_prepared,preflight,execute
 if args.prepare:
  if args.config or args.notice:p.error('Preparation only')
  result=prepare()
 elif args.preflight:
  if not args.config or args.notice:p.error('Prepared config required')
  result=preflight(load_prepared(args.config))
 else:
  if not args.config or not args.notice:p.error('Prepared config and full-series notice required')
  result=execute(args.config,args.notice)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
