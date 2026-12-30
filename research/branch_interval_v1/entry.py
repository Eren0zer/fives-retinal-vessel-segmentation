"""Stdlib-only Windows spawn entry; preparation is separate from execution."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main():
 p=argparse.ArgumentParser()
 a=p.add_mutually_exclusive_group(required=True)
 a.add_argument('--prepare',action='store_true');a.add_argument('--preflight',action='store_true');a.add_argument('--execute-training',action='store_true')
 p.add_argument('--config');p.add_argument('--notice')
 args=p.parse_args()
 from research.branch_interval_v1.training import prepare,load_prepared,preflight,execute
 if args.prepare:
  if args.config or args.notice:p.error('Preparation takes no execution arguments')
  result=prepare()
 elif args.preflight:
  if not args.config or args.notice:p.error('Preflight requires config only')
  result=preflight(load_prepared(args.config))
 else:
  if not args.config or not args.notice:p.error('Execution requires prepared config and prior long-run notice')
  result=execute(args.config,args.notice)
 print(json.dumps(result))
if __name__=='__main__':main()
