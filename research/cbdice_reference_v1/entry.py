"""Minimal Windows spawn entry; no ML imports in worker main."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main():
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['runtime-check','adapter-check','protected-check','prepare','preflight','execute'])
 parser.add_argument('--config');parser.add_argument('--notice');args=parser.parse_args()
 import torch,cv2
 torch.set_num_threads(2);cv2.setNumThreads(1)
 if args.action=='runtime-check':
  from research.cbdice_reference_v1.check_runtime import main as run
  run();return
 if args.action=='adapter-check':
  from research.cbdice_reference_v1.test_adapter import main as run
  run();return
 if args.action=='protected-check':
  from research.cbdice_reference_v1.check_protected import main as run
  run();return
 from research.cbdice_reference_v1.training import prepare,load_prepared,preflight,execute
 result=prepare() if args.action=='prepare' else preflight(load_prepared(args.config)) if args.action=='preflight' else execute(args.config,args.notice)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
