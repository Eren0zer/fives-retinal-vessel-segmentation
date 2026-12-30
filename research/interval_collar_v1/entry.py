"""Spawn-safe entry: no ML imports in loader worker entrypoints."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main():
 p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
 g.add_argument('--prepare',action='store_true');g.add_argument('--preflight',action='store_true');g.add_argument('--execute',action='store_true')
 p.add_argument('--config');p.add_argument('--notice');a=p.parse_args()
 import torch,cv2
 torch.set_num_threads(2);cv2.setNumThreads(1)
 from research.interval_collar_v1.training import prepare,preflight,load_prepared,execute
 result=prepare() if a.prepare else preflight(load_prepared(a.config)) if a.preflight else execute(a.config,a.notice)
 print(json.dumps(result),flush=True)
if __name__=='__main__':main()
