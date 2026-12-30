"""Minimal Windows spawn entry point; heavy imports only in main."""
from pathlib import Path
import sys,argparse,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main():
 p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','numeric','adapter','protected','runtime','execute']);p.add_argument('--config');p.add_argument('--notice');a=p.parse_args()
 import torch,cv2
 torch.set_num_threads(2);cv2.setNumThreads(1)
 if a.action in ('numeric','adapter','protected','runtime'):
  from research.deeplabv3plus_reference_v1 import checks
  getattr(checks,a.action)();return
 from research.deeplabv3plus_reference_v1.training import prepare,execute
 print(json.dumps(prepare() if a.action=='prepare' else execute(a.config,a.notice)),flush=True)
if __name__=='__main__':main()
