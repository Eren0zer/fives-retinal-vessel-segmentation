"""Minimal guarded spawn entry, equivalent to the actual training entry."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'benchmark'))
def main():
 from research.interval_collar_v1.check_pipeline_resources import main as probe
 probe('PIPELINE_RESOURCE_CHECKS_v2.json')
if __name__=='__main__':main()
