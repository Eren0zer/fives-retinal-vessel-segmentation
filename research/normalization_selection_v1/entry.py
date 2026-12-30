"""Worker entrypoint; no implicit training or test stages."""
import argparse,json
from research.normalization_selection_v1.common import read

def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    run=sub.add_parser('run');run.add_argument('--config',required=True);run.add_argument('--notice');run.add_argument('--resume')
    sub.add_parser('prepare');sub.add_parser('finish');a=p.parse_args()
    if a.action=='prepare':
        from research.normalization_selection_v1.prepare import prepare
        result=prepare()
    elif a.action=='finish':
        from research.normalization_selection_v1.analysis import finish
        result=finish()
    else:
        from research.normalization_selection_v1.training import execute
        result=execute(a.config,a.notice,a.resume)
    print(json.dumps(result,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
