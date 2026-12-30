"""Stdlib-only Windows spawn entry; no implicit execution or resume."""
import argparse
import json


def main():
    parser=argparse.ArgumentParser()
    action=parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare',action='store_true')
    action.add_argument('--preflight',action='store_true')
    action.add_argument('--execute-pilot',action='store_true')
    action.add_argument('--execute-training',action='store_true')
    action.add_argument('--verify-resource',action='store_true')
    parser.add_argument('--config')
    args=parser.parse_args()
    if args.prepare or args.verify_resource:
        if args.config:
            parser.error('Preparation/resource verification does not take a config')
        if args.prepare:
            from .contract import prepare_matrix
            result={'prepared':len(prepare_matrix()),'full_training_started':False}
        else:
            from .training import resource_readiness
            result=resource_readiness()
    else:
        if not args.config:
            parser.error('A prepared configuration is required')
        from .contract import load_prepared
        cfg=load_prepared(args.config)
        kind=cfg['quality']['architecture_kind']
        if args.execute_pilot and kind!='pilot' or args.execute_training and kind!='full':
            parser.error('Execution flag and config purpose differ')
        from .training import preflight,execute
        result=preflight(cfg) if args.preflight else execute(cfg)
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':
    main()
