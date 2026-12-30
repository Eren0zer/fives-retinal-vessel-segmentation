"""Keep heavy training imports out of Windows spawned worker entry modules."""
import argparse
import json


def main():
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true')
    action.add_argument('--preflight', action='store_true')
    action.add_argument('--execute-training', action='store_true')
    parser.add_argument('--config')
    args = parser.parse_args()
    if args.prepare:
        if args.config:
            parser.error('Matrix preparation does not take a config')
        from .contract import HERE, prepare_matrix
        print(json.dumps({'prepared_runs': len(prepare_matrix(HERE / 'configs')),
                          'training_started': False}))
        return
    if not args.config:
        parser.error('Preflight/execution requires --config')
    from .contract import load_prepared
    cfg = load_prepared(args.config)
    from .training import preflight, execute
    result = preflight(cfg) if args.preflight else execute(cfg)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == '__main__':
    main()
