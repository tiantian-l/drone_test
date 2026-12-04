"""Read-only inventory of recorded flight paths; no simulator or GPU required."""
import argparse
import json
from pathlib import Path

from analyze_diagnostics import load_episode


def inspect(path, samples):
    run = json.loads(path.read_text())
    directory = path.parent
    episodes = sorted(directory.glob('*.episode.json'))
    maps = list(directory.glob('*.map.json'))
    tracks = list(directory.glob('*.trajectory.jsonl'))
    print(f'\nDIRECTORY: {directory}')
    print('  scenario / policy:', run.get('scenario'), '/', run.get('policy_label'))
    print('  status / mode:', run.get('status'), '/', run.get('mode'))
    print('  expected / episodes / maps / trajectories:',
          run.get('episodes'), len(episodes), len(maps), len(tracks))
    for key in ('checkpoint', 'source_config'):
        value = run.get(key)
        print(f'  {key}: {value} [exists={bool(value and Path(value).exists())}]')
    complete = (run.get('status') == 'complete' and run.get('mode') == 'full'
                and len(episodes) == len(maps) == len(tracks) == run.get('episodes'))
    print('  full capture file counts OK:', complete)
    if not complete:
        print('  ACTION: missing/incomplete full capture; inspect other captures or rerun with --diagnostics full.')
        return
    successes = []
    for ep in episodes:
        record = json.loads(ep.read_text())
        if record['outcome'].get('success'):
            successes.append(ep)
    print('  successful episodes:', len(successes))
    candidates = successes or episodes
    selected = candidates if samples == 0 else candidates[:samples]
    for ep in selected:
        record, geometry, rows = load_episode(ep)
        count = len(geometry['dynamic_cylinders'])
        dynamic_ok = all(len(r.get('dynamic_cylinders', [])) == count for r in rows)
        distances_ok = all('nearby_obstacles' in r and 'clearance_query_radius' in r for r in rows)
        nearby = [(item['clearance'], r['time_s'], item['body_id'])
                  for r in rows for item in r.get('nearby_obstacles', [])
                  if item.get('kind') == 'dynamic']
        print(f"  CHECKED seed={record['seed']} samples={len(rows)} duration={rows[-1]['time_s']:.3f}s "
              f'dynamic_count={count} dynamic_series_OK={dynamic_ok} clearance_fields_OK={distances_ok}')
        print('    minimum recorded dynamic clearance (m, time_s, body_id):', min(nearby) if nearby else 'none within query radius')
        print('    episode:', ep.name)
    print(f'  Validated {len(selected)} candidate trajectories; remaining trajectories were counted only.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/projects/EEHPC-DEV-2026D07-102/dreamer/logdir'))
    parser.add_argument('--samples', type=int, default=3, help='Successful candidates to validate per capture; 0 = all successful candidates')
    args = parser.parse_args()
    if args.samples < 0:
        parser.error('--samples must be nonnegative')
    if not args.root.is_dir():
        parser.error(f'Directory does not exist: {args.root}')
    # Restrict traversal to evaluation outputs, avoiding training replay trees.
    roots = [args.root / name for name in ('final_eval', 'final_eval_diag')]
    roots = [root for root in roots if root.is_dir()] or [args.root]
    found = sorted({p for root in roots for p in root.rglob('run.json')})
    print('ROOT:', args.root, '\nCAPTURES:', len(found))
    for path in found:
        try:
            inspect(path, args.samples)
        except Exception as exc:
            print(f'  ERROR {path}: {type(exc).__name__}: {exc}')
    if not found:
        print('No diagnostic run.json found. Check root or collect full diagnostics.')
    print('\nRead-only audit finished. No evaluations submitted; no files modified.')


if __name__ == '__main__':
    main()
