#!/usr/bin/env python3
"""Apply the developed 3x3 pattern branch using all 100 reference games."""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy import sparse
from sklearn.feature_extraction import FeatureHasher

from local_patterns import game_counts, multinomial


def query_counts(contents):
    total = Counter()
    for content in contents:
        total.update(game_counts(content)['pattern3'])
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, default=Path('aicup2026_player_identification_tests_20261030.zip'))
    parser.add_argument('--counts', type=Path, default=Path('chal2/artifacts/local-patterns'))
    parser.add_argument('--partitions', type=Path, default=Path('chal2/artifacts/style-baseline'))
    parser.add_argument('--output', type=Path, default=Path('chal2/artifacts/pattern-official'))
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    for pool in ('public', 'private'):
        out = args.output / pool
        out.mkdir(parents=True, exist_ok=True)
        base = args.counts / pool
        manifest = json.loads((base / 'counts_manifest.json').read_text())
        parts = json.loads((args.partitions / pool / 'partition.json').read_text())
        players = json.loads((args.partitions / pool / 'players.json').read_text())
        for part, player in zip(parts, players):
            assert part['player_id'] == player
            assert len(set(part['support_game_ids']) | set(part['heldout_game_ids'])) == 100
            assert not set(part['support_game_ids']) & set(part['heldout_game_ids'])
        support = sparse.load_npz(base / 'pattern3_support.npz')
        heldout = sparse.load_npz(base / 'pattern3_query.npz')
        assert support.shape[0] == 400 and heldout.shape[0] == 1600
        # The fourth cumulative validation query contains all 20 held-out games.
        reference = support + heldout[3::4]
        with ZipFile(args.archive) as archive:
            with io.TextIOWrapper(archive.open(f'tests/player_identification_test_{pool}.csv'), encoding='utf-8-sig') as handle:
                rows = list(csv.DictReader(handle))
        assert len(rows) == 400
        jobs, metadata = [], []
        for row in rows:
            size = int(row['num_games'])
            assert size in (5, 10, 15, 20)
            assert all(row[f'color_{i}'] == 'B' for i in range(1, size + 1))
            jobs.append([row[f'sgf_{i}'] for i in range(1, size + 1)])
            metadata.append({'question_id': row['question_id'], 'num_games': size})
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            counts = list(executor.map(query_counts, jobs))
        hasher = FeatureHasher(n_features=manifest['feature_hash_bins'], input_type='dict',
                               alternate_sign=False, dtype=np.float32)
        query = hasher.transform(counts)
        scores = multinomial(reference, query, reference_games=100).astype(np.float32)
        assert scores.shape == (400, 400) and np.isfinite(scores).all()
        np.save(out / 'pattern3_multinomial_scores.npy', scores)
        for name, data in [('players', players), ('queries', metadata)]:
            (out / f'{name}.json').write_text(json.dumps(data, indent=2) + '\n')
        record = {'pool': pool, 'reference_games_per_player': 100,
                  'official_query_labels_used': False,
                  'method': 'D4 canonical 3x3 pre-action neighborhoods, phase bins, smoothed multinomial',
                  'prior_games': 5, 'hash_bins': manifest['feature_hash_bins'],
                  'source_zip_sha256': hashlib.sha256(args.archive.read_bytes()).hexdigest(),
                  'scores_sha256': hashlib.sha256((out / 'pattern3_multinomial_scores.npy').read_bytes()).hexdigest()}
        (out / 'official_manifest.json').write_text(json.dumps(record, indent=2) + '\n')
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()
