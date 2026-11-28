#!/usr/bin/env python3
"""Rebuild the two local benchmark pools from the official training files.

The four files
    player_identification_candidates2_{public,private}.csv, player_identification_test2_{public,private}.csv
in chal2/artifacts/v2-20261111/benchmark-disjoint/ hold official training games arranged like the official test files
(600 candidates with ten reference games, 400 questions of 1 / 2 / 3 / 5 games; drawn on 2026-11-11, seed 20261111).
They contain game records of the organisers' data set, so they are not distributed.  manifest.json in the same folder
(distributed; identifiers, row numbers and checksums only) records for every game the row of the official training
files it was taken from.  This program reads those rows again, writes the four files in their original order and
checks their sha256 against the manifest; it stops if anything differs.  The answer files are not written.

    python3 chal2/rebuild_benchmark_pools.py --training <folder with the official train_*.csv>
"""
import argparse
import csv
import hashlib
import json
import random
import re
from pathlib import Path

LEVELS = ('D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D')          # order in which the row numbers were assigned
ROLES = (('discovery', 'public', 'pub2_'), ('confirm', 'private', 'priv2_'))
MOVE = re.compile(r';([BW])\[([a-s]{2}|tt|)\]')
PROPERTY = re.compile(r'([A-Z]+)\[([^\]]*)\]')
CANDIDATE_FIELDS = ('game_id', 'player_id', 'sgf_content', 'color')
QUERY_FIELDS = ('question_id', 'num_games', *[f'sgf_{i}' for i in range(1, 21)], *[f'color_{i}' for i in range(1, 21)])


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def stable(seed, *values):
    return int.from_bytes(hashlib.sha256(json.dumps([seed, *values], separators=(',', ':')).encode()).digest(), 'big')


def normalise(sgf):
    """The game record as the pools store it (root SZ and HD, then the moves; a pass is written as an empty point) and
    the checksum of its moves."""
    text = sgf.strip(); first = MOVE.search(text)
    assert text.startswith('(;') and text.endswith(')') and first is not None, 'unsupported game record'
    props = dict(PROPERTY.findall(text[2:first.start()]))
    assert set(props) == {'SZ', 'HD'} and props['SZ'] == '19', 'unexpected root properties'
    found = list(MOVE.finditer(text))
    assert ''.join(m.group(0) for m in found) == text[first.start():-1], 'unsupported nodes or variations'
    body = ''.join(f";{c}[{'' if p == 'tt' else p}]" for c, p in (m.groups() for m in found))
    return '(;SZ[19]HD[' + props['HD'] + ']' + body + ')', hashlib.sha256(('SZ[19]' + body).encode()).hexdigest()


def write_csv(path, fields, data):
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(data)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--training', type=Path, required=True, help='folder with the official train_<rank>.csv files')
    p.add_argument('--folder', type=Path, default=Path('chal2/artifacts/v2-20261111/benchmark-disjoint'), help='folder with manifest.json; the four files are written here')
    p.add_argument('--output', type=Path, help='write the files to another folder (default: --folder)')
    a = p.parse_args(); out = a.output or a.folder; out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((a.folder / 'manifest.json').read_text()); seed = manifest['seed']
    expected = {pool['files'][kind]['name']: pool['files'][kind]['sha256'] for pool in manifest['pools'].values() for kind in ('candidates', 'questions')}
    if all((out / name).is_file() and sha(out / name) == digest for name, digest in expected.items()):
        print('benchmark pools: the four files are present and match the manifest'); return

    for source in manifest['sources']:                                       # the official files must be the version the pools were drawn from
        assert sha(a.training / source['name']) == source['sha256'], f"{source['name']} differs from the official training file that was used"
    wanted = {}
    for pool in manifest['pools'].values():
        for info in pool['players'].values():
            for game in info['support']: wanted[game['row_id']] = game
        for question in pool['query_provenance'].values():
            for game in question['games']: wanted[game['row_id']] = game
    records = {}; row_id = 0
    for rank in LEVELS:
        name = f'train_{rank}.csv'
        with (a.training / name).open(newline='', encoding='utf-8-sig') as f:
            for line, row in enumerate(csv.DictReader(f), 2):
                game = wanted.get(row_id)
                if game is not None:
                    assert (game['source_file'], game['source_line'], game['source_game_id'], game['source_player_id'], game['color']) == \
                           (name, line, row['game_id'], row['player_id'], row['color']), f'row {row_id} is not the recorded game'
                    text, digest = normalise(row['sgf_content'])
                    assert digest == game['moves_sha256'], f'row {row_id}: the moves differ from the recorded game'
                    records[row_id] = text
                row_id += 1
    assert row_id == manifest['source_scan']['source_rows'] and len(records) == len(wanted), (row_id, len(records), len(wanted))

    for role, suffix, prefix in ROLES:
        pool = manifest['pools'][role]
        rows = [{'game_id': '', 'player_id': player, 'sgf_content': records[game['row_id']], 'color': game['color']}
                for player in sorted(pool['players']) for game in pool['players'][player]['support']]
        random.Random(stable(seed, 'candidate-rows', role)).shuffle(rows)
        for i, row in enumerate(rows, 1): row['game_id'] = f'{prefix}g_{i:07d}'
        write_csv(out / pool['files']['candidates']['name'], CANDIDATE_FIELDS, rows)
        questions = []
        for question_id in sorted(pool['query_provenance']):
            games = pool['query_provenance'][question_id]['games']
            row = dict.fromkeys(QUERY_FIELDS, ''); row.update(question_id=question_id, num_games=len(games))
            for k, game in enumerate(games, 1): row[f'sgf_{k}'] = records[game['row_id']]; row[f'color_{k}'] = game['color']
            questions.append(row)
        write_csv(out / pool['files']['questions']['name'], QUERY_FIELDS, questions)
    for name, digest in expected.items():
        got = sha(out / name)
        assert got == digest, f'{name}: sha256 {got} differs from the manifest ({digest})'
        print(f'{digest}  {name}  OK')
    print(f'benchmark pools: {len(records)} games taken from {row_id} official rows; the four files match the manifest')


if __name__ == '__main__':
    main()
