#!/usr/bin/env python3
"""Build the official CPU feature generator on Colab with at most2 workers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(a):
    os.umask(0o077)
    a.output.mkdir(parents=True, exist_ok=True)
    source = a.root/'official_main/cpp'
    relative = ['core/global.cpp', 'core/hash.cpp', 'core/rand.cpp', 'core/sha2.cpp', 'core/md5.cpp',
                'core/fancymath.cpp', 'core/test.cpp', 'core/datetime.cpp',
                'game/board.cpp', 'game/boardhistory.cpp', 'game/rules.cpp', 'neuralnet/nninputs.cpp']
    sources = [a.wrapper]+[source/name for name in relative]
    flags = ['-std=c++17', '-O2', '-fPIC', '-ffunction-sections', '-fdata-sections',
             '-fvisibility=hidden', '-pthread', '-I'+str(source)]
    started = time.monotonic()
    def compile_one(path):
        target = a.output/(path.parent.name+'_'+path.stem+'.o')
        result = subprocess.run(['g++', *flags, '-c', str(path), '-o', str(target)],
                                capture_output=True, text=True, timeout=240)
        if result.returncode:
            raise RuntimeError(path.name+'\n'+result.stderr[-6000:])
        return target
    with ThreadPoolExecutor(max_workers=2) as pool:
        objects = list(pool.map(compile_one, sources))
    library = a.output/'libchal2_inputs.so'
    result = subprocess.run(['g++', '-shared', '-pthread', '-Wl,--gc-sections', '-Wl,--no-undefined',
                             *map(str, objects), '-lz', '-o', str(library)],
                            capture_output=True, text=True, timeout=120)
    (a.output/'link.log').write_text(result.stderr)
    assert result.returncode == 0, result.stderr[-8000:]
    record = {'status': 'compiled_not_yet_validated', 'library_sha256': sha(library),
              'sources': {str(path): sha(path) for path in sources}, 'flags': flags,
              'seconds': time.monotonic()-started, 'parallel_compile_workers': 2,
              'input_dimensions': {'spatial': 22, 'global': 19}, 'active_extraction_changed': False}
    (a.output/'build.json').write_text(json.dumps(record, indent=2)+'\n')
    print('NATIVE_INPUT_BUILD', json.dumps(record), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('root', 'wrapper', 'output'):
        p.add_argument('--'+name, type=Path, required=True)
    run(p.parse_args())
