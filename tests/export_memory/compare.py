#!/usr/bin/env python3
"""Compare two fresh-process exporter probes without pooling memory results."""
import argparse
import struct
import zlib
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--baseline', required=True)
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--baseline-libs', required=True)
    parser.add_argument('--candidate-libs', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    def chunk(kind, payload):
        data = kind + payload
        return struct.pack('>I', len(payload)) + data + struct.pack('>I', zlib.crc32(data))
    png = (b'\x89PNG\r\n\x1a\n'
           + chunk(b'IHDR', struct.pack('>IIBBBBB', 1, 1, 8, 6, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(b'\0\xff\xff\xff\xff'))
           + chunk(b'IEND', b''))
    for fmt in range(19):
        for mode in ('unmasked', 'optimized', 'empty', 'isolated', 'sparse', 'holes', 'dense'):
            for fit in (0, 1):
                case = f'{fmt}-{mode}-{fit}'
                outputs = []
                for label, binary, libraries in (
                        ('baseline', args.baseline, args.baseline_libs),
                        ('candidate', args.candidate, args.candidate_libs)):
                    folder = (args.output / label / case).resolve()
                    folder.mkdir(parents=True, exist_ok=False)
                    for name in ('color.png', 'normal.png'):
                        (folder / name).write_bytes(png)
                    command = [binary, str(folder), str(fmt), mode, str(fit), '17', '11', '1']
                    env = dict(os.environ, LD_LIBRARY_PATH=libraries, OMP_NUM_THREADS='1')
                    with (folder / 'process.log').open('w') as log:
                        run = subprocess.run(command, env=env, stdout=log,
                                             stderr=subprocess.STDOUT, timeout=30)
                    snapshot = json.loads((folder / 'result.json').read_text()) if (folder / 'result.json').exists() else None
                    hashes = {}
                    for asset in folder.iterdir():
                        if not asset.name.startswith('asset.'):
                            continue
                        data = asset.read_bytes()
                        if fmt == 3:  # Assxml's comment-only creation timestamp.
                            data = re.sub(rb'^  (?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) [^\n]+$',
                                          b'  <creation time>', data, flags=re.M)
                            data = re.sub(rb'^  Library version: [^\n]+$',
                                          b'  Library version: <build version>', data, flags=re.M)
                        if fmt == 9:  # GLB1: Git checkout vs tarball build metadata.
                            magic, version, length, json_size, kind = struct.unpack('<5I', data[:20])
                            if (magic, version, length, kind) != (0x46546C67, 1, len(data), 0):
                                raise ValueError('Invalid GLB1 header: ' + str(asset))
                            document = json.loads(data[20:20 + json_size])
                            document['asset']['generator'] = '<build version>'
                            # Preserve every semantic JSON field and every binary
                            # payload byte. Only generator text and its alignment
                            # padding differ between Git and source-tarball builds.
                            body_start = (20 + json_size + 3) & ~3
                            data = (json.dumps(document, sort_keys=True).encode()
                                    + b'\0' + data[body_start:])
                        if fmt == 14:  # STEP FILE_NAME header timestamp only.
                            data = re.sub(rb"(FILE_NAME\('asset.stp',')[^']*(')",
                                          rb"\1<creation time>\2", data)
                        hashes[asset.name] = hashlib.sha256(data).hexdigest()
                    outputs.append(dict(exit=run.returncode, snapshot=snapshot, hashes=hashes))
                a, b = outputs
                same_bytes = bool(a['hashes']) and a['hashes'] == b['hashes']
                # Identical serialized assets are stronger evidence than importer
                # snapshots (the legacy GLB1 importer can misread an odd uint16
                # index count, and some importers reject isolated-point files).
                same = a['exit'] == b['exit'] and (same_bytes or (
                    a['exit'] == 0 and isinstance(a['snapshot'], dict) and a['snapshot'] == b['snapshot'] and
                    (not a['snapshot'].get('exported') or a['snapshot'].get('imported'))))
                intentional_empty_rejection = (mode in ('empty', 'isolated') and b['exit'] == 0
                    and b['snapshot'] == {'exported': False} and not b['hashes'])
                same = same or intentional_empty_rejection
                results.append(dict(case=case, match=same, outputs=outputs))
                (args.output / 'results.json').write_text(json.dumps(results, indent=2)+'\n')
                if not same:
                    print('MISMATCH', case, flush=True)
    passed = sum(r['match'] for r in results)
    print(f'{passed}/{len(results)} cases matched', flush=True)
    return passed != len(results)


if __name__ == '__main__':
    raise SystemExit(main())
