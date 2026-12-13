#!/usr/bin/env python3
"""Code symbol indexer.

Usage:
    python3 kb/build_code.py OUTDIR NAME=ROOT [NAME=ROOT ...]

The script reads the repo files using git ls-files, filters by extension and size,
extracts definitions with regexes, and writes one JSON line per symbol.

First version written by the appliance's own agent (paracoding-gpt120b in Flow Hood, 2026-11-11, commit df28db1 on
llmasm/code-index); reviewed and corrected afterwards: export / async / default forms and typed arrow functions in
TypeScript, router.* routes, NAME/ in the title, and the printed counts are symbols (they were files).
Feeds the code rack of the knowledge base (kb_server CODE-V1, probes.find_code).
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MAX_SIZE = 2 * 1024 * 1024  # 2 MiB
EXCLUDE_SUBSTR = ['node_modules/', 'dist/', 'vendor/', 'oss/release/']
EXTENSIONS = {'.ts', '.js', '.py', '.c', '.h', '.asm'}

# Regex patterns per extension. Each entry is (kind, regex).
PATTERNS = {
    '.ts': [
        ('function', re.compile(r'^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*[(<]')),
        ('class', re.compile(r'^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)')),
        ('arrow', re.compile(r'^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>')),
        ('route', re.compile(r'^\s*(?:app|router)\.(get|post|put|delete|patch|all|use)\s*\(\s*[\'\"]([^\'\"]+)[\'\"]')),
    ],
    '.js': [
        ('function', re.compile(r'^\s*(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s*\*?\s*([A-Za-z_$][\w$]*)\s*[(<]')),
        ('class', re.compile(r'^\s*(?:export\s+)?(?:default\s+)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)')),
        ('arrow', re.compile(r'^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*(?::[^=]+)?=>')),
        ('route', re.compile(r'^\s*(?:app|router)\.(get|post|put|delete|patch|all|use)\s*\(\s*[\'\"]([^\'\"]+)[\'\"]')),
    ],
    '.py': [
        ('function', re.compile(r'^\s*def\s+([A-Za-z_][\w]*)\s*\(')),
        ('class', re.compile(r'^\s*class\s+([A-Za-z_][\w]*)')),
    ],
    '.c': [
        ('function', re.compile(r'^[A-Za-z_][\w\s\*]*\s+([A-Za-z_][\w]*)\s*\([^;]*\)\s*\{')),
    ],
    '.h': [
        ('function', re.compile(r'^[A-Za-z_][\w\s\*]*\s+([A-Za-z_][\w]*)\s*\([^;]*\)\s*;')),
    ],
    '.asm': [
        ('label', re.compile(r'^\s*global\s+([A-Za-z_.$][\w.$]*)')),
    ],
}

def should_skip(path: str) -> bool:
    return any(sub in path for sub in EXCLUDE_SUBSTR)

def list_repo_files(root: str) -> list:
    out = subprocess.check_output(['git', '-c', 'safe.directory=*', '-C', root, 'ls-files', '-z'], text=True)
    files = out.split('\0')
    if files and files[-1] == '':
        files.pop()
    return files

def extract_symbols(file_path: str, rel_path: str, name: str, out_f):
    ext = Path(rel_path).suffix.lower()
    patterns = PATTERNS.get(ext, [])
    found = 0
    if not patterns:
        return 0
    with open(file_path, 'r', encoding='utf-8', errors='ignore') as fh:
        lines = fh.readlines()
    for i, line in enumerate(lines):
        for kind, regex in patterns:
            m = regex.search(line)
            if not m:
                continue
            if kind == 'route':
                method, route = m.group(1).upper(), m.group(2)
                symbol = f'{method} {route}'
                kind_name = 'route'
            else:
                symbol = m.group(1)
                kind_name = {'function': 'function', 'class': 'class', 'arrow': 'arrow function', 'label': 'label'}.get(kind, kind)
            line_no = i + 1
            snippet = ''.join(lines[i:i+31])
            obj = {
                'id': f'code:{name}:{rel_path}:{line_no}',
                'source': 'code',
                'title': f'{symbol} ({kind_name}) {name}/{rel_path}:{line_no}',
                'text': snippet,
            }
            out_f.write(json.dumps(obj, ensure_ascii=False) + '\n')
            found += 1
            break
    return found

def main():
    parser = argparse.ArgumentParser(description='Index code symbols from repos.')
    parser.add_argument('outdir', help='Output directory for code.jsonl')
    parser.add_argument('repos', nargs='+', help='NAME=ROOT pairs')
    args = parser.parse_args()
    out_dir = Path(args.outdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / 'code.jsonl.tmp'
    totals = {}
    with out_path.open('w', encoding='utf-8') as out_f:
        for pair in args.repos:
            if '=' not in pair:
                print(f'Skipping malformed argument: {pair}', file=sys.stderr)
                continue
            name, root = pair.split('=', 1)
            root = os.path.abspath(root)
            totals[name] = 0
            try:
                files = list_repo_files(root)
            except subprocess.CalledProcessError as e:
                print(f'git ls-files failed for {root}: {e}', file=sys.stderr)
                continue
            for rel_path in files:
                if Path(rel_path).suffix.lower() not in EXTENSIONS:
                    continue
                if should_skip(rel_path):
                    continue
                abs_path = os.path.join(root, rel_path)
                try:
                    if os.path.getsize(abs_path) > MAX_SIZE:
                        continue
                except OSError:
                    continue
                totals[name] += extract_symbols(abs_path, rel_path, name, out_f)
    os.replace(out_path, out_dir / 'code.jsonl')   # readers never see a half-written file
    for name, cnt in totals.items():
        print(f'{name}: {cnt}')

if __name__ == '__main__':
    main()
