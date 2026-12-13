#!/usr/bin/env python3
"""Test for kb/build_code.py indexer.
Creates a tiny git repo with one source file per language, runs the indexer,
and asserts that the expected symbols appear in the output.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

# Helper to write a file.
def write(path, content):
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)

# Expected symbols (title) per language file.
EXPECTED_TITLES = [
    # TypeScript (test.ts)
    'foo (function) tmprepo/test.ts:1',
    'Bar (class) tmprepo/test.ts:2',
    'baz (arrow function) tmprepo/test.ts:3',
    'GET /hello (route) tmprepo/test.ts:4',
    # JavaScript (test.js)
    'jsFunc (function) tmprepo/test.js:1',
    'JsClass (class) tmprepo/test.js:2',
    'jsArrow (arrow function) tmprepo/test.js:3',
    'POST /post (route) tmprepo/test.js:4',
    # Python (test.py)
    'py_func (function) tmprepo/test.py:1',
    'PyClass (class) tmprepo/test.py:3',
    # C (test.c)
    'c_func (function) tmprepo/test.c:1',
    # ASM (test.asm)
    'asm_label (label) tmprepo/test.asm:1',
    # forms the first version missed (review)
    'expFn (function) tmprepo/more.ts:1',
    'expAsync (function) tmprepo/more.ts:2',
    'typed (arrow function) tmprepo/more.ts:3',
    'Exported (class) tmprepo/more.ts:4',
    'GET /r (route) tmprepo/more.ts:5',
]

with tempfile.TemporaryDirectory() as repo_dir:
    repo_path = Path(repo_dir)
    # Create source files.
    write(repo_path / 'test.ts', """function foo() {}
class Bar {}
const baz = async () => {}
app.get('/hello', () => {});
""")
    write(repo_path / 'more.ts', """export function expFn(a: number) {}
export async function expAsync() {}
export const typed = async (req: Request, res: Response): Promise<void> => {}
export class Exported {}
router.get('/r', h);
const notAFunction = 5;
""")
    write(repo_path / 'test.js', """function jsFunc() {}
class JsClass {}
const jsArrow = () => {};
app.post('/post', () => {});
""")
    write(repo_path / 'test.py', """def py_func():
    pass
class PyClass:
    pass
""")
    write(repo_path / 'test.c', """int c_func(int x) { return x; }
""")
    write(repo_path / 'test.asm', """global asm_label
""")
    # Init git repo.
    subprocess.check_call(['git', '-C', repo_dir, 'init'], stdout=subprocess.DEVNULL)
    # Set user identity for the repo.
    subprocess.check_call(['git', '-C', repo_dir, 'config', 'user.email', 'test@example.com'], stdout=subprocess.DEVNULL)
    subprocess.check_call(['git', '-C', repo_dir, 'config', 'user.name', 'Test User'], stdout=subprocess.DEVNULL)
    subprocess.check_call(['git', '-C', repo_dir, 'add', '.'], stdout=subprocess.DEVNULL)
    subprocess.check_call(['git', '-C', repo_dir, 'commit', '-m', 'test'], stdout=subprocess.DEVNULL)
    # Run the indexer.
    out_dir = tempfile.mkdtemp()
    try:
        subprocess.check_call([
            'python3',
            str(Path(__file__).resolve().parent.parent / 'build_code.py'),
            out_dir,
            f'tmprepo={repo_dir}'
        ], stdout=subprocess.DEVNULL)
        # Read output.
        jsonl_path = Path(out_dir) / 'code.jsonl'
        if not jsonl_path.is_file():
            print('FAIL: no output file', file=sys.stderr)
            sys.exit(1)
        titles = []
        with jsonl_path.open() as f:
            for line in f:
                obj = json.loads(line)
                titles.append(obj.get('title'))
        # Verify each expected title appears.
        missing = [t for t in EXPECTED_TITLES if t not in titles]
        if missing:
            print('FAIL: missing titles', missing, file=sys.stderr)
            sys.exit(1)
        # Verify count matches.
        if len(titles) != len(EXPECTED_TITLES):
            print(f'FAIL: unexpected number of entries {len(titles)}', file=sys.stderr)
            sys.exit(1)
        print('PASS')
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
