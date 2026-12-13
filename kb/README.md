# kb: your own documents, searched from RAM

A local knowledge base that a model's tools can query: load documents, then search them by words, by exact keys, or
by meaning, with every answer coming from memory. Nothing here calls out to a hosted service.

## The parts

| file | what it does |
|---|---|
| `norm_files.py`, `norm_html.py`, `norm_discovery.py` | Turn a folder of text or code files, crawled HTML, or API discovery documents into the one input format: gzipped JSON lines, one document per line with `id`, `source`, `title`, `url`, `text`. |
| `crawl.py` | A polite sitemap crawler (obeys robots.txt) used to fetch public documentation. |
| `scrub.py` | Removes things that look like secrets from every document before it is stored. |
| `kb_load.py` | Loads those files into Postgres: a `docs` table and 1,500-character chunks with a full-text index. Loading is idempotent per file. |
| `kb_up.sh` | Brings the whole thing up on one VM with Postgres' data directory in RAM (`/dev/shm`) and the search API on `127.0.0.1:8700`. |
| `kb_server.py` | The API: `/search?q=&source=&k=` ranked chunks, `/doc?id=&offset=` full text in pages, `/lookup?key=` exact identifiers (a function name, a command, an advisory id) to documents, `/similar?q=` meaning-based matches, `/health`. |
| `embed.py` | Sentence embeddings (all-MiniLM-L6-v2 through ONNX on the CPU) held in RAM as int8 and scored with AVX-512. |
| `kbpack.py` | The knowledge base as a read-only pack with no database: zstd-compressed documents, a block-packed inverted index (BM25), exact keys. Memory-mapped; searched by the assembly kernels in `../kernels/kbkern.asm`. `kb_server.py` serves from a pack when `LLMASM_KB_PACK` points at one. |
| `recipes.py` | A small overlay rack that can be rebuilt and reloaded in seconds, beside the big pack. |
| `build_*.py`, `build_*.sh` | How our own racks were built from public sources (reference documentation, algorithm collections, code symbols). They are examples of the pipeline, and they read from a storage bucket you would replace with your own. |
| `methods/` | Short house playbooks (problem solving, contest mathematics, Lean, Python speed) that were loaded as documents. |
| `ref/` | The C reference for the search kernels and the bit-for-bit test. |

## Attach your own documents

    python3 kb/norm_files.py /path/to/your/docs mydocs https://example.com/docs/ out/mydocs.jsonl.gz .md,.txt,.py
    KB_SRC=$PWD/out bash kb/kb_up.sh                   # Postgres in RAM, loads every *.jsonl.gz under KB_SRC, starts the API
    curl -s '127.0.0.1:8700/search?q=how+do+I+rotate+the+key&source=mydocs&k=5'

`source` is a name you choose; a search can be limited to one source or a family of them by prefix. To serve without
Postgres, build a pack once (`python3 kb/kbpack.py build OUTDIR`) and start `kb_server.py` with
`LLMASM_KB_PACK=OUTDIR`.

`kb_up.sh` was written for our VMs: it installs Postgres with apt and, when a bucket is configured, pulls the corpus
from it. Read it before you run it and set `BUCKET` and `KB_SRC` for your own setup.

## Why it is in RAM

A model that writes 30 tokens per second waits a long time on a tool that takes a second. The pack keeps postings
in blocks of up to 128 documents that the assembly kernel unpacks and scores without a branch per document; on our
test set the kernels are bit-for-bit equal to the C reference (`python3 kb/ref/kbkern_test.py REF.so ASM.so`).
