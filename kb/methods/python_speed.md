# Python speed playbook: make a correct program fast enough (llmasm house method)

A plain Python loop does about 10^7 simple steps per second. Inputs of 10^6 with anything more than a constant amount of
work per item need one of these. numpy is installed in the sandbox and on the graders. Every recipe here is verified.

## 1. Read the whole input at once
```python
import sys, numpy as np
data = sys.stdin.buffer.read().split()          # list of bytes tokens
n = int(data[0]); a = np.array(data[1:1+n], dtype=np.int64)   # numpy parses the byte tokens directly
```

## 2. Pair counts by FFT convolution (sums, differences, arithmetic progressions)
"How many pairs (x, y) from a set have x + y = t", for every t at once, in O(M log M) with M = largest value:
```python
def convolve(a, b):                      # exact integer convolution of two count arrays
    m = len(a) + len(b) - 1; n = 1 << (m - 1).bit_length()
    f = np.fft.rfft(a.astype(np.float64), n) * np.fft.rfft(b.astype(np.float64), n)
    return np.rint(np.fft.irfft(f, n)[:m]).astype(np.int64)
cnt = np.zeros(M + 1, np.int64); cnt[values] = 1     # counts per value
pairs = convolve(cnt, cnt)       # pairs[t] = ordered pairs (i, j), i == j included, with v_i + v_j = t
```
- unordered pairs of distinct elements with sum t: `(pairs[t] - (1 if t is even and cnt[t//2] else 0)) // 2`
- differences x - y = d: convolve `cnt` with `cnt[::-1]`; index `d + M`
- three equally spaced A < B < C (A + C = 2B): for each B, `(pairs[2*B] - 1) // 2`
- exact while every result stays below about 10^15 (float64); with large counts split each count array into low and high halves

## 3. Counting, prefix sums, searching: whole arrays at once
```python
c = np.bincount(a, minlength=M + 1)       # counts per value
pre = np.concatenate(([0], np.cumsum(a)))  # pre[r] - pre[l] = sum of a[l:r]
idx = np.searchsorted(sorted_a, queries)    # binary search for many queries
vals, counts = np.unique(a, return_counts=True)
order = np.argsort(a, kind="stable")
```

## 4. Subset sums and reachability: a Python int as a bitset
```python
bits = 1
for w in weights: bits |= bits << w       # bit s set = sum s reachable; ~10^5 weights x 10^5 bits is fast
reachable = bits >> target & 1
```

## 5. When a loop must stay
- Move work out of the loop: precompute, then index. Local variables and list comprehensions, not attribute lookups in the loop.
- Replace recursion deeper than 10^4 with an explicit stack.
- `heapq`, `bisect`, `collections.deque`, `itertools.accumulate` are all C-speed.

## Which recipe, from the limits
| limits | recipe |
|---|---|
| n or values up to 10^6, counting pairs/triples by sum or difference | 2 (FFT) |
| many range sums / counts | 3 (prefix sums, bincount) |
| many lookups in sorted data | 3 (searchsorted) |
| subset sum / knapsack feasibility with sums up to 10^5-10^6 | 4 (bitset) |
| 10^5-10^6 numbers with O(1) work each | 1 + 3, no Python loop per element |
