# Lean playbook: check the claims a solution rests on (llmasm house method)

Lean 4 with Mathlib is in the sandbox: `run_code` with `language: "lean"`. Use it to CHECK A CLAIM before you build on it:
a closed formula, an index or loop bound, "this predicate is monotone so binary search works", "this greedy choice never
hurts", "this fits in 64 bits". Lean either confirms the claim or prints the counterexample. It does not replace running the
program on the examples; it catches the wrong idea before the program is written.

Rules that make Lean work first time:
- Start every file with `import Mathlib.Tactic` (2-3 s). Lean 4 syntax only: `fun x => ...`, `∑ i ∈ range n, f i`, `induction n with | zero => .. | succ k ih => ..`.
- Prefer checks that a machine decides: `decide`, `native_decide`, `omega`, `norm_num`, `ring`, `nlinarith`. Do not write long manual proofs.
- Use natural numbers `ℕ` for indices and counts, `ℤ` when subtraction can go negative, `ℝ` only for real inequalities.
- One claim per `example` / `theorem`, so the error points at the claim that is false.
- If the file does not compile because of syntax (not because a claim is false), fix the syntax once; if still stuck, fall back to
  a brute-force check in Python. A Lean syntax error says nothing about your idea.

## Templates (each one verified in the sandbox)

```lean
import Mathlib.Tactic
open Finset

-- 1. A claim checked on every case below a bound (small bound: decide; large: native_decide)
example : ∀ n < 40, n^2 % 3 ≠ 2 := by decide
example : ∀ n < 5000, (n * (n + 1)) % 2 = 0 := by native_decide

-- 2. Index arithmetic stays in range (off-by-one hunting): omega proves it or prints a counterexample
example (l r n : ℕ) (h : l ≤ r) (hr : r < n) : (l + r) / 2 < n := by omega
example (i n : ℕ) (hn : 0 < n) : (i + 1) % n < n := Nat.mod_lt _ hn

-- 3. A closed formula, proved for every n
theorem gauss (n : ℕ) : 2 * (∑ i ∈ range (n+1), i) = n * (n+1) := by
  induction n with
  | zero => simp
  | succ k ih => rw [sum_range_succ, mul_add, ih]; ring

-- 4. Fast formula against brute force: prints the first inputs where they differ ([] = none)
def brute (n : Nat) : Nat := ((List.range (n+1)).map (fun i => i*i)).sum
def fast (n : Nat) : Nat := n*(n+1)*(2*n+1)/6
#eval (List.range 300).filter (fun n => brute n != fast n) |>.take 5

-- 5. Algebra and inequalities
example (a b : ℝ) : 2*a*b ≤ a^2 + b^2 := by nlinarith [sq_nonneg (a - b)]
example (x y : ℤ) : (x + y)^2 - (x - y)^2 = 4*x*y := by ring

-- 6. Modular arithmetic (reduce mod m at every step)
example (a b m : ℕ) : (a * b) % m = (a % m) * (b % m) % m := Nat.mul_mod a b m

-- 7. Overflow budget for C, C++, Go, Rust 64-bit integers: worst case n * max value * factor
example : (200000 : ℕ) * 10^9 * 2 < 2^63 := by norm_num

-- 8. Monotone predicate, so binary search on the answer is valid
def ok (x : Nat) : Bool := x * x ≥ 37
example : ∀ x < 60, ∀ y < 60, x ≤ y → ok x → ok y := by decide
```

## Reading the result
- exit 0 and no errors: every claim holds (within the stated bound for templates 1 and 8).
- `Tactic 'decide' proved that the proposition ... is false`: the claim is wrong. Find the case:
  `#eval (List.range 40).find? (fun n => !(claim n))` prints `some 5` - the first counterexample.
- `omega could not prove the goal: a possible counterexample may satisfy ...`: the bound is wrong for some values. Example:
  `(l + r + 1) / 2 < r` fails when `r = l + 1` - the classic binary-search off-by-one.
- `#eval` output: the list of inputs where brute and fast disagree; `[]` means they agree on every input tried.
- `unknown identifier` / `unexpected token`: syntax, not your idea. Fix once, or check in Python instead.

## When to reach for Lean
- Before coding a formula, recurrence or counting identity: template 3 or 4.
- Before binary search on the answer: template 8 (monotone) and template 2 (the mid/lo/hi updates).
- Before a greedy: state "the greedy choice is never worse" on small cases and check with template 1 or 4.
- Index out of range, off-by-one, wrong on the last element: template 2 on the exact index expressions in the program.
- C/C++/Go/Rust answers with big sums or products: template 7.
