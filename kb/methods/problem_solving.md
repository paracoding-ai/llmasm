# Problem-solving playbook (llmasm house methods)

Use this when a problem does not yield to the first approach. Pick the method that fits, name it, apply it, verify by running something.

## 1. Understand before solving (Polya)
State the unknown, the data and the condition in one line each. Restate the task in your own words. If two readings are possible, write both and choose the one the examples support.

## 2. Find a related solved problem
Search the racks for the same unknown or the same structure (`solved/`, `bench/`, `se/`, `fixes/`). Reuse the method, not the answer. Ask: what was the key step there, and does its precondition hold here?

## 3. Make it smaller
Solve n=1, n=2, the empty case, one thread, one file. Find the smallest case that shows the difficulty. Many bugs and many proofs fall out of the smallest failing case.

## 4. Work backwards
Start from the goal: what must be true one step before the answer? Repeat until you reach something you have.

## 5. Decompose
Split into sub-problems with a checkable result each. Solve and verify them in order of risk: the part most likely to be wrong goes first.

## 6. Invariants and extremes
What never changes (parity, sum, ordering, count)? What happens at the largest, smallest, first, last? For concurrency: what must be true between every two steps of every thread?

## 7. Guess and check, then explain
Compute small cases, guess the pattern, test the guess on a case you did not use, only then explain why it holds. Let Lean check the guess: `run_code` with `language: "lean"` decides finite claims (`decide`), index bounds (`omega`) and formulas (`ring`, induction) and prints the counterexample when the guess is wrong. Templates: methods/lean_playbook.md.

## 8. Differential diagnosis (debugging)
List the candidate causes. For each, name the observation that would rule it out. Run the cheapest discriminating experiment first. Change one thing at a time. A fix you cannot explain is not a fix.

## 9. Bisect
When something worked before or works in a smaller form: halve the difference (commits, input, config, code) until the change that matters is isolated.

## 10. Estimate first
Before computing, estimate the order of magnitude. If the result is far off the estimate, one of the two is wrong - find out which.

## 11. Check the answer independently
Verify by a second route: brute force for small n, a property test, a dimensional or boundary check, a different algorithm. Never verify with the same reasoning that produced the answer.

## 12. When stuck
Flip the main assumption; check the dumbest explanation; trace the failing case by hand; start again with a structurally different approach. Say plainly what you tried and what each attempt ruled out.

## 13. Decisions under uncertainty
List options, what each costs if wrong, and what evidence would change the choice. Prefer the reversible option; get the evidence that is cheap.
