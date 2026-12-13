# Contest math notes: AIME-style problems, answer format, working method, the facts most often needed (llmasm house method)

General notes for competition mathematics, written for the local model. They are not built from any test problem.

## How to answer
- AIME answers are integers from 0 to 999. If your result is not such an integer, you have made an error or answered a different question than the one asked: re-read the question and check.
- End with exactly one line: `Answer: N` (N is the integer, no units, no leading zeros).
- Before giving the answer, re-read the last sentence of the problem. Check what it asks for: a count, a sum m+n, a remainder, or the last digits.
- If the problem says "m/n in lowest terms, find m+n", reduce the fraction first (gcd), then add.

## Working method
1. Restate the problem in symbols. List every condition, including words like "distinct", "positive", "at most", "ordered/unordered", "onto" and "nonzero".
2. Try small cases or a smaller version, and look for the pattern before doing general algebra.
3. Choose the cleanest variables: center a symmetric quantity, use the substitution that removes a square root or a log, or use coordinates that put a point at the origin.
4. Do every count two ways when you can (a direct count, and complement or a recursion). Sanity-check sizes: is the number plausible?
5. Watch for off-by-one errors: endpoints included or not, 0 counted or not, "less than or equal" versus "less than".
6. Keep exact values (fractions, radicals) until the end. Do not round in the middle.
7. When stuck, change view: algebra to geometry, counting to a bijection, or sums to generating functions.
8. Verify the final value by plugging it back in, or by checking one small case of the general formula.
9. A decimal from a program is not yet the answer when the problem asks for an exact form. If a numeric search or minimisation gives a value such as 70.908965 and the answer is wanted as m + n√p, a√b, p/q or a multiple of π, compute it to at least 9 digits, then find the form with a second short program: loop over small integers (for m + n√p: p squarefree up to about 100, n from 1 to a few hundred, m = round(value − n√p)) and print every candidate that matches to 1e-7. Expect one sensible match; confirm it by recomputing the value more precisely, then answer from it.

## Algebra
- Vieta: for x^2 - s x + p, the roots sum to s and multiply to p. For cubics, x^3 - a x^2 + b x - c gives a sum of a, pairwise products b and a product c.
- Power sums: for roots r_i, Newton's identities give p_k from the elementary symmetric sums.
- (x+y)^2 - (x-y)^2 = 4xy; x^2 + y^2 = (x+y)^2 - 2xy; x^3 + y^3 = (x+y)^3 - 3xy(x+y).
- AM-GM: (a+b)/2 >= sqrt(ab), with equality only when a = b. Cauchy-Schwarz: (sum a_i b_i)^2 <= (sum a_i^2)(sum b_i^2).
- Logs:
  - log_b(xy) = log_b x + log_b y; log_b(x^k) = k log_b x; log_b x = ln x / ln b.
  - a^{log_b c} = c^{log_b a}.
  - Always check the domain (x > 0, base > 0, base != 1).
- Floor: floor(x) = n means n <= x < n+1. Write x = n + f with 0 <= f < 1.
- Telescoping: 1/(k(k+1)) = 1/k - 1/(k+1). Look for differences of consecutive terms.
- Complex numbers:
  - Roots of unity: 1 + w + ... + w^{n-1} = 0, and z^n = 1 has the roots e^{2 pi i k/n}.
  - |z|^2 = z times its conjugate.
  - Rotating by an angle t means multiplying by e^{it}.

## Number theory
- Divisor count: n = prod p_i^{a_i} has prod (a_i + 1) divisors. The sum of divisors is prod (p^{a+1} - 1)/(p - 1).
- gcd(a, b) * lcm(a, b) = a b. Euclid: gcd(a, b) = gcd(b, a mod b).
- Fermat: a^{p-1} = 1 mod p for prime p not dividing a. Euler: a^{phi(n)} = 1 mod n when gcd(a, n) = 1.
- phi(n) = n prod (1 - 1/p).
- Chinese remainder theorem: solve the problem modulo each prime power, then combine. For mod 1000, work mod 8 and mod 125.
- Lifting the exponent: for odd prime p dividing a - b (and not a or b), v_p(a^n - b^n) = v_p(a - b) + v_p(n).
- Legendre: v_p(n!) = sum_k floor(n/p^k).
- Last digits: work mod 10^k. Powers mod m repeat with a period that divides phi(m) (or the Carmichael lambda).
- Digits: the digit sum gives n mod 9 and the alternating digit sum gives n mod 11. A number with k digits lies in [10^{k-1}, 10^k).
- Squares mod 4 are 0 or 1, and mod 8 are 0, 1 or 4.

## Counting and probability
- Choose-k sets: C(n, k). Arrangements with repeats: n!/(a! b! ...). Stars and bars: C(n + k - 1, k - 1) ways to put n identical items into k boxes (C(n - 1, k - 1) if every box must be nonempty).
- Permutations with constraints:
  - Derangements: D_n = n! sum (-1)^j / j!, and D_n = (n-1)(D_{n-1} + D_{n-2}).
  - Cycle structure: count the cycle types that are allowed.
- Inclusion-exclusion: |A or B or C| = sum of singles - sum of pairs + triple.
- Complementary counting: count what is not wanted and subtract.
- Recursion: define a(n) by the last step; check a(1) and a(2) by hand.
- Bijections: map the objects to lattice paths, binary strings or partitions.
- Symmetry: when the answer is symmetric, count one representative and multiply. Remember overcounting from rotations and reflections (Burnside's lemma: average the number of fixed points).
- Probability:
  - P = favorable / total, valid only when the outcomes are equally likely.
  - Use states and linearity of expectation (E[X + Y] = E[X] + E[Y], even when they are dependent).
  - Conditional probability: P(A|B) = P(A and B)/P(B).
- Binomial sums:
  - sum_k C(n, k) = 2^n, and the alternating sum is 0.
  - Sums over every r-th term use roots of unity (the roots-of-unity filter).
  - Vandermonde: sum_k C(m, k) C(n, r - k) = C(m + n, r).

## Geometry
- Triangle:
  - Area = (1/2) a b sin C = sqrt(s(s-a)(s-b)(s-c)) = r s = abc/(4R).
  - Law of cosines: c^2 = a^2 + b^2 - 2ab cos C. Law of sines: a/sin A = 2R.
- Pythagorean triples: 3-4-5, 5-12-13, 8-15-17, 7-24-25, 20-21-29, 9-40-41, and their multiples.
- Special right triangles: 30-60-90 has sides 1 : sqrt3 : 2, and 45-45-90 has sides 1 : 1 : sqrt2.
- Circles:
  - Power of a point: PA * PB = PC * PD.
  - A tangent from P has length^2 equal to the power of P.
  - An inscribed angle is half the central angle. A cyclic quadrilateral's opposite angles sum to 180 degrees (Ptolemy: ac + bd = ef).
- Coordinates and vectors:
  - Put the figure on axes and use the distance and dot product.
  - Shoelace for polygon areas. A point at distance d from a line ax + by + c = 0 has d = |a x0 + b y0 + c| / sqrt(a^2 + b^2).
- Similar figures: lengths scale by k, areas by k^2, volumes by k^3.

## Checks before the final line
- Is the answer an integer in 0..999?
- Did you answer the exact quantity asked for (not an intermediate value)?
- Did you include or exclude the edge cases the problem specifies?
