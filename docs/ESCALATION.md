> Design note from the lab, kept as written. It mentions a gateway, services and agent rules of our own setup
> that are not part of this repository.

# Three models, one box: small first, big last (TWO-MODEL-V1, ESCALATE-V2)

The appliance keeps two Gemma 4 models loaded side by side and serves them through one OpenAI-compatible API
(the gateway, `POST /v1/chat/completions`). This is the contract a future public API keeps.

| name in `model`          | model                         | engine port | speed on 16 cores (writes)  |
|--------------------------|-------------------------------|-------------|-----------------------------|
| `gemma-fast`             | Gemma 4 26B A4B (MoE, 4B active) | 18301    | ~50-65 tok/s                |
| `gpt-oss-20b` / `mid`    | OpenAI gpt-oss-20b (MoE)      | 18400       | ~55 tok/s                   |
| `gemma-smart`            | Gemma 4 31B (dense)           | 18300       | ~16-18 tok/s                |
| anything else (auto)     | 26B -> gpt-oss-20b -> 31B     | all three   |                             |

Memory: 26B engine ~24 GB + gpt-oss-20b ~14 GB + 31B engine ~54 GB resident; with GitLab and the rest the box uses ~102 GB
of the 117 GB machine (c4-standard-32, CPUs only, no GPU).

One engine computes at a time: both pin their threads to the same cores, so a box-wide lock (`/run/llmasm-gen.lock`,
`GEMMA_GEN_LOCK`) serialises them; the idle model waits in RAM, ready, with no load time.

## Escalation playbook (auto)
1. A task starts on the fast model, with every feature on (memory, knowledge base, recall, Lean checks, stress tests).
2. A task that has failed before starts one tier up per earlier failure (failure memory).
3. In divide-and-conquer each tier but the last gets `LLMASM_ESC_FAST_S` (900 s); when it gives up, the next tier starts over
   in a fresh context, told what the tiers before it tried. gpt-oss reasons at length, so its token budgets are
   x`LLMASM_MID_TOKMULT` (5).
4. Every attempt and outcome lands in the failure/answer memory, so the next time the same task is asked, it starts
   at the level that worked.

Evidence (13 Nov 2026: abc392_g - FFT pair counting - failed 6 rounds on both Gemmas and passed on gpt-oss-20b in 354 s; LiveCodeBench v6 hard set, divide-and-conquer + Lean + stress): the 26B solved 7 of 9 problems it
had failed before in 2-4 minutes each; abc394_c (a string rewriting problem) it failed three times, the 31B solved it on
its first try in 8 minutes.

Configuration: `LLMASM_UPSTREAM` (smart), `LLMASM_UPSTREAM_FAST` (fast; unset = one model, as before),
`LLMASM_ESCALATE=1`, `LLMASM_ESC_FAST_S=900`. Units: `paracoding-gemma.service` (31B), `paracoding-gemma-fast.service`
(26B, `/etc/llmasm/gemma-fast.env`), `paracoding-gemma-gateway.service`.

## Conversation (CONV-ESC-V1)
Ordinary conversation has no programs to compare, so the chain works on the answers themselves:
1. A short complaint about the last answer ("that's wrong", "try again", "are you sure", "think harder", "use the smart
   model") answers that reply on the 31B.
2. A fast answer that says it is unsure ("I'm not sure", "I may be wrong") is redone on the 31B with the draft in hand.
3. A factual question gets an independent answer from gpt-oss-20b; the 26B judges whether the two agree on the facts that
   matter; a disagreement goes to the 31B with both drafts. Agreement keeps the fast answer.
Switch off (3) with `LLMASM_CONV_SECOND=0`. Smoke test: `cloud/conv_test.py <gateway port>`.

## Confidence and consensus for code (CONFIDENCE-V1, CONSENSUS-V1)
A first-tier answer stands when it is high-confidence: from memory, under 3 minutes and passed the examples first time, or
checked against a brute force on small and medium inputs. Otherwise gpt-oss-20b writes its own program; the two run side by
side on the examples and generated inputs (with the error tolerance the statement allows, TOLERANCE-V1); agreement stands,
a disagreement goes to the 31B with both programs and the disputed input.


## Real-time awareness (WEB-V1) and the one-model conversation fixes (CONV-1M-V1)

Two server tools give the model the live web:

- `web_search(query)`: Vertex AI `generateContent` on `gemini-3.1-flash-lite` (env `LLMASM_WEB_MODEL`) with the
  `googleSearch` grounding tool, in project `LLMASM_WEB_PROJECT`, authorised by the VM's service account (ADC;
  needs `roles/aiplatform.user`). It returns a short answer plus its sources. Capped at `LLMASM_WEB_DAILY` (300)
  searches a day, counted in `/var/lib/llmasm/web/`. Pricing: 5,000 grounded prompts a month free, then $14 per 1,000.
- `fetch_url(url, offset)`: reads a public page as text in 12,000-character parts. It refuses anything that is not
  a public internet address (metadata server, localhost, private, link-local and reserved ranges, `*.internal`),
  checks every redirect hop, and checks the address it actually connected to (no DNS rebinding). No proxies, 2 MB
  cap. Page text is labelled untrusted data.

The system prompt tells the model when to look things up (things that change: versions, prices, news, roles, dates),
when not to (stable facts), and to take exact figures from a source page rather than from the search summary. The
gateway appends `Sources: site, site` to any answer that used the web and did not name its sources.

Benchmarks switch the web off: `cloud/lcb.py` creates `/run/llmasm-noweb` while it runs (or set `LLMASM_WEB=0`), so a
benchmark cannot look up published solutions. `LCB_WEB=1` leaves it on.

With one model (no escalation chain) the conversation fixes are:

1. A short complaint ("that's wrong", "try harder") turns thinking on for that reply and tells the model to re-check
   every fact and step, with the knowledge base and the web, and to say what was wrong.
2. An answer that says it is unsure is redone once, with thinking on, after checking the knowledge base and the web.
3. Facts that may have changed are grounded by `web_search`/`fetch_url`, with sources.

Open: Google's grounding terms ask that the Google Search suggestions returned with a grounded answer be shown to the
user; Flow Hood does not show them yet.
