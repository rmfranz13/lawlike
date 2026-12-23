# rebirth: what happens at the blank state?

Branch-only side experiment. It touches nothing in `lawlike/`, and uses none of its results.

## 1. Question

If an observer just *is* its current state, then total memory loss puts every observer in the same
state. Is that blank state a dead end, a junction every thread keeps passing through, or neither?
And does what comes out of it have structure that isn't an artefact of the machine chosen?

Müller raises this and defers it. *Law without law* works with Postulates 3.2, where states only grow.
He says the version with forgetting (Postulates 3.1) has no formulation yet, and speculates
(after Observation 5.4) that with substantial memory erasure an observer's "journey through the space of
observer states would start anew". This is a toy version of that missing case.

## 2. Setup

- **State:** a bit string of length 0..n, oldest bit first. n in {4, 6, 8, 10, 12}; n = 12 has 8191 states.
- **Dynamics:** P(y|x) = probability that a random program, given x, halts with output y. Outputs longer
  than n and non-halting programs are rejected and the rest renormalised. Forgetting is never a
  separate rule; it happens when a program doesn't keep x.
- **Machines,** a 2 x 2 design, because the invariance theorem's constant matters most for short strings:

| | no loops | loops |
|---|---|---|
| **in place** (doing nothing keeps x) | `edit`: push 0, push 1, pop, HALT | `turing`: 2-state 3-symbol TM started on x |
| **fresh output** (doing nothing loses x) | `copy`: emit 0/1, copy bit, skip bit, copy rest, double output, HALT | `queue`: 2-state automaton that reads x, then its own output |

`edit` and `copy` are exact. `turing` and `queue` use randomly sampled transition tables; two independent
halves measure the sampling noise.
- **Control:** `uniform`, where every state is equally likely next.

## 3. Pre-registered (written before any quantity below was computed)

**Not a result:** on a finite chain where blank can be reached and left, blank is recurrent
automatically. So recurrence at fixed n is not evidence for anything. The questions are about size and trend.

- **R1, junction or dead end.** pi_n(blank) is the long-run share of time spent blank.
  *Trap* if pi_12(blank) >= 0.5. *Escape* if pi falls by more than 10% from n = 10 to n = 12 (extrapolated,
  threads stop coming back). *Junction* otherwise.
- **R2, pile-up (the bet).** Cut random length-n histories to their newest k bits. Pile-up is SUPPORTED if,
  at k = n/4, successors overlap the newborn distribution (1 - total variation) by >= 0.5 and their effective
  number (2^entropy) is under 5% of all states. SPREAD if the effective number is over 50%. TIED if overlap < 0.5.
- **R3, exits agree across machines.** Compare P(y|blank) between machines *within* each length, since all
  machines favour short strings. SUPPORTED if every informative pair has mean within-length Spearman > 0.5 with
  permutation p < 0.01 (permuting complement pairs together). A machine whose exits depend on length only is
  uninformative. DEAD END if any informative pair is <= 0.
- **R4, partial versus total.** A dip starts at length >= 3n/4, goes below n/2 and returns to >= 3n/4.
  PARTIAL if under half of dips touch blank. Carry-over is the longest common substring of start and end,
  minus the same for shuffled pairs with equal turning depth. It must be 0 for dips through blank (Markov
  property; this is a check on the code, not a finding).
- **Exploratory, no verdict:** what precedes blank (time-reversed chain); which states are the real hubs;
  whether pi is self-similar over the prefix tree.

**Dead end overall**, as stated to Ryan beforehand: blank is a trap, or the exits change completely between
machines. Only what holds on all four machines counts as a finding.

**Predictions:** pile-up supported; fresh-output machines hit blank far more often than in-place ones; the
exits agree only partly.

## 4. Change log

- **2026-12-23, before the main run, after a plumbing run at n <= 8 with 20,000 tables whose numbers were seen.**
  Blank's exits on `turing` and `queue` now come from all 15^6 tables instead of a sample, because two halves of
  the sample agreed with each other only at 0.47 (`turing`) and 0.79 (`queue`). No threshold or definition changed.
  That plumbing run already hinted that R3 would fail, so R3 was not blind.
- At the same point it was clear that `edit` and `uniform` exits depend on length only, so they're uninformative for R3.
