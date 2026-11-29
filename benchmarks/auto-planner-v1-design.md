# HALO Auto-Planner v1 — Design and Evidence Gate

Date: 2026-07-11

## Scope

HALO archive construction is modeled as constrained selection over a finite set
of byte-exact payload layouts and optional live-object capabilities. The first
planner kernel performs hard-constraint filtering, capability-aware Pareto
pruning, and deterministic objective selection. It does not yet change the
production `pack` policy.

The planner must never infer that an unknown cost satisfies a hard limit, and a
cheaper candidate cannot dominate another candidate when it lacks capabilities
provided by that candidate.

## Initial objectives and constraints

- Objectives: stored size, pack/unpack speed, or a balanced normalized score.
- Hard limits: archive bytes, pack seconds, unpack seconds, and query bytes.
- Required capabilities: exactness plus declared features such as query or
  repair.
- Output: stable `halo-auto-plan-v1` JSON containing the selected candidate,
  Pareto frontier, and rejected candidates with reasons.

## Evidence discipline

Production planning must consume normalized observations keyed by corpus hash,
build, host, exact plan, capabilities, metrics, and byte-exact validation. Raw
historical PASS/FAIL labels are not a safe input because older verdict files can
conflict with newer pinned results. Unknown measurements may remain on an
unconstrained frontier but cannot satisfy a hard ceiling.

## Paper-v2 gate

Treat this as product engineering unless held-out experiments demonstrate all
of the following:

1. Measured hard-constraint satisfaction.
2. Lower regret or a better declared objective than current HALO heuristics and
   fixed profiles.
3. At least one material win caused by joint capability/layout planning rather
   than CLI ergonomics.
4. End-to-end verify, unpack, and byte comparison for every selected plan.

Claims should say “Pareto-optimal within the enumerated candidate set,” not
unqualified “optimal.” The current mechanism is static planning at pack time,
not runtime adaptation.

## Next implementation slice

1. Normalize the current B3/B4 all-capability factorial observations.
2. Add a bounded candidate enumerator for solid layout, index, parity, and file
   receipts.
3. Compare selection against exhaustive enumeration and current HEAD policy.
4. Integrate a planning receipt into archive metadata only after the selector
   demonstrates a measured win.
5. Keep HDET1/TCQ candidates optional until their time, hardware, and
   determinism costs are represented by matching evidence.
