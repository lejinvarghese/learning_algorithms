# Accelerationism in Lean

This is a small, auditable Lean schema for comparing EAcc, DAcc, KAcc, EA, and
selected modern philosophical schools. It formalizes operational commitments
and decision gates, not the truth of any ideology or a claim that a tradition
has one essence.

## Run

With Lean 4 and Lake installed:

```sh
cd accelerationism
lake build
```

The accelerationist definitions are in `Accelerationism/Doctrine.lean`; the
school registry is in `Accelerationism/Schools.lean`. Sources, interpretive
choices, and open ambiguities are in [`RESEARCH.md`](RESEARCH.md) and
[`SOURCES.md`](SOURCES.md).

The registry now unifies the original EAcc/DAcc/KAcc/EA doctrine model with
cross-school commitments through `UnifiedProfile`.
