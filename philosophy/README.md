# Modern Philosophy in Lean

This repository develops a research-backed, formal comparison framework for
modern philosophical and political schools. It is intentionally pluralistic:
the Lean model records operational commitments and decision rules rather than
claiming that any tradition has one uncontested essence.

The project currently covers:

- accelerationist profiles: EAcc, DAcc, and KAcc;
- Effective Altruism and its relationship to acceleration;
- postmodernism, transhumanism, posthumanism, existentialism, critical theory,
  pragmatism, degrowth, and longtermism;
- techno-progressivism, capitalism, techno-capitalism, social democracy,
  socialism, and democratic socialism; and
- cross-cutting “core memes” such as autonomy, equality, solidarity,
  anti-domination, ecological limits, democratic control, open knowledge,
  technological progress, and universal concern.

The model distinguishes three layers:

1. `Doctrine` formalizes priorities, thresholds, evidence, safety gates, and
   decentralization gates.
2. `SchoolProfile` and `CoreMeme` represent recurring commitments shared across
   traditions.
3. `UnifiedProfile` connects the broader school registry to the original
   accelerationist doctrine model, allowing hybrids such as DAcc + EA or
   techno-capitalism + EAcc.

Because these traditions are internally diverse, every profile includes source
IDs, confidence, and a scope note. The research document separates first-party
claims, scholarly overviews, adjacent influences, and this project's own
operational reconstruction. Model questionnaire results are attributed
self-reports, not claims about private consciousness or universal doctrine.

## Run

With Lean 4 and Lake installed:

```sh
cd philosophy
lake build
```

Core definitions are in [`Philosophy/Doctrine.lean`](Philosophy/Doctrine.lean)
and [`Philosophy/Schools.lean`](Philosophy/Schools.lean). The unified research
and source guide is [`RESEARCH.md`](RESEARCH.md).
