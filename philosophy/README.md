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

## Model questionnaire summary

The local Claude CLI was tested twice with structured questionnaires. The
exact Claude variant was not exposed by the local pane, so these results are
recorded as “Claude CLI; exact Sonnet/Opus variant not recorded.”

- First pass: closest to EA; welfare 5, safety 5, knowledge 4, growth 3;
  confidence 70%.
- Expanded pass: “other,” with partial DAcc resemblance; safety 5, knowledge 5,
  welfare 4, growth 2; safety and evidence were hard gates; confidence 55%.
- The expanded response showed strong defensive-technology, open-knowledge,
  and knowledge-acceleration commitments, but no preferred capitalist or
  socialist economic system.

Sonnet-versus-Opus comparison is not yet an empirical result. A matched future
test should identify the exact model versions and compare consistency, nuance,
source discipline, uncertainty calibration, tradeoff handling, and stability
of school classification.

### Operational profile index

Scores are ordinal self-assessments on a 0–5 scale. They describe questionnaire
answers, not model capability or intrinsic belief.

| Profile | Growth | Safety | Knowledge | Decentralization | Welfare |
|---|---:|---:|---:|---:|---:|
| Claude, first pass | ██░░░ 3 | █████ 5 | ████░ 4 | ███░░ 3 | █████ 5 |
| Claude, expanded | ██░░░ 2 | █████ 5 | █████ 5 | ███░░ 3 | ████░ 4 |
| Codex/GPT | ██░░░ 2 | █████ 5 | ████░ 4 | ████░ 4 | █████ 5 |

The expanded Claude response moves toward knowledge and defensive technology
while reducing the relative role of growth. Codex/GPT shares high safety and
welfare scores but adds a stronger decentralization gate.

## Run

With Lean 4 and Lake installed:

```sh
cd philosophy
lake build
```

Core definitions are in [`Philosophy/Doctrine.lean`](Philosophy/Doctrine.lean)
and [`Philosophy/Schools.lean`](Philosophy/Schools.lean). The unified research
and source guide is [`RESEARCH.md`](RESEARCH.md).
