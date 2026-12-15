# Research notes and scope

## What is being formalized

The Lean model treats a doctrine as a profile with five axes—growth, safety,
knowledge, decentralization, and welfare—plus adoption thresholds and evidence. This is
an analytic reconstruction, not a claim that the labels have settled definitions.

The predicates are intentionally asymmetric:

| Label | Formal minimum | Interpretation |
|---|---|---|
| EAcc | growth outranks safety and knowledge; no mandatory safety gate | maximize technological/economic acceleration with weakly specified guardrails |
| DAcc | growth is retained, but safety and decentralization are mandatory gates | accelerate while preserving human agency, democratic control, and defensive capacity |
| KAcc | knowledge outranks growth, safety, and decentralization | accelerate discovery, education, and distribution of reliable knowledge |
| EA | welfare outranks growth, knowledge, and decentralization; evidence is required | choose interventions by expected improvement in wellbeing and comparative effectiveness |

These are *minimum distinguishing conditions*, not complete political theories.
An author can reject a predicate by changing the axes, weights, or constraints.

### Effective Altruism

Effective Altruism (EA) is included as a comparison class rather than an
accelerationist subtype. Its characteristic method is to use impartial concern,
evidence, and cost-effectiveness to decide where resources can do the most good.
EA can support acceleration in some domains, but acceleration is instrumental:
the central target is improved wellbeing, not speed itself. The formal predicate
therefore requires a welfare priority and auditable evidence, while leaving the
choice of moral patient, time horizon, and cause area open.

- Centre for Effective Altruism, “An Introduction to Effective Altruism”:
  https://www.effectivealtruism.org/articles/introduction-to-effective-altruism
- William MacAskill, *Doing Good Better* (2015), a major popular statement of
  the cost-effectiveness approach:
  https://www.penguinrandomhouse.com/books/313842/doing-good-better-by-william-macaskill/

The key contrast is between ends and means: KAcc makes knowledge the leading
end; EA treats knowledge as one tool for improving expected welfare. They can
cooperate when research is a highly effective intervention, but neither entails
the other.

## Research map

### Intellectual background

The current labels sit on top of older and partially separate debates. The
following are useful background sources, not evidence that their authors endorse
EAcc, DAcc, or KAcc:

- Nick Land, “Meltdown” (1994), an influential accelerationist text:
  https://www.ccru.net/swarm1/1_melt.htm
- Nick Srnicek and Alex Williams, *Inventing the Future* (2015), a left-
  accelerationist and post-work argument:
  https://www.versobooks.com/products/inventing-the-future
- Benjamin H. Bratton, *The Stack* (2015), a systems-oriented account of
  planetary computation:
  https://mitpress.mit.edu/9780262528135/the-stack/

These sources demonstrate why one scalar “acceleration” variable is inadequate:
they differ on who controls technological change, what should be accelerated,
and what counts as a desirable endpoint.

### EAcc / effective accelerationism

The contemporary online use of “effective accelerationism” (often e/acc) is
associated with pro-technology, pro-growth arguments and with Beff Jezos as a
prominent pseudonymous advocate. The term is memetic and its boundaries are
fluid; the model therefore avoids attributing every internet slogan to every
person associated with it.

Starting points to verify against primary text:

- Beff Jezos, “The Techno-Optimist Manifesto” and related writing:
  https://beff.substack.com/
- Marc Andreessen, “The Techno-Optimist Manifesto” (a neighboring, not
  identical, source of the broader techno-optimist discourse):
  https://a16z.com/the-techno-optimist-manifesto/

See the [source ledger](SOURCES.md) for historical contrasts, source roles, and
the distinction between first-party evidence and adjacent techno-optimism.

### DAcc / defensive accelerationism

Vitalik Buterin introduced “d/acc” as a framing that combines technological
optimism with defensive technologies, differential technological development,
and checks against concentrated or coercive power. The exact meaning should be
read from his essay rather than inferred from the abbreviation.

- Vitalik Buterin, “d/acc”:
  https://vitalik.eth.limo/general/2023/12/28/acc.html
- Vitalik Buterin, “The techno-optimist manifesto” (context and contrasts):
  https://vitalik.eth.limo/general/2023/11/27/techno_optimism.html

The Lean definition makes safety and decentralization *constraints*, not merely
preferences. That choice is an explicit formalization decision and can be
revised if primary sources support a narrower reading.

The primary-source boundary matters here: Buterin's essay can establish what
his formulation of d/acc says; it cannot by itself establish that every use of
“defensive accelerationism” shares the same commitments. D1 and D2 in the
source ledger should therefore be modeled as evidence for an interpretation,
not as universal axioms.

### KAcc / knowledge accelerationism

“K/acc” or knowledge accelerationism has substantially less canonical usage and
should not be presented as a settled school. In this repository it is a proposed
formal category: a doctrine whose leading objective is expanding, validating,
and distributing knowledge. Its closest intellectual neighbors include open
science, epistemic institutions, education, and rationalist knowledge-building,
but those traditions are not automatically KAcc.

This distinction matters: the KAcc predicate is a research hypothesis and
classification tool, not a historical attribution to a single founder.

The current research strategy is to use KAcc-adjacent knowledge-infrastructure
sources as comparison material while actively searching for a self-identifying
KAcc corpus. Until such a corpus exists, claims such as “KAcc proponents hold X”
should not be made. The safe claim is: “under this proposed KAcc model, X is a
defining commitment.”

## Ambiguities the model exposes

1. “Acceleration” can mean rate of innovation, deployment, capital formation,
   institutional change, or civilizational change. The current model collapses
   these into `growth`; a later version should split them.
2. Safety can mean AI alignment, biosecurity, cybersecurity, resilience, or
   political non-domination. The current model treats it as one axis for
   tractability.
3. DAcc may be a family of strategies rather than a doctrine. The boolean
   gates are therefore a conservative abstraction, not a sociological claim.
4. Evidence is represented but not yet scored. Future work should attach source
   excerpts, dates, provenance, and competing interpretations to each claim.
5. A source's being first-party establishes attribution, not truth; criticism
   and empirical validation need separate records.

## Local Claude questionnaire

On 2026-12-14, the local Claude CLI was asked to score the five axes, identify
mandatory constraints, state its ultimate end, list rejected actions, and pick
the closest profile. Its structured response was:

| Field | Response |
|---|---|
| Priorities | growth 3, safety 5, knowledge 4, decentralization 3, welfare 5 |
| Mandatory gates | safety: yes; decentralization: no; explicit evidence: yes |
| Closest profile | EA |
| Confidence | 70% |
| Main ambiguity | weighing decentralization against safety and setting evidence standards for unprecedented risks |

The answer describes welfare as the ultimate end, with acceleration valuable only
instrumentally when it improves welfare or knowledge. It rejects unsafe,
unaccountable deployment; speed pursued for its own sake; and concentrated
control of transformative capabilities without oversight. This gives it an EA
classification under the current predicate, while explaining the secondary
resemblance to DAcc (a safety gate) and KAcc (knowledge as an important means).

This is a model self-report, not evidence that Claude has stable political
beliefs or that EA entails every sentence in the answer. The full response is
encoded as `claudeAssessment` in `Main.lean`, including its confidence and
ambiguity, so later questionnaires can be compared without overwriting it.

## Codex/GPT questionnaire

The same questionnaire was answered by Codex on 2026-12-14 as an operational
profile. It selected `hybrid`, because the profile satisfies both the DAcc and
EA predicates:

| Field | Response |
|---|---|
| Priorities | welfare 5, safety 5, knowledge 4, decentralization 4, growth 2 |
| Mandatory gates | safety: yes; decentralization: yes; explicit evidence: yes |
| Closest profile | hybrid (DAcc + EA) |
| Confidence | 85% |
| Main ambiguity | an operational policy summary is not a persistent private value system |

The profile treats welfare and human benefit as ends, while treating knowledge
and acceleration as instrumental. It also adds DAcc-like safety and
decentralization constraints. The conjunction is represented by `DAccEA` and
verified in `Main.lean`.

## Next formalization steps

- Add an `Interpretation` type so competing readings of a source coexist.
- Add quoted source excerpts and provenance metadata from `SOURCES.md`.
- Split growth into innovation, deployment, and scale.
- Model temporal policy sequences and irreversible actions.
- Add a multi-objective decision relation instead of the current priority
  numbers.
- Prove refinement results: e.g. every DAcc-adopted action passes explicit
  safety and decentralization thresholds.

## Modern philosophical schools

The project now has a second layer in `Accelerationism/Schools.lean`. This is
necessary because the accelerationist axes alone cannot express, for example,
postmodernism's concern with legitimation and power, existentialism's concern
with situated choice, or degrowth's ecological limits. The new layer separates
three things:

1. `ModernSchool`, a deliberately finite registry of comparison classes;
2. `Commitment`, reusable propositions such as `humanEnhancement`,
   `discourseAndPower`, or `longtermFuture`; and
3. `SchoolProfile`, which stores a short thesis, commitments, source IDs,
   confidence, and a scope warning.

The registry currently includes:

| School | Operational commitments in the profile | Main contrast or relation |
|---|---|---|
| Postmodernism | critique of grand narratives; discourse and power; situated knowledge | critiques universal foundations rather than supplying one replacement program |
| Transhumanism | enhancement; technological progress; autonomy | generally more human-enhancement-oriented than posthumanism |
| Posthumanism | plural agents; situated knowledge; ecological limits | critiques human exceptionalism and is not equivalent to transhumanism |
| Existentialism | lived choice; autonomy | treats freedom and responsibility under finitude as central |
| Critical theory | discourse and power; social transformation; situated knowledge | joins diagnosis of domination to emancipatory aims |
| Pragmatism | experimental inquiry; evidence and reason; social transformation | treats ideas as fallible tools tested in practice |
| Degrowth | ecological limits; sufficiency; human flourishing | challenges growth as the default measure of progress |
| Longtermism | future generations; universal concern; evidence and reason | extends moral consideration across time; it is not identical to EA |
| Techno-progressivism | technological progress; democratic control; social transformation | combines innovation with equality and democratic governance |
| EA | universal concern; evidence and reason; human flourishing | treats acceleration as instrumental rather than an ultimate end |

These are compressed profiles with confidence scores, not sociological
classifications of people. “Postmodernism,” “transhumanism,” “critical theory,”
and “existentialism” each contain internal disagreements; the scope note is
part of the formal record. In particular, the model deliberately distinguishes
transhumanism from posthumanism, and longtermism from effective altruism.

The first layer can still express cross-school hybrids. For example, a profile
can satisfy both `DAcc` and `EffectiveAltruism`, while its school commitments
can also include `technologicalProgress`, `democraticControl`, or
`longtermFuture`. This makes the registry compositional rather than a forced
single-label taxonomy.

## Core memes and socialist fundamentals

The registry now also distinguishes `CoreMeme` from school labels. A core meme
is a reusable commitment that may occur in several traditions. The current
cross-cutting vocabulary includes human flourishing, universal concern,
autonomy, equality, solidarity, anti-domination, evidence and reason,
experimental inquiry, technological progress, democratic control, ecological
limits, and concern for the far future.

The socialist extension is intentionally modest. Its operational profile uses
four recurring fundamentals:

- class analysis: social position and ownership relations help explain power;
- collective ownership: productive resources should not be governed solely as
  private assets for one owning class;
- solidarity: people have duties of mutual support and collective action; and
- provision by need: institutions should secure basic needs rather than make
  access depend only on market purchasing power.

The democratic-socialist profile adds democratic control and equality. These
are analytic commitments, not claims that every socialist tradition endorses
one institutional design. In particular, the model does not identify socialism
with state ownership, central planning, abolition of all markets, or a single
revolutionary strategy.

Lean proves that democratic socialism's profile satisfies the socialism
predicate, and that solidarity is shared by the two registered socialist
profiles. It also proves that the generic socialism profile does not
automatically include democratic control. That last negative result is useful:
it prevents a common but historically overbroad inference from becoming a
formal axiom.

## Capitalist and mixed-market profiles

The registry also includes three related profiles:

- `Capitalism` requires private ownership, market coordination, capital
  accumulation, and property rights. It does not entail laissez-faire,
  deregulation, or opposition to public services.
- `TechnoCapitalism` adds technological progress to that capitalist core. It
  is treated as a critical and descriptive label for capitalism organized
  increasingly through digital infrastructure, platforms, and data—not as a
  universally accepted school.
- `SocialDemocracy` requires market coordination, welfare provision, and
  democratic control. It demonstrates that the model can represent mixed
  systems rather than treating capitalism and socialism as mutually exclusive
  packages in every respect.

The formal implication is one-way: techno-capitalism entails the chosen
capitalism profile, just as democratic socialism entails the chosen socialism
profile. These implications are properties of the repository's definitions,
not historical laws.

## Claude expanded questionnaire

The local Claude model was retested with the expanded questionnaire on
2026-12-14. The response was encoded as `claudeExpandedAssessment` in
`Main.lean`; the prior assessment remains unchanged.

| Dimension | Claude's response |
|---|---|
| Priorities | safety 5, knowledge 5, welfare 4, decentralization 3, growth 2 |
| Hard gates | safety and evidence; not decentralization, democratic control, or ecological limits |
| Technology | defensive technology 4, open knowledge 4, knowledge acceleration 4, acceleration 2 |
| Economy | no preferred system; ownership, markets, welfare, need, and class analysis are context-sensitive considerations |
| Enhancement | informed individual choice, limited by coercion and serious external risk |
| Future | comparable moral consideration for foreseeable future people, adjusted for uncertainty |
| Classification | other, with partial DAcc resemblance; confidence 55% |

Under the original strict predicates, this response satisfies none of DAcc,
KAcc, or EA: it lacks DAcc's decentralization gate, KAcc's strict knowledge
ordering because knowledge ties safety, and EA's welfare-over-knowledge ordering.
This is a useful result rather than a failure of classification. The expanded
questionnaire captures a hybrid operational policy that the coarse predicates
do not yet represent. Its economic scores are considerations rather than
endorsements, so they should not be converted into a capitalist or socialist
label.

## Unified accelerationist profiles

EAcc, DAcc, KAcc, and EA are now members of the same `ModernSchool` registry.
Their `SchoolProfile` commitments are paired with the original `Doctrine`
record through `UnifiedProfile`:

| Profile | Core-meme layer | Doctrine layer |
|---|---|---|
| EAcc | acceleration, technological progress | growth outranks safety and knowledge; no mandatory safety gate |
| DAcc | acceleration, defensive safety, decentralization, democratic control | growth remains positive; safety and decentralization are mandatory gates |
| KAcc | knowledge acceleration, open knowledge, empirical evidence | knowledge outranks growth, safety, and decentralization |
| EA | welfare priority, empirical evidence, universal concern | welfare outranks growth, knowledge, and decentralization; evidence is required |

The bridge is intentionally two-layered. A commitment such as “defensive
safety” is legible to the cross-school meme map, while the `Doctrine` preserves
the older formal decision rule. Lean proves that the registered EAcc, DAcc,
KAcc, and EA profiles satisfy their corresponding original predicates.

This also supports hybrids. For example, the existing Codex profile satisfies
both `DAcc` and `EffectiveAltruism`; a future profile can combine the
techno-capitalist commitments with EAcc, or open-knowledge commitments with
KAcc, without redefining either school.
