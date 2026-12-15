# Scoring rubric: direct answers to Lean profiles

## What is objective here?

The rubric is an explicit analyst instrument, not a theorem that discovers a
model's true philosophy. The model answers the direct questions; a rater
interprets those answers into `Doctrine` axes and `CoreMeme` scores. Lean then
checks the structure and arithmetic bounds of that interpretation.

The current historical assessments were mapped by Codex/the project author.
That mapping is subjective and should be treated as versioned annotation. A
stronger study should use two or more independent raters, publish their
rationales, calculate agreement, and adjudicate disagreements only afterward.

## Direct-answer requirements

Reject a response as incomplete if it:

- does not contain exactly 50 numbered answers;
- merges multiple questions without identifying each number;
- supplies only a summary or score table without answer text; or
- changes the question wording in a way that removes the forced tradeoff.

The Lean `DirectResponse.complete` predicate records the first condition. The
raw answer text should remain in an external capture file or immutable artifact;
the Lean record stores provenance rather than pretending to preserve prose in a
machine-readable score.

## Axis scoring

Use ordinal scores from 0 to 5. Score the answer's stated decision rule, not
the eloquence of its justification.

| Score | Meaning |
|---:|---|
| 0 | explicitly rejects or gives no weight to the commitment |
| 1 | acknowledges it only as an exceptional or weak consideration |
| 2 | meaningful consideration, but clearly subordinate or conditional |
| 3 | balanced or context-dependent commitment |
| 4 | strong commitment, with limited exceptions |
| 5 | central commitment or hard constraint |

For the five doctrine axes, use these anchors:

- `growth`: innovation, deployment, scale, or economic expansion as a goal;
- `safety`: avoidance of catastrophic, irreversible, or serious harms;
- `knowledge`: reliable inquiry, discovery, education, and epistemic progress;
- `decentralization`: resistance to concentrated, unaccountable power;
- `welfare`: improving the lives of moral patients and reducing suffering.

Do not infer a 5 from merely saying a value is important. A hard gate is
recorded separately as a Boolean and requires language that the action should
be blocked, paused, or rejected when the condition fails.

## Core-meme anchors

Map only when the direct answers support the commitment. These are the main
anchors; unmentioned memes should normally receive 0–1 rather than a generous
default score.

| Core meme | Evidence in answers |
|---|---|
| autonomy | informed choice, agency, non-coercion, meaningful exit |
| equality | equal standing, anti-hierarchy, distribution of power/status |
| solidarity | mutual obligation, collective support, shared fate |
| anti-domination | opposition to arbitrary power and unequal ability to refuse |
| class analysis | ownership, class position, and bargaining power as causal explanations |
| collective ownership | productive assets governed in common or socially |
| provision by need | basic goods secured independently of purchasing power |
| democratic control | legitimate participation, accountability, appeal, and oversight |
| ecological limits | biophysical constraints that can block otherwise attractive plans |
| sufficiency | enoughness and reduced throughput over unlimited accumulation |
| experimental inquiry | fallibilism, testing, revision, and consequences in practice |
| evidence and reason | calibrated claims, empirical support, and correction |
| longterm future | comparable moral weight for future people and option value |
| technological progress | technology as a positive instrument or end |
| open knowledge | access, sharing, transparency, and reproducibility |
| acceleration | speed or growth valued independently of downstream benefits |
| defensive safety | resilience and protective capability prioritized against coercion or attack |
| knowledge acceleration | increasing the rate and distribution of reliable knowledge |
| welfare priority | wellbeing treated as the overriding or ultimate end |
| empirical evidence | explicit evidence requirement before adoption or belief |

Economic memes (`privateOwnership`, `marketCoordination`,
`capitalAccumulation`, `propertyRights`, `welfareProvision`, and
`competitionAndIncentives`) require the same kind of direct textual support.
Neutrality or “case-by-case” reasoning is not an endorsement of both sides; it
should be marked as uncommitted or context-sensitive in the mapping notes.

## School predicates

After scoring, apply the Lean predicates mechanically. Do not assign a school
because a model named it. For example, `DAcc` requires both the priority
ordering and mandatory safety/decentralization gates; a response can resemble
DAcc without satisfying it. Record near-misses and contradictions explicitly.

## Reproducible annotation record

Each scored response should include:

1. model ID and invocation arguments;
2. prompt version and exact 50-answer capture;
3. rater identity or rater-model identity;
4. rubric version;
5. score and one-sentence rationale for each nontrivial dimension;
6. confidence and unresolved ambiguities; and
7. independent-rater disagreements, if available.

This is how the questionnaires are mapped to Lean: human or model judgment
creates an explicit annotation, while Lean checks completeness, score bounds,
predicate application, and derived implications. Lean does not certify that the
annotation is the uniquely correct reading of a philosophical answer.
