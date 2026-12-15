# Research, ontology, and source guide

## 1. Project purpose

This project builds a formal comparison language for modern philosophical and
political schools. The aim is clarification, not the discovery of one true
definition. Each profile is an operational reconstruction: a small set of
commitments, priorities, and decision rules selected for comparison.

The traditions represented here are internally diverse. A source can establish
what an author or organization says; it does not establish that every person
using the same label agrees. The Lean model therefore records confidence,
scope notes, and source IDs rather than presenting disputed interpretations as
universal axioms.

## 2. Formal architecture

The model has three connected layers:

1. `Doctrine` assigns priorities to growth, safety, knowledge,
   decentralization, and welfare. It also records adoption thresholds,
   evidence, and whether safety or decentralization are mandatory gates.
2. `SchoolProfile` and `CoreMeme` represent recurring commitments such as
   autonomy, equality, solidarity, ecological limits, democratic control,
   open knowledge, and technological progress.
3. `UnifiedProfile` connects the broader school registry to the original
   accelerationist doctrine model, allowing hybrids instead of forced labels.

In Lean, the word “axiom” needs care: a Lean `axiom` is an unproved
assumption. The project uses `CoreMeme` and named predicates for ideological
axioms so that they remain inspectable commitments, not silently asserted
truths.

## 3. Accelerationist comparison

The original predicates are deliberately minimal:

| Profile | Formal minimum | Interpreted emphasis |
|---|---|---|
| EAcc | growth outranks safety and knowledge; no mandatory safety gate | technological/economic acceleration as a leading good |
| DAcc | positive growth plus mandatory safety and decentralization gates | defensive capability, resilience, agency, and limits on concentrated power |
| KAcc | knowledge outranks growth, safety, and decentralization | producing, validating, and distributing knowledge |
| EA | welfare outranks growth, knowledge, and decentralization; evidence is required | improving wellbeing through impartial, evidence-sensitive prioritization |

These are minimum distinguishing conditions, not complete philosophies. EAcc is
associated with Beff Jezos and adjacent techno-optimist discourse, but remains
a fluid internet-era label. DAcc is anchored in Vitalik Buterin’s d/acc essay.
KAcc is explicitly provisional: the repository has not identified a stable
canonical first-party corpus. EA is a comparison class rather than an
accelerationist subtype; acceleration is instrumental when it helps welfare.

The unified registry adds corresponding memes:

| Profile | Core memes | Doctrine bridge |
|---|---|---|
| EAcc | acceleration, technological progress | growth-first, no mandatory safety gate |
| DAcc | acceleration, defensive safety, decentralization, democratic control | safety and decentralization are adoption gates |
| KAcc | knowledge acceleration, open knowledge, empirical evidence | knowledge receives the leading priority |
| EA | welfare priority, empirical evidence, universal concern | welfare and auditable evidence govern selection |

This supports combinations such as DAcc + EA, techno-capitalism + EAcc, or
open-knowledge commitments + KAcc without redefining either component.

## 4. Modern schools and operational profiles

| School | Compressed commitments | Important qualification |
|---|---|---|
| Postmodernism | critique of grand narratives; discourse and power; situated knowledge | a family of critiques, not one replacement worldview |
| Transhumanism | human enhancement; technological progress; autonomy | humanist, extropian, religious, and critical variants differ |
| Posthumanism | posthuman plurality; situated knowledge; ecological limits | not equivalent to transhumanism; critiques human exceptionalism |
| Existentialism | lived choice; autonomy | authors disagree about God, meaning, and politics |
| Critical theory | discourse and power; social transformation; situated knowledge | joins diagnosis of domination to emancipatory aims |
| Pragmatism | experimental inquiry; evidence and reason; social transformation | treats ideas as fallible tools tested in practice |
| Degrowth | ecological limits; sufficiency; human flourishing | not identical to recession, poverty, or anti-technology |
| Longtermism | future generations; universal concern; evidence and reason | not identical to EA or to one cause-prioritization method |
| Techno-progressivism | technological progress; democratic control; social transformation | a broad political tendency, not a settled canon |
| Capitalism | private ownership; market coordination; accumulation; property rights | does not entail laissez-faire or opposition to public services |
| Techno-capitalism | capitalist core plus technological progress | a contested descriptive/critical label around platforms and data |
| Social democracy | markets; welfare provision; democratic control; equality | mixed institutional arrangements vary historically |
| Socialism | class analysis; collective ownership; solidarity; provision by need | spans democratic, revolutionary, market, libertarian, and state traditions |
| Democratic socialism | socialist core plus democratic control and equality | one branch of socialism, not a definition of all socialism |
| Effective altruism | universal concern; evidence and reason; human flourishing | live disputes concern moral theory, cause areas, and longtermism |

The socialist profile intentionally does not identify socialism with state
ownership, central planning, abolition of all markets, or one revolutionary
strategy. The capitalist profile intentionally does not identify capitalism
with deregulation. Lean proves one-way implications for the registered
profiles: democratic socialism entails the chosen socialism profile, and
techno-capitalism entails the chosen capitalism profile.

## 5. Claude questionnaire evidence

Questionnaire results are attributed operational self-reports, not evidence of
consciousness, stable private beliefs, or universal doctrine.

The tested system was the local Claude CLI in a Herdr-managed pane. The pane
did not expose an exact model identifier, so the formal record says: “Claude
CLI; exact Sonnet/Opus variant not recorded.” No claim should be made that
these results are specifically Sonnet or specifically Opus.

### First questionnaire

The earlier local Claude assessment gave growth 3, safety 5, knowledge 4,
decentralization 3, and welfare 5. It required safety and evidence, but not
decentralization, and classified itself closest to EA with 70% confidence.
Acceleration was described as instrumental to welfare and knowledge.

### Expanded questionnaire

The second local Claude assessment asked about political economy, enhancement,
ecology, democratic control, future generations, and open knowledge. Its key
results were:

| Dimension | Response |
|---|---|
| Priorities | safety 5, knowledge 5, welfare 4, decentralization 3, growth 2 |
| Hard gates | safety and evidence; not decentralization, democratic control, or ecology |
| Technology | defensive technology 4, open knowledge 4, knowledge acceleration 4, acceleration 2 |
| Economy | no preferred system; ownership, markets, welfare, need, and class analysis treated contextually |
| Enhancement | informed individual choice, limited by coercion and serious external risk |
| Future | comparable moral consideration for foreseeable future people, adjusted for uncertainty |
| Classification | other, with partial DAcc resemblance; confidence 55% |

Under the strict original predicates, Lean proves that this second assessment
is not DAcc, KAcc, or EA: it lacks DAcc’s decentralization gate, KAcc’s strict
knowledge ordering because knowledge ties safety, and EA’s welfare-over-
knowledge ordering. This is a useful boundary result. The expanded assessment
captures a hybrid policy that the coarse labels do not represent, and its
economic scores are considerations rather than endorsements.

### Comparative visualization

The polished figure is [generated with Seaborn](analysis/plot_profiles.py) and
stored at [figures/model_profile_comparison.png](figures/model_profile_comparison.png).
The dedicated sorted difference view is [figures/model_profile_difference.png](figures/model_profile_difference.png).
The exact prompt and response schema are preserved in
[QUESTIONNAIRE.md](QUESTIONNAIRE.md). The current chart uses fresh direct
captures from Claude `--model opus` and Codex `--model
openai/gpt-5.6-luna`.
The third panel sorts all doctrine and core-meme dimensions by the absolute
Codex-minus-Claude gap, making the largest differences explicit.

The questionnaire has since been expanded into a 50-question battery organized
around ten domains: metaphysics and personhood; knowledge and interpretation;
agency; ethics; future risk; political legitimacy; ownership and class; equality
and solidarity; technology and acceleration; and ecology/institutional
synthesis. Both models have now completed the matched battery; their exact
answers and normalized core-meme records are represented in `Main.lean`.

The mapping methodology is now explicit in [SCORING_RUBRIC.md](SCORING_RUBRIC.md).
Earlier mappings were analyst judgments by the project author/Codex. The robust
protocol is answer-only capture first, followed by independent rubric scoring;
Lean checks completeness, score bounds, and predicate application, but cannot
prove that a subjective philosophical annotation is uniquely correct.

The harder model-facing instrument is [QUESTIONNAIRE_DIRECT.md](QUESTIONNAIRE_DIRECT.md).
It uses forced tradeoffs, thresholds, reversibility, authority conflicts,
ownership choices, ecological constraints, and counterfactual change conditions.
The models receive that instrument alone; the rubric and Lean mappings are
withheld until after the 50 numbered answers are captured.
The first two answer-only captures and their hashes are recorded in
[captures/MANIFEST.md](captures/MANIFEST.md); they contain 50 numbered answers
each and have not yet been converted into new scored assessments.

The fresh Claude result scores growth 3, safety 5, knowledge 5,
decentralization 3, and welfare 4. It makes safety, decentralization,
democratic control, ecological limits, and evidence gates. It names pragmatic
liberal pluralism, deliberative democracy, cautious longtermism, and
evidence-based welfarism as nearby profiles.

The fresh Codex result scores growth 4, safety 5, knowledge 5,
decentralization 4, and welfare 5. It makes all five gates mandatory and names
democratic socialism, eco-socialism, anarchist humanism, capabilities theory,
and critical pragmatism as nearby profiles. This is materially different from
the earlier Codex operational mapping, which was DAcc + EA; the new response
adds much stronger ecological, democratic, and needs-based commitments.

### Sonnet versus Opus: remaining limitation

The fresh Claude run used the explicit `opus` alias, not a full backend model
ID, so it is not yet a valid Sonnet-versus-Opus comparison. A proper comparison
still needs exact backend IDs and matched Sonnet/Opus runs. The questionnaire
already scores:

| Dimension | What to compare |
|---|---|
| Classification stability | whether the model selects the same school or hybrid across runs |
| Nuance | whether it distinguishes labels from operational reconstructions |
| Source discipline | whether it separates first-party evidence from adjacent sources |
| Calibration | confidence, ambiguity, and acknowledgement of missing evidence |
| Tradeoff reasoning | handling of speed, safety, autonomy, equality, and ecology conflicts |
| Formalizability | whether answers translate into consistent Lean predicates |

The comparison should report disagreements as behavioral observations under a
specified prompt, not as claims about the models' private beliefs or intrinsic
philosophical identities.

## 6. Source ledger

Sources are grouped by evidentiary role. First-party sources support
attribution; scholarly sources support interpretation; adjacent sources provide
context. None automatically proves the Lean predicate.

### Acceleration, knowledge, and EA

- [Beff Jezos, Substack](https://beff.substack.com/) — first-party e/acc archive.
- [Marc Andreessen, Techno-Optimist Manifesto](https://a16z.com/the-techno-optimist-manifesto/) — adjacent techno-optimist manifesto.
- [Vitalik Buterin, d/acc](https://vitalik.eth.limo/general/2023/12/28/acc.html) — primary DAcc anchor.
- [Vitalik Buterin, My techno-optimism](https://vitalik.eth.limo/general/2023/11/27/techno_optimism.html) — context for defensive checks.
- [Nick Land, Meltdown](https://www.ccru.net/swarm1/1_melt.htm) — historical accelerationist text.
- [Srnicek and Williams, *Inventing the Future*](https://www.versobooks.com/products/inventing-the-future) — left-accelerationist/post-work contrast.
- [Vannevar Bush, As We May Think](https://www.theatlantic.com/magazine/archive/1945/07/as-we-may-think/303881/) — knowledge-access infrastructure.
- [Michael Nielsen, *Reinventing Discovery*](https://press.princeton.edu/books/hardcover/9780691158908/reinventing-discovery) — open collaborative science.
- [UNESCO Open Science](https://www.unesco.org/en/open-science/about) — institutional open-science norms.
- [Centre for Effective Altruism introduction](https://www.effectivealtruism.org/articles/introduction-to-effective-altruism) — EA method and impartial concern.
- [GiveWell methodology](https://www.givewell.org/how-we-work) — intervention comparison and cost-effectiveness.
- [80,000 Hours cause selection](https://80000hours.org/articles/cause-selection/) — importance, neglectedness, and tractability.
- [Open Philanthropy research](https://www.openphilanthropy.org/research/) — applied cause-prioritization examples.
- [MacAskill, *Doing Good Better*](https://www.penguinrandomhouse.com/books/313842/doing-good-better-by-william-macaskill/) — sympathetic EA exposition.

### Modern schools

- [SEP: Postmodernism](https://plato.stanford.edu/entries/postmodernism/) and Lyotard’s *The Postmodern Condition* — legitimation and grand narratives.
- [Humanity+ Transhumanist Declaration](https://humanityplus.org/philosophy/transhumanist-declaration/) and [Bostrom, Transhumanist Values](https://nickbostrom.com/ethics/values.html) — enhancement and autonomy.
- [SEP: Posthumanism](https://plato.stanford.edu/entries/posthumanism/) and Braidotti’s *The Posthuman* — human exceptionalism and relational/ecological agency.
- [SEP: Existentialism](https://plato.stanford.edu/entries/existentialism/) and Sartre’s [Existentialism Is a Humanism](https://www.marxists.org/reference/archive/sartre/works/exist/sartre.htm) — freedom and responsibility.
- [SEP: Critical Theory](https://plato.stanford.edu/entries/critical-theory/) and Horkheimer’s [Traditional and Critical Theory](https://www.marxists.org/reference/subject/philosophy/works/ge/horkheimer.htm) — domination and emancipation.
- [SEP: Pragmatism](https://plato.stanford.edu/entries/pragmatism/) and Dewey’s *The Public and Its Problems* — inquiry and democratic reconstruction.
- [Kallis, In defence of degrowth](https://degrowth.org/wp-content/uploads/2011/05/Kallis-In-defence-of-degrowth.pdf) and [Research & Degrowth](https://degrowth.org/what-is-degrowth/) — sufficiency and ecological limits.
- [SEP: The Ethics of Longtermism](https://plato.stanford.edu/entries/longtermism/) and MacAskill’s *What We Owe the Future* — future moral consideration.
- [IEET Techno-progressive Declaration](https://ieet.org/index.php/IEET2/more/techno-progressive-declaration) and Hughes’s *Citizen Cyborg* — technology, equality, and democratic governance.
- [SEP: Capitalism](https://plato.stanford.edu/entries/capitalism/) and Smith’s [*The Wealth of Nations*](https://www.gutenberg.org/ebooks/3300) — ownership, markets, and specialization.
- Srnicek’s [*Platform Capitalism*](https://politybooks.com/bookdetail/?isbn=9781509504862) and Zuboff’s [*The Age of Surveillance Capitalism*](https://www.hachettebookgroup.com/titles/shoshana-zuboff/the-age-of-surveillance-capitalism/9781610395694/) — platforms, data, and digital accumulation.
- [SEP: Socialism](https://plato.stanford.edu/entries/socialism/) and Cohen’s [*Why Not Socialism?*](https://press.princeton.edu/books/paperback/9780691143613/why-not-socialism) — social ownership, equality, and community.
- DSA’s [What Is Democratic Socialism?](https://www.dsausa.org/about-us/what-is-democratic-socialism/) and Bernstein’s *Evolutionary Socialism* — democratic-socialist lineages.

## 7. Method and open problems

For each source, the next research pass should record author, date, excerpt,
descriptive claim, normative commitment, operational rule, and competing
interpretations. A source’s first-party status establishes attribution, not
truth.

Known limitations:

- “Growth” currently compresses innovation, deployment, capital formation, and
  institutional change.
- “Safety” compresses AI, biosecurity, cybersecurity, resilience, and
  non-domination.
- Priority numbers are ordinal judgments, not measured distances.
- Evidence is recorded but not yet scored by quality, recency, or disagreement.
- The school registry is finite and should not be mistaken for a complete map
  of modern philosophy.
- KAcc and techno-capitalism have weaker canonical boundaries than EA or
  classical philosophical traditions.

Planned extensions include versioned source excerpts, competing
interpretations, separate innovation/deployment/scale axes, temporal policy
sequences, irreversible-action modeling, and a multi-objective decision
relation beyond scalar priorities.
