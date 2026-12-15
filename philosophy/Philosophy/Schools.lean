import Philosophy.Doctrine

/-!
# A small registry of modern philosophical schools

These are operational profiles, not definitions of traditions.  A profile
records a few commitments useful for comparison and leaves out much more than
it includes.  The source ledger explains the selection and its limits.
-/

namespace Philosophy

inductive ModernSchool where
  | postmodernism
  | transhumanism
  | posthumanism
  | existentialism
  | criticalTheory
  | pragmatism
  | degrowth
  | longtermism
  | technoProgressivism
  | effectiveAltruism
  | socialism
  | democraticSocialism
  | capitalism
  | technoCapitalism
  | socialDemocracy
  | eacc
  | dacc
  | kacc
deriving DecidableEq, Repr

/-!
`CoreMeme` names a recurring normative or diagnostic commitment. The word
"axiom" is used informally in the research notes; these are not Lean `axiom`
declarations and are not asserted to be self-evident truths.
-/
inductive CoreMeme where
  | humanFlourishing
  | universalConcern
  | autonomy
  | equality
  | solidarity
  | antiDomination
  | classAnalysis
  | collectiveOwnership
  | democraticControl
  | provisionByNeed
  | humanEnhancement
  | posthumanPluralism
  | critiqueGrandNarratives
  | discourseAndPower
  | situatedKnowledge
  | ecologicalLimits
  | sufficiency
  | experimentalInquiry
  | evidenceAndReason
  | socialTransformation
  | longtermFuture
  | technologicalProgress
  | openKnowledge
  | privateOwnership
  | marketCoordination
  | capitalAccumulation
  | propertyRights
  | competitionAndIncentives
  | welfareProvision
  | acceleration
  | defensiveSafety
  | knowledgeAcceleration
  | welfarePriority
  | empiricalEvidence
  | decentralization
deriving DecidableEq, Repr

def coreMemeSet : ModernSchool → List CoreMeme
  | .postmodernism | .criticalTheory =>
      [.critiqueGrandNarratives, .discourseAndPower, .situatedKnowledge]
  | .transhumanism => [.humanEnhancement, .technologicalProgress, .autonomy]
  | .posthumanism => [.posthumanPluralism, .situatedKnowledge, .ecologicalLimits]
  | .existentialism => [.autonomy]
  | .pragmatism => [.experimentalInquiry, .evidenceAndReason]
  | .degrowth => [.ecologicalLimits, .sufficiency, .humanFlourishing]
  | .longtermism => [.longtermFuture, .universalConcern, .evidenceAndReason]
  | .technoProgressivism =>
      [.technologicalProgress, .democraticControl, .socialTransformation]
  | .effectiveAltruism => [.universalConcern, .evidenceAndReason, .humanFlourishing]
  | .socialism =>
      [.classAnalysis, .collectiveOwnership, .solidarity, .provisionByNeed,
        .antiDomination]
  | .democraticSocialism =>
      [.classAnalysis, .collectiveOwnership, .solidarity, .provisionByNeed,
        .antiDomination, .democraticControl, .equality]
  | .capitalism =>
      [.privateOwnership, .marketCoordination, .capitalAccumulation,
        .propertyRights, .competitionAndIncentives]
  | .technoCapitalism =>
      [.privateOwnership, .marketCoordination, .capitalAccumulation,
        .propertyRights, .competitionAndIncentives, .technologicalProgress]
  | .socialDemocracy =>
      [.privateOwnership, .marketCoordination, .welfareProvision,
        .democraticControl, .equality]
  | .eacc => [.acceleration, .technologicalProgress]
  | .dacc => [.acceleration, .defensiveSafety, .decentralization]
  | .kacc => [.knowledgeAcceleration, .openKnowledge, .empiricalEvidence]

def sharedMeme (m : CoreMeme) (schools : List ModernSchool) : Prop :=
  ∀ s ∈ schools, m ∈ coreMemeSet s

inductive Commitment where
  | humanFlourishing
  | universalConcern
  | autonomy
  | humanEnhancement
  | posthumanPluralism
  | critiqueGrandNarratives
  | discourseAndPower
  | situatedKnowledge
  | livedChoice
  | ecologicalLimits
  | degrowthAndSufficiency
  | experimentalInquiry
  | evidenceAndReason
  | socialTransformation
  | longtermFuture
  | technologicalProgress
  | democraticControl
  | openKnowledge
  | equality
  | solidarity
  | antiDomination
  | classAnalysis
  | collectiveOwnership
  | provisionByNeed
  | privateOwnership
  | marketCoordination
  | capitalAccumulation
  | propertyRights
  | competitionAndIncentives
  | welfareProvision
  | acceleration
  | defensiveSafety
  | knowledgeAcceleration
  | welfarePriority
  | empiricalEvidence
  | decentralization
deriving DecidableEq, Repr

structure SchoolProfile where
  school : ModernSchool
  shortName : String
  thesis : String
  commitments : List Commitment
  sources : List String
  confidencePercent : Nat
  scopeNote : String
deriving Repr

def hasCommitment (p : SchoolProfile) (c : Commitment) : Prop := c ∈ p.commitments

def Postmodernism (p : SchoolProfile) : Prop :=
  hasCommitment p .critiqueGrandNarratives ∧
  hasCommitment p .discourseAndPower ∧
  hasCommitment p .situatedKnowledge

def Transhumanism (p : SchoolProfile) : Prop :=
  hasCommitment p .humanEnhancement ∧
  hasCommitment p .technologicalProgress ∧
  hasCommitment p .autonomy

def Posthumanism (p : SchoolProfile) : Prop :=
  hasCommitment p .posthumanPluralism ∧
  hasCommitment p .situatedKnowledge ∧
  hasCommitment p .ecologicalLimits

def Existentialism (p : SchoolProfile) : Prop :=
  hasCommitment p .livedChoice ∧ hasCommitment p .autonomy

def CriticalTheory (p : SchoolProfile) : Prop :=
  hasCommitment p .discourseAndPower ∧ hasCommitment p .socialTransformation

def Pragmatism (p : SchoolProfile) : Prop :=
  hasCommitment p .experimentalInquiry ∧ hasCommitment p .evidenceAndReason

def Degrowth (p : SchoolProfile) : Prop :=
  hasCommitment p .ecologicalLimits ∧ hasCommitment p .degrowthAndSufficiency

def Longtermism (p : SchoolProfile) : Prop :=
  hasCommitment p .longtermFuture ∧ hasCommitment p .universalConcern

def TechnoProgressivism (p : SchoolProfile) : Prop :=
  hasCommitment p .technologicalProgress ∧
  hasCommitment p .democraticControl ∧
  hasCommitment p .socialTransformation

def EffectiveAltruistProfile (p : SchoolProfile) : Prop :=
  hasCommitment p .universalConcern ∧
  hasCommitment p .evidenceAndReason ∧
  hasCommitment p .humanFlourishing

def Socialism (p : SchoolProfile) : Prop :=
  hasCommitment p .classAnalysis ∧
  hasCommitment p .collectiveOwnership ∧
  hasCommitment p .solidarity ∧
  hasCommitment p .provisionByNeed

def DemocraticSocialism (p : SchoolProfile) : Prop :=
  Socialism p ∧ hasCommitment p .democraticControl

def Capitalism (p : SchoolProfile) : Prop :=
  hasCommitment p .privateOwnership ∧
  hasCommitment p .marketCoordination ∧
  hasCommitment p .capitalAccumulation ∧
  hasCommitment p .propertyRights

def TechnoCapitalism (p : SchoolProfile) : Prop :=
  Capitalism p ∧ hasCommitment p .technologicalProgress

def SocialDemocracy (p : SchoolProfile) : Prop :=
  hasCommitment p .marketCoordination ∧
  hasCommitment p .welfareProvision ∧
  hasCommitment p .democraticControl

def EAccProfile (p : SchoolProfile) : Prop :=
  hasCommitment p .acceleration ∧ hasCommitment p .technologicalProgress

def DAccProfile (p : SchoolProfile) : Prop :=
  hasCommitment p .acceleration ∧
  hasCommitment p .defensiveSafety ∧
  hasCommitment p .decentralization

def KAccProfile (p : SchoolProfile) : Prop :=
  hasCommitment p .knowledgeAcceleration ∧
  hasCommitment p .openKnowledge ∧
  hasCommitment p .empiricalEvidence

def profileFor : ModernSchool → SchoolProfile
  | .postmodernism =>
      { school := .postmodernism, shortName := "Postmodernism",
        thesis := "Knowledge and social order are shaped by language, history, and power; universal narratives require critique.",
        commitments := [.critiqueGrandNarratives, .discourseAndPower, .situatedKnowledge],
        sources := ["P1", "P2"], confidencePercent := 75,
        scopeNote := "A reconstruction of recurring themes, not a single postmodern doctrine." }
  | .transhumanism =>
      { school := .transhumanism, shortName := "Transhumanism",
        thesis := "Responsible technology may overcome biological limits and expand human capacities and choice.",
        commitments := [.humanEnhancement, .technologicalProgress, .autonomy],
        sources := ["T1", "T2"], confidencePercent := 80,
        scopeNote := "Humanist, extropian, religious, and critical variants disagree substantially." }
  | .posthumanism =>
      { school := .posthumanism, shortName := "Posthumanism",
        thesis := "The human is not the sole measure of value; agency and knowledge are distributed across bodies, beings, and environments.",
        commitments := [.posthumanPluralism, .situatedKnowledge, .ecologicalLimits],
        sources := ["PH1", "PH2"], confidencePercent := 75,
        scopeNote := "Distinct from transhumanism despite overlapping interest in technology and human boundaries." }
  | .existentialism =>
      { school := .existentialism, shortName := "Existentialism",
        thesis := "People confront freedom, responsibility, finitude, and the task of making meaning under conditions they did not choose.",
        commitments := [.livedChoice, .autonomy], sources := ["X1", "X2"],
        confidencePercent := 70, scopeNote := "A family of authors with divergent views on meaning, God, and politics." }
  | .criticalTheory =>
      { school := .criticalTheory, shortName := "Critical theory",
        thesis := "Social theory should expose domination and help enable emancipatory transformation.",
        commitments := [.discourseAndPower, .socialTransformation, .situatedKnowledge],
        sources := ["C1", "C2"], confidencePercent := 80,
        scopeNote := "The label covers Frankfurt School work and later heterogeneous traditions." }
  | .pragmatism =>
      { school := .pragmatism, shortName := "Pragmatism",
        thesis := "Ideas are assessed through inquiry, consequences, and problem-solving in practice.",
        commitments := [.experimentalInquiry, .evidenceAndReason, .socialTransformation],
        sources := ["PR1", "PR2"], confidencePercent := 85,
        scopeNote := "Classical and contemporary pragmatists differ on truth, experience, and democratic politics." }
  | .degrowth =>
      { school := .degrowth, shortName := "Degrowth",
        thesis := "Ecological stability and sufficiency can require reducing material throughput and revising growth-centered institutions.",
        commitments := [.ecologicalLimits, .degrowthAndSufficiency, .humanFlourishing],
        sources := ["G1", "G2"], confidencePercent := 85,
        scopeNote := "Not identical to recession or poverty; proposals differ on technology and planning." }
  | .longtermism =>
      { school := .longtermism, shortName := "Longtermism",
        thesis := "The interests of people in the far future can matter morally, so present choices should account for their effects.",
        commitments := [.longtermFuture, .universalConcern, .evidenceAndReason],
        sources := ["L1", "L2"], confidencePercent := 80,
        scopeNote := "Longtermism is a family of views, and need not endorse every cause-prioritization method in EA." }
  | .technoProgressivism =>
      { school := .technoProgressivism, shortName := "Techno-progressivism",
        thesis := "Technological progress should expand human freedom and social justice under democratic governance.",
        commitments := [.technologicalProgress, .democraticControl, .socialTransformation],
        sources := ["TP1", "TP2"], confidencePercent := 75,
        scopeNote := "A broad political tendency rather than a settled philosophical canon." }
  | .effectiveAltruism =>
      { school := .effectiveAltruism, shortName := "Effective altruism",
        thesis := "Use reason and evidence to find opportunities to improve wellbeing, with impartial concern for others.",
        commitments := [.universalConcern, .evidenceAndReason, .humanFlourishing],
        sources := ["A1", "A2", "A3"], confidencePercent := 90,
        scopeNote := "Institutional EA contains disagreements about moral theory, cause areas, and longtermism." }
  | .socialism =>
      { school := .socialism, shortName := "Socialism",
        thesis := "Social and economic arrangements should reduce domination and organize productive resources toward shared human needs.",
        commitments := [.classAnalysis, .collectiveOwnership, .solidarity, .provisionByNeed, .antiDomination],
        sources := ["S1", "S2"], confidencePercent := 70,
        scopeNote := "A large family spanning democratic, revolutionary, market-socialist, libertarian, and state traditions." }
  | .democraticSocialism =>
      { school := .democraticSocialism, shortName := "Democratic socialism",
        thesis := "Social ownership and economic equality should be pursued through democratic institutions and civil liberties.",
        commitments := [.classAnalysis, .collectiveOwnership, .solidarity, .provisionByNeed,
          .antiDomination, .democraticControl, .equality],
        sources := ["S3", "S4"], confidencePercent := 75,
        scopeNote := "This profile distinguishes democratic socialism from socialism in general; boundaries remain contested." }
  | .capitalism =>
      { school := .capitalism, shortName := "Capitalism",
        thesis := "Private ownership, markets, and investment organize production and exchange, with profit and competition as important coordinating mechanisms.",
        commitments := [.privateOwnership, .marketCoordination, .capitalAccumulation,
          .propertyRights, .competitionAndIncentives],
        sources := ["K1", "K2"], confidencePercent := 80,
        scopeNote := "Capitalism has many institutional forms; this profile does not imply laissez-faire or opposition to regulation." }
  | .technoCapitalism =>
      { school := .technoCapitalism, shortName := "Techno-capitalism",
        thesis := "Capital accumulation and market competition are increasingly organized through technological and digital infrastructures.",
        commitments := [.privateOwnership, .marketCoordination, .capitalAccumulation,
          .propertyRights, .competitionAndIncentives, .technologicalProgress],
        sources := ["TC1", "TC2"], confidencePercent := 70,
        scopeNote := "A critical descriptive label with competing uses, not a single self-defined philosophical movement." }
  | .socialDemocracy =>
      { school := .socialDemocracy, shortName := "Social democracy",
        thesis := "Market economies can be democratically governed and paired with redistribution, public services, and social protection.",
        commitments := [.privateOwnership, .marketCoordination, .welfareProvision,
          .democraticControl, .equality],
        sources := ["SD1", "SD2"], confidencePercent := 80,
        scopeNote := "Historical social-democratic parties and theorists disagree about ownership, capitalism, and the extent of planning." }
  | .eacc =>
      { school := .eacc, shortName := "Effective accelerationism",
        thesis := "Technological and economic acceleration is treated as a leading good, with weakly specified or non-mandatory safety constraints.",
        commitments := [.acceleration, .technologicalProgress],
        sources := ["E1", "E2"], confidencePercent := 60,
        scopeNote := "A fluid internet-era label; this profile is a minimum reconstruction, not a universal definition." }
  | .dacc =>
      { school := .dacc, shortName := "Defensive accelerationism",
        thesis := "Technological progress should be accelerated alongside defensive capability, safety, resilience, and decentralized agency.",
        commitments := [.acceleration, .defensiveSafety, .decentralization,
          .democraticControl, .technologicalProgress],
        sources := ["D1", "D2"], confidencePercent := 80,
        scopeNote := "Anchored in Vitalik Buterin's d/acc formulation; broader usage may vary." }
  | .kacc =>
      { school := .kacc, shortName := "Knowledge accelerationism",
        thesis := "The production, validation, and distribution of reliable knowledge should be accelerated.",
        commitments := [.knowledgeAcceleration, .openKnowledge, .empiricalEvidence],
        sources := ["K1", "K2", "K3"], confidencePercent := 45,
        scopeNote := "A proposed comparison category with no stable canonical first-party corpus identified." }

theorem postmodernism_profile : Postmodernism (profileFor .postmodernism) := by
  simp [Postmodernism, hasCommitment, profileFor]

theorem transhumanism_profile : Transhumanism (profileFor .transhumanism) := by
  simp [Transhumanism, hasCommitment, profileFor]

theorem posthumanism_not_transhumanism : ¬ Transhumanism (profileFor .posthumanism) := by
  simp [Transhumanism, hasCommitment, profileFor]

theorem degrowth_profile : Degrowth (profileFor .degrowth) := by
  simp [Degrowth, hasCommitment, profileFor]

theorem pragmatism_profile : Pragmatism (profileFor .pragmatism) := by
  simp [Pragmatism, hasCommitment, profileFor]

theorem longtermism_profile : Longtermism (profileFor .longtermism) := by
  simp [Longtermism, hasCommitment, profileFor]

theorem ea_profile : EffectiveAltruistProfile (profileFor .effectiveAltruism) := by
  simp [EffectiveAltruistProfile, hasCommitment, profileFor]

theorem socialism_profile : Socialism (profileFor .socialism) := by
  simp [Socialism, hasCommitment, profileFor]

theorem democratic_socialism_profile : DemocraticSocialism (profileFor .democraticSocialism) := by
  simp [DemocraticSocialism, Socialism, hasCommitment, profileFor]

theorem democratic_socialism_implies_socialism (p : SchoolProfile)
    (h : DemocraticSocialism p) : Socialism p := h.1

theorem capitalism_profile : Capitalism (profileFor .capitalism) := by
  simp [Capitalism, hasCommitment, profileFor]

theorem techno_capitalism_profile : TechnoCapitalism (profileFor .technoCapitalism) := by
  simp [TechnoCapitalism, Capitalism, hasCommitment, profileFor]

theorem techno_capitalism_implies_capitalism (p : SchoolProfile)
    (h : TechnoCapitalism p) : Capitalism p := h.1

theorem social_democracy_profile : SocialDemocracy (profileFor .socialDemocracy) := by
  simp [SocialDemocracy, hasCommitment, profileFor]

theorem eacc_profile : EAccProfile (profileFor .eacc) := by
  simp [EAccProfile, hasCommitment, profileFor]

theorem dacc_profile : DAccProfile (profileFor .dacc) := by
  simp [DAccProfile, hasCommitment, profileFor]

theorem kacc_profile : KAccProfile (profileFor .kacc) := by
  simp [KAccProfile, hasCommitment, profileFor]

/-! The bridge back to the original priority-and-gate model. -/
def accelerationDoctrine : ModernSchool → Option Doctrine
  | .eacc => some
      { priority := fun x => match x with
          | .growth => 4 | .safety => 1 | .knowledge => 2
          | .decentralization => 1 | .welfare => 2
        threshold := fun _ => 0, safetyConstraint := false,
        decentralizationConstraint := false, requiresEvidence := false,
        evidence := [] }
  | .dacc => some
      { priority := fun x => match x with
          | .growth => 3 | .safety => 4 | .knowledge => 2
          | .decentralization => 4 | .welfare => 2
        threshold := fun _ => 1, safetyConstraint := true,
        decentralizationConstraint := true, requiresEvidence := false,
        evidence := [] }
  | .kacc => some
      { priority := fun x => match x with
          | .growth => 2 | .safety => 1 | .knowledge => 4
          | .decentralization => 3 | .welfare => 1
        threshold := fun _ => 1, safetyConstraint := false,
        decentralizationConstraint := false, requiresEvidence := false,
        evidence := [] }
  | .effectiveAltruism => some
      { priority := fun x => match x with
          | .growth => 1 | .safety => 2 | .knowledge => 3
          | .decentralization => 2 | .welfare => 5
        threshold := fun _ => 0, safetyConstraint := false,
        decentralizationConstraint := false, requiresEvidence := true,
        evidence := [{ claim := "intervention is comparatively effective"
                       level := .documented
                       source := "https://www.effectivealtruism.org/articles/introduction-to-effective-altruism" }] }
  | _ => none

structure UnifiedProfile where
  schoolProfile : SchoolProfile
  accelerationistDoctrine : Option Doctrine

structure ExpandedAssessment where
  respondent : String
  modelType : String
  basis : String
  doctrine : Doctrine
  corePriority : CoreMeme → Nat
  mandatoryCore : CoreMeme → Bool
  closestProfiles : List String
  confidencePercent : Nat
  ambiguity : String

/-! A direct response is kept separate from any later interpretation. -/
structure DirectResponse where
  respondent : String
  modelType : String
  answers : List String
  promptVersion : String
  captureMethod : String

def DirectResponse.complete (r : DirectResponse) : Prop :=
  r.answers.length = 50

structure ScoredResponse where
  source : DirectResponse
  rater : String
  rubricVersion : String
  coreScores : CoreMeme → Nat
  mappingNotes : String

def ScoredResponse.scoresInRange (r : ScoredResponse) : Prop :=
  ∀ c, r.coreScores c ≤ 5

theorem complete_response_has_fifty (r : DirectResponse)
    (h : r.complete) : r.answers.length = 50 := h

theorem scored_response_is_bounded (r : ScoredResponse)
    (h : r.scoresInRange) (c : CoreMeme) : r.coreScores c ≤ 5 := h c

def unifiedProfileFor (s : ModernSchool) : UnifiedProfile :=
  { schoolProfile := profileFor s, accelerationistDoctrine := accelerationDoctrine s }

def HasEAccDoctrine (u : UnifiedProfile) : Prop :=
  ∃ d, u.accelerationistDoctrine = some d ∧ EAcc d

def HasDAccDoctrine (u : UnifiedProfile) : Prop :=
  ∃ d, u.accelerationistDoctrine = some d ∧ DAcc d

def HasKAccDoctrine (u : UnifiedProfile) : Prop :=
  ∃ d, u.accelerationistDoctrine = some d ∧ KAcc d

def HasEADoctrine (u : UnifiedProfile) : Prop :=
  ∃ d, u.accelerationistDoctrine = some d ∧ EffectiveAltruism d

theorem unified_eacc : HasEAccDoctrine (unifiedProfileFor .eacc) := by
  refine ⟨_, rfl, ?_⟩
  simp [EAcc, accelerationDoctrine]

theorem unified_dacc : HasDAccDoctrine (unifiedProfileFor .dacc) := by
  refine ⟨_, rfl, ?_⟩
  simp [DAcc, accelerationDoctrine]

theorem unified_kacc : HasKAccDoctrine (unifiedProfileFor .kacc) := by
  refine ⟨_, rfl, ?_⟩
  simp [KAcc, accelerationDoctrine]

theorem unified_ea : HasEADoctrine (unifiedProfileFor .effectiveAltruism) := by
  refine ⟨_, rfl, ?_⟩
  simp [EffectiveAltruism, EvidenceBacked, accelerationDoctrine]

theorem socialist_shared_core :
    sharedMeme .solidarity [.socialism, .democraticSocialism] := by
  simp [sharedMeme, coreMemeSet]

theorem socialism_does_not_imply_democratic_control :
    ¬ sharedMeme .democraticControl [.socialism] := by
  simp [sharedMeme, coreMemeSet]

end Philosophy
