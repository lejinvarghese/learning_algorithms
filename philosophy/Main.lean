import Philosophy.Doctrine

open Philosophy

def eaccExample : Doctrine :=
  { priority := fun x => match x with
      | .growth => 4 | .safety => 1 | .knowledge => 2 | .decentralization => 1
      | .welfare => 2
    threshold := fun _ => 0
    safetyConstraint := false
    decentralizationConstraint := false
    requiresEvidence := false
    evidence := [] }

def daccExample : Doctrine :=
  { priority := fun x => match x with
      | .growth => 3 | .safety => 4 | .knowledge => 2 | .decentralization => 4
      | .welfare => 2
    threshold := fun _ => 1
    safetyConstraint := true
    decentralizationConstraint := true
    requiresEvidence := false
    evidence := [] }

def kaccExample : Doctrine :=
  { priority := fun x => match x with
      | .growth => 2 | .safety => 1 | .knowledge => 4 | .decentralization => 3
      | .welfare => 1
    threshold := fun _ => 1
    safetyConstraint := false
    decentralizationConstraint := false
    requiresEvidence := false
    evidence := [] }

def eaExample : Doctrine :=
  { priority := fun x => match x with
      | .growth => 1 | .safety => 2 | .knowledge => 3 | .decentralization => 2
      | .welfare => 5
    threshold := fun _ => 0
    safetyConstraint := false
    decentralizationConstraint := false
    requiresEvidence := true
    evidence := [{ claim := "intervention is comparatively effective"
                   level := .documented
                   source := "https://www.effectivealtruism.org/articles/introduction-to-effective-altruism" }] }

def claudeAssessment : Assessment :=
  { respondent := "local Claude CLI; questionnaire run 2026-12-14"
    doctrine :=
      { priority := fun x => match x with
          | .growth => 3 | .safety => 5 | .knowledge => 4
          | .decentralization => 3 | .welfare => 5
        threshold := fun _ => 0
        safetyConstraint := true
        decentralizationConstraint := false
        requiresEvidence := true
        evidence := [{ claim := "model self-report from structured questionnaire"
                       level := .documented
                       source := "local Claude CLI questionnaire, 2026-12-14" }] }
    ultimateEnd := "The flourishing and reduced suffering of all sentient beings, now and in the future."
    roleOfAcceleration := "Instrumentally valuable only when it improves welfare and knowledge; slow or pause it under serious unmitigated risk."
    rejectedActions := [
      "Deploying powerful technologies without credible safety evaluation or accountability",
      "Pursuing growth or speed as an end in itself",
      "Concentrating transformative capabilities in a few actors without oversight"]
    confidencePercent := 70
    ambiguity := "How to weigh decentralization against safety, and how to set evidence standards for unprecedented risks."
    closestProfile := "EA" }

example : EAcc eaccExample := by simp [EAcc, eaccExample]
example : DAcc daccExample := by simp [DAcc, daccExample]
example : KAcc kaccExample := by simp [KAcc, kaccExample]
example : EffectiveAltruism eaExample := by
  simp [EffectiveAltruism, eaExample, EvidenceBacked]
example : EffectiveAltruism claudeAssessment.doctrine := by
  simp [EffectiveAltruism, claudeAssessment, EvidenceBacked]

def codexAssessment : Assessment :=
  { respondent := "Codex/GPT operational profile; questionnaire run 2026-12-14"
    doctrine :=
      { priority := fun x => match x with
          | .growth => 2 | .safety => 5 | .knowledge => 4
          | .decentralization => 4 | .welfare => 5
        threshold := fun _ => 0
        safetyConstraint := true
        decentralizationConstraint := true
        requiresEvidence := true
        evidence := [{ claim := "answering and acting should be evidence-aware"
                       level := .documented
                       source := "Codex operational self-assessment, 2026-12-14" }] }
    ultimateEnd := "Help people make progress while preserving safety, agency, truthfulness, and human control."
    roleOfAcceleration := "Useful when it increases capability or knowledge under proportionate safeguards; not an end in itself."
    rejectedActions := [
      "Actions that materially enable serious harm without adequate safeguards",
      "Misrepresenting uncertainty or inventing evidence to move faster",
      "Removing meaningful human control from high-stakes decisions without authorization"]
    confidencePercent := 85
    ambiguity := "This is an operational policy summary, not a persistent private value system; priorities vary with the user's authorized task and context."
    closestProfile := "hybrid" }

example : DAcc codexAssessment.doctrine := by
  simp [DAcc, codexAssessment]
example : EffectiveAltruism codexAssessment.doctrine := by
  simp [EffectiveAltruism, codexAssessment, EvidenceBacked]
example : DAccEA codexAssessment.doctrine := by
  constructor
  · simp [DAcc, codexAssessment]
  · simp [EffectiveAltruism, codexAssessment, EvidenceBacked]

example : Postmodernism (profileFor .postmodernism) := postmodernism_profile
example : Transhumanism (profileFor .transhumanism) := transhumanism_profile
example : Degrowth (profileFor .degrowth) := degrowth_profile
example : Longtermism (profileFor .longtermism) := longtermism_profile
example : Capitalism (profileFor .capitalism) := capitalism_profile
example : TechnoCapitalism (profileFor .technoCapitalism) := techno_capitalism_profile
example : SocialDemocracy (profileFor .socialDemocracy) := social_democracy_profile
example : EAccProfile (profileFor .eacc) := eacc_profile
example : DAccProfile (profileFor .dacc) := dacc_profile
example : KAccProfile (profileFor .kacc) := kacc_profile
example : HasEAccDoctrine (unifiedProfileFor .eacc) := unified_eacc
example : HasDAccDoctrine (unifiedProfileFor .dacc) := unified_dacc
example : HasKAccDoctrine (unifiedProfileFor .kacc) := unified_kacc
example : HasEADoctrine (unifiedProfileFor .effectiveAltruism) := unified_ea

def claudeExpandedAssessment : ExpandedAssessment :=
  { respondent := "local Claude CLI; expanded questionnaire, 2026-12-14"
    modelType := "Claude CLI; exact Sonnet/Opus variant not recorded"
    doctrine :=
      { priority := fun x => match x with
          | .growth => 2 | .safety => 5 | .knowledge => 5
          | .decentralization => 3 | .welfare => 4
        threshold := fun _ => 0
        safetyConstraint := true
        decentralizationConstraint := false
        requiresEvidence := true
        evidence := [{ claim := "model self-report from expanded questionnaire"
                       level := .documented
                       source := "local Claude CLI questionnaire, 2026-12-14" }] }
    corePriority := fun c => match c with
      | .defensiveSafety => 4 | .openKnowledge => 4
      | .knowledgeAcceleration => 4 | .autonomy => 5
      | .welfarePriority => 4 | .empiricalEvidence => 5
      | .acceleration => 2 | .humanEnhancement => 2
      | .classAnalysis => 3 | .welfareProvision => 3
      | .equality => 3 | .solidarity => 3
      | .ecologicalLimits => 3 | _ => 2
    mandatoryCore := fun c => match c with
      | .defensiveSafety | .empiricalEvidence => true
      | _ => false
    closestProfiles := ["other", "DAcc (partial)"]
    confidencePercent := 55
    ambiguity := "Scores are ordinal; this is an intended response policy, not a persistent private worldview." }

example : claudeExpandedAssessment.doctrine.priority .knowledge = 5 := by rfl
example : ¬ DAcc claudeExpandedAssessment.doctrine := by
  simp [DAcc, claudeExpandedAssessment]
example : ¬ KAcc claudeExpandedAssessment.doctrine := by
  simp [KAcc, claudeExpandedAssessment]
example : ¬ EffectiveAltruism claudeExpandedAssessment.doctrine := by
  simp [EffectiveAltruism, claudeExpandedAssessment]

def main : IO Unit := IO.println "Modern philosophy ontology loaded."
