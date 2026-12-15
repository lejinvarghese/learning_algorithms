/-!
# A small, value-explicit model of accelerationist doctrines

This file formalizes a *schema* for comparing doctrines. It does not claim that
the labels EAcc, DAcc, or KAcc have canonical definitions. See `RESEARCH.md`.
-/

namespace Accelerationism

inductive Axis where
  | growth
  | safety
  | knowledge
  | decentralization
  | welfare
deriving DecidableEq, Repr

inductive EvidenceLevel where
  | none
  | anecdotal
  | documented
  | measured
deriving DecidableEq, Repr

structure Evidence where
  claim : String
  level : EvidenceLevel
  source : String
deriving Repr

structure Doctrine where
  /-- Priority assigned to an axis. Larger numbers mean stronger priority. -/
  priority : Axis → Nat
  /-- Minimum condition a proposed action must satisfy before adoption. -/
  threshold : Axis → Nat
  /-- Whether failure on the safety axis blocks adoption. -/
  safetyConstraint : Bool
  /-- Whether power concentration is treated as a first-class risk. -/
  decentralizationConstraint : Bool
  /-- Whether action requires explicit empirical or otherwise auditable evidence. -/
  requiresEvidence : Bool
  evidence : List Evidence

structure Action where
  name : String
  effect : Axis → Nat
  reversible : Bool

/- A questionnaire response is evidence about one respondent's position. It is
not itself a definition of the doctrine it most resembles. -/
structure Assessment where
  respondent : String
  doctrine : Doctrine
  ultimateEnd : String
  roleOfAcceleration : String
  rejectedActions : List String
  confidencePercent : Nat
  ambiguity : String
  closestProfile : String

def satisfies (d : Doctrine) (a : Action) : Prop :=
  ∀ x, d.threshold x ≤ a.effect x

def safetyPasses (d : Doctrine) (a : Action) : Prop :=
  d.safetyConstraint = false ∨ d.threshold .safety ≤ a.effect .safety

def decentralizationPasses (d : Doctrine) (a : Action) : Prop :=
  d.decentralizationConstraint = false ∨
    d.threshold .decentralization ≤ a.effect .decentralization

def adopts (d : Doctrine) (a : Action) : Prop :=
  satisfies d a ∧ safetyPasses d a ∧ decentralizationPasses d a

/-- EAcc: acceleration has priority over the other named axes.

The definition intentionally does not encode a particular person's rhetoric.
It captures the minimal comparative claim: growth is the leading objective and
there is no *required* safety gate in the doctrine profile.
-/
def EAcc (d : Doctrine) : Prop :=
  d.priority .growth > d.priority .safety ∧
  d.priority .growth > d.priority .knowledge ∧
  d.safetyConstraint = false

/-- DAcc: acceleration is conditional on safety and decentralizing checks. -/
def DAcc (d : Doctrine) : Prop :=
  d.priority .growth > 0 ∧
  d.safetyConstraint = true ∧
  d.decentralizationConstraint = true ∧
  d.priority .safety ≥ d.priority .growth

/-- KAcc: the central objective is increasing and spreading knowledge. -/
def KAcc (d : Doctrine) : Prop :=
  d.priority .knowledge > d.priority .growth ∧
  d.priority .knowledge > d.priority .safety ∧
  d.priority .knowledge > d.priority .decentralization

def EvidenceBacked (d : Doctrine) : Prop :=
  ∃ e ∈ d.evidence, e.level = .documented ∨ e.level = .measured

/--
Effective Altruism: use evidence and reason to prioritize the most effective
available opportunities for improving wellbeing. This is a structural summary,
not a complete account of EA's internal debates about impartiality, neglectedness,
longtermism, and moral uncertainty.
-/
def EffectiveAltruism (d : Doctrine) : Prop :=
  d.priority .welfare > d.priority .growth ∧
  d.priority .welfare > d.priority .knowledge ∧
  d.priority .welfare > d.priority .decentralization ∧
  d.requiresEvidence = true ∧
  EvidenceBacked d

def DAccEA (d : Doctrine) : Prop := DAcc d ∧ EffectiveAltruism d

theorem adopts_implies_safety (d : Doctrine) (a : Action)
    (h : adopts d a) (gate : d.safetyConstraint = true) :
    d.threshold .safety ≤ a.effect .safety := by
  rcases h with ⟨_, hs, _⟩
  rcases hs with hfalse | hthreshold
  · simp [gate] at hfalse
  · exact hthreshold

theorem adopts_implies_decentralization (d : Doctrine) (a : Action)
    (h : adopts d a) (gate : d.decentralizationConstraint = true) :
    d.threshold .decentralization ≤ a.effect .decentralization := by
  rcases h with ⟨_, _, hd⟩
  rcases hd with hfalse | hthreshold
  · simp [gate] at hfalse
  · exact hthreshold

theorem eacc_not_dacc (d : Doctrine) (he : EAcc d) : ¬ DAcc d := by
  intro hd
  have hfalse : d.safetyConstraint = false := he.2.2
  have htrue : d.safetyConstraint = true := hd.2.1
  have contradiction : false = true := hfalse.symm.trans htrue
  cases contradiction

theorem dacc_not_eacc (d : Doctrine) (hd : DAcc d) : ¬ EAcc d := by
  intro he
  have hfalse : d.safetyConstraint = false := he.2.2
  have htrue : d.safetyConstraint = true := hd.2.1
  have contradiction : false = true := hfalse.symm.trans htrue
  cases contradiction

end Accelerationism
