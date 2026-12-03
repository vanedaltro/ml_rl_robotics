namespace LeanExtra

-- Uma prova de P → Q é uma função de provas de P para provas de Q.
theorem modusPonens (P Q : Prop) (hP : P) (hPQ : P → Q) : Q := by
  exact hPQ hP

-- Separe as duas hipóteses e reconstrua a conjunção na ordem inversa.
theorem andSwap (P Q : Prop) : P ∧ Q → Q ∧ P := by
  intro h
  constructor
  · exact h.right
  · exact h.left

-- Usamos 0 + n = n porque a adição de Nat recorre no segundo argumento.
theorem addZero (n : Nat) : 0 + n = n := by
  induction n with
  | zero => rfl
  | succ n ih =>
      change Nat.succ (0 + n) = Nat.succ n
      rw [ih]

-- Uma igualdade fechada que Lean pode decidir por cálculo.
theorem concreteAdd : (7 : Nat) + 5 = 12 := by
  decide

-- Definição de paridade por existência de um testemunho.
theorem doubleEven (n : Nat) : ∃ k : Nat, n + n = k + k := by
  exact ⟨n, rfl⟩

end LeanExtra

#print axioms LeanExtra.modusPonens
#print axioms LeanExtra.andSwap
#print axioms LeanExtra.addZero
#print axioms LeanExtra.concreteAdd
#print axioms LeanExtra.doubleEven
