# Computational-basis optimality for two three-qubit registers

[Read the manuscript](paper/manuscript.pdf) · [LaTeX source](paper/manuscript.tex) · [Open Quantum Problems E27](https://openquantumproblems.com/p/E27)

For any pure bipartite state with at most three qubits on each side, the sorted computational-basis Schmidt representative minimizes order-two stabilizer Rényi entropy over all local unitaries. This includes full Schmidt rank eight in the balanced (3+3) qubit case. Arbitrary embeddings into larger registers remain open. This preprint contributes a special case of E27.

The proof uses Proposition 2 of Sierant's preprint, a determinant-corrected compression inequality on the fourth exterior power of $\mathbb C^8$, and an overlap bound with a rational certificate. The result for rank-seven spectra overlaps earlier work. This manuscript has not undergone independent human peer review. No formal verification is supplied. [Sierant, arXiv:2609.13106v2](https://arxiv.org/abs/2609.13106v2) · [Earlier rank-seven result](https://research.shunyaekam.com/papers/schmidt-rank-seven/)

Version 0.4 clarifies the ChatGPT and Codex contributions. Version 0.3 updated the byline and peer-review disclosure. The theorem, proof and certificate are identical to version 0.2.

## Reproduce the checks

Run from this directory with Python 3.10 or newer and assertions enabled. The main checker uses only the standard library.

```sh
python3 checks/verify.py
```

The verifier reconstructs the 70-by-70 Pauli projector and the 210 coefficient polynomials from their definitions. It checks 7,350 rational dual inequalities and 210 equalities. These checks verify the finite data used in the analytic proof. The checker also compares five explicit computational-basis purities against direct Pauli calculations. The latest run is recorded in [the replay log](evidence/verify.log).

The optional regression uses NumPy object arrays to test 15 exact complex full-rank examples. This run used Python 3.12 and NumPy 2.3.5.

```sh
python3 -m pip install numpy==2.3.5
OPENBLAS_NUM_THREADS=1 python3 checks/regression/verify_E165.py
```

Build the paper by running `pdflatex -halt-on-error manuscript.tex` twice in `paper/`. Use `shasum -a 256 -c SHA256SUMS.txt` from the repository root to verify the deposited files.

## Contributions

Daegeon Kang coordinated the project and requested verification and review. ChatGPT developed the initial three-qubit proof argument, later refined the proof and exact verification code, and drafted the manuscript. Codex audited the initial proof, developed related partial results and exact checks, and reviewed and revised the manuscript.
