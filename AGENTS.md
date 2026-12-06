# Project guide

This repository accompanies a study of order-two nonlocal stabilizer entropy on two registers of at most three qubits each.

- `paper/manuscript.tex` is the mathematical source. `paper/manuscript.pdf` is the rendered manuscript.
- `checks/verify.py` reconstructs the Pauli projector and gap-polynomial coefficients and checks the rational certificates in `checks/dual_certificates.json`.
- `checks/regression/verify_E165.py` runs optional exact complex examples. `verify_E162.py`, `verify_E164.py` and `e161_reference.py` supply the exterior-power and Pauli calculations it imports.
- `README.md` describes the theorem, build and replay commands, and review scope. `evidence/` contains the replay output. `SHA256SUMS.txt` records the delivered file hashes.

Run the verifier with Python 3.10 or newer and assertions enabled. Its finite checks are part of the overlap argument. The complex-unitary extension also uses the analytic compression proof and Proposition 2 of Sierant's arXiv:2609.13106v2. Keep the ambient dimension in all theorem summaries because embedding a state into larger registers enlarges its local unitary orbit.

After manuscript edits, rebuild twice with pdfLaTeX and inspect the rendered pages. After changing a tracked input, rerun the relevant checks and regenerate the manifest. Commit completed changes and use an immutable commit link when citing a specific manuscript revision.

Use Daegeon Kang with Project coordinator directly below the name, matching the M7 byline. State the independent human peer-review status explicitly. Keep the manuscript, README and OQP issue consistent on the documented E01–E12 ChatGPT, E13–E75 Codex and later ChatGPT research sequence and the final Codex review.
