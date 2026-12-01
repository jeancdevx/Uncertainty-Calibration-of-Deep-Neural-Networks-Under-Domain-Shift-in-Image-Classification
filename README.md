# Uncertainty Calibration of Deep Neural Networks Under Domain Shift in Image Classification: A Systematic Review and Meta-Analysis

[![PRISMA 2020](https://img.shields.io/badge/Protocol-PRISMA%202020-1B5E20.svg)](https://www.prisma-statement.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

This repository contains the complete, auditable research data, PRISMA 2020 screening and full-text eligibility logs, methodological quality assessments (`QA1–QA8`), bibliographic exports, reproducible meta-analysis scripts, and publication-grade figures accompanying our systematic review and meta-analysis submitted to *Image and Vision Computing* (Elsevier).

## Authors
* **Jeancarlo Morales Robles** (Corresponding Author) — School of Systems Engineering and Artificial Intelligence, Universidad Privada Antenor Orrego (UPAO), Trujillo, Peru. ORCID: [0009-0006-8220-2395](https://orcid.org/0009-0006-8220-2395) | `jmoralesr14@upao.edu.pe`
* **Walter Manuel Cueva Chávez** (Supervision) — School of Systems Engineering and Artificial Intelligence, Universidad Privada Antenor Orrego (UPAO), Trujillo, Peru. ORCID: [0000-0001-9660-6354](https://orcid.org/0000-0001-9660-6354)

## Summary of Main Findings
* **PRISMA 2020 Flow:** `401` identified (Web of Science: 174, OpenAlex: 194, IEEE Xplore: 33) $\to$ `318` unique screened $\to$ `100` sought $\to$ `81` full-text PDFs audited $\to$ **`24` studies included in qualitative synthesis** (mean QA score: `6.67 / 8.0`) and **`21` studies pooled in random-effects meta-analysis**.
* **Pooled Effect (DerSimonian–Laird):** $\Delta\mathrm{ECE} = -0.0768$ (95% CI $[-0.0983, -0.0552]$, $Z = -6.99$, $p = 2.76 \times 10^{-12}$, $I^2 = 99.2\%$, 95% PI $[-0.1807, +0.0272]$).
* **Architecture Subgroups ($Q_{\text{between}} = 15.26, p = 0.0005$):** CNN ($-0.0983$) $>$ Hybrid/Multi-Architecture ($-0.0667$) $>$ Vision Transformer ($-0.0241$).
* **Calibration Families:** Approximate Bayesian/Evidential ($-0.0928$), Train-Time Regularization ($-0.0919$), and Domain-Aware ($-0.0903$) achieved more than double the average ECE reduction of Post-hoc Scaling ($-0.0443$).
* **Publication Bias:** Egger's regression test indicated no significant asymmetry ($p = 0.2076$).

## Repository Structure
```text
.
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── data/
│   ├── Prisma_2020_RSL_Calibracion_DomainShift_v5.xlsx   # Complete PRISMA 2020 audit & extraction workbook
│   ├── RSL_24_Included_Studies_Zotero.ris                # RIS export of the 24 included studies
│   ├── RSL_All_References_Manuscript.ris                 # RIS export of all 42 manuscript references
│   └── references.bib                                    # Verified BibTeX database
├── scripts/
│   └── meta_analysis.py                                  # Reproducible DerSimonian-Laird & Egger script
├── figures/
│   ├── Figure_1_PRISMA_2020_Flow_Diagram.{pdf,png}
│   ├── Figure_2_Forest_Plot_DeltaECE.{pdf,png}
│   ├── Figure_3_Subgroup_MetaAnalysis.{pdf,png}
│   ├── Figure_4_Funnel_Plot_and_QA.{pdf,png}
│   └── Graphical_Abstract.{pdf,png}
└── supplementary/
    ├── meta_analysis_summary.csv                         # Exported overall & subgroup meta-analysis table
    └── highlights.docx                                   # Article highlights
```

## Reproducing the Meta-Analysis
```bash
pip install -r requirements.txt
python scripts/meta_analysis.py
```

## Citation
If you use this dataset, audit protocol, or code, please cite the repository using `CITATION.cff` or the BibTeX entry below:
```bibtex
@misc{moralesrobles2026uncertainty,
  author       = {Morales Robles, Jeancarlo and Cueva Ch{'a}vez, Walter Manuel},
  title        = {{Uncertainty Calibration of Deep Neural Networks Under Domain Shift in Image Classification: A Systematic Review and Meta-Analysis}},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/jeancdevx/Uncertainty-Calibration-of-Deep-Neural-Networks-Under-Domain-Shift-in-Image-Classification}
}
```
