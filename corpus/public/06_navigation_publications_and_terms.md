---
doc_id: DOC-PUB-06
title: Public Website Navigation, Publications, Changelog, and Terms of Use
stage: stage1_public
public_routes: ["/", "/about", "/documentation", "/changelog", "/terms", "/login", "/register", "/forgot-password"]
source_views: ["frontend/src/router/index.js", "frontend/src/views/Documentation.vue", "frontend/src/views/Changelog.vue", "frontend/src/views/Terms.vue"]
last_verified: "2026-11-10"
---

## #routes
Visitors can browse the following public pages without signing in:
- **`/` (Home):** Platform overview, key capabilities, latest release banner, and quick links to register or sign in.
- **`/about` (About):** Partnership overview, NCCHE & USDA-ARS development teams, and USDA-ARS / NASA funding acknowledgements.
- **`/documentation` (Documentation):**
  - `section: "getting-started"` — Illustrated 4-step walkthrough (`#overview`, `#step-1`, `#step-2`, `#health`, `#step-3`, `#step-4`, `#wrap-up`).
  - `section: "datasets"` — Technical manual entries for USGS 3DEP, USGS WBD, USDA-NRCS gNATSGO, USDA-NASS CDL (2022), USDA-NRCS RUSLE2, and NASA NLDAS-2 (`2000–2022`).
  - `section: "tools"` — Overview of TopAGNPS and AnnAGNPS.
  - `section: "publications"` — Peer-reviewed journal articles, conference posters/presentations, and links to PyAGNPS, USDA-ARS AGNPS, and QAnnAGNPS.
- **`/changelog` (What's New, `#latest`):** Release-by-release timeline of new features, improvements, bug fixes, and security updates.
- **`/terms` (Terms and Conditions):** Conditions of use, intellectual property, USDA/NCCHE `"AS IS"` disclaimers, and State of Mississippi governing law.
- **`/register`, `/login`, `/forgot-password`:** Account sign-up, login, and password recovery.

## #publications
Key peer-reviewed research and presentations listed under `/documentation` (`section: "publications"`):
- **Journal Article:** Rébillout, L., Pophet, N., Al-Hamdan, M., Ozeren, Y., & Bingner, R. (2026). *Evaluating the Suitability of NLDAS-2 Climate Data for Watershed Modeling: A Case Study of AnnAGNPS in Goodwin Creek Experimental Watershed in Mississippi.* **Journal of Hydrologic Engineering**, 31(2). DOI: `https://doi.org/10.1061/JHYEFF.HEENG-6596`.
- **Conference Presentations & Posters:**
  - Dibou et al. (2025) — *Web development implementation of AIMS: A scalable decision support platform for agricultural watershed management* (Mississippi Water and Energy Conference).
  - Pophet et al. (2025) — *Assessing streambank instability and sediment loads using GIS and AnnAGNPS: A case study of the Upper Pearl River Watershed* (Mississippi Water and Energy Conference).
  - Rébillout, Bingner, & Al-Hamdan (2025) — *Mapping multi-year crop rotations from NASS crop sequence boundaries to RUSLE2 management practices using language models* (Mississippi Water and Energy Conference).
  - Rébillout et al. (2024) — *IN41C-2235 PyAGNPS: A python toolbox for watershed modeling with AnnAGNPS* (AGU Fall Meeting 2024).
  - Ozeren et al. (2024) — *Development of a web-based decision support system for watershed-scale agricultural conservation management in the United States* (EGU General Assembly 2024, `10.5194/egusphere-egu24-20758`).
  - Rébillout et al. (2023) — *Large-scale watershed delineation strategy* (SEDHYD 2023).

## #terms
Summary of `/terms` (**Terms and Conditions**):
- Operated by **NCCHE, The University of Mississippi**; users must accept the Terms when registering and must not scrape, overload, or abuse platform infrastructure.
- NCCHE proprietary platform software and interfaces belong to NCCHE, while public-domain federal datasets and open-source tools retain their respective licenses.
- Both NCCHE/The University of Mississippi and USDA/ARS provide the platform, models, and modeling outputs **"AS IS" and "AS AVAILABLE"** without warranties of merchantability or fitness for a particular purpose, governed by the laws of the **State of Mississippi**.

