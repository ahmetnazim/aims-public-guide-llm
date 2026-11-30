---
doc_id: DOC-PUB-07
title: Public Guide Scope, Parameter FAQ, and When to Sign In
stage: stage1_public
public_routes: ["/login", "/register", "/documentation"]
source_views: ["frontend/src/views/DocumentationGettingStarted.vue", "frontend/src/views/Documentation.vue"]
last_verified: "2026-11-10"
---

## #what-users-configure
**Frequently Asked Question — What inputs do I set manually vs. what does AIMS prepare automatically?**
In the AIMS web workflow, you only need to choose:
1. **Your watershed outlet location** on the interactive CONUS map (`Step 01`), and
2. **Your Scenario name and simulation start/end dates** (at least **2 years** within **`2000-01-01` to `2022-12-31`**, `Step 02`).

All catchment slopes and reaches (**TopAGNPS / 3DEP**), soil properties (**gNATSGO**), crop cover and management schedules (**2022 CDL + RUSLE2**), Curve Numbers, and daily weather (**NLDAS-2**) are **automatically derived** for you during `Step 03` (`Generate Input Files`). If you want to customize raw AnnAGNPS input tables manually outside the web defaults, you can download the generated input zip archive in `Step 03` for offline editing or use with desktop AnnAGNPS / PyAGNPS / QAnnAGNPS.

## #geographic-and-temporal-coverage
- **Geographic Coverage:** Pre-delineated watersheds across the **contiguous United States (CONUS)** (watersheds outside CONUS are not currently covered).
- **Climate Period:** **`2000-01-01` through `2022-12-31`** (minimum **2-year** simulation length), using daily-aggregated NASA NLDAS-2 forcing.

## #sign-in-for-expert-features
The **Public Guide** answers general questions about AIMS, NCCHE, USDA-ARS, supported datasets/models, registration, and how to run your first simulation.
**Sign in at `/login` (or create a free account at `/register`) to unlock the full AIMS Technical & Visualization Assistant, which can:**
- Explain technical hydrological/hydraulic equations and inspect the exact derived parameters in your scenario's input files,
- Diagnose simulation execution logs if a run stalls or encounters an error, and
- Perform geospatial (GDAL) operations on completed runs to map erosion, sediment yield, water yield, and nutrient hotspots directly on the interactive map and compare multiple scenarios side-by-side.

