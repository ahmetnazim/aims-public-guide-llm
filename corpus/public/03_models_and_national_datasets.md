---
doc_id: DOC-PUB-03
title: Core Watershed Models, Tools, and Assimilated National Datasets
stage: stage1_public
public_routes: ["/documentation"]
source_views: ["frontend/src/views/Documentation.vue"]
last_verified: "2026-11-10"
---

## #models
AIMS integrates two core USDA-ARS / USDA-NRCS watershed modeling tools along with open scientific Python/GIS tooling (`/documentation`, **Tools & Software** tab):
1. **TopAGNPS (Topographic Parameterization Tool):** Developed by USDA-ARS and NRCS, TopAGNPS processes Digital Elevation Models (DEMs) to subdivide watersheds into drainage **cells (catchments)** and **stream reaches**, extracting slopes, drainage networks, ephemeral gullies, wetlands, and riparian buffer geometry needed by AnnAGNPS.
2. **AnnAGNPS (Annualized AGricultural Non-Point Source Model):** Developed by USDA-ARS and NRCS, AnnAGNPS is a continuous **daily-time-step** watershed simulation model that quantifies surface water runoff, sediment erosion/yield (sheet, rill, and gully sources), and nutrient loads across agricultural watersheds.
3. **PyAGNPS & Related Ecosystem Tools:** AIMS uses a customized production subset of **PyAGNPS** (`https://github.com/LucRSquared/pyagnps`) to automate watershed input assembly and output handling. For desktop GIS users, the documentation also links to the official USDA-ARS AGNPS download page and **QAnnAGNPS** (`https://github.com/inigo-barberena/QAnnAGNPS`), an external QGIS plugin developed at the IS-FOOD Institute (Spain).

## #datasets
AIMS assimilates **six authoritative national datasets** across the contiguous United States (`/documentation`, **Datasets** tab):
1. **USGS 3D Elevation Program (3DEP):** High-resolution lidar/IfSAR Digital Elevation Models (DEMs) tiled across large CONUS watersheds and delineated into reaches and catchments via TopAGNPS.
2. **USGS Watershed Boundary Dataset (WBD):** Hierarchical Hydrologic Unit Code (HUC) drainage boundaries used to identify large watershed extents for clipping 3DEP DEMs prior to TopAGNPS delineation.
3. **USDA-NRCS Gridded National Soil Survey Geographic Database (gNATSGO):** Seamless composite U.S. soil raster integrating SSURGO, STATSGO2, and RSS; aggregated at the individual catchment (cell) scale in AnnAGNPS format.
4. **USDA-NASS Cropland Data Layer (CDL):** Annual satellite-derived crop-specific land cover across CONUS (identifying 100+ crop categories); **2022** is used as the base generic year aggregated per catchment cell.
5. **USDA-NRCS RUSLE2 Database:** Crop management schedules, soil erodibility, and watershed-level climate erosivity parameters combined with CDL to build generic AnnAGNPS land-use/management schedules.
6. **NASA NLDAS-2 (North American Land Data Assimilation System Phase 2):** `1/8`-degree hourly meteorological forcing across North America aggregated to **daily** climate files (including estimated parameters such as dew point) for each catchment over **`2000-01-01` through `2022-12-31`** (with future extensions planned by the team).

