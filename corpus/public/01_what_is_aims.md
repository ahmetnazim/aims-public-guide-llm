---
doc_id: DOC-PUB-01
title: What is AIMS (Agricultural Integrated Management System)
stage: stage1_public
public_routes: ["/", "/about"]
source_views: ["frontend/src/views/Home.vue", "frontend/src/views/About.vue"]
last_verified: "2026-11-10"
---

## #overview
**AIMS (Agricultural Integrated Management System)** is a web-based decision-support platform for watershed analysis, conservation planning, and agricultural non-point source modeling across the **contiguous United States (CONUS)**, hosted at `https://aims.ncche.olemiss.edu`.

AIMS is developed in partnership between the **National Center for Computational Hydroscience and Engineering (NCCHE)** at **The University of Mississippi** and the **USDA Agricultural Research Service National Sedimentation Laboratory (USDA-ARS-NSL)**.

## #capabilities
AIMS removes the steep manual setup traditionally required for watershed modeling by combining pre-delineated national geospatial data, automated input assembly, and server-side cluster computing in one browser interface:
- **Zero local software installation:** Everything runs through your web browser on NCCHE's dedicated computing cluster—no desktop GIS preprocessing or manual input-file assembly is needed.
- **Instantaneous watershed exploration & delineation:** Catchments (cells) and stream reaches are pre-delineated across the contiguous United States and appear dynamically as you explore the interactive map.
- **Automated AnnAGNPS input preparation:** Selecting a watershed and simulation date window automatically prepares topography, soil, land-use/management, and daily climate files from authoritative federal datasets.
- **Cluster execution & live monitoring:** Simulations run asynchronously on NCCHE servers with a live terminal log stream and completion/anomaly notifications—you can close your browser and return later.
- **Complete archive downloads:** Users can download both the generated AnnAGNPS input zip package and the combined inputs-plus-results zip archive for offline study or GIS workflows.

## #audience
AIMS is designed for environmental scientists, hydrologists, conservation planners, agricultural researchers, and land managers evaluating how climate windows and agricultural landscapes affect water, sediment, and nutrient loads at the watershed scale. Creating an account on AIMS is free via `/register`.

