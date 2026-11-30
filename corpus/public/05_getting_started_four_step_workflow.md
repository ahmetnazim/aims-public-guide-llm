---
doc_id: DOC-PUB-05
title: Four-Step Getting Started Workflow to Run a Simulation on AIMS
stage: stage1_public
public_routes: ["/documentation"]
source_views: ["frontend/src/views/DocumentationGettingStarted.vue"]
last_verified: "2026-11-10"
---

## #overview
Once signed in, running an AnnAGNPS watershed simulation on AIMS follows **four guided steps** (`/documentation`, **Getting Started** tab):

## #step-1
**Step 01 — Create a Project & Lock Your Watershed (`/documentation` `#step-1`):**
1. From your **Dashboard**, create a new **Project** (each Project represents one study watershed) and give it a name and optional description.
2. Open the interactive map and explore the stream network across the contiguous United States—delineated **catchments (cells)** and **stream reaches** appear dynamically as you hover over the map.
3. Select your desired watershed outlet and **lock the watershed selection** to commit it to the project and unlock Scenario creation (you can unlock it later if you want to pick a different outlet).

## #step-2
**Step 02 — Set Up a Scenario & Climate Window (`/documentation` `#step-2`):**
1. A single Project can hold **multiple Scenarios** so you can test different simulation periods on the same watershed. Click the **`+`** button to add a scenario and give it a name.
2. Choose your **simulation start and end dates** within the NASA **NLDAS-2** historical climate window:
   - **Available Date Range:** **`2000-01-01` to `2022-12-31`** (the team is working to extend this range).
   - **Minimum Duration:** At least **2 years** within `2000-01-01` to `2022-12-31`.

## #health
**System Health Check (`/documentation` `#health`):**
Before launching a simulation, check the real-time status badge: **`SYSTEM READY`** (green) confirms computational cluster services are operational, whereas **`SYSTEM OFFLINE`** (red) alerts you immediately if cluster maintenance or an outage is occurring.

## #step-3
**Step 03 — Generate AnnAGNPS Input Files (`/documentation` `#step-3`):**
Click **Generate Input Files**. AIMS automatically queries its national geospatial datasets and assembles every catchment's topography (**TopAGNPS**), soils (**gNATSGO**), land use & management (**CDL + RUSLE2**), and daily climate (**NLDAS-2**) files. You can cancel generation at any time, and once finished you can download a **zipped archive of all AnnAGNPS input files**.

## #step-4
**Step 04 — Execute the Model & Download Results (`/documentation` `#step-4`):**
1. Click **Execute Model** to launch **AnnAGNPS** on the dedicated NCCHE cluster.
2. Watch progress live in the streaming terminal window (expandable from the top-right control)—or **close your browser and walk away**; the simulation continues server-side and reconnects when you return.
3. When finished, download a **single combined zip archive** containing both your generated inputs and every AnnAGNPS output file (and explore interactive visualizations when signed in).

