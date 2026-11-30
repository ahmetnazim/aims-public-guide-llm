---
doc_id: DOC-PUB-08
title: General Watershed Modeling Concepts for Visitors
stage: stage1_public
public_routes: ["/documentation"]
source_views: []
review_status: approved
last_verified: "2026-11-11"
---

## #watershed-basics
A **watershed** is the land area that drains rainfall and snowmelt to a common point, called the **outlet** (for example, a stream location you pick on the AIMS map). For modeling, AIMS uses TopAGNPS to divide a watershed into small drainage areas called **cells (catchments)** connected by a network of stream **reaches**, so water, sediment, and nutrients can be tracked from the landscape to the outlet.

## #runoff-and-curve-number
**Surface runoff** is the part of rainfall that flows over the land instead of soaking into the soil. Many watershed models, including AnnAGNPS, estimate runoff with the **USDA-NRCS Curve Number (CN) method**, an empirical approach based on soil hydrologic group, land use and cover, and how wet the soil already is. A **higher Curve Number means more runoff** (less infiltration); a lower Curve Number means more water soaks in. In the AIMS web workflow, Curve Numbers are derived automatically from national soil and land-use data rather than typed in by users.

## #erosion-vs-sediment-yield
**Erosion** is soil detached from the land surface by rainfall and flowing water (sheet, rill, and gully erosion). **Sediment yield** is the portion of that eroded soil that is actually delivered to a downstream point such as a reach or the watershed outlet. Sediment yield is usually smaller than total erosion because some sediment is deposited along the way (for example, in field depressions, buffers, or flat areas).

## #rusle-factors
The **Revised Universal Soil Loss Equation (RUSLE)** estimates long-term average sheet and rill erosion from five factors: **rainfall-runoff erosivity (R)**, **soil erodibility (K)**, **slope length and steepness (LS)**, **cover-management (C)**, and **support practices (P)**. AnnAGNPS uses a RUSLE-based approach for sheet and rill erosion, and AIMS draws related crop-management and erosivity information from the USDA-NRCS RUSLE2 database.

## #nonpoint-source-pollution
**Agricultural non-point source (NPS) pollution** comes from diffuse sources across the landscape, such as runoff carrying sediment, nitrogen, and phosphorus from fields, rather than from a single pipe. Watershed models like AnnAGNPS help researchers and planners understand where these loads originate and how they move through a watershed. In the current AIMS web workflow, scenarios on the same watershed differ by simulation period; customizing land management or conservation practices requires downloading the generated input files for offline editing.

