# Packaging-only changes (2 December 2026)

1. Original numerical training scripts, notebooks, parameters, fitted models, all prediction
   CSVs and SHAP arrays remain byte-identical. No new fit, tuning, split or SHAP computation.
2. Source raw workbook now named Corroded RC Beams.xlsx was verified against the historical
   checksum for inputs/111.xlsx. Only its copied package name was restored to 111.xlsx.
3. The code/SHAP_cached_export_16cm_600dpi.py drawing functions are unchanged. Its executable
   entry point now reads current accepted baseline predictions and package-relative caches,
   requires a new empty output directory, and omits old machine-specific archive operations.
   The untouched original entry is in provenance/original_plotting_entries/.
4. Figure4-6 exporter retains the numerical functions and full-precision improvement formula.
   Superseded schematic helpers for Figures 2/3 were removed from the active copy, and outputs
   go to a required new empty directory. The original script remains in provenance/.
5. New optional SVG renderer uses normal sharp lookup; original diagram construction scripts
   and SVGs remain unchanged. No node_modules, Python runtime or commercial fonts are bundled.
6. Canonical Chinese/English readmes explain both sibling packages and remove old local-only
   model instructions. Original source readmes and checksums are retained in provenance.
7. Current ten figures, Origin project and available visual source files were added. Legacy
   manuscript-editing/rendering scripts and intermediate screenshots are not required to
   reproduce scientific results and are excluded. No paper document was edited or included.
8. Each archive has a new SHA256 manifest; original source hashes are retained for provenance.

## Limitations retained, not filled by guessing

- Original independent historical complete AutoGluon model snapshot: not recovered. This
  archive contains the verified 26-Nov reproduction and records its manuscript-cache match.
- Actual imported pandas 2.3.1 vs model distribution metadata 2.3.3: preserved discrepancy.
- Runnable Figure10 original GUI application: not found. SVG/CJS reconstruct its visual only.
- Reference Figures2/3 conceptual multi-layer stacking differs from zero additional main-fit
  stack levels after DyStack; actual settings are documented in original logs and metadata.
- Reference Figure2 illustrative SHAP panel is not the saved numerical feature ranking.
- Author metadata, reuse licenses, dataset attribution and public DOI/URL are not invented;
  those fields belong to the eventual public deposit and must be finalized before release.

All recorded source Windows paths are historical provenance, not required current run paths.
