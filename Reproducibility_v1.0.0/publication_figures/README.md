# Current publication figures

`final/` contains exactly the ten current PNGs, with available PDF/TIFF alternatives.
`figure_manifest.json` specifies exact selected names, pixels, dpi and checksums.
Only the reconstructed 2/3/10 versions are selected; earlier schematic exports are excluded.
No Word manuscript was changed or included during packaging.

## Source map

- Figure 1: `sources/Figure1_Origin/` includes the original Origin project, drawing code,
  workbook, native histogram count settings and export checks. It uses Origin 2026;
  run the drawing script inside Origin, not ordinary Python. The workbook has a descriptive
  note row, and its 158 numeric rows were checked identical to the model raw workbook.
- Figures 2, 3 and 10: SVG vector files and the original JavaScript construction code are
  in `sources/Figure2`, `Figure3`, `Figure10`. Original construction scripts preserve local
  production paths for provenance. For portable re-rendering of the existing SVGs, use
  `sources/render_svg.cjs` with Node.js and sharp 0.35.5 in a new empty output directory:

      node publication_figures/sources/render_svg.cjs ../svg_rerender

  The `package.json` records the renderer dependency. The renderer resolves sharp normally;
  no dependency installation was performed during packaging. Times New Roman and Arial
  must be available for matching text. Commercial font files are not redistributed.
- Figures 4, 5 and 6: `sources/Figures4_6/code/export_scientific_figures.py` and its sibling
  `inputs` contain the accepted saved data and full-precision metric tables. Example:

      python publication_figures/sources/Figures4_6/code/export_scientific_figures.py --output-dir ../figures4_6_rerender

- Figures 7, 8 and 9: use the main package entry point and saved current predictions/SHAP:

      python code/SHAP_cached_export_16cm_600dpi.py --output-dir ../figures7_9_rerender

  Its drawing functions are unchanged from the original export; only paths/output isolation
  were adapted. No learner is loaded and no SHAP values are recomputed.

The numerical plotting environment is recorded in
`sources/Figures4_6/reference_reports/plotting_environment.json`; the SHAP export environment
is the documented AutoGluon reference environment. Figure 1 needs Origin. The original GUI
implementation behind Figure 10 was not found; only its visual reconstruction is supplied.
Figures 2/3 retain reference conceptual stacking text and Figure 2 illustrative SHAP ranks.
Actual fit settings and SHAP results must be taken from the logs, Tables and Figures 8/9.
