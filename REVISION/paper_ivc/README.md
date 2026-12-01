# PhysWeep, Image and Vision Computing version (first draft, 2026-11-28)

Build (no TeX on the server; tectonic in envs/tex):

    source slurm/v2/cluster.env
    cd paper_ivc && $BASE/envs/tex/bin/tectonic main.tex

Tables in `tables/` are generated, never edited: `code/experiments/v2_paper_tables.py` writes them from the
archived analysis outputs in `results_v2/`. Figures come from `figures/` (`code/experiments/v2_figures.py`).
`refs.bib` = `paper/main.bib` with the placeholder author lists filled from the arXiv API, the duplicate
Morpheus entry (`newtonianreal2026`) merged into `zhang2025morpheus` under its current title and author order,
and ten new entries. `highlights.txt`: 5 bullets, 72-80 characters (Elsevier: at most 85).
The WACV paper in `paper/` is unchanged.

## Open items

Authors only:
- Author names, affiliations, corresponding author; CRediT; competing interests; funding; acknowledgements.
- Data availability: release URL (plan step 9 not done; HunyuanVideo-1.5 and LTX-2 license questions first).
- Generative-AI declaration: confirm the drafted wording (Elsevier's general policy: before the references).
- Figure 2 (pipeline, PaperBanana prompt in `figure2_paperbanana_prompt.md`); placeholder box in the draft.
- The IVC Guide for Authors could not be fetched (403 to automated access). Check in a browser: review model
  (single- or double-anonymized), length limits, abstract length, keywords, graphical abstract.
- Proposition in Appendix C: the full proof (WACV appendix Sec. S3) still needs your sign-off.

Writing still to do:
- Appendix B (decomposition details) and Appendix D (generator settings, prompts) are stubs.
- Table 6 (frame vs text channel) is too small at text width; restructure.
- Register every number in `main.tex` in `code/experiments/reproduce_numbers.py` (anchors in this file),
  then regenerate PROVENANCE.md. The numbers are copied from registered step reports or generated tables, but
  this file's anchors are not registered yet, except the photo-scene lines added on 2026-12-01
  (`build_ivc_photo()`).

Added 2026-12-01: the photo-scene check (reviewer point T3): Sec. 7.3 "Photographed rooms" with Table 6
(`tables/photo.tex`, `tab_photo()` in `v2_paper_tables.py`) and Figure 6 (`fig_photo` in `v2_figures.py`);
short additions in the abstract, introduction, Sec. 4.1 (photo style), the validity layer (colour rule), the
positive control, the run totals (5,992 clips, ~275 GPU-h), limitations and conclusion. Source:
`results_v2/PHOTO_CHECK.md`.
