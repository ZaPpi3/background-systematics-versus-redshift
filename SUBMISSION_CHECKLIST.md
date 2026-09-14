# ApJ submission checklist: background-systematics-versus-redshift

## Recommendation and why

**Target: ApJ (regular journal), not ApJL, not RNAAS.**
- Runs 14 pages in `revtex4-2` onecolumn format: too long for ApJL's
  ~4-page letter format without gutting the control sequence that is the
  actual point of the paper, and RNAAS caps out around ~1000 words with
  at most one figure/table.
- The paper isn't a "hot, time-sensitive" result in the Letters sense;
  it's a careful diagnostic/systematics study, which is exactly ApJ's
  normal territory (this is also where the RELICS, JADES, and Hubble
  Legacy Field papers it cites and builds on were published).
- A&A is a reasonable fee-free alternative if you'd rather avoid AAS
  publication charges (see the fee-waiver note below).

**Class: `revtex4-2`, not AASTeX.** First tried AASTeX (`aastex631.cls`)
since it's the AAS-native class, but that failed to compile on Overleaf:
`aastex631.cls` wasn't resolvable there even on a current (2026) TeX Live
image, a real package-availability gap, not a version-pinning issue.
Switched to `revtex4-2` instead: it's your house convention already (11 of
17 paper repos in the workspace use it, now recorded as a standing rule
in `F:\Claude\NOTES.md`), and it's universally available on every LaTeX
install and on Overleaf, unlike AASTeX. It's not ApJ's own native class,
but submitting in a standard, cleanly-typeset class for peer review is
normal; the journal's own typesetters reformat into their house style
after acceptance regardless of what you submit in.

## What I did

- [x] Converted `main.tex` in place to `revtex4-2`
      (`[onecolumn,PRD,amsmath,amssymb,aps,nofootinbib,superscriptaddress,11pt]`),
      matching this workspace's existing convention exactly (author/email/
      homepage/affiliation macro order, `\date{\today}`, `\maketitle` after
      the abstract). Test-compiled clean with `tectonic`: 14 pages, zero
      unresolved citations, PDF visually checked (title/author/abstract
      page and start of Introduction) and matches house style.
- [x] Added your ORCID (`0009-0009-8933-857X`, pulled from your other
      repos; this repo's `main.tex`/`CITATION.cff` didn't have it yet, now
      fixed in both).
- [x] Added `xurl` so the long GitHub URL in Data Availability wraps
      instead of overflowing the margin.
- [x] Updated the Data Availability section to point at the actual live
      GitHub repo instead of "will be made available upon publication";
      it's already public, so say so.
- [x] Drafted `cover_letter.md`.
- Bibliography stays as the original numeric `thebibliography`/`\cite{}`:
  no BibTeX build step needed, single self-contained file.

## What needs your input or action

- [ ] **Re-upload `main.tex` to Overleaf and recompile** to confirm the
      `revtex4-2` version builds clean there too (I only tested locally
      with `tectonic`; `revtex4-2` is far more standard than AASTeX so I'd
      expect it to work, but worth confirming before you submit).
- [ ] **Decide on arXiv.** This paper isn't on arXiv yet. Standard
      practice is to post concurrently with journal submission (allowed,
      doesn't count as prior publication). Your call whether to do that
      now or wait.
- [ ] **AAS Author Portal account + actual submission.** This is the
      browser-based part: account creation, uploading `main.tex` + the
      three figure files it references + the cover letter, and picking
      journal/article type in their portal. Everything's prepped to
      paste/upload; didn't attempt this myself since it's your account and
      your call on timing.
- [ ] **Publication-charge fee waiver.** AAS journals charge per
      published page/unit (roughly $150-200/unit historically, exact
      current rate not something I'd trust from memory) but offer a
      no-questions-asked waiver for corresponding authors without
      institutional funding, self-attested during submission. Worth
      requesting given you're self-funded; flag it when the portal asks.
- [ ] **Suggested reviewers (optional).** AAS submission lets you suggest
      or exclude referees. I didn't draft any since I don't know who's
      active in this specific sub-area of JWST systematics work right
      now; up to you whether to name any.

## Files

- `main.tex` / `main.pdf`: the actual submission manuscript, in place at
  the repo root (no separate copy)
- `cover_letter.md`: draft cover letter, plain text/markdown so you can
  paste it into the portal's cover-letter field or convert to PDF
