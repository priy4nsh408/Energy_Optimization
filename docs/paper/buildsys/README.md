# ACM BuildSys 2027 submission (double-blind)

`paper_buildsys.tex` is the full paper in the ACM `sigconf` template with
`review,anonymous` options: author names, acknowledgment and repository link are
removed, line numbers are shown for reviewers. 8 US-Letter pages including
references (limit for full papers in the 2025 call: 10 pages including references and
appendices — check the 2027 call).

Build (needs the ACM fonts; easiest on Overleaf with the "ACM Conference Proceedings" template):

    pdflatex paper_buildsys.tex && pdflatex paper_buildsys.tex

## Before submitting (deadlines: abstract 7 Jan 2027, paper 14 Jan 2027, AoE)

- [ ] Guides and all authors approve the paper and author order
- [ ] Read the BuildSys 2027 call (https://buildsys.acm.org/2027/): page limit, track, template, anonymity rules
- [ ] Register the abstract on HotCRP by 7 Jan (title, abstract, authors, conflicts of interest)
- [ ] Upload the PDF by 14 Jan; do not upload any file that names the authors
- [ ] Do not post the paper publicly in a way that advertises it to reviewers during review

## Camera-ready (if accepted)

Change the class options to `[sigconf]`, restore the authors with `\author`,
`\affiliation` and `\email`, add the acknowledgment and the public repository
link, and paste the rights block and DOI that ACM sends after the copyright form.
