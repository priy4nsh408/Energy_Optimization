# Conference submission guide

Conference version: `docs/paper/conference/paper_conference.tex` (IEEE two-column, A4, 4 pages).
Full version: `docs/paper/ieee/paper.tex` (8 pages), the starting point for the journal.

Deadlines below were checked on the official sites in December 2026. Check them again before you
plan around them: conference sites change dates and extend deadlines.

## 1. Which conference

| Conference | Fit | Format | Paper deadline | Where / when |
|---|---|---|---|---|
| **IEEE SmartGridComm 2027** (recommended) | Smart-grid and building energy, cyber-security of energy systems, ML for energy | IEEE, ~6 pages, EDAS | 12 Apr 2027 on the conference site (the ComSoc page says 31 Mar; trust the earlier date) | Tokyo, 25–28 Oct 2027 — <https://sgc2027.ieee-smartgridcomm.org/> |
| IEEE ISGT Asia 2027 | Smart grids, demand side, buildings | 6 A4 pages, IEEE | 31 Mar 2027 | Bangkok, 15–17 Sep 2027 — <https://www.isgt-asia-2027.org/> |
| IEEE CONECCT 2027 | Broad electronics/computing, Bengaluru (no travel abroad) | IEEE | around 30 Apr 2027 (site may be stale) | Bengaluru — <https://ieee-conecct.org/> |
| ACM BuildSys 2027 (stretch) | The top venue for building systems | ACM sigconf, double-blind | abstract 7 Jan, paper 14 Jan 2027 | Atlanta, 6–9 Jun 2027 — <https://buildsys.acm.org/2027/> |
| ACM e-Energy 2027 (stretch) | Energy systems + ML/CS | ACM sigconf, up to 10 pages, double-blind | abstract 8 Jan, paper 15 Jan 2027 | <https://energy.acm.org/conferences/eenergy/2027/pages/cfp.php> |

**Recommendation:** SmartGridComm 2027 as the main target. The topic (cyber-resilient energy
management with real-data results) fits it well, it is IEEE-indexed and well regarded, and its
April deadline leaves time to add the first journal step (a Mistral 7B evaluation) to strengthen
the conference paper. ISGT Asia (March) is the backup; CONECCT is the low-cost option in
Bengaluru. BuildSys/e-Energy are three weeks away and need a rewrite into ACM format with
anonymisation — only attempt them if all three authors and both guides can commit now.

**Never submit the same paper to two conferences at the same time.** If one rejects it, revise it
and submit to the next one.

## 2. Step by step

1. **Agree with the guides.** Send Dr. S. Anupama Kumar and Dr. Vijayalakshmi M.N. the PDF and
   this guide. Agree on the venue, the author order and whether the guides are co-authors
   (common practice in India for guided projects; their affiliation would be the same department).
   Add them to the author block if so; at present they are thanked in the Acknowledgment.
2. **Read the call for papers (CFP)** on the official site: topics/track, page limit (and whether
   extra pages can be bought), single- or double-blind review, template, and whether the paper must
   be presented in person.
3. **Pick the track/symposium** that matches the paper (at SmartGridComm, e.g. "Cyber and Physical
   Security" or "Data Analytics and Machine Learning for Smart Grids" — use the names on the CFP).
4. **Adapt the paper to the CFP.**
   - Page limit: the paper is 4 pages; up to 6 are allowed at IEEE conferences listed above, so you
     can add back the closed-loop detector table or the UCI forecasting results if you wish.
   - If the review is **double-blind**: remove the author names, the acknowledgment and the
     repository link; cite your own earlier work in the third person.
   - Use the template the conference links (IEEEtran `conference` class is already used).
5. **Compile and check the PDF.**
   ```bash
   cd docs/paper/conference && pdflatex paper_conference.tex && pdflatex paper_conference.tex
   ```
   Check: no overfull lines in the margin, figures readable when printed, every reference
   complete, page count within the limit.
6. **IEEE PDF eXpress** (required by most IEEE conferences for the *final* version, sometimes also
   for submission): create an account at <https://ieee-pdf-express.org> with the conference ID given
   in the author kit, upload the PDF, and use the returned PDF.
7. **Create an account on the submission system** named in the CFP — EDAS (<https://edas.info>)
   for IEEE ComSoc conferences such as SmartGridComm, Microsoft CMT or HotCRP for others.
   All authors usually need accounts (and ORCID IDs help).
8. **Register the paper before the abstract/registration deadline** (often one week before the
   paper deadline): title, authors, abstract, keywords, track.
9. **Upload the PDF before the paper deadline.** Deadlines are usually "Anywhere on Earth"
   (AoE = UTC−12), i.e. 17:30 IST the next day. Do not wait for the last hour: submission systems
   slow down.
10. **Wait for reviews** (about 2–3 months). Usually there is no rebuttal at these IEEE
    conferences. If rejected, use the reviews to improve the paper and submit elsewhere.
11. **If accepted — camera-ready:**
    - Address the reviewers' comments.
    - Run the final PDF through IEEE PDF eXpress.
    - Sign the IEEE copyright form (eCF) — linked from the submission system.
    - **Register** at least one author at the full (non-student, for some conferences) rate before
      the author-registration deadline; unregistered papers are removed from IEEE Xplore.
12. **Present** the paper (talk or poster) at the conference. Papers not presented ("no-shows")
    are often withheld from IEEE Xplore.

## 3. Costs and logistics (plan early)

- Registration: typically USD 500–900 for an IEEE conference abroad; IEEE student-member rates are
  lower, but some conferences require a full registration per paper.
- Travel for Tokyo/Bangkok: visa (apply ≥ 2 months ahead), flights, hotel. Ask the college about
  travel grants; IEEE and the conference often offer student travel grants.
- CONECCT in Bengaluru avoids travel costs.

## 4. Before you submit — checklist

- [ ] Venue and author list agreed with the guides
- [ ] Template and page limit match the CFP
- [ ] Anonymised if double-blind
- [ ] Abstract within the word limit (the current one is ~180 words)
- [ ] All figures and tables legible in greyscale print
- [ ] References complete (all were checked against the publishers' pages)
- [ ] No claim beyond the evidence (LLM agents are not evaluated — the paper says so)
- [ ] The repository is public or available to reviewers if the paper links to it
- [ ] PDF eXpress check passed (if required)
- [ ] Submitted before the AoE deadline; confirmation e-mail received
