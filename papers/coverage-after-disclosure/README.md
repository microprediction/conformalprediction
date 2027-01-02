# Disclosing Calibration Data Without Losing Coverage

**Highly preliminary draft.** [Read the manuscript](coverage-after-disclosure.pdf) or [inspect the source](coverage-after-disclosure.tex).

Which calibration errors can an analyst see before deciding whether to issue a prediction interval? We keep the interval rule fixed and ask which reports preserve coverage on the issued cases for every decision based on the report.

The main claim is the converse in Theorem 2. For an equal-tailed rank interval with an odd calibration sample, the exact median is permissible. Every permissible report can be simulated from the median and independent randomness. A one-sided rank bound admits no informative report. Theorem 3 treats the different decision of choosing one of two models. The familiar example of selecting the narrower interval is in Appendix C.

The statements require the exact rank coverage, every tie-free exchangeable law and decisions using only the stated report of unordered scores. They do not assess all methods of selection or recalibration. Appendix B explains why strictly positive absolute errors matter in the two-model result.

## Questions for review

* Does the necessity argument in Appendix A cover arbitrary randomized reports, including the extension to continuous independent observations?
* How much of the characterization is already implicit in work on conditional validity and information design?
* Which applications would need a guarantee for every decision based on a report? Which would be better served by analyzing one specific decision?

## Reproduce the finite examples

Run these commands in this directory with Python 3.8 or later and a TeX installation with pdfLaTeX and Palatino fonts.

```sh
python3 check_disclosure.py
pdflatex -halt-on-error coverage-after-disclosure.tex
pdflatex -halt-on-error coverage-after-disclosure.tex
pdflatex -halt-on-error coverage-after-disclosure.tex
```

The script uses the Python standard library. It enumerates calibration order statistics for pools of up to 20 scores, checks the two median groups and the narrower-interval examples, and computes the largest permissible uniform subsample in the 99-score example. These finite checks leave the general proofs and priority claims for review.
