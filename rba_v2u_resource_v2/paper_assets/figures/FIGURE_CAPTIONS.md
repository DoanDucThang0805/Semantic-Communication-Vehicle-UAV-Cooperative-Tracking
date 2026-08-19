# Suggested manuscript figures and captions

## Figure 1 — main text, immediately after Table 6

**Tracking-quality and communication operating points on the held-out
official-validation sequences.** (a) The diagnostic quality score
`Q = Recall - 0.05 RMSEp` and (b) public-AB3DMOT-compatible AMOTA are plotted
against payload bitrate. RBA-Update transmits 93.46% fewer payload bits than
All-object and retains 86.74% of its Q gain over Receiver-only. Its AMOTA is
slightly below Receiver-only, so the figure does not support an AMOTA
non-inferiority claim. The horizontal axis uses a symmetric-log scale to retain
the zero-bitrate Receiver-only point.

Files: `fig1_main_quality_resource_tradeoff.pdf` and `.png`.

## Figure 2 — main text, matched-budget subsection

**Quality-bitrate operating curves and nearest-bitrate comparison.** (a) Full
operating curves for the learned and rule-based policies. (b) Enlargement near
the locked RBA operating point; stars identify baseline points chosen only by
nearest observed bitrate, without using test quality. RBA has a positive
sequence-level quality confidence interval against Random and Periodic, but not
against Uncertainty or Innovation.

Files: `fig2_matched_budget_operating_curves.pdf` and `.png`.

## Figure 3 — main text, channel-results subsection

**RBA-Update under packet loss and delay.** Cells report diagnostic Q and
on-time delivery rate. Delays of 0 and 100 ms satisfy the locked 120-ms
deadline. At 300 ms and above every packet misses the deadline, delivery falls
to zero, and Q returns to the Receiver-only value. This is a deadline/loss
replay result, not evidence of a physical-layer or channel-aware utility model.

Files: `fig3_channel_robustness.pdf` and `.png`.

## Figure 4 — main text if space permits; otherwise supplementary material

**Paired sequence-bootstrap quality differences.** Points are mean differences
and bars are 95% confidence intervals over nine held-out sequences with 2,000
bootstrap resamples. Panel (a) uses RBA minus matched-bitrate baseline; panel
(b) uses full model minus ablation. Intervals crossing zero are inconclusive.
The without-innovation/NIS ablation is significantly better than the full model
on Q and must not be presented as confirming the proposed feature contribution.

Files: `fig4_paired_bootstrap_confidence_intervals.pdf` and `.png`.
