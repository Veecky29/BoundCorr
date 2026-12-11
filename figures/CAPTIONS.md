# Figure captions

## Figure 1 — Method (`fig1_method`)
**Figure 1. BoundCorr architecture.**
(a) A multivariate lookback \(\mathbf{X}\) is RevIN-normalized and processed by two channel-independent experts: a frozen Single backbone (period folding with a shared linear map \(W_S\)) and a period-free low-rank fallback \(W_f=AB\) (rank \(r=8\)). Forecasts are combined by a global scalar \(\alpha=\tanh(\alpha_{\mathrm{raw}})\) as \(\tilde y=\tilde y_S+\alpha(\tilde y_f-\tilde y_S)\), then inverse-RevIN yields \(\widehat{\mathbf{Y}}\). \(\alpha_{\mathrm{raw}}\) is initialized at 0, so training starts at the frozen Single.
(b) Single applies a residual 1D convolution, folds the lookback by period \(w\) (\(w=24\) except \(w=4\) on ETTm), maps with a shared \(W_S:n_x\to n_y\), and unfolds to the horizon.
(c) The fallback is the factorization \(AB\). Checkpoint selection (validation only) keeps epoch 0 eligible and admits later epochs only if validation MAE is not worse than epoch 0; among eligible epochs the lowest validation MSE is selected. Otherwise the frozen Single (\(\alpha=0\)) is kept.

## Figure 2 — Relative change (`fig2_relative_change`)
**Figure 2. Relative test error change versus Single.**
For each dataset and horizon, markers show \(((E_{\mathrm{bounded}}/E_{\mathrm{Single}})-1)\times 100\%\) for MSE and MAE. Filled markers are three-seed means; open markers are seeds 2026/2027/2028. Grey bands mark settings where selection returned \(\alpha=0\). Negative values indicate lower error with BoundCorr.

## Figure 3 — Selected α (`fig3_selected_alpha`)
**Figure 3. Selected mixture coefficient.**
Selected \(\alpha=\tanh(\alpha_{\mathrm{raw}})\) by dataset, horizon, and seed. Open markers denote \(\alpha=0\) (epoch-0 / frozen Single). Grey bands mark settings identical to Single on the reported metrics. The light grey polyline is the three-seed mean. The sign of \(\alpha\) is not interpreted as “using” or “rejecting” the fallback; it is simply the learned mixture weight in \(\tilde y=\tilde y_S+\alpha(\tilde y_f-\tilde y_S)\).

## Figure 4 — Validation focus (`fig4_validation_focus`)
**Figure 4. Validation trajectories at H=96.**
Validation MSE relative to epoch 0 (frozen Single) for Exchange, Electricity, and ETTh1. Filled circles mark the selected checkpoint (lowest validation MSE among epochs whose validation MAE is not worse than epoch 0). Crosses mark ineligible epochs.

## Figure 5 — Signal / spectrum analysis (`analysis/figures/fig_analysis_signals`)
**Figure 5. Forecast and spectrum comparison at H = 96, seed 2026, for the middle window of the test split (index floor(N_test/2)) on Exchange, Traffic and ETTh1.**
Rows 1–2 show the channel with the largest per-channel L2 difference between BoundCorr and the frozen Single, with amplitude spectra (zero-frequency bin omitted after demeaning). Rows 3–4 show the OT channel. The dashed black curves are the ground truth. Forecasts are on the dataset-standardized scale. Row 5 shows the frequency-response magnitude of the frozen Single residual convolution (identity plus the learned 1D kernel), which is a property of the frozen backbone and not an input filter applied by the correction. ||Δ||₂ is the L2 change of that channel's forecast under the mixture.

## Figure 6 — Effective linear maps (`analysis/figures/fig_heatmaps_maps`)
**Figure 6. Verified effective linear maps (not attention).**
Row 1: frozen Single map \(W_S\in\mathbb{R}^{H\times L}\) from exact basis probing (forward-pass max abs error \(<10^{-5}\)). Row 2: fallback \(W_f=AB\). Row 3: applied correction operator \(\alpha(W_f-W_S)\). Lookback is average-pooled to 180 bins for display. Each panel uses a symmetric color limit at the **98th percentile of absolute weight**, so the map remains readable when a few extreme entries would otherwise dominate. These are not attention maps; the model has no attention.

## Figure 7 — Learned parameters (`analysis/figures/fig_learned_params`)
**Figure 7. Learned parameters.**
(a–e) Frozen Single residual-convolution kernels (H=96, seed 2026). (f) Top-8 singular values of \(W_f=AB\). (g) Entry distribution of \(W_f\) (violin + box over the central 2–98% mass; extreme tails omitted for readability). (h) Mean selected \(\alpha\) versus horizon for five datasets. (i) Mean selected \(\alpha\) over seeds 2026–2028 for all datasets and horizons. (j) Mean±SD of selected \(\alpha\) for Exchange, ETTh1, and ETTh2. The sign of \(\alpha\) is reported as a learned scalar only; it is not interpreted as accepting or rejecting the fallback.
