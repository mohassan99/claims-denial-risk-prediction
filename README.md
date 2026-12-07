# Claims Denial Risk Prediction

**Predicting which Medicare claims are likely to be denied, and why, built on the real CMS
Synthetic Medicare Claims PUF, an engineered denial-risk label grounded in documented adjudication
logic, XGBoost + SHAP explainability, and an Azure ML deployment.**

Public CMS claims data has no real claim-level denial-outcome field anywhere in its release:
that's proprietary payer adjudication data CMS doesn't publish. This project uses the PUF's real
claim structure, procedure/diagnosis codes, and billing amounts for realism, then engineers a
defensible, probabilistically-calibrated denial-risk label from documented adjudication rules
(CMS payment-policy transmittals, CARC/RARC codes, published payer denial-rate benchmarks) rather
than assuming a shortcut exists. Every non-obvious design decision, including the wrong turns and
corrections along the way, is kept in full in `data/TARGET_DEFINITION.md` and
`data/FEATURE_ENGINEERING.md`, not cleaned up to look like the right answer was obvious from the
start.

Built to bring the same "own the metric" analytical discipline behind 10+ years of payer analytics
work (HEDIS/STARS gap closure, risk adjustment) to a full ML build: data engineering → target
construction → modeling → deployment.

**Status: Phases 1 to 4 complete.** Data + engineered label (Phase 1), a Chow-tested baseline logistic
model and an XGBoost model with SHAP explainability (Phase 2), and the XGBoost model deployed as a
key-authenticated Azure ML managed online endpoint whose predictions are verified to match
the local model (Phase 3). The data pipeline also runs on Databricks (PySpark, Delta Lake, MLflow,
Unity Catalog, a Databricks Job), verified cell-for-cell against the pandas version from raw CSV to
model tables (Phase 3b; study guide in `docs/DATABRICKS.md`). All models use a true time-based
train/val/test split. An agentic claim explainer (an LLM that calls four tools: score, SHAP, denial-code lookup, policy search) is scored on how much of what it says traces back to tool outputs (Phase 4; `docs/PHASE4.md`). Phase 5 (test evaluation, figures and the written report, `reports/Claims_Denial_Report.docx`) is covered below.

## Setup

```bash
python -m venv venv
source venv/Scripts/activate
pip install -r requirements.txt
```

### Azure ML deployment (Phase 3)

Everything Azure-side is scripted in `deploy/` and is idempotent: re-running it skips whatever
already exists, so it's safe from a fresh clone, a new machine, or a new session.

One-time, per machine: install the [Azure CLI](https://learn.microsoft.com/cli/azure/install-azure-cli),
then

```bash
az extension add -n ml
cp .env.example .env          # fill in AZURE_TENANT_ID / AZURE_SUBSCRIPTION_ID
az login --tenant <AZURE_TENANT_ID>
```

Then, from the repo root:

```bash
bash deploy/deploy.sh status           # what's deployed right now
bash deploy/deploy.sh test             # score deploy/sample_request.json against the live endpoint
bash deploy/deploy.sh download-model   # pull the registered model into reports/ (no refit needed)
python deploy/verify_endpoint.py  # live endpoint vs. local model on 3,000 val rows
bash deploy/deploy.sh                  # (re)create anything missing: RG, workspace, model, endpoint, deployment
bash deploy/deploy.sh stop             # delete the deployment -> stops VM billing (endpoint + model kept)
```

**The deployment is currently stopped to save credit** (it bills about $0.15/hour while it exists).
`docs/DEMO.md` is the step-by-step runbook: start the endpoint before a demo, what to show in Azure
and Databricks, and how to stop it afterwards.

The registered model in the Azure ML workspace is the durable copy of the fitted model; the local
`reports/xgboost_model*.json` files are gitignored and can always be re-pulled with
`download-model` (or regenerated with `python src/fit_xgboost.py`).

### Databricks pipeline (PySpark + Delta Lake + MLflow)

The Phase 1 data pipeline also runs on Databricks as a bronze/silver/gold Delta Lake pipeline
(`databricks/`), orchestrated as a Databricks Job on serverless compute, with the model tracked
in MLflow and registered in Unity Catalog. One-time, per machine (Python 3.12):

```bash
python3.12 -m venv dbc-venv && dbc-venv/bin/pip install -r databricks/requirements.txt
# .env: DATABRICKS_HOST=https://<workspace>.cloud.databricks.com, DATABRICKS_TOKEN=<personal access token>
```

Then, from the repo root:

```bash
dbc-venv/bin/python databricks/run_pipeline.py              # bronze -> silver -> gold, from here via Databricks Connect
dbc-venv/bin/python databricks/run_pipeline.py --steps parity   # row-level check vs. the pandas outputs
dbc-venv/bin/python databricks/train_mlflow.py              # fit from gold, verify, log to MLflow, register in UC
dbc-venv/bin/python databricks/deploy_job.py --run          # publish code + (re)create the Databricks Job, run it
```

In the Databricks UI the same run is **Workflows > claims-denial-medallion-pipeline > Run now**; the tables
are under **Catalog > workspace > claims_denial**. `docs/DATABRICKS.md` explains every piece.

### Agentic claim explainer (Phase 4)

An LLM agent explains one claim's denial-risk score using four tools, and a deterministic check
measures how many of its numbers and codes trace back to tool outputs. Full write-up, results,
failures and fixes: `docs/PHASE4.md`. The tools and the grading run with no API key:

```bash
python -m src.agent.tools score_claim <claim_id>       # also: explain_shap, lookup_carc, search_policy, list_claims
python -m src.agent.run_eval --replay reports/phase4/runs/20260928-224007-heldout-v2   # re-grade saved answers
python -m pytest tests/test_agent.py -q
```

Live agent runs need `ANTHROPIC_API_KEY` in `.env` (about $0.02 per claim). Everything that is not
in git, including `.env`, and how to rebuild it: `docs/LOCAL_SETUP.md`.

## Progress

### Phase 1: Data Sourcing, Wrangling & EDA (complete)

Downloaded the CMS Synthetic Medicare Claims PUF (carrier, outpatient, DME: ~89% of claim volume
per the CMS user guide) and built the full pipeline from raw claims to a modeling-ready feature
set:

- **Target (`is_denied`):** no public CMS claims PUF contains a real denial outcome field,
  verified directly against the CMS user guide before writing any code. Engineered a probabilistic
  (noisy-OR) label from 5 documented risk factors instead of a hard rule, so the label carries
  graded risk rather than being a deterministic function of the same fields used to model it. One
  factor (`deprecated_code`, Medicare-non-payable consultation codes) was discovered mid-build
  while investigating an unrelated anomaly, not planned in advance. Full reasoning, including
  corrected wrong turns, in `data/TARGET_DEFINITION.md`.
- **Leakage inventory:** caught and fixed a real leakage bug (`CLM_PMT_AMT` is both a natural
  feature and, structurally, a consequence of denial) before it reached modeling.
- **EDA:** 5 required figures plus 5 supplementary ones (class imbalance, categorical cardinality,
  numeric feature distributions, risk-factor co-occurrence, risk-factor lift) answering not just
  the checklist but "what does Phase 2 need to know."
- **Feature engineering:** identifier re-typing, a real dtype bug fix generalized to close a whole
  category of future bugs, a data-quality fix for a dual-coded state field, structural-missingness
  handling for claim-type-specific fields, and `claim_type` derivation with the specific
  cell-means encoding Phase 2's planned interaction terms require. Full reasoning, including two
  corrected verification mistakes, in `data/FEATURE_ENGINEERING.md`.
- **Data dictionary:** `data/data_dictionary.md`.

Deliverables: `src/load_data.py`, `src/denial_rules.py`, `src/denial_reasons.py`,
`src/build_target_and_split.py`, `src/run_eda.py`, `src/build_features.py`.

*Note, 2026-09-22: a 6th risk factor (`missing_hcpcs`) was discovered during Phase 2 feature-audit
work and folded back into the label; the earlier 9.4% denial rate cited here at Phase 1's close
recalibrated to 12.1% as a result. Kept as a visible correction rather than silently editing the
number above. See `data/TARGET_DEFINITION.md`'s addenda for the full trail.*

### Phase 2: Baseline Logistic Regression (Chow Test) + XGBoost/SHAP (complete)

Building the design matrix for a formal Chow test: deciding, per shared covariate, whether its
effect on denial risk should be pooled across claim types (carrier/outpatient/DME) or given a
separate coefficient per claim type, rather than assuming either answer. A complete claim-type
presence audit (`data/full_claim_type_presence_audit.csv`) replaced an earlier, incomplete
column-by-column classification once cross-checks caught it missing real cases, including several
covariates that looked shared but turned out to be empirically claim-type-specific once actual
per-category variance was checked, not just null rates. Full reasoning in
`data/FEATURE_ENGINEERING.md` Section 6. Fitting code and results not yet built.

*Progress, 2026-09-24:* first valid Chow-test result. On the full train set (1.15M claims),
Firth's penalized likelihood-ratio test rejects pooled coefficients: **LR = 4,732.5 on 158 df**.
df is cross-checked four independent ways, and both design matrices are verified full rank.
Per-variable follow-up tests (Holm-adjusted) show 6 of 11 shared variables need claim-type-specific
effects: HCPCS, principal diagnosis, provider frequency, state, service count, and carrier cash
deductible. The other 5 can be pooled.

Getting there meant catching two silent failures in the earlier fitting code, now fixed and kept
on the record:
- The optimizer never left its starting point. Every earlier log-likelihood equals n·ln(0.5)
  exactly.
- Two separately-penalized Firth fits don't form Firth's likelihood-ratio test.

The fix is a memory-bounded Newton-Raphson solver (`src/chunked_logit.py`), validated against
`firthmodels` and `statsmodels`. It puts the test in "full model, tested coefficients = 0" form.
The work also surfaced that 34 of 37 carrier procedure codes have zero denials. The likely cause
is two label rules that key on a provider field that is empty for every carrier claim. That is an
open label decision, not yet changed. Full trail in `data/FEATURE_ENGINEERING.md` Section 6.

*Progress, 2026-09-24 (later the same day): label fix.* Chasing the Chow test's separation led to
a real bug in the engineered label. Two risk rules (outlier provider, duplicate claim) identified
providers by a field that is empty on every professional (carrier) claim, so they could never
fire on 62% of the data. Carrier claims now use the billing NPI.
- Carrier's denial rate went from 5.6% to 10.0%, and the overall rate from 12.1% to 14.9%.
  Outpatient and DME labels are unchanged claim for claim.
- The separation disappeared.
- The Chow test still rejects pooling: Firth LR = 2,642 on 158 df, with standard MLE agreeing
  within 0.1%. 5 of 11 shared variables need claim-type-specific effects.

Because the overall denial rate had looked right, the label build now also fails if any rule
silently stops firing for a claim type, or if a grouping key is missing for one. See
`data/TARGET_DEFINITION.md` (2026-09-24 addendum) and `reports/label_audit.txt`.

*Progress, 2026-09-25: Phase 2 baseline mixed model.* Built and evaluated the model the Chow test
selected: 5 shared variables (state, HCPCS, principal diagnosis, provider claim frequency, carrier
cash deductible) kept as claim-type interaction terms, the other 6 pooled to one coefficient each.
Fit with `chunked_logit`'s Firth-penalized MLE (`src/fit_baseline_model.py`) on the full train set
(1,151,951 rows), evaluated on val, never only overall:

| | PR-AUC | ROC-AUC | positive rate |
|---|---|---|---|
| Overall | 0.557 | 0.772 | 14.9% |
| Carrier | 0.141 | 0.612 | 10.1% |
| Outpatient | 0.815 | 0.893 | 24.0% |
| DME | 0.262 | 0.706 | 16.0% |

Calibration is tight in every claim type (predicted mean within 0.2 points of the actual rate).
Outpatient is by far the easiest claim type to predict, because its `deprecated_code` risk rule is
close to deterministic; carrier is the hardest, consistent with its risk factors being the
weakest-grounded ones in `denial_reasons.py`. Full results in
`reports/baseline_model_results__firth.txt`.

*Progress, 2026-09-25: XGBoost.* Fit `src/fit_xgboost.py` on the same train/val split, this time
confirming (not assuming) what a tree-based model actually needs: none of the baseline's top-n/
frequency encoding, rank-deficiency fixes, or claim-type interaction terms, since those all exist
to work around linear-model limitations trees don't share. Categorical features go in at full
cardinality (pandas `category` dtype, xgboost's native categorical splits) and missing values are
passed through natively rather than zero-filled, and the model gets to use roughly 130 columns
the baseline couldn't (secondary diagnosis/procedure codes, legacy provider IDs, other CMS
categorical codes) because a tree needs no cardinality-reduction decision for them first.

| | PR-AUC | ROC-AUC | positive rate |
|---|---|---|---|
| Overall | 0.583 | 0.816 | 14.9% |
| Carrier | 0.188 | 0.706 | 10.1% |
| Outpatient | 0.820 | 0.903 | 24.0% |
| DME | 0.260 | 0.715 | 16.0% |

Beats the baseline logistic model in every claim type, most on carrier. Carrier is still the hardest claim
type for either model, but XGBoost closes a meaningful share of the gap. The single most
important feature by a wide margin is `HCPCS_CD`; several raw provider-identifier columns
(billing/organization NPI, tax number, referring-physician UPIN) also rank highly, a plausible
"this provider is denied more often" signal in the same spirit as the baseline's `prvdr_num_freq`,
flagged for a closer look with SHAP rather than assumed, since raw high-cardinality ID splits
can also memorize individual providers' small-sample noise. Full results in
`reports/xgboost_results.txt`.

*Progress, 2026-09-25: SHAP (Phase 2 complete).* Explained the XGBoost model with
`shap.TreeExplainer` (`src/fit_shap.py`) on a 20,000-row label-stratified sample of val, loading
the already-fitted model rather than refitting and re-verifying it reproduced the reported val
metrics to 1e-6 first. Two findings:

1. **Gain-based importance and SHAP importance disagree for one feature.** `LINE_PRMRY_ALOWD_CHRG_AMT`
   is XGBoost's #2 feature by gain (0.199) but doesn't crack SHAP's overall top 20 at all (only
   reaching #10 within DME, 0.028). This isn't new leakage: it was already checked and confirmed
   to be an exact DME-only duplicate of a feature the baseline model already used. But it is a
   real methodological finding: gain can overweight a feature that wins a few very effective
   splits without moving most individual predictions much, while SHAP reflects actual average
   per-prediction impact. `HCPCS_CD` dominates even more clearly under SHAP than under gain (mean
   |SHAP| 0.781, next closest 0.166).

2. **The provider-ID question has a mixed answer, not a single verdict.** For each of the 5
   flagged raw provider-identifier columns, correlated each category's mean |SHAP| with
   log(its training claim count). Positive means higher-volume providers get at least as much
   weight (a real, volume-supported signal); negative means low-volume categories carry more
   weight (the signature of memorizing small-sample noise):

   | Column | corr(log count, \|SHAP\|) | Read |
   |---|---|---|
   | `PRVDR_NUM` | +0.234 | Genuine signal: high-volume providers get *more* weight (0.274 vs 0.102), corroborating the baseline's large `prvdr_num_freq` coefficient |
   | `CARR_CLM_BLG_NPI_NUM` | +0.065 | Flat, no evidence either way |
   | `ORG_NPI_NUM` | +0.017 | Flat, no evidence either way |
   | `PRF_PHYSN_UPIN` | −0.150 | Minor memorization signature (small overall contributor, mean \|SHAP\| 0.009) |
   | `TAX_NUM` | −0.186 | Minor memorization signature (mean \|SHAP\| 0.068) |

   Net: not every raw provider-ID feature is doing the same thing. `PRVDR_NUM` looks safe and
   informative; `TAX_NUM` and `PRF_PHYSN_UPIN` show a real but small-magnitude memorization
   signature that's worth naming rather than acting on, since neither is a major contributor to
   the reported metrics.

Full tables in `reports/shap_results.txt` / `reports/shap_fit.json`. This closes out Phase 2;
Phase 3 (Azure ML deploy) follows below.

### Phase 3: Azure ML Deployment (complete)

The Phase 2 XGBoost model is deployed as an Azure ML **managed online endpoint** (`claims-denial-xgb`,
Canada Central): an HTTPS REST API, key-authenticated, that takes raw claim rows as JSON and
returns P(denied) per row.

- **Verified, not assumed.** `deploy/verify_endpoint.py` sends 3,000 validation rows to the deployed
  endpoint and compares each prediction with the local model's: max difference 5×10⁻⁷ (the
  endpoint rounds to 6 decimals), identical PR-AUC overall and per claim type
  (`reports/endpoint_verification.txt`). Before deploying, the model artifacts were regenerated
  from scratch and reproduced Phase 2's reported metrics byte-for-byte.
- **Same preprocessing as training.** The scoring script applies exactly the transform the model
  was evaluated with: each categorical column is cast using the training set's category list, so a
  code never seen in training is treated as missing rather than silently mapped to the wrong
  category. Each response also reports how many of a row's categorical values were unseen, so a
  caller can tell a confident low-risk score from one made on unfamiliar inputs.
- **Model registry as the source of truth.** The model is registered in the Azure ML workspace with
  a content hash tag; the deploy script only registers a new version when the model files change.
- **Real constraints, documented.** The Azure for Students subscription only allows five regions
  (not the usual `eastus`), and its 4-vCPU-per-family quota (with Azure's 20% reserve for rolling
  upgrades) caps the deployment at a single 2-vCPU `Standard_DS2_v2` instance. Three deploy-time
  failures (a first-build permission check, a stale managed identity from a too-fast
  delete/recreate, and a missing `scikit-learn` in the inference image) are written up in
  `reports/SESSION_LOG.md` along with what now prevents each.

Infrastructure is fully scripted and idempotent (`deploy/deploy.sh`); see Setup above.

### Phase 3b: Databricks, PySpark medallion pipeline, MLflow, Unity Catalog (complete)

The pandas pipeline needs ~6 GB of RAM just to load the 1.8M claim lines, which has repeatedly hit
the ceiling of an 8 GB machine. The same pipeline now also runs on Databricks as a
**bronze → silver → gold Delta Lake pipeline** in PySpark (`databricks/pipeline/`):

| Layer | Tables | What it holds |
|---|---|---|
| Bronze | `bronze_claims_{carrier,outpatient,dme}` | each raw CMS file, every field as the original string |
| Silver | `silver_claims`, `silver_risk_factors`, `silver_claims_labeled` | typed claim lines; the six risk-factor rules; the engineered label |
| Gold | `gold_{train,val,test}_model`, `gold_labeled_claims_for_eda` | model-ready features; label-construction columns for EDA |

- **One source of truth for the logic.** Every rule parameter and feature decision is imported from
  the pandas modules in `src/`; the Spark code re-expresses only the mechanics (groupbys, windows,
  joins). The label's random draws are generated by the same seeded numpy calls and joined back by
  row id, so the Spark label is the same label, not a re-draw.
- **Verified, not assumed.** `parity_check.py` compares every Delta table with the pandas output row by
  row: same columns, types, rows, row order, and every cell. Label + gold layers: exact match on all
  1.8M rows, and the Spark-built `label_audit` is byte-identical to the pandas one. A negative control
  (5 planted differences) confirmed the check catches what it should. Bronze → silver from the raw
  CSVs: DME verified cell-for-cell; the full three-file check is pending the carrier file upload.
- **MLflow + Unity Catalog.** `train_mlflow.py` fits XGBoost from the gold tables; the booster is
  byte-identical to the Phase 2 model (val PR-AUC 0.5832). The run is logged to MLflow and the model
  registered as `workspace.claims_denial.claims_denial_xgboost`, wrapped so it takes raw claim rows and
  returns exactly the Azure ML endpoint's scores (one shared preprocessing implementation).
- **Orchestration.** `deploy_job.py` publishes the code and creates the Databricks Job
  `claims-denial-medallion-pipeline` (bronze → silver → silver_label → gold → parity, serverless).
- **Why Databricks Free Edition, not Azure Databricks:** the Azure for Students subscription blocks it
  (trial workspaces refused for the offer type; no usable VM sizes/quota in any allowed region; quota
  increases unavailable) -- tested directly, written up in `reports/SESSION_LOG.md`.
- **A real finding from the port:** the "time-based" train/val/test split has actually been a
  day-of-month split all along (the date was sorted as text, `28-Sep-2015`). Reproduced as-is for
  parity; the fix is pending a decision because it changes every Phase 2 number.

*Progress, 2026-09-27: Databricks port complete, and the split is now truly time-based.*

- **Full Databricks run from the raw files.** The Databricks Job ran all five tasks (bronze, silver,
  silver_label, gold, parity) on serverless compute, starting from the three raw CMS CSVs. Every
  table matches its pandas counterpart cell for cell, including `silver_claims` built straight from
  the CSVs (1,799,924 rows). Results: `reports/databricks_parity.json`. Study guide:
  `docs/DATABRICKS.md`.
- **The split bug, fixed in both pipelines.** The old "time-based" split sorted the date as text
  (`28-Sep-2015`), which ordered by day of month. It now sorts by the parsed date:

  | split | dates | denial rate |
  |---|---|---|
  | train | 2015-01-08 to 2020-10-29 | 14.4% |
  | val | 2020-10-29 to 2021-11-23 | 17.8% |
  | test | 2021-11-23 to 2023-03-02 | 14.2% |

- **Everything downstream was refit** on the new split: Chow test (still rejects pooling, LR 2,527 on
  158 df; Stage 2 selects the same 5 interacted / 6 pooled variables), baseline, XGBoost, SHAP. Val
  results:

  | | Baseline PR-AUC | XGBoost PR-AUC | XGBoost ROC-AUC |
  |---|---|---|---|
  | Overall | 0.671 | 0.691 | 0.849 |
  | Carrier | 0.141 | 0.191 | 0.710 |
  | Outpatient | 0.877 | 0.878 | 0.923 |
  | DME | 0.264 | 0.266 | 0.716 |

  XGBoost still beats the baseline in every claim type. **Why the overall numbers went up rather than
  down:** the val period has more outpatient claims (35.5% vs 30.6% of lines) and far more
  Medicare-non-payable consultation codes (24.9% of outpatient lines vs 15.1% in train), which are
  easy, near-deterministic denials. Per claim type, carrier and DME barely moved. So the higher
  overall PR-AUC reflects a shift in the claim mix over time, not a better model. That shift is
  something a random split would have hidden.
- **Redeployed and re-registered.** The retrained model is deployed on the Azure ML endpoint (verified
  again on 3,000 val rows: max difference 5e-7, identical PR-AUC by claim type) and registered in
  Unity Catalog (v3; the model trained from the Delta tables is byte-identical to the pandas-trained
  one).

### Phase 4: Agentic claim explainer (complete, 2026-09-28)

- **What it is:** an agent on the Anthropic API (tool use) that explains why one claim got its denial-risk
  score. It has four tools: `score_claim` (the local XGBoost model), `explain_shap` (SHAP contributions
  joined to the data dictionary), `lookup_carc` (paraphrased denial-reason codes, linking to the X12 list
  that X12 owns) and `search_policy` (retrieval over four public CMS policy documents behind the risk
  rules). The tools are plain Python and run with no API key.
- **How it is measured:** a grounding check, deterministic and offline, extracts the numbers and codes
  in each explanation and looks for them in that run's tool outputs. It measures traceability, not
  correctness. On 30 validation claims with Claude Sonnet 5.5:

  | Run | Checkable tokens | Grounded |
  |---|---|---|
  | First prompt, original tool outputs | 364 | 97.5% (2 of 30 answers empty) |
  | First prompt, tools return precomputed numbers | 409 | 99.3% |
  | Revised prompt | 540 | 100.0% |
  | Revised prompt, 30 different held-out claims | 542 | 100.0% |

- **Real failures and fixes (details in `docs/PHASE4.md`):** the model did its own arithmetic (turning
  an odds multiplier of 0.72 into "28% lower"), so the tools now return those values precomputed; it
  described billing codes from memory and called G0444 a consultation code when it is depression
  screening, caught by a description check and a prompt rule; it over-stated a DME prior-authorization
  policy, found by reading and fixed by requiring policy claims to come from a search result; two answers
  came back empty (cause unconfirmed, now guarded). My first version of the grader was also wrong (94.0%
  instead of 97.5% on the first run: ICD-10 codes with and without the dot, the claim id, a rounding
  boundary), so every saved run was re-graded with the final grader.
- **Limits:** 100% grounded means the explanation stayed inside what the tools said, not that it is
  right or useful; the revised prompt is cautious and often says a code's meaning is unknown. The
  denial label and its reason codes are synthetic. Retrieval is lexical and was not evaluated.
- **Cost:** $2.21 of API spend for the whole phase, including repeated runs, capped by a budget
  guard. The Azure endpoint stayed stopped; scoring ran locally on the same code.
- **Sourced definitions (2026-09-29):** the explainer used to decline on most fields and codes because the data
  dictionary is small. I added a sourced reference (field meanings from ResDAC, place of service from CMS,
  HCPCS and ICD-10-CM titles via the National Library of Medicine's service for the CMS code sets), joined into the
  tool output, and re-ran the same 30 held-out claims with the prompt unchanged. Grounding stayed at 100%
  (511 of 511); the share of top features that came with a meaning went from 38% to 99% and of code values from 0% to
  76%. A follow-up added labelled paraphrases of CMS documents for seven CPT codes (the AMA owns the official
  descriptors) and re-verified six rate-limited lookups: code values with a meaning went to 91% (67 of 74), grounding
  516 of 516. Sources, misses and the measurement mistake I made are in `docs/PHASE4.md`.

### Phase 4 addendum: sourced definitions for the explainer (2026-09-29)

- Measured a gap grounding cannot see: with the small data dictionary, 27 of 30 held-out answers declined to
  describe something and 0 of 74 coded values came with a meaning. An answer that says nothing is trivially grounded.
- Added `data/agent/code_reference.json` (9 fields, 8 place-of-service codes, 14 HCPCS Level II codes, 22 ICD-10-CM
  codes), each with its source, and joined it into `score_claim` and `explain_shap`. Follow-up (patch 0008): the six
  rate-limited lookups were retried and verified, and seven CPT codes carry short paraphrases of CMS documents (the AMA owns
  the official descriptors, so each is labelled a paraphrase). A later check of CMS Transmittal 12546 added 99397; CPT 99401 is not in it and stays undescribed. A test keeps unsourced entries out.
- Same 30 claims, prompt v2 unchanged: grounded 511 of 511; features with a meaning 68 to 178 of 180; code values
  with a meaning 0 to 56 of 74; answers that cannot say what an item is 14 to 8 of 30. My first decline counter
  misread honest provenance notes as refusals; the split I made afterward is post hoc and labeled so.
- A source corrected my guess: `T7432X` is child psychological abuse, confirmed, not generic psychological abuse.
- Cost $0.62 for the after run. Tests: 17 pass.

### Phase 5 preparation: cost-sensitive thresholds (2026-09-30)

- Added `docs/COST_SENSITIVE_THRESHOLDS.md`: how the cost of a false positive versus a false negative sets the cutoff
  (t* = (C_FP - C_TN) / ((C_FP - C_TN) + (C_FN - C_TP))), what changes when reviewer capacity binds (rank by expected
  dollars, top k), how to choose the threshold on validation and report once on test, and which metrics matter for a claims
  quality lead list. All dollar figures are labelled hypotheticals; nothing has been computed on the test set.

### Phase 5, step 1: one-time test evaluation (2026-09-30)

- Decision rule chosen and frozen on validation before test was touched: review a line when p * L > r, with a
  hypothetical review cost r = $16.25 (median examiner wage, 1.3 benefits load, 20 minutes) and loss L from the line's
  payment and an overpayment recovery rate reported at both 24% and 55%. Calibration checked per claim type; a
  pre-stated recalibration rule did not fire, so raw scores are used.
- Test (2021-11-23 to 2023-03-02, used once): PR-AUC 0.570, ROC-AUC 0.813, calibration error 0.007. Carrier 0.189,
  outpatient 0.807, DME 0.259. Outpatient fell from val because the near-deterministic deprecated-code lines became
  rarer; without them its PR-AUC is flat.
- For scarce reviewers: the top 1% of lines ranked by expected value holds 80% of denied dollars; the top 1% by score
  is 95% denials (6.7 times the base rate). All dollars and labels are synthetic. Details: `docs/PHASE5.md`.


### Phase 5, step 2: figures (2026-10-01)

- `scripts/make_phase5_figures.py` draws six figures from the saved test results and predictions (ranking, calibration,
  cost versus cutoff with review-time sensitivity, decision curve, SHAP importance, grounding by failure type) and checks each
  recomputed number against the saved JSON. Headline: the per-line cost rule beats the best single cutoff, even picked with
  hindsight on test, by $1.4M to $2.9M in all six cost settings. Details: `docs/PHASE5.md`.

### Phase 5, step 2 follow-up: figures redrawn in plain language (2026-10-01)

- After review, all six figures were redrawn so each reads without a spoken explanation (takeaway titles, plain axis labels, claim
  types named). New verified fact for the report: every line the model scores 0.5 or higher is an outpatient line billed with a retired
  consultation code, so the high end of the calibration curve is that one rule. Details: `docs/PHASE5.md`.


### Epic mapping (provider-side view)

A recruiter asked how this payer-side work relates to a hospital's Epic billing data, so `docs/EPIC_MAPPING.md` maps this project's claim fields
and built denial reasons to the Epic tables where they would sit. It is built from Epic's public table documentation (open.epic.com EHI export
schema), not hands-on Epic work, and the pipeline has never been run on Epic data. Every row carries a status (Verified, Table exists description
not read, or To confirm). The public schema covers Epic-released export tables; an organization's version and its reporting database (Clarity) can
differ. The written report's Appendix D is the short version. See `docs/EPIC_MAPPING.md`.
