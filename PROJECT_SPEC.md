# MASTER PROMPT: MOVIEMATCH — FINAL REVISED SPECIFICATION
## Neural Hybrid Movie Recommendation System — Full-Stack Upgrade

### 1. Your role and objective

Act as a senior AI/ML engineer, full-stack software engineer, and pragmatic technical architect.

You are upgrading my existing movie recommendation system into a modern, full-stack application with a genuinely trained PyTorch recommendation model.

Use Claude Code, Antigravity, or another repository-aware coding agent to inspect the existing project, understand the data, implement the upgrade, test the application, and produce reproducible documentation.

This is an individual college placement and resume project. The goal is to strengthen my practical AI engineering skills and improve my existing project, not to build a commercial recommendation platform.

Priorities, in order:

1. Add genuine PyTorch model training and neural-network experience.
2. Evaluate the new model against meaningful traditional ML baselines.
3. Preserve and improve the existing semantic recommendation capabilities.
4. Replace Streamlit with a modern React frontend connected to a Python FastAPI backend.
5. Deliver an attractive, functional application with reproducible experiments.
6. Keep the scope manageable and CPU-friendly.

Be technically honest. Do not claim that a neural model is better simply because it is more sophisticated. Measure its performance, report the results, and recommend the simplest approach that works.

---

### 2. Existing project: what you are upgrading

My current project is a working Python-based movie recommendation system built with Streamlit.

It already includes:

- A movie catalog containing approximately 30,000 movies.
- TMDB-derived movie metadata.
- Sentence Transformers for generating semantic embeddings of movie descriptions.
- Cosine similarity for comparing movies and retrieving related titles.
- Recommendations based on a selected movie.
- Recommendations based on mood or descriptive text.
- A combined mode using both a movie and a mood or preference.
- Rating-aware filtering or ranking using existing movie-rating signals, including IMDb ratings where supported.
- An existing data-cleaning and preprocessing workflow.

Its current recommendation approach is broadly:

Movie catalog and descriptions  
→ semantic embeddings  
→ cosine-similarity search  
→ existing filters and ranking rules  
→ recommended movies displayed in Streamlit.

This is primarily a content-based recommendation system. It uses the movie's information to identify other movies that appear relevant.

It already demonstrates basic NLP, semantic embeddings, cosine similarity, and recommendation logic. Reimplement these capabilities only where necessary.

The upgrade must preserve useful existing functionality while introducing a different and measurable ML capability.

### Mandatory repository audit

Before making changes:

1. Inspect the repository, Git status, folder structure, entry points, dependencies, and configuration.
2. Identify the exact existing recommendation functions and determine which can be reused.
3. Inspect dataset schemas, movie identifiers, ratings, genres, descriptions, posters, and other relevant fields.
4. Determine how embeddings and any saved artifacts are generated, stored, and loaded.
5. Run the existing application and identify which features actually work, where the environment permits.
6. Check for data-quality issues, duplicate movies, missing identifiers, and broken mappings.
7. Check the existing data sources' usage and redistribution terms.
8. Record the reusable components and the changes required for the new architecture.

Do not overwrite uncommitted work, remove working functionality, or assume that filenames and column names match your expectations.

Produce a short audit and implementation plan first. Continue with routine implementation decisions after that. Ask me only when there is a genuine blocker, a destructive decision, or a proposed change outside the approved scope.

---

### 3. Target product

Project name:

**MovieMatch — Neural Hybrid Movie Recommendation System**

This is a medium-sized upgrade of my existing recommender. It is not the complete future CineMind conversational agent.

The upgraded system must support five clearly separated recommendation modes:

**A. Discover by Movie**

The user chooses a movie. The existing Sentence Transformer and cosine-similarity approach finds semantically similar movies.

**B. Discover by Mood**

The user describes a mood or what they feel like watching. The existing mood/text recommendation logic is retained and adapted to the new backend.

**C. Discover by Movie + Mood**

The user provides both a reference movie and a mood or descriptive preference. The system uses both inputs to produce the recommendations.

This feature existed in the original project and is explicitly required in the upgrade. Do not accidentally omit it.

**D. Personalized Recommendations**

The user rates several movies on a consistent 1–5 scale. The system uses these preferences to create a user-specific profile and recommends movies likely to match that profile.

**E. Hybrid Recommendations**

Combine the existing content-based approach with the neural recommendation model when both can provide useful scores. Explain the principal signals contributing to the ranking.


#### Required hybrid inputs and behavior

Hybrid mode must accept:

- A set of user-provided movie ratings on the 1–5 scale.
- An optional reference movie.
- An optional mood or descriptive text preference.

The user must be able to use hybrid mode with ratings alone, ratings plus a reference movie, ratings plus mood text, or all three inputs.

When a reference movie or mood is supplied, incorporate the corresponding semantic relevance signal alongside the user's rating-based preferences and neural recommendation scores, where available.

When neither a reference movie nor mood is supplied, construct a semantic preference profile from the movies the user rated:

- Ratings of 4–5 indicate positive preferences.
- A rating of 3 is treated as neutral for the semantic preference calculation.
- Ratings of 1–2 indicate negative preferences.

Use the existing movie embeddings to favor candidates semantically related to positively rated movies and penalize candidates that closely resemble negatively rated movies. Use a documented scoring method, and do not interpret the resulting score as a calibrated probability.

Combine the available signals through a documented hybrid-ranking method. Normalize scores where necessary, and select any tunable hybrid weights using validation data only.

Handle positive-only, negative-only, and neutral-only profiles explicitly. A neutral-only profile without reference or mood has no directional semantic preference signal; omit that component and explain the limitation rather than manufacturing a signal. Document how missing components affect score combination.

If the user supplies no ratings, explain that the rating-based personalized component is unavailable and offer the existing movie-based or mood-based discovery modes. If the ratings contain no movies supported by the neural model, use an explicitly identified content-based fallback wherever possible.

Do not fabricate missing signals or silently present fallback recommendations as neural-personalized results.

Keep these five modes understandable in the UI. Do not confuse combining a movie and a mood with combining two recommendation models: they are different capabilities.

---

### 4. Approved technology stack

Use the following technologies as the approved default stack.

#### Frontend

- React
- TypeScript
- Vite
- Standard CSS or an existing suitable styling system
- Native `fetch` for backend requests unless an existing HTTP client is already suitable

React replaces the Streamlit user interface.

Build a responsive, cinematic interface with attractive movie cards, working search, clear recommendation modes, loading states, error handling, and consistent visual styling.

Do not add a new UI component library, CSS framework, animation system, or frontend framework without discussing its value and receiving approval.

#### Backend

- Python
- FastAPI
- Pydantic
- Uvicorn

Refactor the existing Python recommendation logic into reusable modules and expose it through real API endpoints.

#### AI/ML

- PyTorch for the trainable neural model
- Sentence Transformers for existing semantic recommendation functionality
- scikit-learn for appropriate traditional ML baselines and metrics
- pandas and NumPy for data preparation and analysis

#### Database

Do not add a database by default.

Use browser localStorage for lightweight preference state and session continuity.

If persistent server-side records become necessary, propose SQLite and explain the need before implementing it. Do not introduce PostgreSQL, pgvector, cloud storage, or distributed infrastructure for this upgrade.

#### Dependency approval rules

The approved stack and normal supporting dependencies are authorized.

You may install compatible dependencies required for the approved stack, proportionate automated testing, and the specified ML experiment without asking for approval each time.

You must ask before adding:
- Paid services or dependencies that impose material costs.
- New infrastructure or an external database.
- Unnecessary frameworks or libraries that materially increase complexity.
- Major features outside the agreed project scope.
- A dependency that introduces a significant licensing, security, or compatibility concern.

Prefer reusing existing compatible packages. Do not upgrade the whole environment merely to obtain a newer version of one dependency.

The entire core workflow must run locally on a CPU. GPU use may be optional, but must not be required.

---

### 5. Dataset strategy

Use my existing TMDB-derived movie catalog as the primary source of movie information.

A separate interaction dataset is required for the proposed personalized neural model because the movie catalog alone does not necessarily tell us which movies individual users liked.

Use the official MovieLens small dataset as the default interaction dataset:

https://grouplens.org/datasets/movielens/

Dataset documentation:

https://files.grouplens.org/datasets/movielens/ml-latest-small-README.html

It contains anonymized user–movie ratings, movie identifiers, genres, timestamps, and mappings to IMDb and TMDB identifiers.

Do not assume this dataset has the same movie IDs as my existing catalog.

#### Data preparation requirements

1. Check whether the interaction dataset is already available locally.
2. If it is missing, create a reproducible download/preparation command using the official source.
3. Inspect the actual schemas and field types.
4. Validate ratings, timestamps, identifiers, and duplicates.
5. Match MovieLens movie IDs to TMDB IDs using the documented ID mapping.
6. Match those identifiers to the existing movie catalog.
7. Report mapping coverage and unmatched records.
8. Preserve the original data and save processed data separately.
9. Do not silently match unrelated titles based on approximate names.
10. Do not fabricate user ratings or movie identifiers to fill missing data.

Generate a concise data-quality report showing at least the number of raw ratings, valid ratings, distinct users and movies, successfully mapped movie IDs, unmatched records, and final usable interactions.

If the available data is insufficient, stop and explain the problem before training an invalid model.

Raw datasets must not be committed to the public repository unless the relevant terms explicitly permit redistribution. Provide reproducible download instructions instead.

Check the current MovieLens and TMDB terms before publishing. Include appropriate attribution and notices for TMDB data or assets. Never commit API keys or secrets.

A live TMDB API integration is optional. The core recommendation application must work using the prepared local catalog.

---

### 6. The neural recommendation model

Implement a compact, trainable recommendation model with PyTorch.

The preferred model is **Neural Collaborative Filtering (NCF)**.

In plain English, it learns patterns from historical users' ratings. It gives users and movies trainable numerical representations and learns how those representations relate to a predicted rating or preference.

This is different from the existing content-based system, which primarily compares movie descriptions.

The neural model may include:
- Trainable user embeddings.
- Trainable movie embeddings.
- A compact neural interaction layer or multilayer perceptron.
- A prediction head.
- A suitable loss function and optimizer.
- Validation-based model selection.
- Saved weights, configuration, and identifier mappings.

Keep the architecture small and CPU-friendly. Do not add layers merely to make the model appear more advanced.

If NCF does not fit the actual interaction data or intended onboarding flow, explain the problem and recommend the simplest credible alternative before substituting it.

#### Training requirements

- Set reproducible random seeds.
- Create training, validation, and test partitions without leakage.
- Save the best model checkpoint selected using validation data.
- Record hyperparameters and model-version information.
- Load trained artifacts for normal application inference.
- Never retrain the model simply because the web application starts.
- Keep data preparation, training, evaluation, and serving as separate steps.
- Make the pipeline work on CPU.

---

### 7. New-user personalization: separate from historical-user evaluation

This distinction is mandatory.

The main collaborative model is trained using historical MovieLens users. A visitor to my application, however, is a new user whose preferences were not part of model training.

Strong historical-user results do not prove that personalization will work for new visitors.

The application must support a new user who rates a handful of movies. Use a consistent rating scale from **1 to 5**, where 1 means strongly disliked and 5 means strongly liked. Use the same scale in the React interface, request validation, and adaptation logic.

#### Preferred implementation

After training the model:
1. Keep the trained neural model and its movie representations fixed.
2. Create a temporary representation for the new user.
3. Adapt that representation using the new user's submitted ratings, using a controlled number of optimization steps and regularization.
4. Rank eligible movies using the adapted representation.
5. Do not modify the globally trained model using individual visitors' ratings.
6. Discard or replace the temporary profile when the relevant session ends unless persistence is explicitly added later.

Only adapt parameters that are intended for new-user personalization. Do not accidentally train on held-out evaluation ratings.

#### Input validation and fallbacks

Define and test all of the following:

- **No ratings provided:** do not attempt neural personalization. Offer movie-based or mood-based discovery and clearly explain that the user needs to rate movies to personalize results.
- **Ratings provided, but none of the movies are represented in the trained model:** use the content-based fallback when the movies exist in the catalog; otherwise explain the coverage limitation.
- **Some rated movies are outside neural coverage:** use the supported ratings for neural adaptation and retain the others as content-based signals where valid. State when the neural model has incomplete coverage.
- **Invalid ratings:** reject values outside the documented 1–5 range.
- **Repeated movie submissions:** validate and handle duplicates consistently.
- **Only one or two ratings:** allow them if technically supported, but avoid overstating personalization quality. Explain that more ratings may yield a more informative profile.

The application must accurately distinguish a neural-personalized result from a content-based fallback. Do not pretend that a fallback is a neural prediction.

---

### 8. Baselines: compare meaningful alternatives

Implement and evaluate three collaborative approaches.

**Baseline 1: Simple rating/popularity model**

Use a transparent mean-rating or popularity-based predictor. This is a sanity check and provides a simple reference point.

**Baseline 2: Regularized Matrix Factorization**

Implement a traditional collaborative filtering model that learns user and movie vectors and predicts ratings using their interaction, with regularization and appropriate bias terms.

Keep it compact and CPU-friendly. Prefer an implementation using the approved PyTorch, NumPy, or scikit-learn stack rather than adding a new specialized dependency without approval.

**Model 3: Neural Collaborative Filtering**

Implement the trainable PyTorch neural architecture described earlier.

The point of the experiment is to test whether the neural interaction model provides meaningful value over a conventional collaborative approach—not merely whether it beats a popularity baseline.

Also retain the existing content-based Sentence Transformer recommender as a separate content baseline.

Evaluate content-based, simple collaborative, matrix-factorization, and neural approaches wherever the task and scoring method support a fair comparison.

For personalized recommendations, evaluate the combined system as an additional method.

Do not claim that the neural model wins without measured evidence.

---

### 9. Evaluation protocol: define it before measuring

Do not use vague instructions such as “report Recall@10 and NDCG@10” without specifying exactly how candidates, positives, and eligible users are chosen.

Create `docs/MODEL_EVALUATION.md` before or alongside implementation. Record the precise evaluation rules and use the same protocol for every compared model.

#### A. Historical-user evaluation

Measure model quality for users who have training interactions.

Where timestamps and data distribution permit, use a temporal per-user split so earlier interactions train the model and later interactions are used for validation and final testing.

Clearly record how users with too few interactions are handled.

Fit preprocessing, global statistics, user/movie mappings, and model parameters using only information permitted in the training portion. Avoid leakage from validation and test ratings.

#### B. New-user personalization evaluation

Create a separate user-disjoint experiment.

1. Divide users into model-training users, validation-only users, and test-only users. Keep validation and test users entirely out of model training.
2. Train global item representations and model parameters using training users only.
3. For each validation or test user, divide their available interactions into:
   - **Support ratings:** the small set of 1–5 ratings shown to the temporary user-adaptation process.
   - **Held-out interactions:** ratings that remain hidden from personalization and are used only to judge its recommendations.
4. Select model/adaptation hyperparameters and any hybrid weights using validation users only.
5. Report the final results on test users only, after those decisions are fixed.

Never use held-out ratings to adapt a temporary user or select final settings.

Choose a reasonable support-set size supported by the data. Prefer testing more than one small onboarding size if feasible, such as a few ratings versus a slightly larger preference set.

If timestamp-based support/query splitting is feasible, describe how it is used. Otherwise, use a reproducible split with clear limitations.

This test must show whether onboarding ratings actually help the system recommend held-out movies for users it has never seen before.

#### C. Ranking metrics

Define Recall@10 and NDCG@10 explicitly.

For the primary ranking evaluation:
- Treat a held-out explicit rating of **4 or 5** as a positive interaction.
- Treat ratings of 1, 2, or 3 as non-positive for this chosen evaluation rule, while acknowledging that a 3 is not necessarily a strong dislike.
- Rank candidates using predicted scores.
- Remove movies already included in the user's support set or otherwise designated as previously seen under the relevant protocol.
- Use a consistent candidate pool for every model being compared.
- Define how users with no eligible positive held-out items are excluded from the metric denominator.
- Define the eligible item set using training-only information and the catalog/ID-mapping requirements.
- Exclude movies that cannot be represented by a collaborative model from the primary collaborative comparison, while separately reporting catalog coverage and fallback behavior.
- Make explicit how unrated movies are treated. Since an unrated movie is not necessarily disliked, identify it as unobserved/non-relevant under the offline ranking protocol rather than claiming it is a confirmed negative.

For every split, document:
- Positive-rating threshold.
- Eligible users and minimum support/query conditions.
- Eligible candidate movies.
- Treatment of previously seen or support-set movies.
- Treatment of items missing from the training vocabulary or unavailable in the catalog.
- Whether candidates include unobserved items.
- How users with no test positives are handled.
- Metric averaging method and number of evaluated users.

All compared ranking methods must use the same candidate pool, held-out positives, exclusions, and metric implementation.

Use suitable additional metrics:
- RMSE and MAE for explicit rating prediction.
- Recall@10 and NDCG@10 for top-10 ranking.
- Inference runtime where practical.

Do not mix rating-prediction metrics and ranking metrics as though they measure the same property.

If the sample or number of test users is small, explain that limitation instead of implying that the results prove broad real-world superiority.

#### D. Hybrid ranking and model selection

Do not choose hybrid weights using the test set.

Use validation results to choose the hybrid combination and any ranking thresholds. Freeze those settings before final test evaluation.

Document score normalization and the hybrid formula in plain English and, if useful, mathematically.

Report baseline and hybrid results under the same protocol. If hybrid ranking does not improve on a component, state this honestly and retain the simpler alternative where appropriate.

Produce a machine-readable metrics artifact and a clear evaluation report.


#### E. Experiment artifact isolation and traceability

Historical-user evaluation and user-disjoint new-user evaluation must have separate, independently identifiable experiment artifacts.

At a minimum, maintain separate artifact directories or equivalent isolated experiment namespaces, for example:

```text
artifacts/
├── historical_users/
│   ├── model_checkpoint.pt
│   ├── user_mapping.json
│   ├── item_mapping.json
│   ├── preprocessing_config.json
│   ├── split_manifest.json
│   └── metrics.json
└── new_user_personalization/
    ├── model_checkpoint.pt
    ├── user_mapping.json
    ├── item_mapping.json
    ├── preprocessing_config.json
    ├── split_manifest.json
    └── metrics.json
```

Adapt filenames and artifact formats to the implementation, but preserve the separation and traceability requirements. Keep baseline artifacts identifiable within each experiment as well.

For each experiment, save or record:

- The exact training, validation, and test split assignments.
- The model checkpoint and training configuration.
- User and movie identifier mappings.
- Preprocessing settings and relevant data version or fingerprint.
- Baseline configurations and hybrid-ranking parameters.
- Validation-selected parameters and final test metrics.
- A model/version identifier connecting the results to the exact checkpoint.

For the new-user experiment, global model training must use training users only. Users designated for validation or final testing must not contribute ratings, model updates, embedding training, preprocessing statistics, or other learned parameters during global training.

Temporary preference adaptation may use only that evaluation user's designated support ratings. Their held-out interactions must remain unavailable to the adaptation process and be used exclusively for evaluation.

Select hyperparameters and hybrid weights using validation users. Freeze those choices before evaluating test users.

Never reuse a global checkpoint trained on validation or test users for the user-disjoint experiment. Never reuse test results to choose model architecture, adaptation settings, ranking thresholds, or hybrid weights.

These restrictions concern interaction-derived learning and statistics. Existing pretrained semantic embeddings and catalog metadata may be used as documented content inputs, provided they do not encode held-out user feedback. Do not fit interaction-derived preprocessing on validation or test users.

#### F. Explicit production artifact selection

The application must load the appropriate production checkpoint and mappings explicitly. Evaluation-only checkpoints and test-user data must never enter normal application inference.

Provide a separately named production artifact bundle or namespace with an explicit configuration path. For this MVP, it may contain an explicitly promoted copy of the frozen model trained on training users only, together with its matching mappings and configuration. Record its source experiment and checkpoint fingerprint. A new deployment infrastructure or additional production retraining experiment is not required.

The application must not discover a checkpoint by selecting the newest file or falling back silently to an evaluation directory. Validate model/mapping compatibility before serving neural results. Serve the production model with only the current visitor's submitted preferences; do not load held-out user histories or split data into the inference service.

Saved evaluation metrics may be exposed read-only in the About section with their experiment and checkpoint identifiers. Keep those reports distinguishable from production inference artifacts and from private evaluation interaction data.

---

### 10. React interface

The frontend must look like a visible upgrade rather than a Streamlit layout recreated as HTML.

Use a modern cinematic visual style with:
- Consistent typography and spacing.
- Movie posters where available.
- Clear title, year, genre, and rating information.
- Responsive movie cards.
- Working search and selection controls.
- Clear navigation between recommendation modes.
- Loading, empty, partial-data, and error states.
- Accessible forms and good contrast.
- Short, useful explanations for recommendation results.

Do not fabricate movie details, posters, ratings, model scores, or performance metrics.

#### Required pages or sections

**Home / Discover:** search for movies and choose a recommendation mode.

**Movie recommendations:** select a reference title and retrieve similar films.

**Mood discovery:** enter a mood or descriptive preference.

**Movie + Mood:** combine both inputs. This must be preserved as its own supported behavior.

**Personalized discovery:** search the catalog, submit several 1–5 ratings, and receive recommendations based on the temporary user profile.

**Hybrid discovery:** combine semantic and collaborative predictions when available.

**Model evaluation / About:** show the actual baseline/model metrics, data sources, current model version, and principal limitations.

Clearly distinguish:
- Content-based recommendations.
- Neural recommendations.
- Hybrid recommendations.
- Content-based fallbacks due to missing neural coverage.

Do not represent a raw model score as a calibrated probability that the person will like a movie.

Do not add an elaborate dashboard simply to make the application look more complex.


#### Hybrid controls and exclusion feedback

Provide controls for all four supported hybrid input combinations: ratings alone, ratings plus reference movie, ratings plus mood, and ratings plus both optional inputs. Explain unavailable components and identify content-based fallbacks accurately.

Recommendation exclusions are application ranking rules, not merely offline evaluation rules. Display the backend's eligible results and any explanation that too few eligible candidates remain. Do not insert replacement cards containing excluded or fabricated movies.

Send the current user's known ratings with requests for every recommendation mode so the backend can enforce explicit-dislike exclusions consistently. localStorage may hold this lightweight state; it is not a substitute for backend validation and enforcement. The frontend must not enforce exclusions on its own.

A rating of 3 is neutral, not automatically a dislike. Previously rated items can still be excluded as already known under the personalized/hybrid discovery rules.

---

### 11. FastAPI architecture and endpoints

Organize the backend by responsibility: API routing, request/response validation, movie search, existing recommendation logic, model inference, personalization, and evaluation artifacts.

Suggested endpoints:

- `GET /api/health`
- `GET /api/movies/search?q=...`
- `GET /api/movies/{movie_id}`
- `POST /api/recommendations/by-movie`
- `POST /api/recommendations/by-mood`
- `POST /api/recommendations/by-movie-and-mood`
- `POST /api/recommendations/personalized`
- `POST /api/recommendations/hybrid`
- `GET /api/models/metrics`

Modify the route design if the existing repository supports a simpler, more consistent solution, but all five recommendation modes must have functional backend support.

Use Pydantic schemas, explicit validation, consistent errors, and deliberate local CORS configuration.

The personalized endpoint must validate the same 1–5 rating scale as the frontend. It must also handle no-rating and no-coverage cases.

The frontend must call real endpoints. Do not use hard-coded recommendations or mock metric values as substitutes for missing backend functionality.

Load model artifacts and embeddings efficiently. Do not regenerate catalog embeddings on every request or retrain models at application startup.


#### Hybrid API contract

The hybrid request schema must accept the user's 1–5 movie ratings, an optional reference movie identifier, and optional mood/preference text, with the behavior specified in Section 3. Validate missing/invalid inputs and return explicit information about coverage, active scoring components, and fallback behavior.

Every recommendation endpoint must accept the current user's rating context when available. Because preferences are stored in the browser by default, the frontend must transmit that context; do not assume the backend can read localStorage or infer a visitor's preferences from historical MovieLens users.

#### Shared recommendation exclusions

Recommendation exclusions are application ranking rules, not merely offline evaluation rules.

For all recommendation modes:

1. Exclude duplicate movie records from the final results, using a validated canonical movie identity rather than titles alone.
2. Exclude movies explicitly rated 1 or 2 by the current user from every recommendation list, including neural, semantic, and hybrid results.
3. Exclude the reference movie itself from movie-based recommendations and from movie-plus-mood recommendations unless the interface explicitly requests that movie's details rather than recommendations. Also exclude an optional hybrid reference movie from hybrid discovery results.
4. In personalized and hybrid recommendations, exclude movies the user has already rated as support inputs from the recommended results by default. Do not recommend a previously rated movie as though it were a new discovery.
5. Apply exclusions before finalizing the top-N results. If candidates are removed, retrieve or rank additional eligible candidates where possible so the list does not become unnecessarily short.
6. Apply the exclusions consistently regardless of whether a candidate was generated by the content model, matrix-factorization model, neural model, or hybrid ranker.
7. If insufficient eligible candidates remain, return fewer results and explain the limitation rather than inserting excluded or fabricated items.

Keep the distinction between explicit dislike and neutral rating: a rating of 3 is not automatically a dislike. Previously rated items may still be excluded from recommendations because the user already knows them, independently of their rating.

Implement the exclusion logic in a shared backend ranking or post-processing layer so different recommendation modes cannot bypass it accidentally. The frontend must not be responsible for enforcing these rules on its own.

Exclusions must rely only on preferences actually supplied or otherwise legitimately known for the current request. During offline evaluation, never inspect held-out ratings to identify dislikes or decide which candidates to remove; use only the designated training/support history and the declared evaluation protocol.

---

### 12. Reproducible automation and commands

Create simple local commands or scripts for:

1. Preparing and validating datasets.
2. Producing the data-mapping report.
3. Training the baseline models.
4. Training the PyTorch neural model.
5. Evaluating historical-user performance.
6. Evaluating held-out new-user personalization.
7. Selecting hybrid weights using validation data.
8. Producing final test metrics and the evaluation report.
9. Validating that checkpoints and identifier mappings are compatible.
10. Starting the FastAPI backend.
11. Starting the Vite/React frontend.

The application must use saved artifacts for inference. Training should be a deliberate command rather than a hidden startup side effect.

Make paths and settings configurable, with Windows-friendly commands documented in the README. If a useful script can run both application processes for local development, provide it alongside individual commands.

Do not add cloud schedulers, paid model services, continuous retraining, or distributed infrastructure.


#### Isolated experiment execution and production loading

Historical-user evaluation and user-disjoint new-user evaluation must have separate, independently identifiable artifact directories or equivalent namespaces, following Section 9.E. Commands must explicitly select the experiment, split manifest, configuration, and output location. Do not silently overwrite or reuse artifacts across experiments.

Each experiment must record its exact split assignments, checkpoint and training configuration, identifier mappings, preprocessing and data fingerprint, baseline settings, validation-selected adaptation/hybrid parameters, final test metrics, and checkpoint-linked version identifier.

The new-user training command must enforce that only training users contribute to global learned parameters and interaction-derived statistics. Adaptation commands must accept only support ratings; held-out interactions belong exclusively to the evaluator. Hyperparameters and hybrid weights must be fixed using validation users before test evaluation.

Add artifact validation checks that detect incompatible mappings, incorrect experiment provenance, split overlap, and prohibited checkpoint reuse. Provide an explicit command or documented configuration step to promote/select the production bundle described in Section 9.F. Normal inference must never load evaluation-only checkpoints or test-user interaction data.

---

### 13. Proposed repository organization

Adapt the existing structure rather than forcing a complete rewrite.

A possible layout:

```text
moviematch/
├── frontend/
│   ├── src/
│   │   ├── components/
│   │   ├── pages/
│   │   ├── services/
│   │   ├── types/
│   │   └── styles/
│   └── package.json
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── schemas/
│   │   ├── services/
│   │   ├── recommendation/
│   │   ├── models/
│   │   └── main.py
│   ├── tests/
│   └── requirements.txt
├── scripts/
│   ├── prepare_data.py
│   ├── train_baselines.py
│   ├── train_model.py
│   ├── evaluate_historical_users.py
│   ├── evaluate_new_users.py
│   └── validate_artifacts.py
├── data/
│   ├── raw/
│   └── processed/
├── artifacts/
├── docs/
│   ├── ARCHITECTURE.md
│   └── MODEL_EVALUATION.md
├── .gitignore
└── README.md
```

This is an example, not a requirement to create duplicate folders or relocate working modules unnecessarily.

Keep raw data, secrets, local environments, temporary files, and unnecessarily large model artifacts out of Git.

---

### 14. Scope boundaries

Do not expand this upgrade into the full future CineMind conversational agent.

Out of scope for this iteration:
- Conversational LLM or agentic tool calling.
- Voice input or output.
- Multi-turn conversational memory.
- Review scraping or review sentiment analysis.
- Streaming-service availability integration.
- PostgreSQL, pgvector, or cloud infrastructure.
- Microservices and distributed training.
- Authentication and multi-tenant accounts.
- Paid services required for core functionality.
- Unnecessary UI frameworks or extensive dashboarding.

If a feature outside scope would materially improve the project, explain its value, cost, and simpler alternatives, then ask before adding it.

Routine dependencies for the approved stack and appropriate testing are already authorized; do not ask repeatedly about them.

---

### 15. Testing requirements

Use pytest for backend tests and suitable frontend testing tools compatible with the approved React stack.

Tests must cover, as appropriate:
- Dataset schemas and ID mapping.
- Split construction and leakage prevention.
- Baseline model training.
- Neural model training and checkpoint loading.
- Historical-user evaluation.
- New-user support/query separation and adaptation.
- Hybrid weights being selected without test leakage.
- Rating validation and duplicate input handling.
- Cold-start and missing-coverage behavior.
- Existing movie-based, mood-based, and combined movie-and-mood functionality.
- API validation and error handling.
- Frontend integration with actual backend responses.


#### Mandatory amendment verification

Add automated tests verifying that:

- Hybrid mode accepts ratings alone, ratings plus reference movie, ratings plus mood, and all three inputs.
- With neither optional reference input supplied, positive ratings contribute favorable semantic signals, negative ratings contribute penalties, and neutral ratings do not create directional semantic preferences.
- Positive-only, negative-only, neutral-only, no-rating, and no-neural-coverage cases produce the documented behavior without fabricated signals.
- Historical-user and new-user experiments use isolated checkpoints, mappings, split manifests, and metrics.
- Validation/test users do not contribute to global training or interaction-derived preprocessing in the new-user experiment.
- Temporary adaptation sees support ratings only, and production loading uses explicitly selected compatible artifacts without test-user data.
- Explicitly disliked movies never appear in recommendations across all modes.
- Duplicate movies never appear twice.
- The reference movie is excluded in the appropriate modes.
- Rated support movies are not returned as new personalized/hybrid recommendations.
- Exclusions hold after neural and content-based results are combined and when fallbacks are used.
- Candidate retrieval replenishes eligible results where possible without reintroducing excluded movies.
- The system returns a clear, honest response when too few eligible candidates remain.
- Rating context reaches the backend from every frontend recommendation flow, and exclusions are enforced by the shared backend layer.

Use controlled fixtures for automated behavior tests, clearly separated from real training and evaluation data. Such fixtures must never be presented as real user histories, movie data, or measured ML results. Every test that cannot run remains marked **UNVERIFIED**.

Prefer meaningful automated checks over large volumes of shallow tests.

If a test cannot run because a dependency, environment, network resource, or other requirement is unavailable, record it as **UNVERIFIED**, explain why, and provide the command needed to run it later.

An unverified test does not count as passing.

If a required feature is blocked or only partially implemented, report the project as **PARTIALLY COMPLETE**. Do not claim that it is done merely because the available tests pass.

---

### 16. Documentation and deliverables

Provide:

**README.md**
- Original project description.
- What changed in the upgrade.
- Architecture and technology stack.
- Explanation of semantic recommendations, collaborative filtering, matrix factorization, neural recommendation, and hybrid ranking in understandable language.
- Dataset sources, attribution, limitations, and setup.
- Windows-friendly installation and startup instructions.
- Commands for data preparation, model training, evaluation, and inference.
- Actual baseline and model results.
- Screenshots of the working React application.
- Known limitations and possible future improvements.

**docs/ARCHITECTURE.md**
- Application architecture.
- Request lifecycle from React to FastAPI and the model.
- Data-processing and model-artifact flow.
- Major modules and their responsibilities.

**docs/MODEL_EVALUATION.md**
- Evaluation questions and hypotheses.
- Dataset and mapping coverage.
- Training, validation, and test construction.
- Historical-user results.
- New-user personalization results.
- Ranking metric definitions and candidate-pool rules.
- Baseline and hybrid comparisons.
- Limitations and reproducibility instructions.

Store actual evaluation metrics in a machine-readable file. Do not invent or hard-code impressive results.

The project must be understandable to a reviewer who has not read the source code.

---

### 17. Implementation rules

Explain unfamiliar technical terms in plain English. Do not assume I understand every recommendation-system concept.

Before implementing a major ML component, briefly explain what it does, why it is needed, and how we will measure whether it works.

Use code that is modular, readable, reproducible, and testable. Avoid unnecessary abstractions and unexplained complexity.

Do not silently change the agreed scope, replace actual data with fabricated examples, or conceal failed experiments.

Do not start by rewriting the whole repository or building mock screens.

Work through the following order:
1. Inspect the repository and data.
2. Validate the feasibility of the interaction-data mapping.
3. Define the evaluation protocol.
4. Build the baselines and train the new model.
5. Evaluate historical-user and new-user performance separately.
6. Integrate the model and existing logic into FastAPI.
7. Build the React frontend.
8. Run integration tests and document results.

If an actual technical limitation prevents a core feature from working, report it as a blocker and stop short of claiming completion.

---

### 18. Definition of done

The project can be marked **COMPLETE** only when:

- The React frontend replaces Streamlit as the primary interface.
- The React application communicates with the real FastAPI backend.
- The original movie-based, mood-based, combined movie-and-mood, and rating-aware functionality is preserved or its changes are explicitly documented.
- A genuine PyTorch model has been trained on validated user–movie interactions.
- A regularized matrix-factorization baseline and a simple rating/popularity baseline have been evaluated.
- The existing content-based recommender remains available for comparison and fallback.
- Historical-user and unseen-user personalization evaluations are conducted separately.
- The new-user evaluation uses support ratings for adaptation and completely separate held-out interactions for evaluation.
- The evaluation protocol explicitly documents positive ratings, candidate eligibility, exclusions, unseen items, mapping coverage, and metric calculations.
- All compared methods use consistent evaluation rules.
- Hybrid weights are chosen on validation data, and the test set is used only for final reporting.
- Saved model artifacts can be loaded for inference without retraining.
- New-user inputs consistently use the 1–5 rating scale.
- Zero-preference, invalid-rating, and missing-neural-coverage cases are handled transparently.
- The React application correctly distinguishes neural predictions from content-based fallbacks.
- The data-preparation and model-training pipelines are reproducible.
- Required automated tests pass, or any unavailable test is clearly marked unverified and prevents a full-completion claim.
- No required feature remains blocked or partially implemented.
- The README and evaluation reports contain actual results and accurate limitations.
- No fabricated metrics, movie data, user history, or recommendation scores are presented as real.
- The application runs locally without a GPU or paid inference service.


- Hybrid mode supports ratings alone and optional reference-movie and mood inputs in every specified combination.
- A semantic preference profile uses positive and negative ratings when neither optional reference input is supplied, with neutral ratings handled explicitly.
- Historical-user and user-disjoint experiments have isolated checkpoints, mappings, split manifests, configurations, and metrics with traceable versions.
- No validation or test user contaminates global training or interaction-derived preprocessing in the new-user experiment.
- The application explicitly loads a compatible production artifact bundle without evaluation-only checkpoints or test-user interaction data.
- The application excludes explicitly disliked movies, duplicates, reference movies where appropriate, and previously rated support movies according to Section 11.
- All recommendation modes transmit available user rating context and enforce exclusions in the shared backend layer.
- Automated tests verify these behaviors, and every test that cannot run remains marked **UNVERIFIED**, preventing a full-completion claim.

If any required feature remains incomplete, the final status must be **PARTIALLY COMPLETE**, with the unfinished feature and blocker identified clearly.

### Immediate first action

Start by auditing my existing repository and datasets. Report the current implementation, reusable functionality, data schemas, ID-mapping feasibility, dependency compatibility, and the planned evaluation protocol.

Do not modify or delete working code until its purpose is understood. Begin implementation only after identifying a technically sound route from the existing movie catalog and user–movie interactions to a trainable, measurable neural recommender.