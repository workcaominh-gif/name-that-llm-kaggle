# PROBES insights

CV: 5-fold StratifiedGroupKFold by prompt_id, 2,699 passages, 18 classes (chance 0.056). Probe features = logit of each classifier's label probabilities.

- Best single classifier: **roberta-base-go_emotions** balanced acc 0.110 (lab-level 0.243, within-family 0.308).
- All probes together: LR 0.185, LightGBM 0.176.
- EDA stack (word+char+style, reproduced from cached OOF): 0.369. Best stack with probes: **+ raw probe logits (PCA-free, C=0.05) = 0.386** (gain +0.017).
- Best sibling-pair accuracy by any single probe (chance 0.5, SE about 0.03): gpt5.6 luna v sol: 0.57 (albert-base-v2_mbti-classification); gpt5.6 luna v terra: 0.58 (bert-base-cased-cefr); gpt5.6 sol v terra: 0.55 (emotion-english-distilroberta-base); gem 3.6 v 3.7: 0.59 (roberta-base-CoLA); gem 3.6 v 3.8: 0.60 (roberta-base-CoLA); gem 3.7 v 3.8: 0.56 (bert-base-personality); glm-5.3 v flash: 0.56 (emotion-english-distilroberta-base); opus 4-6 v 4-8: 0.62 (roberta-base-CoLA); GLM v Claude: 0.55 (mdebertav3-subjectivity-english)

## Most distinguishing (classifier, label) combos, ANOVA F over 18 models on prompt-centred probs

- roberta-base-CoLA / grammatical: F=60.7; highest gem-3.6-flash (0.839), lowest kimi-k3 (0.604), overall mean 0.728
- roberta-base-CoLA / ungrammatical: F=60.7; highest kimi-k3 (0.396), lowest gem-3.6-flash (0.161), overall mean 0.272
- bert-base-multilingual-uncased-sentiment / 3 stars: F=50.4; highest gpt-6-astra (0.161), lowest gem-3.6-flash (0.068), overall mean 0.113
- roberta-base-formality-ranker / formal: F=42.6; highest gem-3.7-flash (0.849), lowest cl-opus-5 (0.701), overall mean 0.773
- roberta-base-formality-ranker / informal: F=42.6; highest cl-opus-5 (0.299), lowest gem-3.7-flash (0.151), overall mean 0.227
- bert-base-multilingual-uncased-sentiment / 5 stars: F=42.3; highest gem-3.6-flash (0.436), lowest cl-opus-5 (0.197), overall mean 0.308
- mdebertav3-subjectivity-english / objective: F=30.1; highest gpt5.6-luna (0.380), lowest gem-3.1-pro (0.256), overall mean 0.331
- mdebertav3-subjectivity-english / subjective: F=30.1; highest gem-3.1-pro (0.744), lowest gpt5.6-luna (0.620), overall mean 0.669
- bert-base-personality / extraversion: F=25.0; highest gem-3.7-flash (0.520), lowest cl-opus-5 (0.486), overall mean 0.501
- roberta-base-go_emotions / neutral: F=24.3; highest cl-opus-5 (0.801), lowest gem-3.1-pro (0.614), overall mean 0.721
- bert-base-multilingual-uncased-sentiment / 2 stars: F=23.2; highest cl-opus-5 (0.248), lowest gem-3.6-flash (0.120), overall mean 0.175
- bert-base-cased-cefr / B2: F=21.1; highest gpt-6-astra (0.416), lowest gem-3.8-flash (0.132), overall mean 0.299
- bert-base-cased-cefr / C1: F=19.2; highest gem-3.7-flash (0.771), lowest gpt-6-astra (0.430), overall mean 0.609
- bert-base-multilingual-uncased-sentiment / 4 stars: F=18.2; highest gpt5.6-luna (0.292), lowest cl-opus-5 (0.178), overall mean 0.237
- distilbert-base-uncased-finetuned-sst-2-english / POSITIVE: F=18.1; highest gem-3.7-flash (0.682), lowest cl-opus-5 (0.221), overall mean 0.517
- distilbert-base-uncased-finetuned-sst-2-english / NEGATIVE: F=18.1; highest cl-opus-5 (0.779), lowest gem-3.7-flash (0.318), overall mean 0.483
- twitter-roberta-base-sentiment-latest / neutral: F=15.9; highest gpt5.6-terra (0.667), lowest gem-3.1-pro (0.541), overall mean 0.614
- bert-base-multilingual-uncased-sentiment / 1 star: F=15.4; highest cl-opus-5 (0.243), lowest gpt5.6-luna (0.119), overall mean 0.167
- polite-guard / polite: F=13.0; highest gem-3.6-flash (0.795), lowest cl-opus-5 (0.499), overall mean 0.668
- bert-base-personality / agreeableness: F=12.1; highest gpt-6-astra (0.486), lowest gem-3.8-flash (0.461), overall mean 0.476
- bert-base-cased-cefr / C2: F=12.1; highest gem-3.8-flash (0.089), lowest gpt-5.5 (0.006), overall mean 0.026
- twitter-roberta-base-irony / non_irony: F=12.0; highest cl-opus-5 (0.922), lowest gem-3.8-flash (0.847), overall mean 0.885
- twitter-roberta-base-irony / irony: F=12.0; highest gem-3.8-flash (0.153), lowest cl-opus-5 (0.078), overall mean 0.115
- roberta-base-go_emotions / approval: F=11.5; highest gem-3.1-pro (0.142), lowest cl-opus-5 (0.081), overall mean 0.114
- polite-guard / impolite: F=11.2; highest cl-opus-5 (0.405), lowest gem-3.7-flash (0.159), overall mean 0.245

## Stacking with EDA features

| name                                  |     ba |    lab |   within |
|:--------------------------------------|-------:|-------:|---------:|
| EDA stack (word+char+style)           | 0.3686 | 0.6075 |   0.466  |
| EDA char+style                        | 0.3689 | 0.614  |   0.4694 |
| char only OOF                         | 0.3082 | 0.5235 |   0.4331 |
| + ALL-probe LR OOF scores             | 0.3708 | 0.6019 |   0.4694 |
| + ALL-probe LightGBM OOF scores       | 0.3726 | 0.6056 |   0.4706 |
| + raw probe logits (PCA-free, C=0.05) | 0.3856 | 0.6129 |   0.4835 |
| + top-3 single-probe OOF scores       | 0.3649 | 0.5932 |   0.4639 |
| + all per-probe OOF scores            | 0.3667 | 0.6006 |   0.4669 |

## Sibling pairs: EDA stack vs stack+probes (binary balanced acc from stacked 18-way scores)

| pair                |   EDA stack |   +probes |
|:--------------------|------------:|----------:|
| gpt5.6 luna v sol   |       0.627 |     0.623 |
| gpt5.6 luna v terra |       0.61  |     0.637 |
| gpt5.6 sol v terra  |       0.607 |     0.59  |
| gem 3.6 v 3.7       |       0.603 |     0.573 |
| gem 3.6 v 3.8       |       0.637 |     0.66  |
| gem 3.7 v 3.8       |       0.533 |     0.5   |
| glm-5.3 v flash     |       0.487 |     0.497 |
| opus 4-6 v 4-8      |       0.707 |     0.73  |

## Per classifier

| name                                            |   nfeat |    ba |   lab |   within |   pair_mean |   P:gpt5.6 luna v sol |   P:gpt5.6 luna v terra |   P:gpt5.6 sol v terra |   P:gem 3.6 v 3.7 |   P:gem 3.6 v 3.8 |   P:gem 3.7 v 3.8 |   P:glm-5.3 v flash |   P:opus 4-6 v 4-8 |   P:GLM v Claude |   T:gpt5.6 trio |   T:gemini flash trio |
|:------------------------------------------------|--------:|------:|------:|---------:|------------:|----------------------:|------------------------:|-----------------------:|------------------:|------------------:|------------------:|--------------------:|-------------------:|-----------------:|----------------:|----------------------:|
| roberta-base-go_emotions                        |      28 | 0.11  | 0.243 |    0.308 |       0.542 |                 0.533 |                   0.55  |                  0.527 |             0.53  |             0.57  |             0.5   |               0.553 |              0.57  |            0.478 |           0.36  |                 0.353 |
| albert-base-v2_mbti-classification              |      16 | 0.108 | 0.284 |    0.293 |       0.532 |                 0.573 |                   0.543 |                  0.503 |             0.487 |             0.547 |             0.547 |               0.533 |              0.523 |            0.537 |           0.358 |                 0.344 |
| roberta-base-CoLA                               |       2 | 0.106 | 0.287 |    0.301 |       0.553 |                 0.553 |                   0.57  |                  0.493 |             0.59  |             0.597 |             0.523 |               0.48  |              0.617 |            0.507 |           0.376 |                 0.409 |
| bert-base-multilingual-uncased-sentiment        |       5 | 0.101 | 0.261 |    0.293 |       0.52  |                 0.567 |                   0.51  |                  0.537 |             0.483 |             0.51  |             0.48  |               0.527 |              0.547 |            0.501 |           0.362 |                 0.338 |
| bert-base-personality                           |       5 | 0.094 | 0.237 |    0.298 |       0.531 |                 0.527 |                   0.523 |                  0.483 |             0.533 |             0.567 |             0.563 |               0.543 |              0.51  |            0.453 |           0.331 |                 0.373 |
| twitter-roberta-base-emotion-multilabel-latest  |      11 | 0.091 | 0.213 |    0.294 |       0.527 |                 0.547 |                   0.497 |                  0.503 |             0.543 |             0.577 |             0.493 |               0.533 |              0.523 |            0.494 |           0.364 |                 0.38  |
| toxic-bert                                      |       6 | 0.089 | 0.199 |    0.294 |       0.52  |                 0.567 |                   0.487 |                  0.533 |             0.497 |             0.487 |             0.523 |               0.523 |              0.543 |            0.474 |           0.349 |                 0.342 |
| polite-guard                                    |       4 | 0.089 | 0.243 |    0.271 |       0.527 |                 0.553 |                   0.52  |                  0.513 |             0.537 |             0.497 |             0.527 |               0.507 |              0.563 |            0.538 |           0.347 |                 0.336 |
| emotion-english-distilroberta-base              |       7 | 0.087 | 0.208 |    0.296 |       0.546 |                 0.557 |                   0.527 |                  0.553 |             0.547 |             0.56  |             0.53  |               0.563 |              0.533 |            0.519 |           0.384 |                 0.373 |
| bert-base-cased-cefr                            |       6 | 0.084 | 0.245 |    0.288 |       0.527 |                 0.507 |                   0.577 |                  0.507 |             0.53  |             0.523 |             0.477 |               0.56  |              0.537 |            0.524 |           0.34  |                 0.322 |
| tweet-topic-21-multi                            |      19 | 0.081 | 0.209 |    0.282 |       0.535 |                 0.517 |                   0.543 |                  0.54  |             0.537 |             0.57  |             0.53  |               0.51  |              0.533 |            0.519 |           0.342 |                 0.358 |
| distilbert-base-uncased-finetuned-sst-2-english |       2 | 0.081 | 0.203 |    0.274 |       0.51  |                 0.547 |                   0.503 |                  0.543 |             0.51  |             0.527 |             0.49  |               0.453 |              0.503 |            0.497 |           0.369 |                 0.338 |
| twitter-roberta-base-sentiment-latest           |       3 | 0.08  | 0.201 |    0.27  |       0.519 |                 0.517 |                   0.517 |                  0.533 |             0.507 |             0.503 |             0.52  |               0.553 |              0.5   |            0.496 |           0.353 |                 0.353 |
| twitter-roberta-base-irony                      |       2 | 0.077 | 0.205 |    0.256 |       0.5   |                 0.53  |                   0.533 |                  0.477 |             0.463 |             0.463 |             0.503 |               0.467 |              0.563 |            0.503 |           0.347 |                 0.3   |
| roberta-base-formality-ranker                   |       2 | 0.076 | 0.191 |    0.287 |       0.519 |                 0.533 |                   0.507 |                  0.483 |             0.53  |             0.52  |             0.54  |               0.513 |              0.527 |            0.515 |           0.342 |                 0.371 |
| chatgpt-detector-roberta                        |       2 | 0.075 | 0.201 |    0.279 |       0.517 |                 0.507 |                   0.46  |                  0.517 |             0.567 |             0.573 |             0.473 |               0.503 |              0.533 |            0.466 |           0.329 |                 0.367 |
| mdebertav3-subjectivity-english                 |       2 | 0.072 | 0.212 |    0.264 |       0.515 |                 0.517 |                   0.517 |                  0.497 |             0.523 |             0.5   |             0.53  |               0.503 |              0.533 |            0.546 |           0.34  |                 0.347 |
| roberta-base_topic_classification_nyt_news      |       8 | 0.07  | 0.198 |    0.274 |       0.504 |                 0.513 |                   0.497 |                  0.46  |             0.46  |             0.547 |             0.503 |               0.493 |              0.557 |            0.541 |           0.307 |                 0.351 |
| twitter-roberta-base-hate-latest                |       2 | 0.067 | 0.182 |    0.264 |       0.508 |                 0.55  |                   0.51  |                  0.523 |             0.49  |             0.513 |             0.497 |               0.49  |              0.487 |            0.508 |           0.36  |                 0.338 |
| roberta-base-openai-detector                    |       2 | 0.066 | 0.207 |    0.258 |       0.509 |                 0.47  |                   0.53  |                  0.543 |             0.503 |             0.523 |             0.517 |               0.507 |              0.477 |            0.488 |           0.353 |                 0.353 |