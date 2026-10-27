# LoRA vs Prompting for Structured Extraction from Vehicle Safety Complaints

[![CI](https://github.com/ChetanYarlagadda/llm-lora-complaint-extraction/actions/workflows/ci.yml/badge.svg)](https://github.com/ChetanYarlagadda/llm-lora-complaint-extraction/actions/workflows/ci.yml)

**Can a 0.5B-parameter model, LoRA-tuned on 1,500 complaints, turn NHTSA vehicle complaint narratives into a validated
JSON record as well as 3-4B local LLMs prompted with the schema, and how much of what looks like model error is really
noise in the "free" labels?** This project compares nine extraction systems on the same 100 test complaints, scores them
against the structured fields the filers entered and against reference labels read from the narratives, and splits
every disagreement into label noise and model error.

It mirrors document-intelligence work on customer text: a safety or quality team receives free-text complaints and
needs the same few fields from each one (which component failed, was there a crash, a fire, injuries, deaths) to route,
count and trend them. NHTSA complaints come with a narrative *and* the filer's own answers to those questions, so
supervision is free. The question is how good that free supervision is, and whether a small fine-tuned model can stand
in for a bigger prompted one.

```json
{"components": ["SERVICE BRAKES"], "crash": true, "fire": false, "injured": 1, "deaths": 0}
```

![Field-level F1 of every system against the NHTSA fields](reports/figures/01_scorecard.png)

## Key findings

| Question | Result (100 test complaints) | Validation |
|---|---|---|
| Mean F1 over the five fields, scored against the NHTSA fields | **LoRA Qwen2.5-0.5B 0.750** (95% CI 0.66-0.81), qwen3:4b zero-shot 0.782 (0.70-0.84), llama3.2:3b few-shot 0.746, TF-IDF on 72k labels 0.726, same 0.5B model prompted 0.403 | paired bootstrap: LoRA - qwen3:4b = -0.03 (CI -0.10 to +0.02), Holm p = 1.0 |
| Whole record exactly right | **LoRA 0.35**, qwen3:4b zero-shot 0.32, TF-IDF 72k 0.29, llama3.2:3b 0.25, DistilBERT 0.21 | LoRA beats TF-IDF on the same 1.5k labels (+0.12, Holm p = 0.024) and DistilBERT (+0.14, p < 0.001) |
| How clean are the free labels? | crash, fire, injury, death fields match the narrative in 96, 99, 92, 97 of 100 complaints; component lists in **42** | reference spot-check, single annotator, criteria below |
| How much "error" is label noise? | of LoRA's disagreements with the NHTSA flags, **15 of 22** are cases where the model matches the narrative and the field does not; on component families 67 of 144 | same reference labels |
| Valid JSON | 100/100 for every system; the constrained decoder overrode the fine-tuned model **0 times in 3,849 steps**, the base model 204 times in 4,372 | Pydantic validation of every reply |
| Latency per complaint (laptop RTX 4050) | LoRA 1.01 s (Hugging Face, batch 1; 0.12 s in batches of 16), qwen3:4b 1.03 s (Ollama), TF-IDF 2 ms (CPU) | median over timed single requests |

1. **LoRA turns a weak 0.5B model into a competitive one.** Prompted zero-shot with the schema and the component list
   (and constrained to valid JSON), Qwen2.5-0.5B-Instruct scores 0.40. One epoch of LoRA on 1,500 complaints (188
   steps, 116 s, 8.8M trainable parameters) lifts it to 0.75 (+0.35, CI +0.25 to +0.44), level with llama3.2:3b few-shot
   (0.75) and within 0.03 of qwen3:4b (no significant difference), with the highest exact-match rate of all systems.
2. **The free labels are clean for the flags and noisy for the components.** Against reference labels read from the
   narratives, the NHTSA crash, fire, injury and death fields agree in 92-99% of complaints. The component field does
   not: filers list 1.63 families per complaint against 1.29 that the narrative supports, 70 of their family choices
   have no support in the narrative, and 36 families the narrative describes are missing. Read as a prediction of the
   reference labels, the NHTSA component field itself scores F1 0.64.
3. **A large share of the measured error is label noise.** For qwen3:4b zero-shot and the LoRA model, about two in
   three disagreements with the NHTSA flags are complaints where the model agrees with the narrative (16 of 21 and 15
   of 22): a "crash" for a complaint about waiting for a recall part, a "fire" where the narrative only reports smoke,
   deaths entered for complaints that describe an injury. Of the 16 flag decisions where the NHTSA field and the
   reference disagree, LoRA sides with the narrative on 15, although it was trained only on NHTSA fields. Across all
   122 disputed decisions, a majority of the nine systems sides with the reference label on 94.
4. **Scored against the narrative, the ranking changes.** Every LLM gains when scored against the reference labels;
   qwen3:4b zero-shot leads with 0.92 and now beats LoRA (0.85; -0.07, Holm p = 0.006), mainly on components (0.73 vs
   0.61). LoRA learned the filers' component habits (1.67 families per complaint, like the filers' 1.63); the prompted
   models follow the written field definitions, which are also the reference criteria (see limitations).
5. **More free labels help the cheap model most on components.** TF-IDF + logistic regression on all 72,235
   de-duplicated 2025 complaints has the best component F1 against the NHTSA fields (0.64 vs 0.56 for LoRA; Holm p =
   0.18) and answers in 2 ms on a CPU, but it is weaker on the rare flags (deaths F1 0.40 vs 0.67). On the same 1,500
   labels as LoRA, TF-IDF and DistilBERT score 0.68 and 0.66.

## Results

### How clean is the free supervision?

![Agreement of the NHTSA fields with the reference labels](reports/figures/02_label_quality.png)

The 100 test complaints were given reference labels from the narrative text alone, before any model output or NHTSA
field of these complaints was looked at ([`label_quality.csv`](reports/results/label_quality.csv)):

| Field | Complaints where NHTSA = reference | NHTSA yes, narrative no | Narrative yes, NHTSA no | NHTSA field as a prediction: P / R / F1 |
|---|---:|---:|---:|---|
| Components (whole family set) | 42 | 70 families | 36 families | 0.57 / 0.72 / 0.64 |
| Crash | 96 | 3 | 1 | 0.90 / 0.97 / 0.93 |
| Fire | 99 | 1 | 0 | 0.92 / 1.00 / 0.96 |
| Any injury | 92 | 7 | 1 | 0.67 / 0.93 / 0.78 |
| Any death | 97 | 3 | 0 | 0.625 / 1.00 / 0.77 |

The flag disagreements are mostly one-sided: the filer ticked *yes* for something the narrative does not report.
Two of the seven injury cases are definitional (the narrative reports deaths only; the reference counts surviving
injured people, the filer apparently counted the dead as injured too); one filer entered two injuries for a complaint
whose only casualty was a dog that the vet found unhurt. 35 of the 100 complaints have at least one field whose
reference label was a judgement call (27 of them the component list); restricted to the confident labels, component
agreement rises to 40 of 73 complaints (F1 0.72).

### Label noise or model error?

![Disagreements with the NHTSA fields split into label noise and model error](reports/figures/03_noise_vs_error.png)

Each record is broken into 24 yes/no decisions (20 component families and the crash, fire, any-injury and any-death
flags). Wherever a system disagrees with the NHTSA field, the reference label decides: if the system agrees with the
narrative, the disagreement is **label noise**; if the NHTSA field agrees with the narrative, it is **model error**
([`noise_vs_error_summary.csv`](reports/results/noise_vs_error_summary.csv)).

| System | Flags: model error + label noise | Components: model error + label noise |
|---|---:|---:|
| qwen3:4b zero-shot | 5 + 16 (76% noise) | 52 + 82 (61%) |
| qwen3:4b few-shot | 7 + 14 (67%) | 72 + 80 (53%) |
| Qwen2.5-0.5B + LoRA | 7 + 15 (68%) | 77 + 67 (47%) |
| llama3.2:3b few-shot | 22 + 11 (33%) | 48 + 81 (63%) |
| TF-IDF + LR, all 2025 labels | 14 + 10 (42%) | 56 + 59 (51%) |
| DistilBERT, 1.5k labels | 43 + 9 (17%) | 107 + 63 (37%) |

All of LoRA's disagreements with the NHTSA fields, with the reference note for each complaint, are in
[`error_examples.csv`](reports/results/error_examples.csv); every decision where the NHTSA field and the reference
disagree, with the systems that side with each, is in [`disputed_labels.csv`](reports/results/disputed_labels.csv).
LoRA's seven real flag errors are mostly about counting people: it misses the injuries in four complaints the
reference marks as borderline or clear (pain from a braking event, ringing ears after an airbag deployment), misses
two deaths in a four-occupant crash, adds an injury to a head-on crash that killed both drivers, and misses a crash
that a long corrosion complaint mentions in its last sentence.

### Scored against the narrative instead

![Mean F1 and exact match against the NHTSA fields and against the reference labels](reports/figures/04_two_label_sets.png)

| System | Mean field F1 vs NHTSA | vs reference | Exact match vs NHTSA | vs reference |
|---|---:|---:|---:|---:|
| qwen3:4b zero-shot | 0.782 | **0.920** | 0.32 | **0.49** |
| qwen3:4b few-shot | 0.781 | 0.895 | 0.26 | 0.35 |
| Qwen2.5-0.5B + LoRA, constrained | 0.750 | 0.853 | **0.35** | 0.43 |
| llama3.2:3b few-shot | 0.746 | 0.822 | 0.25 | 0.39 |
| TF-IDF + LR, all 2025 labels | 0.726 | 0.759 | 0.29 | 0.35 |
| Keyword rules | 0.684 | 0.770 | 0.21 | 0.36 |
| TF-IDF + LR, 1.5k labels | 0.679 | 0.726 | 0.23 | 0.34 |
| DistilBERT, 1.5k labels | 0.657 | 0.640 | 0.21 | 0.24 |
| Qwen2.5-0.5B zero-shot, constrained | 0.403 | 0.386 | 0.01 | 0.01 |

<sub>All rows with 95% bootstrap intervals: [`scores.csv`](reports/results/scores.csv). Paired differences against the
LoRA model with Holm correction per metric and label set: [`comparisons.csv`](reports/results/comparisons.csv).
Free (unconstrained) decoding of the LoRA model gives identical records and is listed there separately.</sub>

The gap between the two columns is the label noise each system "pays" when scored against the NHTSA fields. It is
largest for the prompted models and small for the classifiers, which learn the NHTSA fields' habits directly. With
the narrative as the target, qwen3:4b zero-shot is ahead of the LoRA model on mean field F1 (-0.067, CI -0.144 to
-0.021, Holm p = 0.006) and component F1 (-0.124, Holm p = 0.007); the exact-match difference is not significant.
Few-shot examples did not help qwen3:4b: the four examples carry NHTSA labels, and with them the model lists more
component families (1.87 per complaint vs 1.55 zero-shot), as the filers do.

### Per component family

![Component F1 per family for five systems](reports/figures/06_per_family.png)

UNKNOWN OR OTHER separates the trained classifiers from the LLMs: filers chose it for 13 test complaints, most of
which name a part (the reference uses it for 5). TF-IDF and DistilBERT, which learn when filers pick it, reach F1
0.38-0.47 against the NHTSA fields; the LLMs, including the LoRA model, 0.09-0.19. Besides that family, the LoRA model
is weakest on vehicle speed control (0.17), lane departure (0.25) and forward collision avoidance (0.30). Each family
has 3-24 test complaints, so these per-family numbers are rough ([`per_family.csv`](reports/results/per_family.csv)).

### Valid JSON, constrained decoding and latency

![Latency per complaint and quality against latency](reports/figures/05_latency.png)

Every system returned 100 valid records ([`validity.csv`](reports/results/validity.csv)): the classifiers and rules
build the record in code, the Ollama models decode under a JSON schema, and the Hugging Face models decode under a
token-level grammar. After fine-tuning, the grammar is not needed: free greedy decoding of the LoRA model is valid
100/100 and the constrained decoder never overrode it (0 of 3,849 steps). For the base model, prompted with the
same instructions as the Ollama models, the constraint replaced the model's top token in 204 of 4,372 steps (4.7%).

The constrained decoder was checked against free decoding: a first version broke exact ties between bf16 logits
(e.g. `",` and `"],` with the same score) differently from greedy argmax and changed 11 of 100 LoRA records; ranking
candidates like argmax (lower token id first among equal scores) made constrained and free decoding identical. The
reported runs use the fixed decoder; a unit test covers the tie case.

LoRA (Hugging Face `generate`, batch 1, eager PyTorch) and qwen3:4b (Ollama's llama.cpp runtime, 8x the parameters)
both need about one second per complaint (median 1.01 s and 1.03 s, [`latency.csv`](reports/results/latency.csv)), so
the serving stack matters as much as the model size here; batched in groups of 16, the LoRA model processes the 100
test complaints in 12 s. The classifiers answer in 2-6 ms.

### LoRA training

![LoRA training loss](reports/figures/07_lora_training.png)

One epoch over 1,500 complaints (340,644 tokens) took 116 s; the loss on answer tokens falls from 1.27 to below 0.2
within 25 steps ([`lora_training.csv`](reports/results/lora_training.csv)). In a first smoke run without activation
checkpointing, a batch of eight needed about 9 GB, spilled into shared memory on the 6 GB laptop GPU and ran about ten
times slower; with checkpointing the peak was 2.0 GB and a step took 0.6 s.

## Data

| | |
|---|---|
| Source | NHTSA Office of Defects Investigation, `COMPLAINTS_RECEIVED_2025-2026.zip` from [static.nhtsa.gov/odi/ffdd/cmpl](https://static.nhtsa.gov/odi/ffdd/cmpl/), file dated 2026-10-09 (sha256 in [`run_metadata.json`](reports/results/run_metadata.json)) |
| Coverage | 135,048 vehicle complaints (product type `V`) received 2025-01-01 to 2026-10-07; median narrative 553 characters |
| Fields used | narrative (`CDESCR`, the input), component descriptions (`COMPDESC`, up to three per complaint), `CRASH`, `FIRE`, `INJURED`, `DEATHS`; city, VIN, dealer and operator fields are never read |
| License | U.S. government work, public domain; narratives are published by NHTSA with personal details redacted (`[XXX]`) |
| Reference labels | [`data/reference/reference_labels.csv`](data/reference/reference_labels.csv): 100 test complaints, criteria below |

**Target record.** NHTSA's top-level component names are merged into 20 families (e.g. `SERVICE BRAKES, HYDRAULIC`
and `PARKING BRAKE` -> `SERVICE BRAKES`; `ENGINE AND ENGINE COOLING` -> `ENGINE`; blind-spot detection stays under
`LANE DEPARTURE` as in NHTSA's taxonomy; child-seat, equipment and other rare components -> `UNKNOWN OR OTHER`;
`extractlab/schema.py`). The record holds up to three families, two booleans and two counts.

**Splits.** Complaints are split by the date NHTSA received them: training sample from 2025, validation from January to
March 2026, test from April to September 2026. Narratives shorter than 30 characters are dropped and exact duplicate
narratives are kept only in their earliest complaint, so no test narrative occurs in the training period. Because
crashes, fires, injuries and deaths are rare (3.7%, 1.4%, 2.3% and 0.05% of complaints), each sample is enriched by
stratified sampling in hash order of the complaint id:

| Sample | Complaints | Crash | Fire | Any injury | Any death |
|---|---:|---:|---:|---:|---:|
| All vehicle complaints | 135,048 | 3.7% | 1.4% | 2.3% | 0.05% |
| Training (2025) | 1,500 | 19.1% | 8.9% | 12.3% | 2.3% |
| Validation (Jan-Mar 2026) | 400 | 23.8% | 10.2% | 14.8% | 1.5% |
| Test (Apr-Sep 2026) | 100 | 31% | 12% | 21% | 8% |

<sub>[`data_summary.csv`](reports/results/data_summary.csv); the test complaints with their NHTSA fields, reference
labels and the stratum each was drawn for are in [`test_items.csv`](reports/results/test_items.csv) (ids only, no
narrative text).</sub>

## Method

### Systems

| System | What it is |
|---|---|
| Keyword rules | crash / fire / injury / death keywords outside hypothetical or negated phrases; up to three families by keyword hits |
| TF-IDF + LR | word 1-2-gram TF-IDF, one-vs-rest class-balanced logistic regression over 24 labels, per-label thresholds tuned on validation; trained on the 1,500-complaint sample and, separately, on all 72,235 de-duplicated 2025 complaints |
| DistilBERT | `distilbert-base-uncased`, 24-way sigmoid head, 3 epochs, encoder learning rate 1e-4 and head 1e-3, max 512 tokens, fp16, epoch and thresholds chosen on validation |
| Qwen2.5-0.5B zero-shot | `Qwen/Qwen2.5-0.5B-Instruct` with the instruction prompt below, greedy, grammar-constrained |
| Qwen2.5-0.5B + LoRA | the same model fine-tuned with LoRA (below), one-sentence prompt, greedy, grammar-constrained (and free) |
| qwen3:4b zero-shot / few-shot | Ollama, `think: false`, JSON-schema `format`, temperature 0, seed 0 |
| llama3.2:3b few-shot | Ollama, JSON-schema `format`, temperature 0, seed 0 |

The prompted models get a system prompt with the field definitions and the 20 families with short glosses
(`extractlab/prompts.py`); few-shot adds four short training complaints with their NHTSA records (a crash with an
injury, a fire, a multi-component and a single-component complaint, picked by rule).

### LoRA fine-tuning

PEFT LoRA (r = 16, alpha = 32, dropout 0.05) on every attention and MLP projection of Qwen2.5-0.5B-Instruct
(8.8M trainable parameters, 1.8% of the model), bf16 base weights with fp32 adapters, AdamW at 2e-4 with 5% warm-up and
linear decay, batches of eight length-bucketed complaints, one epoch, activation checkpointing. The target is the
canonical JSON of the NHTSA fields followed by the end-of-turn token; the loss covers only those tokens:

$$\mathcal{L} = -\frac{1}{|A|}\sum_{t \in A} \log p_\theta(y_t \mid y_{<t}, \text{prompt})$$

where $A$ is the set of answer positions. The language-model head is applied only at those positions, so the 151k-word
vocabulary never produces logits for prompt tokens.

### Constrained decoding

A Hugging Face `LogitsProcessor` (`extractlab/lora.py`) keeps, at every step, the best-scoring token whose text keeps
the output a prefix of the record grammar, a regular expression over the canonical serialisation (`schema.output_regex`,
checked with the `regex` module's partial matching), and allows end-of-turn only once the record is complete. Candidates
are ranked like `argmax` (lower token id first among equal scores), so whenever free greedy decoding stays valid the two
are identical. The Ollama models use Ollama's JSON-schema `format` with every field required and the family names as an
`enum`.

### Metrics

Every reply is parsed and validated with Pydantic (strict types, no extra keys, known families, at most three, counts
0-99); an invalid reply scores as an empty record. Per item and field the scorer counts true positives, false
positives and false negatives: components as (complaint, family) pairs, the flags as yes/no decisions (counts as "any
injury" and "any death"), so

$$F_1 = \frac{2\,TP}{2\,TP + FP + FN}$$

pooled over complaints. The headline "mean field F1" averages the five fields; exact match requires the same family
set, flags and exact counts. Confidence intervals come from 2,000 bootstrap resamples of complaints, shared across
systems so that differences are paired; two-sided bootstrap p-values are Holm-corrected within each metric and label
set (eight comparisons against the LoRA model).

### Reference spot-check

The reference labels are a spot-check by a single annotator, assigned from the narrative alone before the NHTSA fields
or any model output for these complaints were seen; they were not independently validated (`extractlab/reference.py`):

- **crash**: the narrative says the vehicle hit, or was hit by, a vehicle, object, animal or person in the incident
  described; near misses and "could cause a crash" are not crashes;
- **fire**: flames or something burning; smoke or a burning smell alone is not a fire;
- **injured**: people described as physically hurt (pain, wounds, fractures, treatment) who survived, one per person
  mentioned when no count is given; **deaths**: people the narrative says died;
- **components**: up to three families of the parts the narrative describes as failing, not parts only damaged as a
  consequence; UNKNOWN OR OTHER when no part can be identified;
- an `uncertain` column marks judgement calls (35 complaints).

## Validation and limitations

- **The reference labels are one annotator's reading.** They decide every label-noise vs model-error call. Component
  calls are the most subjective (27 of the 35 uncertain complaints); the flag calls are mostly unambiguous. That a
  majority of the nine systems, including those trained only on NHTSA fields, sides with the reference on 94 of the 122
  disputed decisions is a consistency check, not a validation.
- **The reference criteria and the prompts share their definitions.** The prompted models were given the same field
  definitions and family glosses that guided the reference labels, while the LoRA model and the classifiers learned the
  filers' conventions. Scores against the reference therefore favour the prompted models; scores against the NHTSA
  fields favour the trained ones. Both are reported.
- **Field definitions differ from the filers'.** The reference counts surviving injured people; some filers evidently
  count the dead among the injured (two of the seven injury disputes).
- **Enriched, small test set.** 100 complaints with 31% crashes, 12% fires, 21% injuries and 8% deaths. On the
  natural mix, where these are 1-4% of complaints, precision on the flags would be lower. The any-death F1 rests on 8
  positive complaints, and the intervals are wide throughout (about +/-0.07 on mean field F1).
- **One configuration, one seed.** LoRA and DistilBERT were trained once with fixed settings; there was no
  hyperparameter search. The training sample was cut from 3,000 to 1,500 complaints, and Qwen2.5-1.5B with 4-bit
  QLoRA was not run, to keep GPU time low.
- **Two fixes after a first run.** DistilBERT with a single learning rate of 5e-5 under-fit (validation mean field F1
  0.20 at threshold 0.5; test 0.59), so the head was given a 10x learning rate (validation 0.54). The decision was
  based on the validation numbers, but the first test score had been seen. The first constrained decoder broke logit
  ties differently from free decoding (above). Neither change touched the prompts, the LoRA training or the test set.
- **Latency compares serving stacks, not only models**: eager Hugging Face generation at batch size 1 for the 0.5B
  models, llama.cpp through Ollama for the 3-4B models, all on one laptop GPU.
- **Not measured:** the validity of the base 0.5B model without the grammar (dropped from the final run to save GPU
  time), and agreement between independent annotators. NHTSA does not verify complaints.

## Reproduce

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
ollama pull qwen3:4b && ollama pull llama3.2:3b    # Ollama on localhost:11434
python scripts/run_pipeline.py            # downloads the NHTSA file (41 MB) once; about 9 GPU-minutes on a laptop RTX 4050 with empty caches
python scripts/run_pipeline.py --quick    # smoke test on 6 test complaints; outputs go to data/cache/smoke/
python scripts/make_figures.py            # redraw figures from reports/results/
python scripts/api_smoke.py               # in-process API check with the trained adapter on the CPU
pytest
```

Everything expensive is cached under `data/cache/` with keys that include its inputs and settings: the parsed file,
the splits, the classifier predictions, the DistilBERT weights, the LoRA adapter, every Hugging Face generation and
every Ollama reply (SQLite, with the latency of the original call). A re-run only computes what is missing;
[`compute_log.csv`](reports/results/compute_log.csv) lists each stage's time when it was computed. Metrics of each
system are also logged to a local MLflow store (`mlruns/`).

### API

```bash
uvicorn app.main:app --port 8000          # Swagger UI at http://localhost:8000/docs
curl -X POST localhost:8000/extract -H "Content-Type: application/json" \
     -d '{"narrative": "The rearview camera screen goes black whenever the car is shifted into reverse."}'
```

`/extract` returns the validated record (FastAPI + Pydantic) from the LoRA model with constrained decoding;
`EXTRACTLAB_BACKEND=keyword` serves the rule baseline instead, `EXTRACTLAB_DEVICE=cpu` forces the CPU. The service was
checked in process with FastAPI's TestClient on the CPU (2.6 s per request with two threads;
[`api_smoke.json`](reports/results/api_smoke.json)).

## Project structure

```
extractlab/
  schema.py       the record: 20 component families, Pydantic model, parser, JSON schema, grammar for decoding
  data.py         NHTSA download, one row per complaint, cleaning, de-duplication, temporal stratified splits
  prompts.py      instruction prompt, few-shot selection, LoRA prompt and training targets
  llm.py          Ollama client with JSON-schema output and an SQLite reply cache
  lora.py         LoRA training (PEFT), constrained and free greedy decoding, latency timing
  classifiers.py  keyword rules, TF-IDF + logistic regression, DistilBERT multi-label
  metrics.py      field-level scores, exact match, bootstrap, Holm, label-noise vs model-error split
  reference.py    reference labels and their criteria
  figures.py      report figures; plotting.py shared colour-blind-safe style
  tracking.py     MLflow logging
app/              FastAPI service (/extract, /schema, /health)
data/reference/   reference labels for the 100 test complaints (committed)
scripts/          run_pipeline.py (everything), make_figures.py, api_smoke.py
notebooks/        analysis.ipynb, the walkthrough with tables and figures
reports/          figures/ and results/ (every number quoted above; predictions without narrative text)
tests/            pytest: schema and parser, constrained decoder on a toy tokenizer (incl. ties), metrics on
                  hand-computed cases, flat-file parsing, sampling, prompts, keyword rules, classifier outputs, API
.github/workflows/ CI: pyflakes and the pytest suite on CPU-only PyTorch (toy tokenizer, keyword backend, no
                  NHTSA, model or Ollama access)
```

## License

MIT; see [LICENSE](LICENSE). NHTSA complaint data are U.S. government works in the public domain. Models keep their own
licenses: Qwen2.5-0.5B-Instruct and qwen3 (Apache-2.0), Llama 3.2 (Llama 3.2 Community License), DistilBERT
(Apache-2.0).
