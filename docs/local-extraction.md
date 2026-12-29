# Local extraction with Ollama

The Paper Reader can use a small local model instead of the hosted one. The hosted
model stays the default, and without these settings nothing changes.

> **⚠️ This does not keep the abstracts on your computer.** Only the extraction step
> becomes local. The Evidence Evaluator, Study Comparator and Summary agents still
> send the abstracts to `DEFAULT_LLM_PROVIDER`.

The model is Qwen3-1.7B, fine-tuned in the separate project
[`pico-extract-llm`](https://github.com/Anurag-YadavIIH/clinical-trial-llm-finetuning) and
stored as a 4-bit GGUF file. It is not published, so you need that project's
`serving/Modelfile` and model file:

```bash
ollama create pico-extract -f serving/Modelfile   # in the pico-extract-llm folder
```

Then set in `.env`:

```bash
EXTRACTION_BACKEND=ollama            # default: hosted
EXTRACTION_HOSTED_FALLBACK=false     # true: send a study to the hosted model if the local one fails
```

- **No silent switch.** If Ollama is not running, or an answer is cut off or does not
  match the schema, the study is reported under `warnings`. With the fallback on, the
  warning says which studies went to the hosted model. The log names the backend for
  every study (`extraction.done backend=ollama`).
- **Format check.** Before each run, a made-up abstract is sent and its token count is
  compared with the one from training. Another chat format is refused.
- **Memory.** The model is unloaded after every 10 abstracts and at the end, because
  Ollama keeps earlier prompts in RAM.
- With the API in Docker, `OLLAMA_BASE_URL` must point to the host, for example
  `http://host.docker.internal:11434` (not tested).

The nine full runs with this model, failures included, are in [verification.md](verification.md#full-runs-with-the-local-model).

**Known limits**

- **Fewer fields.** It fills population, intervention, comparator, outcomes and sample
  size. Objective, study design, main findings, statistical significance and
  limitations stay empty. The comparison and the summary then read the abstract itself.
- **Quality of the full model.** In the final test of `pico-extract-llm`, on 183 abstracts
  labelled by medical experts, the fine-tuned model scored a mean F1 of 0.602 over the four
  text fields, against 0.478 for the same model with a few-shot prompt (difference +0.124,
  95% interval 0.083 to 0.162).
- **The 4-bit version used here was scored on validation only**, on 464 abstracts with crowd
  labels: 0.608, against 0.619 for the full model. 3 of its answers were not valid JSON. It
  was not run on the final test, and not compared with the hosted model used here.
- **Weak on control groups:** in the final test the full model scored F1 0.398 and missed 20
  of the 53 labelled controls. No gain over prompting is shown for this field.
- **It often gives a sample size when it should give none.** Where the experts gave no clear
  total, the full model left it empty in only 15 of 37 abstracts. Check this number.
- It was trained on abstracts of randomised trials, so other study types are untested.
- **Speed:** about 5 s per abstract on a GTX 1050 (4 GB), plus the time to load the model.
- Abstracts over 8,000 characters are refused.
