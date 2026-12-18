# intent-lab

Intent routing for a clinic voice agent. A caller says something, and the router decides whether it is a booking, cancellation, reschedule, price question, clinic-info question, a request for a human, or something the clinic can't help with. When the model isn't sure, the call is handed to staff instead of acted on.

The same task is solved three ways and compared in one MLflow experiment:

| Model | Framework | Test accuracy | Macro F1 | Latency (1 utterance, CPU) | Train time |
|---|---|---|---|---|---|
| BiGRU | TensorFlow / Keras | 0.929 | 0.928 | 2.7 ms | 9.9 s |
| BiGRU | PyTorch | 0.900 | 0.897 | 0.3 ms | 2.1 s |
| Char n-gram TF-IDF + logistic regression | scikit-learn | 0.929 | 0.928 | 0.6 ms | 0.2 s |
| Qwen2.5-1.5B-Instruct, zero-shot | vLLM | not run yet ([notebook](notebooks/vllm_zero_shot.ipynb), needs a GPU) | | | |

Test set: 70 hand-written utterances (10 per intent), never generated and never seen in training. Measured on a 2-core CPU.

## What I learned

- **Template data overfits.** The first version reached 100% validation accuracy and only 0.66 (PyTorch) and 0.69 (Keras) on the hand-written set. Validation was drawn from the same templates, so it measured memorisation. Widening the templates (family members, payment methods, more paraphrases) moved test accuracy to 0.90–0.93. A test that checks no test sentence leaks into training now runs in CI.
- **The classical baseline is hard to beat.** TF-IDF on character n-grams matches the Keras model on accuracy, trains 50x faster and needs no deep-learning runtime, so it is the default backend in the Docker image.
- **Eager Keras is slow for single requests.** Calling the model directly took 132 ms per utterance; wrapping it in `tf.function` brought it to 2.7 ms.
- **Remaining errors** are mostly paraphrases the templates don't cover, for example "what will a root canal set me back" (predicted out of scope) and "please remove my name from tomorrow's list" (predicted booking).

## Serving

```bash
pip install -r requirements-serve.txt
INTENT_BACKEND=tfidf uvicorn intentlab.api:app --port 8080     # or torch / keras

curl -s localhost:8080/predict -H 'content-type: application/json' \
  -d '{"text": "can i shift my visit to monday"}'
```

```json
{"intent": "reschedule_appointment", "confidence": 0.9907, "action": "route", "scores": {...}, "backend": "tfidf", "latency_ms": 0.95}
```

`action` is `handoff` when the caller asks for a person or the confidence is below `INTENT_MIN_CONFIDENCE` (default 0.55).

Docker (TF-IDF backend, non-root user, health check):

```bash
docker build -t intent-lab . && docker run -p 8080:8080 intent-lab
```

## Training and tracking

```bash
pip install -e ".[train,dev]"
make train      # TF-IDF baseline, Keras BiGRU, PyTorch BiGRU, all logged to MLflow (sqlite:///mlflow.db)
make ui         # MLflow UI: compare runs, metrics per epoch, saved model artifacts
make test       # 17 tests: API contract, handoff rules, data determinism, no train/test leakage
```

## Layout

```
intentlab/data.py         template generator with speech-to-text noise, hand-written test loader
intentlab/baseline.py     TF-IDF + logistic regression
intentlab/train_keras.py  TensorFlow/Keras BiGRU
intentlab/train_torch.py  PyTorch BiGRU with packed sequences and early stopping
intentlab/api.py          FastAPI service with swappable backends and confidence-based handoff
notebooks/                vLLM zero-shot baseline for a GPU runtime
data/test_handwritten.jsonl
```

## Next

- Run the vLLM notebook and add its row to the table.
- Fine-tune a small transformer (DistilBERT) on the same data and compare.
- Collect real transcripts from the Vesper voice agent and retrain on them.

License: MIT
