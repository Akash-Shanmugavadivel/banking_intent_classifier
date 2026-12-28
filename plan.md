# Banking Intent Classification Roadmap

## Final project goal

Build a production-ready banking intent classification engine that compares TF-IDF, DistilBERT, SetFit, and LLM-based classification across accuracy, latency, cost, memory consumption, and agent-routing reliability.

## Learning roadmap

| Phase | Topics | Status | Project outcome |
|---:|---|---|---|
| 1 | Dataset preparation, cleaning, label mapping | Completed | Validated banking dataset and intent-to-agent mapping |
| 2 | TF-IDF, tokenization, N-grams | Completed | Text feature pipeline |
| 3 | Logistic Regression | Completed | Baseline intent classifier |
| 4 | Precision, recall, F1-score, confusion matrix | Practiced | Error-analysis workflow |
| 5 | Hyperparameter tuning, cross-validation | In progress | Reproducible model selection |
| 6 | Transformers, attention mechanism, BERT | In progress | Transformer fundamentals |
| 7 | DistilBERT fine-tuning | Next | Fine-tuned contextual intent classifier |
| 8 | Sentence embeddings, cosine similarity | Pending | Semantic-similarity baseline |
| 9 | SetFit classification | Pending | Few-shot classifier comparison |
| 10 | Zero-shot and few-shot classification | Pending | Prompt-based classification baseline |
| 11 | Confidence calibration, ambiguity detection | Pending | Safe fallback decisions |
| 12 | Out-of-scope detection | Pending | Reliable non-banking request handling |
| 13 | Hybrid classification architecture | Pending | Router combining deterministic and ML approaches |
| 14 | Model optimization, ONNX, quantization | Pending | Efficient inference package |
| 15 | FastAPI, model deployment, monitoring | Pending | Deployable monitored API |

## Current focus: DistilBERT

Learn these concepts before moving to another model:

- WordPiece tokenization
- Input IDs and attention masks
- Token embeddings and positional encoding
- Self-attention: Query, Key, and Value
- Transformer encoder architecture
- Classification head
- Transfer learning and fine-tuning
- Cross-entropy loss
- Backpropagation and AdamW optimization
- Learning-rate scheduling
- Overfitting and early stopping

### Practical deliverables

1. Train `code/train_distilbert.py` using `dataset/banking_dataset.csv`.
2. Compare its untouched-test accuracy, macro F1, and agent-routing accuracy against the TF-IDF baseline.
3. Review the per-intent classification report and top confusion pairs.
4. Use `code/predict_distilbert.py` to validate real customer-query predictions.
5. Record training time, model size, CPU/GPU inference latency, and memory use.

## Evaluation standards

Use the same untouched test set for every model comparison. Track:

- Intent accuracy
- Macro precision, recall, and F1 score
- Per-intent recall for frequent and high-risk intents
- Agent-routing accuracy
- Out-of-scope precision and recall
- Confusion-pair counts
- Inference latency and throughput
- Model artifact size and runtime memory use
- Estimated per-request cost

## Production acceptance criteria

A model is ready for production evaluation only when it:

1. Uses a frozen, untouched test set.
2. Has documented label-to-agent mappings.
3. Routes low-confidence or ambiguous predictions to a fallback path.
4. Handles out-of-scope requests deliberately.
5. Produces reproducible training and evaluation results.
6. Meets defined latency, memory, reliability, and monitoring requirements.
