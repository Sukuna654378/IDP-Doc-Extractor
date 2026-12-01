# Intelligent Document Processing (IDP) & Bilingual Entity Extractor

End-to-end document automation pipeline combining **2D Computer Vision (Custom CNN + Grad-CAM)** with **Bilingual Token-Level Named Entity Recognition (Bi-GRU / Bi-LSTM on French & Arabic)** and a **Human-in-the-Loop Business Confidence Gate**.

## System Architecture
1. **Volet CNN (`vision_cnn/`):** Trained on the Arabic Handwritten Characters Dataset (**AHCD**, 16,800 images across 28 classes) using a leak-free `70/15/15` stratified split. Benchmarks a lightweight **Custom 3-Block 2D-CNN** against **MobileNetV2 Transfer Learning** with **Grad-CAM** stroke attribution.
2. **Volet RNN (`ner_bilstm/`):** Trained on **Bilingual WikiANN (`fr` + `ar`)** with a leak-free `40,000`-token vocabulary for word-level BIO tagging (`PER`, `ORG`, `LOC`). Benchmarks **Unidirectional LSTM**, **Bi-GRU**, and **Bi-LSTM** using entity-level `seqeval` F1.
3. **Business Confidence Gate (`pipeline/`):** Evaluates per-token and per-character softmax probabilities against a configurable automation threshold, routing high-confidence records to **ERP-ready JSON** while quarantining uncertain extractions into a **Human Audit Queue** with live time/cost savings telemetry.

## Experimental Benchmarks

### Volet CNN — Arabic Handwritten Character Recognition (AHCD Test Set)
| Model | Parameters | Test Accuracy | Macro F1 | Latency / Sample |
| :--- | :---: | :---: | :---: | :---: |
| **Custom 2D-CNN** | **159,868** | **93.61%** | **93.65%** | **3.24 ms** |
| MobileNetV2 (Transfer) | 2,293,852 | 62.82% | 62.86% | 6.51 ms |

### Volet RNN — Bilingual French & Arabic NER (`seqeval` Entity-Level F1)
| Model | Parameters | Overall F1 | French F1 | Arabic F1 | Precision | Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| LSTM_NER | 5,252,487 | 63.36% | 62.65% | 64.16% | 61.63% | 65.19% |
| **BiGRU_NER** | **5,251,527** | **74.74%** | **72.47%** | **77.40%** | **74.85%** | **74.62%** |
| BiLSTM_NER | 5,294,151 | 73.66% | 71.45% | 76.29% | 72.32% | 75.05% |

## Run Locally
```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install -r requirements.txt
streamlit run app.py