# Task 4: ML System Design – Fraud Detection

## Overview

Design of a production ML system for **fraud detection**: from raw transaction data to real-time scoring, with monitoring, drift detection, and retraining.

---

## Diagram

```mermaid
flowchart TB
    subgraph Ingestion["Data Ingestion"]
        A[Transaction Events] --> B[Message Queue / Kafka]
        B --> C[Stream Processor]
        C --> D[Raw Transaction Store]
    end

    subgraph Training["Training Pipeline"]
        D --> E[Sample / Batch Export]
        E --> F[Validation & Cleaning]
        F --> G[Feature Engineering]
        G --> H[Train/Val Split]
        H --> I[Model Training]
        I --> J[Model Registry]
        J --> K[Artifact Store]
    end

    subgraph Inference["Inference Flow"]
        C --> L[Feature Computation]
        L --> M[Model Server / API]
        K --> M
        M --> N[Score & Decision]
        N --> O[Alert / Block / Allow]
    end

    subgraph Monitoring["Monitoring & Drift"]
        N --> P[Metrics Logger]
        D --> Q[Data Drift Detector]
        P --> R[Dashboard / Alerts]
        Q --> R
        R --> S[Trigger Retrain?]
        S --> Training
    end
```

---

## 1. Data Ingestion

- **Sources:** Transaction events (amount, sender/receiver, timestamp, device, IP, etc.) from payment gateways or internal systems.
- **Flow:** Events are published to a **message queue** (e.g. Kafka) for durability and backpressure; a **stream processor** (e.g. Kafka Consumer, Flink) validates and writes to a **raw transaction store** (e.g. data lake / warehouse).
- **Requirements:** Idempotency, schema validation, and retention policy for raw data to support replay and auditing.

---

## 2. Training Pipeline

- **Trigger:** Scheduled (e.g. daily/weekly) or event-driven (e.g. drift alert, performance drop).
- **Steps:**
  1. **Sample / batch export** from raw store (time-windowed or stratified) into a training dataset.
  2. **Validation & cleaning:** Schema checks, null handling, duplicate removal; stats (e.g. medians) computed on train only and stored as artifacts.
  3. **Feature engineering:** Time-based, amount-based, and aggregated features; all population-based stats fit on train and saved for inference.
  4. **Train/val split** (stratified, time-aware if needed) with fixed seed for reproducibility.
  5. **Model training:** e.g. XGBoost with cross-validation; hyperparameters from config or a small search (no full AutoML).
  6. **Model registry:** Version model binary + config + metrics; promote to “production” after validation.
  7. **Artifact store:** Save model file + cleaning/feature stats so inference uses the same transforms.

---

## 3. Inference Flow

- **Real-time path:** Incoming transaction → **feature computation** (same logic and artifacts as in training, using only data available at decision time) → **model server** loads current production model from artifact store → **score** (probability) → **decision** (e.g. allow / review / block) via threshold or rule overlay.
- **Batch path:** Export batch of transactions → same feature computation and model → batch scores for investigations or backtesting.
- **Latency:** Model server (e.g. REST/gRPC or embedded in stream job) should meet SLA (e.g. &lt; 100 ms p99) for real-time use.

---

## 4. Monitoring & Drift Detection

- **Performance monitoring:** Log predictions and outcomes (when labels become available); compute **precision, recall, F1, ROC-AUC** over windows; alert on drop (e.g. recall below threshold).
- **Data drift:** Compare feature distributions (e.g. amount, hour, velocity) between training reference and recent production traffic (e.g. PSI, KL divergence, or statistical tests); alert when drift exceeds a threshold.
- **Dashboard & alerts:** Central place for metrics, drift scores, and model version; alerts feed into incident response and **retraining triggers**.

---

## 5. Retraining Strategy

- **When to retrain:**
  - **Scheduled:** e.g. weekly, to absorb normal distribution shift.
  - **Triggered:** Performance metric drops (e.g. recall &lt; X%); significant feature drift; or new fraud patterns (e.g. new fraud_type).
- **How:**
  - New training batch is built from raw store (same validation/cleaning/feature logic).
  - Train new model; evaluate on held-out test set and shadow vs production if needed.
  - If metrics meet bar, register new version and promote to production; keep previous version for rollback.
- **Reproducibility:** Fixed seeds, versioned code and config, and stored artifacts ensure reproducible training and inference.

---

## Summary

| Component           | Choice / approach |
|--------------------|--------------------|
| Data ingestion     | Message queue → stream processor → raw store |
| Training pipeline  | Batch export → validate → clean → features (fit on train) → train → registry + artifacts |
| Inference          | Feature computation + model server → score → decision (threshold/rules) |
| Monitoring         | Performance metrics + data drift (feature dist.) → dashboard & alerts |
| Retraining         | Scheduled + triggered by performance/drift; versioned model + artifacts, rollback-capable |

This design keeps the pipeline modular, avoids end-to-end black boxes, and aligns with the constraints (no AutoML, no single black-box library for the full pipeline).
