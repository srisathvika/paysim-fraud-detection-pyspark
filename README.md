
# 💳 PaySim Financial Fraud Detection & Big Data Analytics

A large-scale financial transaction analytics and fraud detection project built using **Apache Spark, PySpark and Spark MLlib**.

This project explores distributed data processing, financial fraud patterns, feature engineering, machine learning and Spark performance optimisation using over 6.3 million synthetic mobile-money transactions.

It combines large-scale data analysis with a Random Forest classification pipeline to investigate fraudulent transaction patterns and evaluate fraud detection performance on highly imbalanced data.

## 🚀 Project Overview

Financial transaction datasets can contain millions of records, making efficient processing and analysis essential.

This project uses Apache Spark to process and analyse the PaySim synthetic mobile-money dataset. It explores transaction behaviour, identifies statistical patterns associated with fraud, evaluates distributed processing strategies and develops a machine learning model for fraud prediction.

The project covers four major areas:

- **Big Data Processing:** Large-scale data loading, cleaning and transformation using PySpark.
- **Fraud Analytics:** Transaction analysis, statistical comparisons and fraud pattern exploration.
- **Machine Learning:** Random Forest classification using Spark MLlib.
- **Performance Engineering:** Evaluation of joins, caching, partitioning, Parquet storage, SQL operations, RDDs and DataFrames.

## ✨ Key Features

- Processed 6.36 million financial transactions using Apache Spark.
- Automated dataset acquisition from Hugging Face with revision tracking.
- Data quality validation and preprocessing using PySpark.
- Fraud distribution analysis across different transaction types.
- Feature engineering and statistical relationship analysis.
- Random Forest fraud classification using Spark MLlib.
- Chronological training, validation and test splitting.
- Validation-based classification threshold selection.
- SQL aggregations, ranking and window functions.
- CSV versus Parquet storage and query performance comparison.
- Shuffle join versus broadcast join evaluation.
- Spark partitioning and caching experiments.
- RDD versus DataFrame performance benchmarking.
- Regular-expression validation of transaction identifiers.

## 🏗️ Data Processing Pipeline

```mermaid
flowchart TD
    A[Hugging Face PaySim Dataset] --> B[Data Acquisition]
    B --> C[Apache Spark]
    C --> D[Schema Validation and Data Quality]
    D --> E[Data Cleaning and Preprocessing]
    E --> F[Feature Engineering]
    F --> G[Distributed Analytics]
    F --> H[Fraud Prediction with Spark MLlib]
    G --> I[Performance Benchmarking]
    H --> J[Model Evaluation]
    I --> K[Results and Insights]
    J --> K
```

## 📊 Dataset

**Source:** [PaySim Financial Transactions Dataset](https://huggingface.co/datasets/LordNR/AMLGraphX-Paysim)

PaySim is a synthetic mobile-money transaction simulator created for financial fraud research.

The dataset contains transaction records with information about transaction types, amounts, account identifiers, account balances and fraud labels.

| Dataset Property | Value |
|---|---:|
| Total transactions | 6,362,620 |
| Original columns | 11 |
| Fraudulent transactions | 8,213 |
| Legitimate transactions | 6,354,407 |
| Fraud prevalence | 0.129% |
| Transaction types | 5 |

### Transaction Types

- CASH_IN
- CASH_OUT
- DEBIT
- PAYMENT
- TRANSFER

### Data Preprocessing

The processing workflow includes:

1. Loading the PaySim dataset using Spark DataFrames.
2. Validating the expected schema and column types.
3. Checking missing values, duplicate records and invalid values.
4. Reviewing transaction identifiers and balance consistency.
5. Removing invalid records where required.
6. Creating additional analytical features.
7. Writing the prepared dataset in Parquet format.
8. Validating record counts after storage and read-back.

All 6,362,620 records were retained after the documented cleaning checks.

### Feature Engineering

Additional features were created to support transaction analysis:

| Feature | Description |
|---|---|
| `amount_log1p` | Log-transformed transaction amount |
| `amount_to_origin_balance` | Transaction amount relative to the original account balance |
| `origin_zero_balance` | Indicator for zero origin balance |
| `destination_zero_balance` | Indicator for zero destination balance |

Post-transaction balance fields and `isFlaggedFraud` were excluded from the fraud prediction features to reduce leakage.

## 🤖 Machine Learning – Fraud Detection

The fraud prediction pipeline uses **RandomForestClassifier from Apache Spark MLlib**.

### Model Features

The model uses:

- Transaction amount
- Transaction time step
- Origin account balance
- Destination account balance
- Transaction type encoded using StringIndexer and OneHotEncoder

The target variable is `isFraud`.

### Model Configuration

| Parameter | Value |
|---|---|
| Algorithm | Random Forest |
| Number of trees | 50 |
| Maximum depth | 10 |
| Random seed | 42 |
| Evaluation | Precision, Recall, F1 and PR-AUC |

### Chronological Data Splitting

A chronological split was used to separate training, validation and independent test data.

| Dataset | Records |
|---|---:|
| Training | 4,463,587 |
| Validation | 980,416 |
| Testing | 918,617 |

The classification threshold was selected using validation data before evaluating the independent test set.

### Model Evaluation

At the default threshold of 0.50:

| Metric | Result |
|---|---:|
| Precision | 100.00% |
| Recall | 20.84% |
| F1-score | 34.50% |
| PR-AUC | 0.6695 |

After selecting a threshold of 0.20 using validation data:

| Metric | Independent Test Result |
|---|---:|
| Precision | 98.63% |
| Recall | 39.67% |
| F1-score | 56.58% |
| PR-AUC | 0.6695 |
| True Positives | 1,589 |
| False Positives | 22 |
| False Negatives | 2,417 |

The model achieved high precision but relatively low recall, demonstrating the challenge of detecting fraud in highly imbalanced datasets.

The results are specific to the synthetic PaySim dataset and should not be interpreted as production financial fraud detection performance.

## ⚡ Apache Spark Performance Optimisation

Several experiments were conducted to understand how different Spark processing strategies affect execution time, data distribution and storage efficiency.

### 1. CSV vs Parquet

| Metric | CSV | Parquet |
|---|---:|---:|
| Storage size | 233.37 MiB | 93.84 MiB |
| Write time | 14.32 sec | 8.71 sec |
| Median query time | 11.04 sec | 1.69 sec |

Parquet reduced storage size by approximately 59.8% and was around 6.54 times faster for the tested aggregation workload.

### 2. RDD vs DataFrame

| Approach | Execution Time |
|---|---:|
| RDD | 54.71 sec |
| DataFrame | 1.43 sec |

Both approaches returned equivalent aggregation results. The DataFrame implementation was approximately 38.3 times faster in the measured run.

### 3. Caching and Reuse

Caching was evaluated by comparing repeated aggregations with and without persistence.

The experiment demonstrated that caching is not always beneficial. For only three repeated aggregations, the initial cache materialisation cost exceeded the savings.

### 4. Partitioning and Shuffle Performance

Different partitioning strategies were evaluated:

- Original partition distribution.
- Repartitioning by transaction type.
- Round-robin repartitioning.
- Different Spark SQL shuffle partition settings.

The experiments highlighted the relationship between partition balance, shuffle overhead and execution time.

### 5. Broadcast and Shuffle Joins

Compared broadcast hash joins and sort-merge joins using a transaction-type lookup. Both produced matching results, while their physical execution plans demonstrated different data movement strategies.

### 6. Partitioned Parquet

Compared partitioned and unpartitioned Parquet storage for selective transaction-type queries.

The experiment demonstrated how partition pruning can improve selective reads while increasing file counts and metadata overhead.

### 7. Spark SQL and Window Functions

Used Spark SQL, aggregation functions and window operations to:

- Summarise transaction volume and fraud rates.
- Analyse transaction activity by type and simulation step.
- Rank accounts by transaction frequency.
- Calculate cumulative transaction amounts.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Big Data Processing | Apache Spark, PySpark |
| Machine Learning | Spark MLlib, Random Forest |
| Data Processing | Spark SQL, DataFrames, RDDs |
| Feature Engineering | StringIndexer, OneHotEncoder, VectorAssembler |
| Storage Formats | CSV, Parquet |
| Dataset Source | Hugging Face Hub |
| Data Analysis | Pandas, NumPy |
| Visualisation | Matplotlib |
| Development | Google Colab, Jupyter Notebook |
| Version Control | Git, GitHub |

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or compatible environment.
- Apache Spark / PySpark 4.0.5 for reproducing the recorded environment.
- Internet connection for retrieving the dataset.
- Google Colab or a compatible Spark environment.

### 1. Clone the repository

```bash
git clone https://github.com/srisathvika/paysim-fraud-detection-pyspark.git

cd paysim-fraud-detection-pyspark
```

### 2. Install dependencies

In Google Colab or a Jupyter notebook, run:

```python
!pip install pyspark huggingface_hub pandas matplotlib
```

### 3. Open the notebook

Open `Group59_CN7031.ipynb` in Google Colab or Jupyter Notebook.

Run the cells sequentially, starting with Spark configuration and dataset preparation.

### 4. Dataset acquisition

The notebook retrieves the dataset from Hugging Face, records the repository revision and extracts the transaction file for Spark processing.

The dataset archive is approximately 470.67 MiB. It is not included in this GitHub repository.

## 📁 Repository Structure

```text
paysim-fraud-detection-pyspark/
│
├── Group59_CN7031.ipynb
├── README.md
└── .gitignore
```

The notebook contains the data acquisition, preprocessing, analytical experiments, model training, evaluation and performance benchmarks.

## 🔐 Responsible Use and Limitations

- PaySim contains synthetic financial transactions, not genuine customer banking records.
- Fraud prevalence is highly imbalanced, at approximately 0.129%.
- High precision does not imply that all fraudulent transactions are detected.
- False positives and false negatives must be considered in any fraud detection application.
- The model should not be used to automatically block accounts, accuse customers or make financial decisions.
- Performance measurements depend on the Spark environment and workload.
- Dataset reuse and redistribution must follow the source repository's CC BY-SA 4.0 licence and attribution requirements.

## 🔮 Future Improvements

- Explore additional fraud detection algorithms and ensemble approaches.
- Improve recall while controlling false-positive rates.
- Investigate advanced anomaly detection techniques.
- Introduce feature importance and model explainability.
- Evaluate on additional datasets with different fraud patterns.
- Experiment with streaming transaction analysis.
- Explore scalable fraud detection pipelines and cloud deployment.

## 👩‍💻 Contributors

This project was developed collaboratively.

- Sri Sathvika Mudari
- Nagarjuna Galla
- Srilekha Bandaravuri
- Tejaswi Priya Kosu

## 📚 References

- PaySim: Lopez-Rojas, E.A., Elmir, A. and Axelsson, S. (2016). *PaySim: A financial mobile money simulator for fraud detection.*
- Breiman, L. (2001). *Random Forests*. Machine Learning, 45, 5–32.
- [Apache Spark Documentation](https://spark.apache.org/docs/4.0.5/)
- [PySpark API Documentation](https://spark.apache.org/docs/4.0.5/api/python/)
- [PaySim Dataset – Hugging Face](https://huggingface.co/datasets/LordNR/AMLGraphX-Paysim)

---

⭐ Explore the notebook to see the complete data processing, fraud analytics, machine learning and Spark performance experiments.
