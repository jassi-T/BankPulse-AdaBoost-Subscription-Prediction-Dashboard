# BankPulse — Bank Subscription Prediction Dashboard

BankPulse is an interactive machine-learning dashboard built with **Streamlit**. It uses an **AdaBoost Classifier** to estimate whether a bank customer is likely to subscribe to a product or service based on customer and campaign information.

The app includes model configuration controls, customer-level predictions, performance metrics, visual analytics, and a dataset explorer.


## Features

- **Interactive model controls**
  - Number of AdaBoost estimators
  - Learning rate
  - Test-data split
  - Random seed
- **Performance overview**
  - Accuracy, precision, recall, and F1 score
  - Subscription distribution
  - Dataset summary
- **Customer prediction**
  - Enter a customer's profile
  - Predict whether the customer is likely to subscribe
  - View estimated subscription and non-subscription probabilities
- **Model analytics**
  - Confusion matrix
  - Feature-importance chart
  - Detailed classification report
  - Training-versus-testing accuracy comparison
- **Dataset explorer**
  - Filter records by job category and subscription outcome
  - View cleaned records
  - Download filtered data as a CSV file

## Tech Stack

- Python
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- AdaBoost (ensemble learning)

## Project Structure

```text
BankPulse/
├── adaboost_app.py
├── bank_marketing.csv
├── requirements.txt
└── README.md
```

`bank_marketing.csv` is the dataset expected by the application. Keep it in the same directory as `adaboost_app.py`.

## Dataset Requirements

The app reads the file `bank_marketing.csv` and expects these columns:

| Column | Description |
|---|---|
| `age` | Customer age |
| `balance` | Customer account balance |
| `loan` | Whether the customer has a personal loan |
| `job` | Customer job category |
| `previous_result` | Result of a previous campaign |
| `subscribed` | Target label: `Yes` or `No` |
| `call_duration_sec` | Duration of the campaign call in seconds |
| `calls_this_campaign` | Number of calls made to the customer in the current campaign |

The app performs basic cleaning, handles missing numeric values using median imputation, standardizes selected categorical values, removes duplicate records, and one-hot encodes the `job` and `previous_result` columns.

> **Important:** The dataset is not included in this repository by this README. Add your permitted `bank_marketing.csv` file before running the application.

## Installation and Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd BankPulse
```

If you already have the project files, open a terminal in the project folder instead.

### 2. Create a virtual environment (recommended)

**Windows PowerShell**

```powershell
python -m venv venv
.env\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

Create a `requirements.txt` file with:

```text
streamlit
pandas
numpy
matplotlib
scikit-learn
```

Then install the packages:

```bash
pip install -r requirements.txt
```

### 4. Add the dataset

Place `bank_marketing.csv` in the same folder as `adaboost_app.py`.

### 5. Run the application

```bash
streamlit run adaboost_app.py
```

Streamlit will provide a local address in the terminal. Open that address in your browser to use the dashboard.

## How to Use

1. Start the app using the command above.
2. Use the **Control panel** in the sidebar to configure the AdaBoost model and train/test split.
3. Explore the **Overview** tab for model metrics and dataset information.
4. Open **Make a prediction**, enter a customer profile, and submit it to receive a prediction.
5. Use **Model analytics** to inspect the confusion matrix, feature importance, and classification report.
6. Open **Dataset explorer** to filter records and download the filtered data.

## Model Overview

AdaBoost (Adaptive Boosting) is an ensemble-learning algorithm. It combines multiple weak learners into a stronger predictive model by giving more attention to records that earlier learners misclassified.

This application uses scikit-learn's `AdaBoostClassifier`. The model is trained on a stratified training split and evaluated on the held-out test split.

The dashboard reports:

- **Accuracy:** Overall proportion of correct predictions.
- **Precision:** Among customers predicted as subscribers, the proportion who actually subscribed.
- **Recall:** Among actual subscribers, the proportion correctly identified.
- **F1 score:** Harmonic mean of precision and recall.

The prediction probability is a model estimate, not a guarantee of customer behaviour.

## Deployment

The app can be deployed to a Streamlit-compatible hosting service.

Before deployment, make sure that:

- `adaboost_app.py` is included in the repository.
- `bank_marketing.csv` is available to the deployed app and is permitted for sharing.
- All dependencies are listed in `requirements.txt`.
- The deployment's main file path is set to `adaboost_app.py`.

## Author

**Harpreet Singh**

🔗 **Live Demo:** [Open BankPulse Dashboard](https://bankpulse-adaboost-subscription-prediction-dashboard-c6dtrdusz.streamlit.app/)

## Disclaimer

This project is intended for educational and demonstration purposes. Predictions should not be treated as financial advice or as the sole basis for real-world customer decisions. Ensure that any dataset used is lawfully obtained and does not expose private customer information.
