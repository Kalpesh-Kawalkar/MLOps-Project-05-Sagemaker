# End-to-End AWS SageMaker Mobile Price Classification

This repository contains a small end-to-end AWS SageMaker project for training a
scikit-learn model that predicts a mobile phone's `price_range` from hardware and
feature specifications.

The project uses a Random Forest classifier, prepares train/test CSV files from a
mobile price classification dataset, uploads those files to Amazon S3, trains the
model with the SageMaker SKLearn estimator, and optionally deploys the trained
artifact behind a SageMaker endpoint for inference.

## Project Contents

| File | Purpose |
| --- | --- |
| `script.py` | SageMaker training entry point. Reads train/test data from SageMaker channels, trains a `RandomForestClassifier`, saves `model.joblib`, and prints test metrics. |
| `research.ipynb` | Notebook workflow for data exploration, train/test split generation, S3 upload, SageMaker training job creation, model artifact lookup, endpoint deployment, sample prediction, and endpoint deletion. |
| `mob_price_classification_train.csv` | Original labeled dataset with 2,000 rows and 21 columns. |
| `train-V-1.csv` | Training split generated from the original dataset. Contains 1,700 rows plus the header. |
| `test-V-1.csv` | Testing split generated from the original dataset. Contains 300 rows plus the header. |
| `requirements.txt` | Python dependencies needed for local notebook work and SageMaker SDK usage. |
| `awssagemaker.zip` | Archive containing the same project files. |

## Problem Statement

Given a mobile phone's technical specifications, predict its price category:

| Label | Meaning |
| --- | --- |
| `0` | Low cost |
| `1` | Medium cost |
| `2` | High cost |
| `3` | Very high cost |

The target column is `price_range`. All other columns are used as model features.

## Dataset Schema

The dataset includes the following feature columns:

| Column | Description |
| --- | --- |
| `battery_power` | Total battery energy capacity in mAh. |
| `blue` | Whether Bluetooth is available: `0` or `1`. |
| `clock_speed` | Processor clock speed. |
| `dual_sim` | Whether dual SIM is supported: `0` or `1`. |
| `fc` | Front camera megapixels. |
| `four_g` | Whether 4G is supported: `0` or `1`. |
| `int_memory` | Internal memory in GB. |
| `m_dep` | Mobile depth. |
| `mobile_wt` | Mobile weight. |
| `n_cores` | Number of processor cores. |
| `pc` | Primary camera megapixels. |
| `px_height` | Pixel resolution height. |
| `px_width` | Pixel resolution width. |
| `ram` | RAM size. |
| `sc_h` | Screen height. |
| `sc_w` | Screen width. |
| `talk_time` | Longest single battery charge talk time. |
| `three_g` | Whether 3G is supported: `0` or `1`. |
| `touch_screen` | Whether a touch screen is available: `0` or `1`. |
| `wifi` | Whether Wi-Fi is available: `0` or `1`. |

Target column:

| Column | Description |
| --- | --- |
| `price_range` | Classification label from `0` to `3`. |

## Workflow Overview

1. Load `mob_price_classification_train.csv` in `research.ipynb`.
2. Inspect the dataset shape, missing values, label distribution, features, and target column.
3. Split the data into train and test sets using:

   ```python
   train_test_split(x, y, test_size=0.15, random_state=0)
   ```

4. Save the split data as:

   ```text
   train-V-1.csv
   test-V-1.csv
   ```

5. Upload both CSV files to S3 with the SageMaker SDK.
6. Launch a SageMaker SKLearn training job using `script.py`.
7. Retrieve the model artifact from the completed training job.
8. Optionally deploy the artifact to a SageMaker endpoint.
9. Run sample predictions against the endpoint.
10. Delete the endpoint when finished to avoid ongoing AWS charges.

## Model Training Script

`script.py` is designed to run inside SageMaker, but it can also run locally if
you provide local paths that mimic SageMaker's input channels.

The script:

- Parses hyperparameters:
  - `--n_estimators`, default `100`
  - `--random_state`, default `0`
- Reads training data from `SM_CHANNEL_TRAIN`.
- Reads testing data from `SM_CHANNEL_TEST`.
- Assumes the last CSV column is the label column.
- Trains:

  ```python
  RandomForestClassifier(
      n_estimators=args.n_estimators,
      random_state=args.random_state,
      verbose=2,
      n_jobs=1
  )
  ```

- Saves the trained model as:

  ```text
  model.joblib
  ```

- Prints test accuracy and a scikit-learn classification report.

## Setup

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run Locally

To test `script.py` outside SageMaker, create a model output directory and point
the train/test channels at the project directory:

Windows PowerShell:

```powershell
New-Item -ItemType Directory -Force model
$env:SM_MODEL_DIR = "model"
$env:SM_CHANNEL_TRAIN = "."
$env:SM_CHANNEL_TEST = "."
python script.py --train-file train-V-1.csv --test-file test-V-1.csv
```

macOS/Linux:

```bash
mkdir -p model
SM_MODEL_DIR=model \
SM_CHANNEL_TRAIN=. \
SM_CHANNEL_TEST=. \
python script.py --train-file train-V-1.csv --test-file test-V-1.csv
```

After a successful run, the trained model is saved at:

```text
model/model.joblib
```

## Run on AWS SageMaker

The notebook in `research.ipynb` demonstrates the AWS workflow.

Before running it, update the AWS-specific values for your own account:

```python
bucket = "your-s3-bucket-name"
role = "your-sagemaker-execution-role-arn"
```

The notebook currently uses:

- S3 prefix: `sagemaker/mobile_price_classification/sklearncontainer`
- SageMaker framework version: `0.23-1`
- Training instance type: `ml.m5.large`
- Endpoint instance type: `ml.m4.xlarge`

Training job example from the notebook:

```python
from sagemaker.sklearn.estimator import SKLearn

FRAMEWORK_VERSION = "0.23-1"

sklearn_estimator = SKLearn(
    entry_point="script.py",
    role="your-sagemaker-execution-role-arn",
    instance_count=1,
    instance_type="ml.m5.large",
    framework_version=FRAMEWORK_VERSION,
    base_job_name="RF-custom-sklearn",
    hyperparameters={
        "n_estimators": 100,
        "random_state": 0,
    },
)

sklearn_estimator.fit({"train": trainpath, "test": testpath}, wait=True)
```

## Endpoint Deployment

The notebook deploys the trained model artifact with `SKLearnModel`:

```python
from sagemaker.sklearn.model import SKLearnModel

model = SKLearnModel(
    name=model_name,
    model_data=artifact,
    role="your-sagemaker-execution-role-arn",
    entry_point="script.py",
    framework_version=FRAMEWORK_VERSION,
)

predictor = model.deploy(
    initial_instance_count=1,
    instance_type="ml.m4.xlarge",
    endpoint_name=endpoint_name,
)
```

Sample prediction:

```python
predictor.predict(testX[features][:2].values.tolist())
```

Delete the endpoint after testing:

```python
sm_boto3.delete_endpoint(EndpointName=endpoint_name)
```

## Important Notes

- AWS resources can incur charges. Delete deployed endpoints when they are no
  longer needed.
- The notebook contains account-specific placeholders and historical values for
  the S3 bucket and IAM role. Replace them before running in your AWS account.
- `script.py` includes a `model_fn` function for SageMaker model loading. For
  endpoint inference, it should return the loaded model object:

  ```python
  def model_fn(model_dir):
      return joblib.load(os.path.join(model_dir, "model.joblib"))
  ```

- The training script assumes that the target column is the final column in the
  CSV file. If the CSV schema changes, keep `price_range` as the last column or
  update the script.

## Verification

The current `script.py` passes Python syntax compilation:

```bash
python -m py_compile script.py
```

Full local training requires the dependencies in `requirements.txt`: `sagemaker`,
`scikit-learn`, `pandas`, `numpy`, and `ipykernel`. The training script also
imports `joblib`, which is installed as a scikit-learn dependency.
