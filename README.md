# AI Platform Engineering POC

A production-pattern AI/ML platform engineering toolkit demonstrating end-to-end MLOps infrastructure on AWS.

## What This Demonstrates

- **MLflow experiment tracking** — run management, metric logging, artifact storage on S3, model registry with staging/production transitions
- **SageMaker training job orchestration** — training job lifecycle management via boto3 (mocked with moto for testing)
- **S3 data lake management** — dataset versioning, lifecycle policies, access control, and catalogue automation
- **ML pipeline monitoring** — health checks, training job status polling, pipeline SLO tracking
- **GitHub Actions ML CI/CD** — workflow templates for model build, scan, register, and deploy
- **Terraform IaC** — AWS modules for EKS, ECR, S3, SageMaker domain, and IAM

## Stack

| Layer | Technology |
|-------|-----------|
| Cloud | AWS (SageMaker, EKS, S3, ECR, IAM, CloudWatch) |
| IaC | Terraform |
| MLOps | MLflow, boto3 |
| Language | Python 3.11 |
| Testing | pytest, moto |
| CI/CD | GitHub Actions |
| Containers | Docker |

## Structure

```
ai-platform-engineering-poc/
├── README.md
├── requirements.txt
├── .gitignore
├── terraform/
│   ├── main.tf              # EKS, SageMaker, ECR, S3 modules
│   ├── variables.tf
│   └── outputs.tf
├── src/
│   ├── mlflow_manager.py         # Experiment tracking + model registry
│   ├── sagemaker_orchestrator.py # Training job lifecycle management
│   ├── data_lake_manager.py      # S3 data lake operations
│   └── pipeline_monitor.py       # Pipeline health + SLO checks
├── .github/workflows/
│   └── ml_cicd.yml              # ML model CI/CD pipeline
└── tests/
    ├── test_mlflow_manager.py    (12 tests)
    ├── test_sagemaker.py         (12 tests)
    ├── test_data_lake.py         (12 tests)
    └── test_pipeline_monitor.py  (12 tests)
```

## Running Tests

```bash
pip install -r requirements.txt
pytest tests/ -v
```

## Key Design Patterns

- **Model registry promotion** — automated staging → production transition with approval gates
- **Training job idempotency** — job naming with content hash prevents duplicate runs
- **Data lake versioning** — S3 object versioning + metadata tagging for reproducible training datasets
- **Observability-first** — every pipeline stage emits structured metrics for Grafana dashboards

## Author

Mourya Padmanabhuni — [GitHub](https://github.com/mouryapt) | [LinkedIn](https://www.linkedin.com/in/mourya-padmanabhuni/)
