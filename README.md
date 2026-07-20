# Workflow CI MLflow - Oryza Valendio

Repository ini menjalankan retraining melalui MLflow Project, menyimpan direktori MLflow sebagai GitHub Actions artifact, lalu membangun dan push image menggunakan `mlflow models build-docker` bila secrets Docker Hub tersedia.

```bash
pip install -r MLProject/requirements.txt
mlflow run MLProject --env-manager local
```

Secrets untuk level Advanced: `DOCKERHUB_USERNAME` dan `DOCKERHUB_TOKEN`.
