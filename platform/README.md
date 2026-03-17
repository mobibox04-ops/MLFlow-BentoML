# AMAZING6G Platform

Stack partilhada para os use cases do projeto.

## Serviços partilhados

- MLflow: `http://127.0.0.1:5000`
- Prometheus: `http://127.0.0.1:9090`
- Grafana: `http://127.0.0.1:3001`
- cAdvisor: `http://127.0.0.1:8081`

## Pré-requisitos

- Docker instalado
- Docker Compose disponível via `docker compose`
- opcional para jobs locais: `pip install -r ../requirements.txt`
- portas livres:
  - `5000`
  - `9090`
  - `3001`
  - `8081`
  - `3005`, `3010`, `3060`, `3015` para os Bentos dos use cases

## Bootstrap

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/platform
bash bootstrap.sh
```

## Smoke test

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/platform
bash smoke_test.sh
```

## Storage MLflow

O storage default da plataforma fica em:
- `platform/state/mlflow`

Isto permite clonar o repositório numa máquina nova e arrancar a stack sem depender de pastas do E1 ou do E3.

Se quiseres migrar o histórico antigo de uma instalação anterior baseada no E3:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/platform
bash migrate_existing_mlflow.sh
```
