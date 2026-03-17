# MLFLOW_BENTOML

Monorepo com dois use cases de AIaaS sobre uma plataforma comum:

- `platform/` -> MLflow, Prometheus, Grafana, cAdvisor
- `E1/` -> classificação binária de perfil CPE/UE (`normal` vs `active`) com `26` features adotadas após estudo comparativo
- `E3/` -> previsão de energia para múltiplos horizontes (`5m`, `10m`, `60m`) com conjuntos de `27/27/28` features adotados após estudo comparativo

## Arquitetura

```text
                         +----------------------+
                         |      platform/       |
                         | MLflow + Prometheus  |
                         | Grafana + cAdvisor   |
                         +----------+-----------+
                                    |
                    +---------------+---------------+
                    |                               |
                    v                               v
          +-------------------+           +-------------------+
          |        E1         |           |        E3         |
          | train / promote   |           | train / promote   |
          | Bento @ :3015     |           | Bentos @ 3005/    |
          | CPE classification|           | 3010/3060         |
          +-------------------+           +-------------------+
```

## Sequência

```text
1. subir platform
2. subir E1 e/ou E3
3. treinar modelos
4. promover winners no MLflow
5. rebuild/reload dos Bentos
6. validar via healthchecks e testes de integração
```

## Estado validado

Este fluxo já foi validado numa simulação de máquina nova:

1. reset da runtime local
2. bootstrap da `platform`
3. bootstrap do `E1`
4. `train + promote + deploy + integration tests` do `E1`
5. bootstrap do `E3`
6. `train + promote + reload + integration tests` do `E3`

## Pré-requisitos

- Docker + Docker Compose
- Python 3.12 para utilitários fora de Docker
- portas livres:
  - `5000` MLflow
  - `9090` Prometheus
  - `3001` Grafana
  - `8081` cAdvisor
  - `3015` E1 Bento
  - `3005`, `3010`, `3060` E3 Bento

## Instalação local opcional

Para correr treino, promoção e utilitários fora de Docker:

```bash
cd MLFLOW_BENTOML
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Bootstrap

`platform` deve subir primeiro. `E1` e `E3` podem subir em qualquer ordem.

```bash
cd platform && bash bootstrap.sh
cd ../E1 && bash bootstrap.sh
cd ../E3 && bash bootstrap.sh
```

## Máquina nova

Numa máquina nova, a infraestrutura sobe mesmo sem modelos já promovidos.  
Para serving útil, cada use case precisa de fazer pelo menos uma vez:

1. `train`
2. `promote`
3. `reload` ou `promote_and_deploy`

## Documentação

- [platform/README.md](platform/README.md)
- [E1/README.md](E1/README.md)
- [E3/README.md](E3/README.md)
