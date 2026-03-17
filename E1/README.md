# E1 CPE Profile Detection AIaaS

Use case `E1`: classificação binária de perfil de tráfego CPE/UE.

- classes servidas: `normal` e `active`
- datasets de treino: `CPE_normal.csv`, `CPE_medium.csv`, `CPE_high.csv`
- cenário de transição: `CPE_normal_medium.csv`
- serving: BentoML em `http://127.0.0.1:3015`
- conjunto de features adotado após estudo comparativo: `compact_stats` (`26` features)

## Arquitetura

```text
+--------------------------------------------------------------+
| Datasets CPE (Orange)                                        |
| - CPE_normal.csv                                             |
| - CPE_medium.csv                                             |
| - CPE_high.csv                                               |
| - CPE_normal_medium.csv                                      |
+-------------------------------+------------------------------+
                                |
                                v
+--------------------------------------------------------------+
| Treino E1 (host local)                                       |
| - windowing temporal fixo                                    |
| - features estatísticas por janela                           |
| - modelos baseline / logreg / randomforest / hgb             |
+-------------------------------+------------------------------+
                                |
                                v
+--------------------------------------------------------------+
| Platform partilhada                                           |
| - MLflow / Prometheus / Grafana / cAdvisor                    |
+-------------------------------+------------------------------+
                                |
                                v
+--------------------------------------------------------------+
| Promoção E1                                                   |
| - seleção do melhor run                                       |
| - atualização do MODEL_URI do Bento                           |
+-------------------------------+------------------------------+
                                |
                                v
+--------------------------------------------------------------+
| Serving E1                                                    |
| - e1-aiaas :3015                                              |
| - modelo carregado do MLflow Registry                         |
+--------------------------------------------------------------+
```

## Sequência

```text
             | Train E1 | MLflow | Promote E1 | Bento E1 | Test |
-------------+----------+--------+------------+----------+------+
1. windowing |--------->|        |            |          |      |
2. train/log |--------->|------->|            |          |      |
3. pick best |          |<-------|------------|          |      |
4. register  |          |<-------|------------|          |      |
5. sync URI  |          |        |----------->|          |      |
6. rebuild   |          |        |----------->|          |      |
7. reload    |          |        |----------->|          |      |
8. predict   |          |        |            |<---------|------|
9. compare   |          |<--------------------------------|------|
```

## Componentes

- treino: `repo/src/train_cpe_profile.py`
- promoção: `repo/src/select_and_promote_cpe_profile.py`
- serving: `repo/src/serving/service.py`
- cliente de teste: `repo/src/serving/client_test.py`
- deploy Bento: `deploy/docker-compose.yml`
- config Bento: `deploy/env/bentoml.env`

## Endpoints

- MLflow partilhado: `http://127.0.0.1:5000`
- Bento E1: `http://127.0.0.1:3015`
- Prometheus partilhado: `http://127.0.0.1:9090`
- Grafana partilhado: `http://127.0.0.1:3001`

## Bootstrap

Subir a plataforma primeiro:

```bash
cd ../platform
bash bootstrap.sh
```

Depois subir o `E1`:

```bash
cd ../E1
bash bootstrap.sh
bash smoke_test.sh
```

Numa máquina nova, o Bento pode subir com `loaded_models: []` até existir um modelo promovido. Isso é esperado.

## Treino

Wrapper recomendado:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E1
bash jobs/train_cpe_profile.sh
```

Equivalente explícito:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E1/repo/src
python train_cpe_profile.py \
  --data-dir ~/AMAZING6G/MLFLOW_BENTOML/E1/data/raw \
  --tracking-uri http://127.0.0.1:5000 \
  --experiment E1_CPE_Profile_Detection \
  --window-seconds 60 \
  --stride-seconds 60 \
  --min-points 4 \
  --feature-selection-method compact_stats \
  --models baseline,logreg,randomforest,hgb
```

Teste local sem criar runs/modelos no MLflow:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E1/repo/src
python train_cpe_profile.py \
  --data-dir ~/AMAZING6G/MLFLOW_BENTOML/E1/data/raw \
  --window-seconds 60 \
  --stride-seconds 60 \
  --min-points 4 \
  --models baseline,logreg,randomforest,hgb \
  --feature-selection-method compact_stats \
  --no-mlflow
```

O comando acima treina e imprime métricas no terminal, mas não cria runs nem modelos no MLflow.

## Promoção e deploy

Tudo numa etapa:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E1
bash jobs/promote_and_deploy_cpe_profile.sh
```

Fluxo usado:
- promove o winner no MLflow
- atualiza `deploy/env/bentoml.env`
- faz rebuild do Bento
- espera pelo `/health`
- faz `reload`
- corre healthcheck

## Healthcheck e testes

Healthcheck:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E1
bash jobs/healthcheck.sh http://127.0.0.1:3015
```

Teste end-to-end:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E1
bash jobs/integration_test_all.sh \
  ~/AMAZING6G/MLFLOW_BENTOML/E1/data/raw \
  http://127.0.0.1:5000 \
  http://127.0.0.1:3015 \
  60
```

## Inferência manual via curl

Endpoint:

- `POST /predict`

Payload:

```json
{
  "features": {
    "point_count": 12,
    "URLLC_Received_thrp_Mbps_mean": 228.4,
    "URLLC_Received_thrp_Mbps_std": 11.2,
    "URLLC_Received_thrp_Mbps_p95": 240.7,
    "URLLC_Received_thrp_Mbps_delta": 4.6,
    "URLLC_Received_thrp_Mbps_slope": 0.31,
    "URLLC_Sent_thrp_Mbps_mean": 8.4,
    "URLLC_Sent_thrp_Mbps_std": 0.9,
    "URLLC_Sent_thrp_Mbps_p95": 9.8,
    "URLLC_Sent_thrp_Mbps_delta": 0.2,
    "URLLC_Sent_thrp_Mbps_slope": 0.01,
    "URLLC_BytesReceived_mean": 1710000.0,
    "URLLC_BytesReceived_std": 43000.0,
    "URLLC_BytesReceived_p95": 1765000.0,
    "URLLC_BytesReceived_delta": 52000.0,
    "URLLC_BytesReceived_slope": 4100.0,
    "URLLC_BytesSent_mean": 61000.0,
    "URLLC_BytesSent_std": 4200.0,
    "URLLC_BytesSent_p95": 68000.0,
    "URLLC_BytesSent_delta": 3000.0,
    "URLLC_BytesSent_slope": 280.0,
    "dl_ul_mean_ratio": 27.19,
    "dl_ul_std_ratio": 3.42,
    "dl_burstiness": 0.05,
    "ul_burstiness": 0.11,
    "bytes_dl_ul_ratio": 28.03
  }
}
```

Resposta:

```json
{
  "problem_type": "normal_vs_active",
  "window": "60s",
  "prediction_label": "active",
  "model_uri": "models:/m-..."
}
```

Comando `curl`:

```bash
curl -sS -X POST http://127.0.0.1:3015/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "features": {
      "point_count": 12,
      "URLLC_Received_thrp_Mbps_mean": 228.4,
      "URLLC_Received_thrp_Mbps_std": 11.2,
      "URLLC_Received_thrp_Mbps_p95": 240.7,
      "URLLC_Received_thrp_Mbps_delta": 4.6,
      "URLLC_Received_thrp_Mbps_slope": 0.31,
      "URLLC_Sent_thrp_Mbps_mean": 8.4,
      "URLLC_Sent_thrp_Mbps_std": 0.9,
      "URLLC_Sent_thrp_Mbps_p95": 9.8,
      "URLLC_Sent_thrp_Mbps_delta": 0.2,
      "URLLC_Sent_thrp_Mbps_slope": 0.01,
      "URLLC_BytesReceived_mean": 1710000.0,
      "URLLC_BytesReceived_std": 43000.0,
      "URLLC_BytesReceived_p95": 1765000.0,
      "URLLC_BytesReceived_delta": 52000.0,
      "URLLC_BytesReceived_slope": 4100.0,
      "URLLC_BytesSent_mean": 61000.0,
      "URLLC_BytesSent_std": 4200.0,
      "URLLC_BytesSent_p95": 68000.0,
      "URLLC_BytesSent_delta": 3000.0,
      "URLLC_BytesSent_slope": 280.0,
      "dl_ul_mean_ratio": 27.19,
      "dl_ul_std_ratio": 3.42,
      "dl_burstiness": 0.05,
      "ul_burstiness": 0.11,
      "bytes_dl_ul_ratio": 28.03
    }
  }'
```

### O que o modelo espera na inferência

O modelo não recebe a série bruta. Recebe um vetor já agregado numa janela de `60s`.

O vetor esperado recomendado tem `26` features numéricas:

- `point_count`
- para cada coluna base:
  - `URLLC_Received_thrp_Mbps`
  - `URLLC_Sent_thrp_Mbps`
  - `URLLC_BytesReceived`
  - `URLLC_BytesSent`
- estatísticas por coluna:
  - `mean`, `std`, `p95`, `delta`, `slope`
- features derivadas:
  - `dl_ul_mean_ratio`
  - `dl_ul_std_ratio`
  - `dl_burstiness`
  - `ul_burstiness`
  - `bytes_dl_ul_ratio`

O payload `curl` acima já está alinhado com este vetor compacto final.

Este conjunto é o mais indicado para integração com a API da Orange porque:

- reduz o número de campos a calcular em tempo real
- remove estatísticas muito redundantes
- mantém diversidade suficiente de sinal
- simplifica o payload e o debug da API
- manteve desempenho praticamente igual ao baseline completo no teste local

Para gerar um payload válido a partir de um CSV real:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E1
python repo/src/serving/client_test.py \
  --data ~/AMAZING6G/MLFLOW_BENTOML/E1/data/raw/CPE_medium.csv \
  --tracking-uri http://127.0.0.1:5000 \
  --api-url http://127.0.0.1:3015 \
  --window-seconds 60 \
  --print-payload
```

## Estrutura mínima

```text
E1/
├── data/raw/
├── deploy/
│   ├── docker-compose.yml
│   └── env/bentoml.env
├── jobs/
│   ├── train_cpe_profile.sh
│   ├── promote_cpe_profile.sh
│   ├── promote_and_deploy_cpe_profile.sh
│   ├── healthcheck.sh
│   ├── reload_all.sh
│   ├── integration_test.sh
│   └── integration_test_all.sh
└── repo/src/
    ├── train_cpe_profile.py
    ├── select_and_promote_cpe_profile.py
    └── serving/
        ├── service.py
        └── client_test.py
```
