# E3 Energy Forecasting AIaaS

Use case `E3`: previsão de energia com modelos por horizonte.

- horizontes servidos: `5m`, `10m`, `60m`
- conjunto de features adotado após estudo comparativo: `compact_plus_inv`
- serving:
  - `http://127.0.0.1:3005`
  - `http://127.0.0.1:3010`
  - `http://127.0.0.1:3060`
- weather:
  - treino com histórico Open-Meteo
  - inferência com auto-fetch opcional via Open-Meteo

## Arquitetura

```text
+--------------------------------------------------------------+
| Fontes de Dados                                              |
| - CSV telemetria/energia                                     |
| - solar_park_metadata.json                                   |
+-------------------------------+------------------------------+
                                |
                                v
+--------------------------------------------------------------+
| Treino E3                                                     |
| - time/lags/rolling                                           |
| - seleção de features                                         |
| - treino por horizonte                                        |
| - enriquecimento meteorológico                                |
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
| Promoção E3                                                   |
| - melhor run por horizonte                                    |
| - aliases @prod / @staging                                    |
+-------------------------------+------------------------------+
                                |
                                v
+--------------------------------------------------------------+
| Serving E3                                                    |
| - bentoml_5m  :3005                                           |
| - bentoml_10m :3010                                           |
| - bentoml_60m :3060                                           |
| - auto-fetch meteo opcional na inferência                     |
+--------------------------------------------------------------+
```

## Sequência

```text
                 |   Train   | OpenMeteo |  MLflow  | Promote | Bento | Test |
-----------------+-----------+-----------+----------+---------+-------+------+
1. preparar dados|---------->|           |          |         |       |      |
2. meteo treino  |---------->| archive   |          |         |       |      |
3. log treino    |---------->|           |--------->|         |       |      |
4. registar mdl  |---------->|           |--------->|         |       |      |
5. selecionar    |           |           |<---------|---------|       |      |
6. promover      |           |           |<---------|---------|       |      |
7. reload serve  |           |           |          |-------->|       |      |
8. inferência    |           |           |          |         |<------|------|
9. fetch meteo   |           |<--------------------------------------|      |
10. comparar     |           |           |<---------------------------------|
```

## Componentes

- treino: `repo/src/train.py`
- promoção: `repo/src/select_and_promote.py`
- serving: `repo/src/serving/service.py`
- cliente de teste: `repo/src/serving/client_test.py`
- deploy Bento: `deploy/docker-compose.yml`
- config Bento: `deploy/env/bentoml.env`

## Endpoints

- MLflow partilhado: `http://127.0.0.1:5000`
- Bento 5m: `http://127.0.0.1:3005`
- Bento 10m: `http://127.0.0.1:3010`
- Bento 60m: `http://127.0.0.1:3060`
- Prometheus partilhado: `http://127.0.0.1:9090`
- Grafana partilhado: `http://127.0.0.1:3001`

## Bootstrap

Subir a plataforma primeiro:

```bash
cd ../platform
bash bootstrap.sh
```

Depois subir o `E3`:

```bash
cd ../E3
bash bootstrap.sh
bash smoke_test.sh
```

Numa máquina nova, o serving sobe antes de existirem winners. O fluxo completo é `train -> promote -> reload`.
Como o `promote.sh` já assume `required_feature_set=compact_plus_inv` por defeito, uma máquina nova não volta a escolher o contrato antigo `v1`.

## Treino

### Wrapper rápido

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
bash jobs/train.sh
```

O wrapper rápido usa agora por defeito:
- `feature_set=compact_plus_inv`
- weather histórico via Open-Meteo apenas quando ativado
- vetor mais compacto para integração com a API da Simtel

### Treino com weather do site real

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
bash jobs/train.sh \
  ~/AMAZING6G/MLFLOW_BENTOML/E3/data/raw/1YearHistoricalData/gsy8b_inverter_data_fullyear_20251027_142339.csv \
  http://127.0.0.1:5000 \
  E3_GSY8B_Forecasting \
  1,2,12,60 \
  baseline,xgboost,randomforest,hgb \
  false \
  random \
  20 \
  4 \
  true \
  44.430876 \
  26.004572 \
  0.05 \
  6 \
  Europe/Bucharest \
  mlflow-artifacts:/ \
  ~/AMAZING6G/MLFLOW_BENTOML/E3/data/raw/1YearHistoricalData/solar_park_metadata.json \
  compact_plus_inv
```

Notas:
- os horizontes `1,2,12,60` são *steps* de 5 minutos
- equivalem a `5m`, `10m`, `60m`, `300m` no treino
- o wrapper de promoção atual promove `5m`, `10m` e `60m`
- o estudo comparativo de features indicou `compact_plus_inv` como melhor compromisso entre desempenho e simplicidade operacional
- reduz o vetor de treino de `42/43` features para cerca de `27` features
- o runtime atualmente validado já serve:
  - `5m`: `27` features
  - `10m`: `27` features
  - `60m`: `28` features

## Promoção

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
bash jobs/promote.sh http://127.0.0.1:5000 E3_GSY8B_Forecasting false true
```

Isto:
- escolhe o winner por horizonte
- por defeito considera apenas runs com `feature_set=compact_plus_inv`
- atualiza aliases no MLflow
- faz `reload` automático dos Bentos do `E3`

## Limpeza do registry antigo

Para remover versões antigas do registry que ainda usem `feature_set=v1`:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
bash jobs/cleanup_registry_versions.sh http://127.0.0.1:5000 compact_plus_inv true true
```

Se a lista estiver correta, apagar de facto:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
bash jobs/cleanup_registry_versions.sh http://127.0.0.1:5000 compact_plus_inv false true
```

Isto apaga apenas `model versions` antigas no MLflow Registry. Não apaga as runs do experimento.

## Healthcheck e testes

Healthcheck:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
bash jobs/healthcheck.sh
```

Teste end-to-end:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
bash jobs/integration_test_all.sh
```

## Inferência manual via curl

Endpoint:

- `POST /predict`

Payload:

```json
{
  "horizon": "5m",
  "timestamp_iso": "2025-06-01T11:30:00",
  "features": {
    "p_ac_system_w": 247812.7,
    "e_kwh_5m": 11.245,
    "p_ac_inv1_w": 102341.2,
    "p_ac_inv2_w": 95871.4,
    "p_ac_inv3_w": 49600.1,
    "srad_w_m2": 961.93,
    "t_celsius": 29.4,
    "hour": 11,
    "dayofweek": 6,
    "month": 6,
    "e_kwh_5m_lag1": 10.982,
    "e_kwh_5m_lag2": 10.761,
    "e_kwh_5m_lag12": 7.114,
    "p_ac_system_w_lag1": 241903.5,
    "p_ac_system_w_lag2": 236550.8,
    "p_ac_system_w_lag12": 158201.1,
    "e_kwh_5m_rollmean3": 10.996,
    "e_kwh_5m_rollstd3": 0.231,
    "e_kwh_5m_rollmean12": 9.874,
    "e_kwh_5m_rollstd12": 1.127,
    "p_ac_system_w_rollmean3": 242455.9,
    "p_ac_system_w_rollstd3": 4011.4,
    "p_ac_system_w_rollmean12": 215334.1,
    "p_ac_system_w_rollstd12": 22541.8
  }
}
```

Resposta:

```json
{
  "horizon": "5m",
  "prediction_kwh": 11.8939584538,
  "model_uri": "models:/E3_GSY8B_e_kwh_5m_h005m_winner@prod",
  "srad_threshold": 20.0,
  "weather_filled_features": [
    "meteo_temperature_2m_c",
    "meteo_relative_humidity_2m_pct",
    "meteo_precipitation_mm"
  ]
}
```

Comando `curl`:

```bash
curl -sS -X POST http://127.0.0.1:3005/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "horizon": "5m",
    "timestamp_iso": "2025-06-01T11:30:00",
    "features": {
      "p_ac_system_w": 247812.7,
      "e_kwh_5m": 11.245,
      "p_ac_inv1_w": 102341.2,
      "p_ac_inv2_w": 95871.4,
      "p_ac_inv3_w": 49600.1,
      "srad_w_m2": 961.93,
      "t_celsius": 29.4,
      "hour": 11,
      "dayofweek": 6,
      "month": 6,
      "e_kwh_5m_lag1": 10.982,
      "e_kwh_5m_lag2": 10.761,
      "e_kwh_5m_lag12": 7.114,
      "p_ac_system_w_lag1": 241903.5,
      "p_ac_system_w_lag2": 236550.8,
      "p_ac_system_w_lag12": 158201.1,
      "e_kwh_5m_rollmean3": 10.996,
      "e_kwh_5m_rollstd3": 0.231,
      "e_kwh_5m_rollmean12": 9.874,
      "e_kwh_5m_rollstd12": 1.127,
      "p_ac_system_w_rollmean3": 242455.9,
      "p_ac_system_w_rollstd3": 4011.4,
      "p_ac_system_w_rollmean12": 215334.1,
      "p_ac_system_w_rollstd12": 22541.8
    }
  }'
```

### O que o modelo espera na inferência

O serviço recebe um vetor de features já preparado, não o CSV cru.

Campos fixos:
- `horizon`: `5m`, `10m` ou `60m`
- `timestamp_iso`: usado para auto-fetch meteo quando necessário
- `features`: dicionário com as features do horizonte

O conjunto exato de features depende do modelo promovido em cada horizonte e do `feature_set` usado no treino.  
Para novas runs, a recomendação é usar `compact_plus_inv`.

No estado atualmente validado em serving:

- `5m`: `27` features
- `10m`: `27` features
- `60m`: `28` features

Famílias de features usadas:
- sinais instantâneos:
  - `p_ac_system_w`, `e_kwh_5m`, `p_ac_inv1_w`, `p_ac_inv2_w`, `p_ac_inv3_w`
  - `srad_w_m2`, `t_celsius`
- temporais:
  - `hour`, `dayofweek`, `month`
- lags:
  - `e_kwh_5m_lag*`, `p_ac_system_w_lag*`
- rolling:
  - `e_kwh_5m_rollmean*`, `e_kwh_5m_rollstd*`
  - `p_ac_system_w_rollmean*`, `p_ac_system_w_rollstd*`
- meteorologia:
  - `meteo_temperature_2m_c`
  - `meteo_relative_humidity_2m_pct`
  - `meteo_precipitation_mm`
  - opcionalmente `meteo_wind_speed_10m_ms` em horizontes mais longos

Isto reduz a complexidade de integração com a API da Simtel porque evita depender de:
- `m_ac_pf_cosphi`
- `m_ac_q_var`
- `m_ac_s_va`
- `m_ac_u_v`
- `m_ac_f_hz`
- lags de `srad_w_m2` e `t_celsius`
- rollings intermédios de janela `6`

Se `WEATHER_AUTO_FETCH=true`, podes omitir as features meteo e deixar o serviço preenchê-las com base em:
- `timestamp_iso`
- `WEATHER_LAT`
- `WEATHER_LON`
- `WEATHER_TIMEZONE`

Para gerar um payload válido a partir do dataset:

```bash
cd ~/AMAZING6G/MLFLOW_BENTOML/E3
python repo/src/serving/client_test.py \
  --data ~/AMAZING6G/MLFLOW_BENTOML/E3/data/raw/1YearHistoricalData/gsy8b_inverter_data_fullyear_20251027_142339.csv \
  --tracking-uri http://127.0.0.1:5000 \
  --api-url http://127.0.0.1:3005 \
  --horizon 5m \
  --weather-fetch-if-needed \
  --api-weather-source service \
  --print-payload
```

## Configuração de weather em serving

Em `deploy/env/bentoml.env`, o runtime está alinhado com o site validado:

- `WEATHER_LAT=44.430876`
- `WEATHER_LON=26.004572`
- `WEATHER_TIMEZONE=Europe/Bucharest`

Isto é importante para que a inferência Bento e a inferência local via MLflow produzam exatamente o mesmo resultado.

## Estrutura mínima

```text
E3/
├── data/raw/1YearHistoricalData/
├── deploy/
│   ├── docker-compose.yml
│   └── env/bentoml.env
├── jobs/
│   ├── train.sh
│   ├── promote.sh
│   ├── healthcheck.sh
│   ├── reload_all.sh
│   ├── integration_test.sh
│   └── integration_test_all.sh
└── repo/src/
    ├── train.py
    ├── select_and_promote.py
    └── serving/
        ├── service.py
        └── client_test.py
```
