# knob-senses

Projeto de estimação contemporânea da potência ativa em corrente alternada (PCA)
de inversores fotovoltaicos a partir de irradiância no plano dos módulos,
temperatura ambiente e temperatura estimada do módulo. A estimativa usa as
variáveis do mesmo intervalo e não depende da série de potência. O modelo
escolhido, um MLP de 1 h quantizado para `int8`, roda no ESP32-S3 com TensorFlow
Lite Micro. O ensaio cobre três inversores e lacunas artificiais de 6 h a 10 d.

## Resultados principais

| Etapa | Resultado |
|---|---|
| Base | 410 451 registros brutos; 401 087 retidos após os filtros |
| MLP 1 h, teste de 2025 em E1 | MAE 0,0543 kW; RMSE 0,0688 kW; R² 0,9807; viés +0,0028 kW |
| RF 1 h, mesmo teste | MAE 0,0664 kW; RMSE 0,0835 kW; R² 0,9717; viés +0,0022 kW |
| Regressão linear 1 h, sem correção | MAE 0,1168 kW; R² 0,9048 |
| Regressão linear calibrada, 1 h | MAE 0,0802 kW; o MLP reduz o MAE em 32,3% |
| MLP embarcado `int8`, três inversores | 12 126 registros; MAE 0,0584 kW; RMSE 0,0765 kW; R² 0,9757; viés +0,0145 kW |
| Por inversor | E1 0,0548 kW; E2 0,0629 kW; E3 0,0576 kW |
| Arquivo quantizado | 19,27 KiB contra 44,86 KiB em ponto flutuante, cerca de 57% menor |
| Inferência média | 991,9 µs bruta; 980,3 µs sem aquecimento |
| Lacunas artificiais | 551 observações; MAE 0,0555 kW dentro e 0,0586 kW fora |
| Interpolação linear | MAE 0,6008 kW nas mesmas lacunas |

Os valores offline de MLP e RF vêm da avaliação de 2025 em E1; o MLP de 1 h
aparece antes da limitação física final, e a comparação pareada aplica o clip.
As métricas usadas são MAE, RMSE, R², viés e P90. O MAPE existe no servidor,
mas não é usado nos resultados.

## Estrutura do repositório

```
docs/figuras/  figuras dos resultados
notebooks/     preparação, análise, treino, ensaio e análise do ensaio
models/src/    contrato, dados, métricas, servidor e modelos (RF e MLP)
src/           firmware do ESP32-S3 e wrappers dos modelos
include/       headers dos modelos
lib/           bibliotecas geradas (RF), TFLite Micro e Edge Impulse legado
data/raw/      CSVs brutos por estação e ano
data/splits/   treino, calibração e teste, com a coluna freq
dist/          artefatos treinados e quantizados por granularidade
results/       tabelas, gráficos e logs do ensaio
utils/         scripts de exportação, quantização, geração e verificação
platformio.ini ambientes rf, mlp-tflite e mlp-ei
```

## Começando

### Ambiente Python

Há um único `.venv`, com Python 3.13.13, TensorFlow 2.21 e Keras 3.15. O Python
do PATH é o embutido do ESP-IDF, então não use `python` diretamente para os
notebooks.

```bash
.venv/Scripts/python.exe -m pip install -e .
```

O `pyproject.toml` usa hatchling e uma única distribuição (`knob-sense-models`)
com os módulos `common`, `rf` e `mlp`. Não use `uv sync`: ele recria o ambiente
e derruba as dependências instaladas.

Os notebooks declaram o kernel `python3`, que resolve pelo PATH e pode cair no
Python do ESP-IDF. Para executar pela linha de comando, passe o kernel
explicitamente:

```bash
.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.kernel_name=knob-senses notebooks/dataset_prep.ipynb
```

### Firmware

```bash
pio run -e mlp-tflite -t upload   # caminho principal (MLP int8, TFLite Micro)
pio run -e rf -t upload           # Random Forest com emlearn
pio run -e mlp-ei -t upload       # legado: Edge Impulse
pio device monitor
```

O upload e o monitor usam a UART/CH343 em `COM28`; o ensaio usa a CDC do USB
nativo em `COM29`. Feche o OpenOCD antes do ensaio, porque a porta CDC não
admite duas aberturas.

## Dados

### Base

- `data/raw/ifpee*.csv`: nove arquivos de 5 min, apenas período diurno (ângulo
  zenital ≤ 80° na origem). `ifpee1` tem 2021 a 2025; `ifpee2` e `ifpee3`,
  2024 e 2025.
- Total bruto: 410 451 registros. Após remover 76 sem PCA e aplicar os filtros,
  restam 401 087.
- Filtros: apagão (PCA nula com `ghit > 50`), irradiância baixa (`ghit < 5`),
  temperatura ambiente ≥ 50 °C e saturação (`PCA ≥ 2 kW`). A saturação é
  excluída, não ceifada.
- Zeros remanescentes com `5 ≤ ghit ≤ 50 W/m²` são observações válidas. No
  ensaio embarcado, as nove referências de potência nula participam de todas as
  métricas reportadas.

### Preparação e partição

`notebooks/dataset_prep.ipynb` reúne os CSVs, aplica os filtros, agrega por média
nas quatro resoluções e grava os splits. A média diária usa apenas as
observações diurnas existentes, não um intervalo contínuo de 24 h.

`data/splits/{train,calibration,test}.csv` empilham as quatro frequências,
identificadas pela coluna `freq`. Os arquivos `data/splits/test/{inversor}.csv`
repetem 2025 de cada usina.

| split | 5 min | 10 min | 1 h | 1 d | total |
|---|---:|---:|---:|---:|---:|
| treino (E1, 2021 a jun/2024) | 156 440 | 79 065 | 14 133 | 1 250 | 250 888 |
| calibração (E1, 2024H2) | 22 533 | 11 366 | 2 033 | 182 | 36 114 |
| teste (2025) | 44 911 | 22 637 | 4 042 | 354 | 71 944 |

A partição é cronológica, sem embaralhamento. E1 é usado no treino e na
calibração; E2 e E3 não participam do treino nem da calibração, e o ensaio
embarcado usa o teste de 2025 das três usinas. A granularidade do ensaio é 1 h:
4 042 pares por inversor e 12 126 no total.

O CSV tem as colunas `inversor, datetime, PCA, ghit, ioeff, jacques, kc, kt,
pvsyst_cell, sandia, sandia_cell, temp_amb, freq`. O contrato usa apenas
`temp_amb`, `ghit` e `jacques`, nessa ordem, e o alvo `PCA`. Não há lag nem
coluna derivada da série de potência.

### Análise

`notebooks/dataset_analysis.ipynb` faz a análise exploratória, incluindo a razão
`PCA/ghit` por mês para o diagnóstico de degradação.
`notebooks/analise_ensaio.ipynb` gera a análise final do ensaio e as figuras
usadas nos resultados.

## Modelos

O contrato fica em `models/src/common/contract.py`:

```python
RF_FEATURES = ("temp_amb", "ghit", "jacques")
TARGET = "PCA"
INDEX = "datetime"
SEED = 42
TRAIN_INVERSOR = "ifpee1"
GRANULARIDADES = ("5min", "10min", "1h", "1D")
```

### Random Forest

`notebooks/treino_random_forest.ipynb` avalia 14 configurações por granularidade,
seleciona entre as duas melhores por R² na calibração de 2024H2 a de menor tempo
de inferência e gera a biblioteca C em `lib/knob-senses-rf/` com emlearn. A
configuração selecionada varia com a resolução; a lista completa está em
`results/treino_rf/configs_rf.md`.

A biblioteca recebe grandeza bruta, normaliza internamente por z-score e devolve
kW já limitado à faixa física `[0, 2]`. A verificação nativa compara o C gerado
com o sklearn em `models/src/common/verify.py`.

### MLP

`notebooks/treino_mlp.ipynb` treina a rede local e exporta os artefatos em
`dist/<freq>/`: `modelo.keras`, `modelo.tflite`, `modelo_quantizado.tflite`,
`normalizacao.json` e `transformacao_alvo.json`.

- Entrada: 3 features, min-max ajustado apenas no treino.
- Alvo: PCA média em kW, com Box-Cox ajustado no treino e inversa no
  pós-processamento.
- Arquitetura: `Dense(128) → Dense(64) → Dense(32)`, ReLU, dropout 0,1, saída
  linear.
- Loss: Huber; parada antecipada monitorando `val_mae`; `ReduceLROnPlateau`.
- Hiperparâmetros por granularidade no notebook de treino.

O MLP de 1 h é o modelo do ensaio. Ele foi quantizado para `int8` com TensorFlow
Lite Micro e executado no ESP32-S3. O caminho `mlp-tflite` usa
`lib/knob-mlp-tflite` e o runtime `esp-tflite-micro`/`esp-nn` em `tools/`.

### Comparação em 1 h

| Modelo | MAE (kW) | RMSE (kW) | R² | Viés (kW) |
|---|---:|---:|---:|---:|
| Regressão linear, sem correção | 0,1168 | 0,1531 | 0,9048 | +0,1140 |
| Random Forest | 0,0664 | 0,0835 | 0,9717 | +0,0022 |
| MLP | **0,0543** | **0,0688** | **0,9807** | +0,0028 |
| Regressão linear calibrada | 0,0802 | 0,1022 | n/d | n/d |

Os valores de MLP e RF são da avaliação offline; o MLP de 1 h aparece antes da
limitação física final, e a comparação pareada aplica o clip. A linha calibrada
vem da avaliação com correção de viés e não reporta R² nem viés. O MLP tem MAE
cerca de 18% menor que o RF e 32,3% menor que a regressão linear calibrada. A
tabela completa das quatro resoluções está em `results/treino_mlp/metricas_mlp.md`
e `results/treino_rf/metricas_rf.md`.

### Ensaio embarcado

O ensaio levou o MLP de 1 h quantizado para `int8` ao ESP32-S3. No conjunto
pareado de 4 042 pares de E1, o MAE passou de 0,054260 kW em ponto flutuante para
0,054795 kW após a quantização no computador e 0,054815 kW na placa. Nos três
inversores, o MAE foi de 0,0584 kW e o R² de 0,9757. O tempo médio de inferência
foi de 991,9 µs.

## Firmware e ensaio

### Ambientes

| env | modelo | biblioteca | estado |
|---|---|---|---|
| `rf` | Random Forest com emlearn | `lib/knob-senses-rf` | atual |
| `mlp-tflite` | MLP `int8` com TFLite Micro | `lib/knob-mlp-tflite` | caminho atual |
| `mlp-ei` | MLP com SDK do Edge Impulse | `lib/knob-senses` | legado, mantido para comparação |

O `src/main.cpp` escolhe o modelo por `-DMODEL_RF`, `-DMODEL_MLP` ou
`-DMODEL_MLP_TFLITE`. O env `mlp-ei` usa o impulso v9 do Edge Impulse, cuja ordem
de eixos e normalização não coincidem com o modelo local atual. Não use esse
caminho em um ensaio novo sem reexportar o impulso e conferir o scaler.

### Protocolo

O ensaio usa mensagens binárias little-endian sobre USB CDC Serial, em lotes:

| mensagem | sentido | formato |
|---|---|---|
| handshake | host → ESP32 | `0x52` (RESET) ou `0x4B` (RESUME) |
| lote de amostras | host → ESP32 | `0x01` + base u32 + n u32 + n × 3 `float32` |
| lote de predições | ESP32 → host | `0x03` + base u32 + n u32 + n × `float32` + n × `uint32` (µs) |
| fim do dataset | host → ESP32 | `0x01` + base u32 + n = 0 |

O cabeçalho tem nove bytes (tipo, base e contagem). O lote tem no máximo 64
amostras. O firmware é apátrida por lote: em timeout, o host envia RESUME e
retransmite o mesmo lote, que é idempotente. O timeout é de 2 s no firmware e
5 s no servidor. Cada usina tem 4 042 linhas e roda em cerca de 8 s.

### Servidor de teste

`notebooks/model_teste.ipynb` abre a CDC (`COM29`), serve o teste de 2025 na
granularidade de 1 h e grava `results/ensaio/{inversor}_val.csv` e
`results/ensaio/board_test.csv`. O notebook `notebooks/analise_ensaio.ipynb`
gera `results/analise_final.md` e as figuras.

O log tem uma linha por amostra (`sample, pred, real, err, inference_us,
inversor, gap, gap_size`) e as métricas MAE, RMSE, R², viés, P90 e tempo de
inferência. O MAPE ainda existe no código do servidor, mas não é usado nos
resultados.

### Notas de firmware

| Sintoma | Causa | Solução |
|---|---|---|
| header não encontrado | `lib_ldf_mode` no padrão `chain` | use `lib_ldf_mode = deep+` |
| biblioteca some do build | `library.json` sem `"frameworks": "arduino"` | declare o framework |
| `multiple definition` no Edge Impulse | `ei_run_classifier.h` em mais de um `.cpp` | inclua em um único wrapper |
| predição colapsa num valor fixo | dado chegou em z-score e a lib normalizou de novo | mande grandeza bruta ao RF |
| ordem de features trocada | falha silenciosa | confira `contract.RF_FEATURES` e `KNOB_RF_ORDEM` |
| porta serial ocupada | OpenOCD ou monitor aberto | feche o outro acesso ao COM |
| notebook não importa `common` | kernel caindo no Python do ESP-IDF | use o kernel `knob-senses` |

## Resultados

As tabelas e figuras dos resultados são geradas pelos notebooks e copiadas para
`docs/figuras/` quando necessário. Os arquivos de referência são:

- `results/analise_final.md`: série, métricas por inversor, lacunas, tempo de
  inferência e figuras.
- `results/treino_mlp/metricas_mlp.md`: métricas do MLP nas quatro resoluções.
- `results/treino_rf/metricas_rf.md`: métricas do RF e da regressão linear.
- `results/ensaio/`: logs por inversor e métricas do servidor; a execução final
  de 12 126 registros está consolidada em `results/analise_final.md` e
  `results/ensaio/board_test.csv`.

### Lacunas artificiais

Foram inseridos 18 blocos, seis por inversor, com durações de 6 h, 24 h, 3 d e
10 d, totalizando 551 observações. O MAE dentro das lacunas foi de 0,0555 kW,
próximo ao de fora (0,0586 kW). A interpolação linear entre as extremidades,
possível apenas após a retomada da telemetria, teve MAE de 0,6008 kW. O erro
agregado não cresceu de forma monotônica com a duração: foi maior em 6 h
(0,0919 kW) e menor em 3 d (0,0480 kW). O ensaio não isola efeitos causais; a
leitura é descritiva.

## Limitações e pendências

- A validação em campo permanece pendente: o ensaio reproduz dados históricos
  enviados pelo computador, sem aquisição autônoma na planta.
- O treinamento e a calibração usaram apenas E1; E2 e E3 avaliam transferência
  na mesma planta, não generalização para outras plantas ou fabricantes.
- As observações em saturação foram excluídas; as métricas globais podem ser
  otimistas nesse regime, cujo erro não foi medido.
- O RF não teve erro medido no ensaio embarcado; os resultados de placa se
  referem ao MLP.
- A calibração de viés é uma constante por modelo e granularidade; o viés
  condicional por faixa de potência não foi analisado.
- O env `mlp-ei` é legado e não está alinhado com o modelo local; a pipeline
  atual usa `mlp-tflite`.
- O servidor ainda calcula MAPE, mas ele não é usado nos resultados.
- O `server.check_axis_order()` existe, mas não é chamado automaticamente pelo
  notebook de ensaio; rode-o à mão antes de transmitir.

## Mapa de arquivos

```
docs/figuras/                 figuras dos resultados
notebooks/
  dataset_prep.ipynb          filtros, agregação e splits
  dataset_analysis.ipynb      análise exploratória e eficiência
  treino_random_forest.ipynb  treino e geração da lib C do RF
  treino_mlp.ipynb            treino e exportação do MLP
  model_teste.ipynb           servidor de ensaio
  analise_ensaio.ipynb        análise final e figuras
models/src/
  common/                     contrato, dados, paths, métricas, servidor, plots e verificação
  rf/                         treino e geração do RF
  mlp/                        MLP Keras e exportação
src/
  main.cpp                    cliente de ensaio e seleção do modelo
  rf_model.cpp                wrapper do RF
  mlp_model.cpp               wrapper do Edge Impulse (legado)
  mlp_model_tflite.cpp        wrapper do TFLite Micro
include/                      headers dos modelos
lib/
  knob-senses-rf/             RF gerado pelo notebook
  knob-mlp-tflite/            modelo TFLite Micro embutido
  knob-senses/                Edge Impulse legado
data/
  raw/                        CSVs brutos
  splits/                     treino, calibração e teste por frequência
dist/                         modelos e transformações por granularidade
results/                      tabelas, figuras e logs
utils/                        scripts de exportação, quantização e verificação
platformio.ini                ambientes rf, mlp-tflite e mlp-ei
```
