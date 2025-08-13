# Hortech RPi Vision — Projeto de visão computacional para horta automatizada

Esse pacote contém scripts para capturar uma foto diária (GoPro via rede ou câmera USB), estimar área da planta e detectar sinais de pragas usando um classificador TFLite (MobileNetV2 transfer learning).

## Conteúdo
- capture.py: captura imagem da GoPro via HTTP ou de uma webcam USB.
- preprocess.py: pré-processamento e segmentação simples por cor (máscara verde) para estimativa de área.
- detect.py: inferência TFLite (usa tflite-runtime se disponível).
- export.py: exporta resultados para results.csv e results.json.
- main.py: orquestrador para rodar diariamente (cron).
- train.py / convert_tflite.py: scripts para treinar e converter modelo (rodar em PC/Colab com GPU).
- requirements.txt: dependências mínimas.

## Deploy rápido no Raspberry Pi
1. Copie models/model.tflite para a pasta `models/` no RPi (o modelo deve ser gerado em um PC/Colab e convertido).
2. Instale dependências. Para tflite-runtime prefira a wheel oficial (procure pela versão compatível com seu SO/arch).
3. Teste rodando: `python3 main.py` (criará imagens na pasta images/ e registrará results.csv/json).
4. Agende um cron: `crontab -e` -> `0 08 * * * /usr/bin/python3 /home/pi/hortech_rpi_vision/main.py >> /home/pi/hortech_rpi_vision/log.txt 2>&1`

## Datasets sugeridos (treino)
- PlantVillage (Kaggle/GitHub)
- PlantDoc (GitHub/RoboFlow)
- Outros datasets em Kaggle com "plant disease"

## Observações
- Ajuste a faixa HSV em preprocess.py conforme iluminação da GoPro.
- Para medir em cm, coloque um objeto de referência fixo na cena para converter pixels->cm.
- Se quiser, posso incluir script que salva imagens anotadas com máscaras/bboxes também.
