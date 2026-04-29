# Projeto de Classificação de Cálculo Renal (Pedra nos Rins)

Este documento descreve o plano de execução para um projeto de Machine Learning focado em imagens médicas, utilizando a metodologia **CRISP-DM** (Cross-Industry Standard Process for Data Mining).

**Objetivo Central:** Classificação binária de imagens (Pedra nos Rins vs. Normal) a partir do dataset [Kidney Stone Dataset Splitted](https://www.kaggle.com/datasets/srinivasbece/kindey-stone-dataset-splitted).

---

## 1. Business Understanding (Entendimento do Negócio)

Nesta fase inicial, o foco é compreender os objetivos e requisitos do projeto sob a perspectiva da aplicação prática.

*   **Objetivo do Projeto:** Desenvolver um modelo de visão computacional capaz de identificar automaticamente a presença de cálculos renais em exames de imagem.
*   **Contexto e Justificativa:** A detecção automatizada pode atuar como uma ferramenta de triagem para auxiliar médicos radiologistas e urologistas, agilizando o diagnóstico e servindo como uma segunda opinião para reduzir falsos negativos.
*   **Critérios de Sucesso:**
    *   **Técnico:** Alcançar uma performance superior a um baseline estabelecido (ex: Acurácia e F1-Score > 85%).
    *   **Clínico/Negócio:** O modelo deve priorizar o **Recall (Sensibilidade)** para a classe positiva (Pedra), pois na área médica, deixar de diagnosticar uma condição existente (falso negativo) é geralmente mais arriscado do que um alarme falso (falso positivo).

## 2. Data Understanding (Entendimento dos Dados)

Fase de coleta e familiarização com os dados para identificar problemas de qualidade e os primeiros *insights*.

*   **Fonte de Dados:** Dataset obtido via Kaggle. O usuário fará o download manualmente.
*   **Escopo Restrito:** Como o objetivo é estritamente **classificação binária**, a análise se concentrará apenas nas imagens correspondentes a `Stone` (com pedra) e `Normal` (sem pedra). Caso o dataset possua outras anomalias (ex: cistos, tumores), essas pastas deverão ser ignoradas ou agrupadas.
*   **Atividades Chave:**
    *   **Exploração Visual:** Inspecionar amostras de imagens de ambas as classes para entender o tipo de exame (ex: tomografia, ultrassom) e as características visuais da anomalia.
    *   **Análise de Distribuição:** Verificar o balanceamento das classes. Existem mais imagens "Normais" do que com "Pedras"? Se sim, técnicas de balanceamento serão necessárias.
    *   **Qualidade:** Checar se há imagens corrompidas, com resoluções muito divergentes ou ruído extremo.

## 3. Data Preparation (Preparação dos Dados)

Esta fase costuma consumir a maior parte do tempo. Envolve preparar os dados brutos para alimentar o modelo.

*   **Seleção e Limpeza:** Filtrar apenas os dados das classes alvo e remover eventuais arquivos corrompidos identificados na fase anterior.
*   **Pré-processamento de Imagens:**
    *   **Redimensionamento (Resizing):** Padronizar o tamanho de todas as imagens (ex: `224x224` pixels) para compatibilidade com as Redes Neurais.
    *   **Normalização/Escalonamento:** Converter os valores dos pixels para um intervalo comum (normalmente de `0 a 1` ou `-1 a 1`) para facilitar a convergência do modelo.
    *   **Tratamento de Canais:** Garantir que todas as imagens tenham o mesmo número de canais de cor (ex: convertendo tudo para RGB ou Escala de Cinza, dependendo do modelo a ser usado).
*   **Data Augmentation (Aumento de Dados):**
    *   Aplicar transformações aleatórias apenas no conjunto de treino (rotação leve, espelhamento, zoom, variações de brilho) para criar variações das imagens existentes, mitigando o *overfitting* (sobreajuste).
*   **Divisão dos Dados (Data Splitting):**
    *   Embora o dataset já seja nomeado como "splitted", é crucial garantir a existência de três conjuntos bem definidos: **Treino** (para aprender), **Validação** (para ajustar hiperparâmetros) e **Teste** (para a avaliação final).

## 4. Modeling (Modelagem)

Fase de aplicação das técnicas de aprendizado de máquina. Para imagens, o padrão ouro são as Redes Neurais Convolucionais (CNNs).

*   **Seleção da Abordagem:**
    1.  **Modelo Baseline (CNN Simples):** Criar uma arquitetura CNN customizada e enxuta do zero para ter um ponto de partida e verificar se a rede consegue aprender padrões básicos.
    2.  **Transfer Learning (Recomendado):** Utilizar modelos pré-treinados em grandes bases de imagens (ex: VGG16, ResNet50, MobileNetV2, EfficientNet). Como esses modelos já "sabem" extrair características (bordas, texturas), ajustamos apenas as últimas camadas para o nosso problema binário.
*   **Configuração do Treinamento:**
    *   **Função de Perda:** `Binary Crossentropy` (ideal para problemas binários).
    *   **Otimizador:** Adam ou SGD.
    *   **Callbacks:** Implementar `EarlyStopping` (para interromper o treino se o modelo parar de melhorar) e `ModelCheckpoint` (para salvar os pesos da melhor época).
*   **Execução:** Treinar os modelos iterativamente e registrar os resultados de perda (loss) e acurácia ao longo das épocas (curvas de aprendizado).

## 5. Evaluation (Avaliação)

Aqui avalia-se rigorosamente até que ponto o modelo atinge os critérios de sucesso estabelecidos na fase 1.

*   **Avaliação no Conjunto de Teste:** Utilizar os dados separados na fase 3 que o modelo nunca "viu" durante o treino.
*   **Métricas Quantitativas:**
    *   **Matriz de Confusão:** Analisar visualmente os erros e acertos (Verdadeiros Positivos, Falsos Positivos, Verdadeiros Negativos, Falsos Negativos).
    *   **Classification Report:** Calcular Precision, Recall (foco principal) e F1-Score.
    *   **Curva ROC e AUC:** Avaliar a capacidade do modelo de distinguir entre as duas classes em diferentes limiares de probabilidade.
*   **Interpretabilidade (Explainable AI - Opcional, mas de alto valor):**
    *   Aplicar técnicas como **Grad-CAM**. Essa técnica gera um "mapa de calor" sobre a imagem, mostrando quais regiões foram mais importantes para o modelo tomar a decisão. Isso aumenta a confiança clínica ao confirmar se o modelo está "olhando" para a pedra ou para um artefato irrelevante no fundo.

## 6. Deployment (Implantação)

A fase final foca em como o modelo será integrado ao fluxo de trabalho do usuário.

*   **Serialização:** Salvar o modelo final treinado em um formato otimizado (ex: arquivo `.h5` do Keras/TensorFlow, `.pt` do PyTorch ou `.onnx`).
*   **Construção da Solução (Proposta):**
    *   Desenvolver uma interface de usuário simples utilizando bibliotecas como **Streamlit** ou **Gradio**.
    *   **Fluxo do Usuário:** O médico/usuário faz o upload da imagem do exame na interface -> a interface pré-processa a imagem -> envia ao modelo -> retorna na tela a predição ("Pedra" ou "Normal") junto com a probabilidade de confiança e, preferencialmente, o mapa de calor (Grad-CAM).
*   **Manutenção:** Documentar as dependências do projeto (ex: `requirements.txt`) para garantir que o ambiente possa ser recriado facilmente e monitorar o modelo caso novos dados sejam adicionados no futuro.
