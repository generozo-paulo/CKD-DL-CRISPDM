# 🏥 Detecção de Cálculo Renal via Deep Learning (CRISP-DM)

Este projeto implementa uma solução de inteligência artificial clínica ponta-a-ponta para diagnosticar cálculos renais (pedras nos rins) a partir de exames de imagem, utilizando **Visão Computacional** e fornecendo explicabilidade algorítmica através do **Grad-CAM**.

## 📌 Escopo Clínico e Metodologia
O projeto foi estruturado seguindo o framework **CRISP-DM** (*Cross-Industry Standard Process for Data Mining*), focando em uma das principais dores da área da saúde médica: a detecção rápida e confiável de anomalias sem sacrificar a interpretabilidade da decisão do algoritmo.

* **Objetivo de Negócio:** Reduzir o tempo de triagem radiológica, priorizando a métrica **Recall** (minimização rigorosa de Falsos Negativos clínicos).
* **Escopo:** Classificação Binária (`Normal` vs `Stone`).
* **Dataset Base:** [Kaggle Kidney Stone Dataset](https://www.kaggle.com/datasets/srinivasbece/kindey-stone-dataset-splitted)

---

## 🏗️ Arquitetura do Modelo
A inteligência artificial emprega técnicas de **Transfer Learning** sobre a arquitetura otimizada **ResNet50V2**. As etapas compreendem:
1. **Pré-Processamento:** Dimensionamento fixo em `224x224`, normalização de tensores e *Data Augmentation* (giros, zoom e flip) para evitar *overfitting* devido à escassez de amostras médicas.
2. **Backbone:** ResNet50V2 (Pesos ImageNet congelados).
3. **Top Neural Network:** `GlobalAveragePooling2D` -> `Dense(256)` -> `Dropout(0.4)` -> `Sigmoid (1 neurônio)`.
4. **Callbacks:** *EarlyStopping*, *ReduceLROnPlateau* e salvamento do modelo focado no maior Recall de validação.

*(Para uma visão mais profunda das escolhas neurais, consulte o arquivo `deep_learning_guide.md` e o cronograma clínico no `crisp_dm_kidney_stone.md`)*.

---

## 🧠 Explicabilidade Clínica (Grad-CAM)
Em sistemas de saúde, modelos *black-box* (caixa-preta) são inaceitáveis. Desenvolvemos um módulo **Grad-CAM** (*Gradient-weighted Class Activation Mapping*) personalizado que bypassa os obstáculos geométricos do data augmentation para mapear os gradientes da última camada de convolução (`post_relu`).

O resultado é um **Mapa de Calor Térmico**, plotado com transparência de 40% sobre o exame original do paciente, destacando exatamente os tecidos/regiões anatômicas em que a IA se baseou para dar o diagnóstico (vermelho denso = cálculo ativo).

---

## 🚀 Como Executar o Projeto

### 1. Preparação do Ambiente
Recomenda-se utilizar o **Google Colab** com GPU T4 ativada para o treinamento devido à intensidade de matrizes radiográficas.
Para rodar localmente, instale as dependências:
```bash
pip install -r requirements.txt
```

### 2. Treinamento e Extração Grad-CAM
Abra o arquivo `Kidney_Stone_Classification_SHAP.ipynb` (o nome manteve a marcação SHAP original, mas foi atualizado em código para o padrão-ouro Grad-CAM).
1. Faça o upload do `.zip` do Kaggle ou aponte os diretórios do seu computador.
2. Execute todas as células em ordem. 
3. No final, o modelo será salvo como `best_stone_model.keras` e você verá a plotagem visual anatômica.

### 3. Deploy Clínico (Interface Web)
Para subir o "aplicativo de médico" visual que simula a interface na ponta, criamos um módulo com **Gradio**. Tendo o `best_stone_model.keras` na mesma pasta, rode:
```bash
python app.py
```
Acesse seu IP local no navegador para fazer upload das tomografias e testar a classificação instantânea.

---

## 🛠️ Stack Tecnológico
* **Linguagem:** Python 3.10+
* **Deep Learning:** TensorFlow 2.x & Keras
* **Manipulação / EDA:** NumPy, Pandas, Matplotlib
* **Interface / Deploy:** Gradio
* **Controle de Versão:** Git
