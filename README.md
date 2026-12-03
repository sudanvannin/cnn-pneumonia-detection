# CNN para Detecção de Pneumonia

Projeto de TCC sobre detecção automática de pneumonia em imagens de raio-X utilizando Redes Neurais Convolucionais com Transfer Learning.

## 📋 Sobre o Projeto

Este trabalho investiga a aplicação de técnicas de Deep Learning para auxiliar no diagnóstico de pneumonia através da análise automatizada de radiografias torácicas. Foram implementados e comparados dois modelos baseados em arquiteturas pré-treinadas:

- **ResNet50**: Rede residual com 50 camadas
- **EfficientNetB0**: Arquitetura otimizada para eficiência computacional

### Resultados Principais (Modelo Final - ResNet50 Fine-Tuned)

| Métrica | Valor |
|---------|-------|
| Acurácia | 80.5% |
| Sensibilidade (Recall) | 81.5% |
| Especificidade | 76.1% |
| Precisão (VPP) | 86.0% |
| F1-Score | 83.7% |
| AUC-ROC | 0.8618 |

## 🗂️ Estrutura do Projeto

```
cnn-pneumonia-detection/
├── Tcc1.ipynb              # Notebook principal com o experimento
├── tcc1.pdf                # Documento do TCC
├── README.md               # Este arquivo
├── requirements.txt        # Dependências do projeto
└── dataset/                # Dataset (não incluído no repositório)
    ├── train/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    ├── val/
    │   ├── NORMAL/
    │   └── PNEUMONIA/
    └── test/
        ├── NORMAL/
        └── PNEUMONIA/
```

## 🎯 Dataset

O dataset utilizado é baseado em radiografias torácicas pediátricas:
- **Treinamento**: 5.216 imagens
- **Validação**: 16 imagens
- **Teste**: 624 imagens
- **Classes**: NORMAL e PNEUMONIA

> **Nota**: O dataset não está incluído neste repositório. Para reproduzir os experimentos, baixe o dataset [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) do Kaggle.

## 🚀 Como Executar

### Pré-requisitos

- Python 3.9+
- GPU recomendada (mas não obrigatória)
- Google Colab (recomendado) ou ambiente local

### Instalação

1. Clone este repositório:
```bash
git clone https://github.com/sudanvannin/cnn-pneumonia-detection.git
cd cnn-pneumonia-detection
```

2. Instale as dependências:
```bash
pip install -r requirements.txt
```

3. Organize o dataset na estrutura de pastas descrita acima

### Execução no Google Colab

1. Faça upload do notebook `Tcc1.ipynb` para o Colab
2. Coloque o dataset no seu Google Drive seguindo a estrutura:
   ```
   MyDrive/
   └── dataset/
       ├── train/
       ├── val/
       └── test/
   ```
3. Execute as células sequencialmente

### Execução Local

```bash
jupyter notebook Tcc1.ipynb
```

Ajuste a variável `BASE_DRIVE_PATH` no notebook para apontar para o diretório local do dataset.

## 🔬 Metodologia

### Transfer Learning

Utilizamos transfer learning com modelos pré-treinados na ImageNet:
1. **Fase Inicial**: Congelamento do modelo base e treinamento apenas das camadas superiores
2. **Fine-Tuning**: Descongelamento parcial das últimas camadas do modelo base para ajuste fino

### Técnicas Aplicadas

- **Data Augmentation**: Rotação, translação, zoom e inversão horizontal
- **Regularização**: Dropout (50%) e L2 regularization
- **Balanceamento**: Pesos de classe para lidar com desbalanceamento
- **Early Stopping**: Parada antecipada baseada em val_loss

### Métricas de Avaliação

- Acurácia, Sensibilidade (Recall), Especificidade
- Precisão (Valor Preditivo Positivo)
- F1-Score
- AUC-ROC (Area Under the Curve)

## 📊 Resultados Detalhados

### Evolução do Modelo ResNet50

| Fase | Sensibilidade | Especificidade | Acurácia |
|------|--------------|----------------|----------|
| Inicial | 94.4% | 32.1% | 73.6% |
| Otimizada | 81.5% | 76.1% | 80.5% |

A otimização permitiu um melhor equilíbrio entre sensibilidade e especificidade, reduzindo falsos positivos.

### Matrizes de Confusão

Os gráficos gerados durante a execução são salvos em `output/results/`:
- `ResNet50_confusion_matrix.png`
- `EfficientNetB0_confusion_matrix.png`
- `roc_curve_comparison.png`
- `grafico_evolucao_3_fases.png`

## 🛠️ Tecnologias e Ambiente

### Software
- **TensorFlow/Keras 2.18.0**: Framework de Deep Learning
- **NumPy & Pandas**: Manipulação de dados
- **Matplotlib & Seaborn**: Visualização
- **Scikit-learn**: Métricas de avaliação

### Hardware (Google Colab)

Os experimentos foram executados no Google Colab com as seguintes especificações:

#### Configuração Utilizada
- **GPU**: NVIDIA Tesla T4 (15GB VRAM)
- **RAM**: 12.7 GB
- **Disco**: 78 GB disponíveis
- **CPU**: Intel(R) Xeon(R) @ 2.20GHz (2 cores)

#### Recursos Computacionais
- **Tipo de Runtime**: GPU (gratuito)
- **Backend**: CUDA 12.x
- **cuDNN**: 8.9.x

## 👤 Autor

Felipe Sudan, PUC Minas
