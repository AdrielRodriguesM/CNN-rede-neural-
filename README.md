# CNN - LeNet-5 para Classificação MNIST

Implementação da arquitetura **LeNet-5** usando TensorFlow/Keras para reconhecimento de dígitos manuscritos no dataset **MNIST**.

## Arquitetura

| Camada | Detalhes |
|--------|----------|
| Conv2D | 6 filtros, kernel 5x5, stride 1, ativação tanh |
| AveragePooling2D | pool 2x2, stride 2 |
| Conv2D | 16 filtros, kernel 5x5, stride 1, ativação tanh |
| AveragePooling2D | pool 2x2, stride 2 |
| Conv2D | 120 filtros, kernel 5x5, stride 1, ativação tanh |
| Flatten | - |
| Dense | 84 neurônios, ativação tanh |
| Dense (saída) | 10 neurônios, ativação softmax |

## Pré-processamento

- Padding das imagens 28x28 para 32x32
- Split treino (90%) / validação (10%)
- Normalização dos pixels para [0, 1]

## Treinamento

- Otimizador: Adam
- Loss: sparse categorical crossentropy
- Batch size: 128
- Épocas: 20 (com early stopping)
- Callbacks: EarlyStopping e ReduceLROnPlateau

## Como executar

```bash
python neural.py
```

## Dependências

- Python 3.x
- TensorFlow
- Matplotlib
- NumPy
