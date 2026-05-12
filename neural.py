import tensorflow as tf
import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras import Sequential
from tensorflow.keras.layers import Conv2D, AveragePooling2D, Flatten, Dense
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

(x_treino, y_treino), (x_teste, y_teste) = tf.keras.datasets.mnist.load_data()


for i in range(5):
  plt.subplot(1, 5, i + 1)
  plt.tight_layout()
  plt.imshow(x_treino[i].reshape(28, 28), cmap='gray')
  plt.title('Rótulo: {}'.format(y_treino[i]))
  plt.xticks([])
  plt.yticks([])
plt.show()

split = int(len(x_treino) * 0.9)
x_validacao = x_treino[split:, ..., np.newaxis]
y_validacao = y_treino[split:]
x_treino = x_treino[:split, ..., np.newaxis]
y_treino = y_treino[:split]

x_teste = x_teste[..., np.newaxis]

x_treino = np.pad(x_treino, ((0,0),(2,2),(2,2),(0,0)), 'constant')
x_validacao = np.pad(x_validacao, ((0,0),(2,2),(2,2),(0,0)), 'constant')
x_teste = np.pad(x_teste, ((0,0),(2,2),(2,2),(0,0)), 'constant')

print('Informações sobre as mudanças dos dados de entrada:', end='\n\n')
print('Conjunto de treinamento: {}'.format(x_treino.shape))
print('Conjunto de Validação: {}'.format(x_validacao.shape))
print('Conjunto de Testes: {}'.format(x_teste.shape))

normalizar_dados = lambda t: t / 255
x_treino = normalizar_dados(x_treino)
x_validacao = normalizar_dados(x_validacao)
x_teste = normalizar_dados(x_teste)


def arquitetura_LeNet_5(funcao_ativacao):
    modelo = Sequential()

    modelo.add(Conv2D(6, kernel_size=(5, 5),
                        strides=(1, 1),
                        activation=funcao_ativacao,
                        input_shape=(32, 32, 1),
                        padding='valid'))

    modelo.add(AveragePooling2D(pool_size=(2, 2),
                                strides=(2, 2),
                                padding='valid'))

    modelo.add(Conv2D(16, kernel_size=(5, 5),
                        strides=(1, 1),
                        activation=funcao_ativacao,
                        padding='valid'))

    modelo.add(AveragePooling2D(pool_size=(2, 2),
                                strides=(2, 2),
                                padding='valid'))

    modelo.add(Conv2D(120, kernel_size=(5, 5),
                        strides=(1, 1),
                        activation=funcao_ativacao,
                        padding='valid'))

    modelo.add(Flatten())

    modelo.add(Dense(84, activation=funcao_ativacao))

    modelo.add(Dense(10, activation='softmax'))

    return modelo


modelo = arquitetura_LeNet_5('tanh')
modelo.compile(optimizer='adam',
               loss='sparse_categorical_crossentropy',
               metrics=['accuracy'])

modelo.summary()

callbacks = [
    EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True),
    ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=2, min_lr=1e-6),
]

historico = modelo.fit(x_treino, y_treino,
                       batch_size=128,
                       epochs=20,
                       validation_data=(x_validacao, y_validacao),
                       callbacks=callbacks)

perda, acuracia = modelo.evaluate(x_teste, y_teste)
print(f'\nAcurácia no conjunto de teste: {acuracia:.4f}')

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(historico.history['loss'], label='Treino')
plt.plot(historico.history['val_loss'], label='Validação')
plt.xlabel('Época')
plt.ylabel('Loss')
plt.legend()
plt.title('Loss')

plt.subplot(1, 2, 2)
plt.plot(historico.history['accuracy'], label='Treino')
plt.plot(historico.history['val_accuracy'], label='Validação')
plt.xlabel('Época')
plt.ylabel('Acurácia')
plt.legend()
plt.title('Acurácia')
plt.show()

modelo.save('lenet5_mnist.keras')

indice_imagem = 1
 
predicao = modelo.predict(x_teste[indice_imagem].reshape(1,32,32,1))
 
print('Predição: {}'.format(predicao[0]), end = '\n\n')
 
print('Nosso modelo CNN prevê que o dígito na imagem é:', predicao.argmax())
plt.imshow(x_teste[indice_imagem].reshape(32,32), cmap='Greys')