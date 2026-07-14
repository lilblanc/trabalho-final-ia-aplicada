import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib.pyplot as plt

def main():
    print("Iniciando o modelo de previsão de energia Solar com MLP...")

    # ==========================================
    # 1. Carregamento e Preparação dos Dados
    # ==========================================
    print("Carregando o arquivo Excel (isso pode levar alguns segundos)...")
    arquivo = 'Solar station site 1 (Nominal capacity-50MW).xlsx'
    df = pd.read_excel(arquivo)

    print("\nVisualização dos dados carregados (5 primeiras linhas):")
    print(df.head())
    
    # Tratando as colunas
    # Features (variáveis de clima e irradiação)
    # A coluna de temperatura às vezes vem com erro de encoding (ex: C), vamos acessar pelo índice ou nome exato retornado
    # Para evitar erros com o símbolo, pegamos os nomes exatos
    colunas = df.columns
    col_temp = [c for c in colunas if 'Air temperature' in c][0]

    features = [
        'Total solar irradiance (W/m2)',
        'Direct normal irradiance (W/m2)',
        'Global horizontal irradiance (W/m2)',
        col_temp,
        'Atmosphere (hpa)',
        'Relative humidity (%)'
    ]

    target = 'Power (MW)'

    # Separando Features (X) e Targets (y)
    X = df[features]
    y = df[target]

    # ==========================================
    # 2. Divisão e Normalização dos Dados
    # ==========================================
    # Dividir em conjunto de treino (80%) e teste (20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Normalizando as Features
    scaler_X = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)

    # ==========================================
    # 3. Construção e Treinamento do MLP
    # ==========================================
    # Criando o Perceptron Multicamadas para Regressão
    # Configuração de 2 camadas ocultas com 100 e 50 neurônios.
    mlp = MLPRegressor(
        hidden_layer_sizes=(100, 50), 
        activation='relu',       # Função de ativação
        solver='adam',           # Otimizador (Adam é excelente para problemas em geral)
        max_iter=200,            # Como a base tem 70 mil linhas, 200 épocas já é bastante
        batch_size=256,          # Usar batches para acelerar o treinamento em bases grandes
        random_state=42,
        early_stopping=True,     # Para o treino se não houver melhora
        verbose=True             # Para vermos o progresso durante o treino
    )

    print("\nTreinando o modelo MLP... (Pode demorar um pouco com 70 mil registros)")
    mlp.fit(X_train_scaled, y_train)
    print("Treinamento concluído.")

    # ==========================================
    # 4. Avaliação do Modelo
    # ==========================================
    # Fazer previsões no conjunto de teste
    y_pred = mlp.predict(X_test_scaled)

    # Calcular métricas de erro
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\n--- Resultados da Avaliação ---")
    print(f"Erro Quadrático Médio (MSE): {mse:.2f}")
    print(f"Erro Absoluto Médio (MAE): {mae:.2f} MW")
    print(f"R² (Coeficiente de Determinação): {r2:.4f}")

    # ==========================================
    # 5. Visualização dos Resultados
    # ==========================================
    # Vamos pegar uma amostra de 200 pontos para não poluir o gráfico
    plt.figure(figsize=(10, 6))
    
    amostra = 200
    y_test_amostra = y_test.values[:amostra]
    y_pred_amostra = y_pred[:amostra]

    plt.plot(y_test_amostra, label='Geração Real (MW)', color='blue', alpha=0.7)
    plt.plot(y_pred_amostra, label='Previsão do MLP (MW)', color='orange', alpha=0.7, linestyle='--')
    
    plt.xlabel('Amostras (Tempo)')
    plt.ylabel('Potência Gerada (MW)')
    plt.title('Comparação: Geração Solar Real vs Previsão')
    plt.legend()
    plt.grid(True, linestyle=':', alpha=0.6)
    
    plt.tight_layout()


    plt.savefig('resultado_previsao.png')
    print("\nGráfico de resultados salvo como 'resultado_previsao.png'.")

if __name__ == "__main__":
    main()
