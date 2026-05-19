import pandas as pd
import numpy as np
import random

# Cantidad de registro
n = 500000

productos = [
    'Laptop', 'Mouse', 'Monitor',
    'Impresora', 'Tablet', 'Teclado'
]

categorias = [
    'Tecnologia', 'Oficina', 'Gaming'
]

regiones = [
    'Norte', 'Sur', 'Centro', 'Occidente'
]

segmentos = [
    'Corporativo', 'Consumidor', 'Pyme'
]

data = {
    'Order_ID': range(1, n + 1),
    'Product': np.random.choice(productos,n),
    'Category': np.random.choice(categorias, n),
    'Region': np.random.choice(regiones, n),
    'Sales': np.random.randint(100, 5000, n),
    'Profit': np.random.randint(20, 1000, n),
    'Quantity': np.random.randint(1, 20, n),
    'Customer_Segment': np.random.choice(segmentos, n),
    'Shipping_Cost': np.random.randint(5, 100, n),
    'Order_Date': pd.date_range(
        start ='2026-01-01',
        periods=n,
        freq='min'
    )
}

df = pd.DataFrame(data)

df.to_csv(
    'ventas_500k.csv',
    index=False
)

print("Dataset generado correctamente")