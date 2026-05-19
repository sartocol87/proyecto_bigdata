# Dependencias a instalar
# pyspark
# pandas
# numpy
# plotly
# dash
# scikit-learn
# pip install -r requerimientos.txt

# Importar las librerias
from pyspark.sql import SparkSession
from pyspark.sql.functions import *

import pandas as pd
import plotly.express as px

from dash import Dash, html, dcc
from dash.dependencies import Input, Output

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# Creamos la Sesión SPARK
spark = SparkSession.builder \
    .appName("DashboardBigData") \
    .getOrCreate()

# Cargar archivo CSV
df = spark.read.csv(
    '../data/ventas_500k.csv',
    header=True,
    inferSchema=True
)

# Visualizamos el esquema
print("====================")
print("Esquema del DATASET")
print("====================")

df.printSchema()

# Limpieza de datos
df = df.dropna()

# eliminar duplicados
df = df.dropDuplicates()

# Crear nuevas columnas

df = df.withColumn(
    "Total_Sale",
    col("Sales") * col("Quantity")
)

df = df.withColumn(
    "Net_Profit",
    col("Profit") - col("Shipping_Cost")
)

# Analisis agrupado

ventas_region = df.groupBy("Region").agg(
    sum("Total_Sale").alias("Total_Ventas"),
    avg("Net_Profit").alias("Ganancia_Promedio")
)

ventas_categoria = df.groupBy("Category").agg(
    sum("Total_Sale").alias("Ventas_Categoria")
)

ventas_producto = df.groupBy("Product").agg(
    
    sum("Total_Sale").alias("Ventas_Producto")
)

ventas_fecha = df.groupBy("Order_Date").agg(
    sum("Total_Sale").alias("Ventas_Diarias")
)

# Convertir a PANDAS
ventas_region_pd = ventas_region.toPandas()

ventas_categoria_pd = ventas_categoria.toPandas()

ventas_producto_pd = ventas_producto.toPandas()

ventas_fecha_pd = ventas_fecha.toPandas()

regiones_dropdown = ['Todas'] + list(ventas_region_pd['Region'].unique())

# Preparar PCA

variables = ventas_region_pd[
    ['Total_Ventas', 'Ganancia_Promedio']
]

# Escalamiento
scaler = StandardScaler()

datos_escalados = scaler.fit_transform(
    variables
)

# PCA
pca = PCA(n_components=2)

componentes = pca.fit_transform(
    datos_escalados
)

# Dataframa PCA
pca_df = pd.DataFrame(
    componentes,
    columns=['PC1', 'PC2']
)

pca_df['Region'] = ventas_region_pd['Region']

# Graficos 

# Graficos de Barras
fig_bar = px.bar(
    ventas_region_pd,
    x='Region',
    y='Total_Ventas',
    title='Ventas por Región'
)

# Grafico PIE
fig_pie = px.pie(
    ventas_categoria_pd,
    names='Category',
    values='Ventas_Categoria',
    title='Ventas por Categoria'
)

# Grafico Productos
fig_productos = px.bar(
    ventas_producto_pd,
    x='Product',
    y='Ventas_Producto',
    title='Ventas por Producto'
)

# Grafico PCA
fig_pca = px.scatter(
    pca_df,
    x='PC1',
    y='PC2',
    text='Region',
    title='Análisis PCA por Región'
)
fig_hist = px.histogram(
    df.limit(50000).toPandas(),
    x='Sales',
    nbins=50,
    title='Distribución de Ventas',
    color_discrete_sequence=['#2563eb']
)
fig_line = px.line(
    ventas_fecha_pd,
    x='Order_Date',
    y='Ventas_Diarias',
    title='Tendencia de Ventas en el Tiempo'
)

# Creamos APP Dash
app = Dash(__name__)

# Layout Dashboard
app.layout = html.Div([
    html.H1(
        "Dashboard Big Data y Ciencia de Datos - Dev Senior",
        style={
            'textAlign': 'center',
            'color': '#1f2937',
        }
    ),

    html.Div([
    html.H3(
        "Total Registros",
        style={'marginBottom': '10px'}
    ),

    html.H2(
        f"{df.count():,}",
        style={
            'color': '#2563eb',
            'fontSize': '40px'
        }
    )

], style={
    'backgroundColor': 'white',
    'padding': '20px',
    'borderRadius': '15px',
    'boxShadow': '0px 2px 10px rgba(0,0,0,0.1)',
    'width': '300px',
    'marginBottom': '30px'
}),

html.Div([

    html.H3("Filtrar por Región"),

    dcc.Dropdown(
        id='dropdown-region',
        options=[
            {'label': region, 'value': region}
            for region in regiones_dropdown
        ],
        value='Todas',
        clearable=False,
        style={
            'width': '300px'
        }
    )

], style={
    'marginBottom': '30px'
}),
    dcc.Graph(
        id='grafico-barras'
    ),

    dcc.Graph(
        id='grafico-pie',
        figure=fig_pie
    ),

    dcc.Graph(   
        id='grafico-productos',
        figure=fig_productos
    ),
    dcc.Graph(
        id='grafico-pca',
        figure=fig_pca
    ),
    dcc.Graph(
        id='grafico-histograma',
        figure=fig_hist
    ),
    dcc.Graph(
        id='grafico-lineal',
        figure=fig_line
),
], 
style={
    'padding': '30px',
    'backgroundColor': '#f4f6f9'
})

@app.callback(
    Output('grafico-barras', 'figure'),
    Input('dropdown-region', 'value')
)

def actualizar_grafico(region):

    if region == 'Todas':
        data_filtrada = ventas_region_pd
    else:
        data_filtrada = ventas_region_pd[
            ventas_region_pd['Region'] == region
        ]

    fig = px.bar(
        data_filtrada,
        x='Region',
        y='Total_Ventas',
        title='Ventas por Región'
    )

    return fig

if __name__ == '__main__':
    app.run(debug=True)