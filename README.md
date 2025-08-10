## Etiquetador: Retrieval por color y forma

Implementación educativa de:
- K-Means propio para etiquetado/agrupación de colores
- K-Nearest Neighbors para recuperación por forma (categoría de prenda)

### Estructura
- `Kmeans.py`: implementación de K-Means (init: first, random, kmeans++, first_plus), `fit`, `withinClassDistance`, `find_bestK`, utilidades `distance` y `get_colors`.
- `KNN.py`: clasificador k-NN sobre imágenes (aplana y usa distancias euclídeas).
- `utils.py`: utilidades de color (RGB→Lab, modelo de probabilidad de color, constantes). 
- `utils_data.py`: lectura de dataset y utilidades de visualización.
- `my_labeling.py`: ejemplo end-to-end de retrieval por color y por forma.
- `images/`: dataset con `train/`, `test/`, `gt.json`, `gt_reduced.json`.
- `test/`: casos `.pkl` para tests unitarios.
- `TestCases_kmeans.py`, `TestCases_knn.py`: tests unitarios.
- `output/`: capturas de pantalla de ejemplo.

### Requisitos
Python 3.10+ y los paquetes:
```
numpy
scipy
pillow
matplotlib
scikit-image
opencv-python
```
Instalación rápida:
```
python -m pip install -r requirements.txt
```

### Cómo ejecutar
1) Tests unitarios
```
python TestCases_kmeans.py
python TestCases_knn.py
```

2) Ejemplo de retrieval
```
python my_labeling.py
```
Edita en `my_labeling.py`:
- Color: variable `color_query` (ej. `'blue'`)
- Forma: variable `query_shape` (ej. `'Jeans'`)

Shapes disponibles (de `images/gt_reduced.json`): `Shorts`, `Sandals`, `Flip Flops`, `Handbags`, `Heels`, `Shirts`, `Dresses`, `Socks`, `Jeans`.

### Resultados (output)
Las siguientes capturas están en `output/` y muestran resultados de ejecución del ejemplo:

![Train blue 1](output/Screenshot%202025-08-10%20132548.png)
![Train/Test blue 2](output/Screenshot%202025-08-10%20133645.png)
![Train/Test blue 3](output/Screenshot%202025-08-10%20133721.png)
![Train/Test jeans 4](output/Screenshot%202025-08-10%20133739.png)
![Train/Test red 5](output/Screenshot%202025-08-10%20133826.png)
![Train/Test red 6](output/Screenshot%202025-08-10%20133835.png)
![Train/Test shirts 7](output/Screenshot%202025-08-10%20133851.png)

### Notas
- `my_labeling.py` usa rutas relativas `./images/train` y `./images/test`.

