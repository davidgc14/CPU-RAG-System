# Usamos exactamente tu versión de Python en versión ligera (slim)
FROM python:3.12.3-slim

# Directorio de trabajo dentro del contenedor
WORKDIR /app

# Instalamos dependencias esenciales del sistema operativo
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copiamos e instalamos los requerimientos de Python primero 
# (aprovecha la caché de capas de Docker)
COPY requirements.txt .

# Instalamos las librerías indicando el repositorio de CPU para PyTorch
RUN pip install --no-cache-dir -r requirements.txt

# Copiamos todo el proyecto (incluyendo tu código y la carpeta 'cache/' con los modelos ya descargados)
COPY . .

# Creamos las carpetas de logs por si no existen
RUN mkdir -p logs documents

# Exponemos el puerto de FastAPI
EXPOSE 8000

# Comando para arrancar la API con Uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]