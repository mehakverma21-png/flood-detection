# Use a standard, official Python runtime image as the base
FROM python:3.11-slim

# Install system dependencies including basic compiler tools and GDAL drivers
RUN apt-get update && apt-get install -y \
    build-essential \
    gdal-bin \
    libgdal-dev \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set up required environment variables so rasterio can find GDAL during pip install
ENV CPLUS_INCLUDE_PATH=/usr/include/gdal
ENV C_INCLUDE_PATH=/usr/include/gdal

# Set up a working container structure
WORKDIR /code

# Copy requirements list first to cache installation layer steps
COPY ./requirements.txt /code/requirements.txt

# Install python dependencies cleanly
RUN pip3 install --no-cache-dir --upgrade -r /code/requirements.txt

# Copy the rest of your app assets into the image
COPY . .

# Set up global write permissions for file uploads inside the container environment
RUN chmod -R 777 /code

# Open up port 7860 (Hugging Face default listening proxy port)
EXPOSE 7860

# Command to execute your optimized Flask server block layout
CMD ["python3", "app/main.py"]