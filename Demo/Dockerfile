FROM python:3.11-slim

WORKDIR /workspace

# Install system dependencies if required (e.g. for shapely or cv2 later)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install python dependencies
COPY requirements.txt .
# Add fastAPI server dependencies specifically
RUN pip install --no-cache-dir -r requirements.txt
RUN pip install --no-cache-dir fastapi uvicorn pytest pandas requests

# Copy source code
COPY . /workspace

# Expose port
EXPOSE 8000

# Start Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
