# Use official Python slim image
FROM python:3.13-slim

# Set working directory
WORKDIR /app

# Copy dependency files first (layer caching — only reinstalls if these change)
COPY requirements.txt setup.py ./

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt && \
    pip install --no-cache-dir -e .

# Copy the rest of the project
COPY . .

# Create necessary artifact directories
RUN mkdir -p artifacts/data \
             artifacts/models \
             artifacts/transformed \
             artifacts/rules \
             artifacts/reports \
             artifacts/logs \
             artifacts/uploads

# Expose Flask port
EXPOSE 5000

# Run with gunicorn (production-ready)
CMD ["gunicorn", "--bind", "0.0.0.0:5000", "--workers", "2", "--timeout", "120", "app:app"]