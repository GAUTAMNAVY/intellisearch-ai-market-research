FROM apache/airflow:2.9.1-python3.10

USER root
# Install git and other system dependencies if needed
RUN apt-get update \
  && apt-get install -y --no-install-recommends \
         build-essential \
         git \
  && apt-get autoremove -yqq --purge \
  && apt-get clean \
  && rm -rf /var/lib/apt/lists/*

USER airflow

# Copy requirements file (we assume it's in processing/)
COPY processing/requirements.txt /requirements.txt

# Install python dependencies including requests, spacy, etc.
RUN pip install --no-cache-dir -r /requirements.txt

# Download spaCy model
RUN python -m spacy download en_core_web_sm
