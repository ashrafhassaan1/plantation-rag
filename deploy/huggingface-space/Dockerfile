# Hugging Face Space for the plantation-rag demo.
# The Space holds only this file and README.md; the code is cloned from GitHub when the Space is built.
# To pick up new commits from GitHub: Space Settings -> "Factory rebuild".
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user PATH=/home/user/.local/bin:$PATH PLANTATION_DATA=/tmp/plantrag-data
WORKDIR /home/user

ARG REPO=https://github.com/ashrafhassaan1/plantation-rag.git
ARG BRANCH=main
RUN git clone --depth 1 --branch $BRANCH $REPO app
WORKDIR /home/user/app
RUN pip install --no-cache-dir --user -r app/requirements.txt

# download bge-small while building, so waking the Space does not have to
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"

EXPOSE 8501
CMD ["streamlit", "run", "app/streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0"]
