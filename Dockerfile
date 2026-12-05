# Offline reproduction of the paper's analyses from stored model responses.
# No network access is needed at run time and no API key is used.
FROM python:3.12-slim

ENV PYTHONUTF8=1 PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
WORKDIR /artifact

COPY requirements-analysis.txt requirements-figures.txt ./
RUN pip install --no-cache-dir -r requirements-figures.txt

COPY . .

CMD ["python", "-X", "utf8", "reproduce.py"]
