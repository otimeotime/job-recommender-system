# Web app image: builds the Vue site, then runs the FastAPI API, which also serves the site.

FROM node:22-alpine AS web
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY api/requirements.txt api/requirements.txt
RUN pip install --no-cache-dir -r api/requirements.txt
# the OCR models (about 30 MB) are downloaded once here, not on the first scanned CV
RUN python -c "from rapidocr import RapidOCR; RapidOCR()"
# api/ reuses the team's cleaning and family rules from pipeline/ and collectors/
COPY pipeline/ pipeline/
COPY collectors/ collectors/
COPY recommender/ recommender/
COPY api/ api/
COPY --from=web /web/dist web/dist
EXPOSE 8000
# Demo jobs are added only to an empty database; real jobs: see docker-compose.yml
CMD ["sh", "-c", "python -m api.seed_demo --if-empty && uvicorn api.main:app --host 0.0.0.0 --port 8000"]
