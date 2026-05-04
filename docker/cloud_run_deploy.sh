#!/usr/bin/env bash
set -euo pipefail

# Required env vars:
#   PROJECT_ID
#   REGION (e.g. us-central1)
# Optional env vars:
#   SERVICE_NAME (default: churn-agent)
#   IMAGE_NAME (default: churn-agent)
#   OPENAI_API_KEY_SECRET (default: openai-api-key)

PROJECT_ID="${PROJECT_ID:?PROJECT_ID is required}"
REGION="${REGION:?REGION is required}"
SERVICE_NAME="${SERVICE_NAME:-churn-agent}"
IMAGE_NAME="${IMAGE_NAME:-churn-agent}"
OPENAI_API_KEY_SECRET="${OPENAI_API_KEY_SECRET:-openai-api-key}"

IMAGE_URI="gcr.io/${PROJECT_ID}/${IMAGE_NAME}"

echo "Building image: ${IMAGE_URI}"
gcloud builds submit --project "${PROJECT_ID}" --tag "${IMAGE_URI}"

echo "Deploying Cloud Run service: ${SERVICE_NAME}"
gcloud run deploy "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --image "${IMAGE_URI}" \
  --region "${REGION}" \
  --allow-unauthenticated \
  --port 7860 \
  --set-secrets OPENAI_API_KEY="${OPENAI_API_KEY_SECRET}:latest" \
  --set-env-vars OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.shopaikey.com/v1}" \
  --set-env-vars OPENAI_MODEL="${OPENAI_MODEL:-gpt-5.1-all}" \
  --set-env-vars OPENAI_FAST_MODEL="${OPENAI_FAST_MODEL:-gpt-5.1-all}" \
  --memory 2Gi \
  --cpu 2 \
  --max-instances 3

echo "Deployment complete."

