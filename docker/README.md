# Deployment Notes

## Build locally

```bash
docker build -t churn-agent:local .
docker run --rm -p 7860:7860 \
  -e OPENAI_API_KEY="$OPENAI_API_KEY" \
  -e OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.shopaikey.com/v1}" \
  -e OPENAI_MODEL="${OPENAI_MODEL:-gpt-5.1-all}" \
  churn-agent:local
```

## Cloud Run deploy

1. Ensure `gcloud` is authenticated and project is set.
2. Create secret once:

```bash
echo -n "$OPENAI_API_KEY" | gcloud secrets create openai-api-key --data-file=-
```

3. Deploy:

```bash
PROJECT_ID="your-project" REGION="us-central1" bash docker/cloud_run_deploy.sh
```

4. Validate:

```bash
curl "<service-url>/health"
```

