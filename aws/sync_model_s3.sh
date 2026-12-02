#!/bin/bash
# Optional: keep model artefacts in S3 instead of git.
#   ./aws/sync_model_s3.sh upload   -> push models/ + reports/ to S3 after training
#   ./aws/sync_model_s3.sh download -> pull them onto the EC2 server before `docker compose up`
# Requires the AWS CLI (`aws configure`) and an existing bucket.
set -euo pipefail
BUCKET="${MODEL_BUCKET:-s3://your-bucket-name/fraud-detection}"

case "${1:-}" in
  upload)   aws s3 sync models/ "$BUCKET/models/" && aws s3 sync reports/ "$BUCKET/reports/" ;;
  download) aws s3 sync "$BUCKET/models/" models/ && aws s3 sync "$BUCKET/reports/" reports/ ;;
  *) echo "usage: $0 upload|download"; exit 1 ;;
esac
