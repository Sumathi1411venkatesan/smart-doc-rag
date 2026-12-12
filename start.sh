#!/bin/sh
# Build the search index on first start (needs OPENAI_API_KEY), then start the agent service.
set -e
if [ ! -d chroma_db ]; then
  echo "Building the document index..."
  python src/chunker.py
  python src/indexer.py
fi
exec uvicorn service:app --host 0.0.0.0 --port 9000
