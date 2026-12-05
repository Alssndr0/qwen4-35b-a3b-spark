#!/usr/bin/env bash
# Stops the serve (waits up to 60 s for in-flight requests to end).
NAME="${NAME:-qwen4-35b-a3b}"
docker stop -t 60 "$NAME" >/dev/null 2>&1 && docker rm "$NAME" >/dev/null 2>&1 && echo "· stopped" || echo "· not running"
