#!/usr/bin/env bash
# Follows the server log (Ctrl-C detaches; the serve keeps running).
NAME="${NAME:-qwen4-35b-a3b}"
exec docker logs -f --tail 40 "$NAME"
