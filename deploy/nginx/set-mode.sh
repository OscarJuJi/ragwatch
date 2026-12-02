#!/bin/sh
set -eu

routing=/etc/nginx/routing
split="$routing/split.conf"

case "${1:-}" in
    stable)
        rm -f "$split"
        ;;
    split)
        if ! wget -T 4 -q -O /dev/null http://api-canary:8000/readyz; then
            printf 'Candidate /readyz did not succeed. Routing mode unchanged.\n' >&2
            exit 1
        fi
        pending=$(mktemp "$routing/.split.XXXXXX")
        trap 'rm -f "$pending"' EXIT
        printf 'canary canary;\n' > "$pending"
        mv -f "$pending" "$split"
        ;;
    *)
        printf 'Usage: %s stable|split\n' "$0" >&2
        exit 2
        ;;
esac

nginx -t
nginx -s reload
