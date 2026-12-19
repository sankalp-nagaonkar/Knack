#!/bin/sh
# This demo uses only an existing Python. No setup, downloads or account changes.
set -eu
cd -P "$(dirname "$0")"
unset KNACK_WORKSPACE
if [ ! -f Knack.pyz ]; then
    printf '%s\n' "Keep Try Knack.command and Knack.pyz in the same folder."
    exit 1
fi

for exe in python3.12 python3.13; do
    for path in "$(command -v "$exe" || :)" "/opt/homebrew/bin/$exe" "/usr/local/bin/$exe" "$HOME/.local/bin/$exe"; do
        if [ -x "$path" ]; then
            exec "$path" -I -S Knack.pyz demo --interactive
        fi
    done
done
printf '%s\n' "Training needs Python 3.12 or 3.13." \
    "To try the already-trained example without Python, open Try-Knack.html in this folder."
exit 1
