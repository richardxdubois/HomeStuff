#!/bin/bash
# mac_audit.sh - read-only space and inventory report for a Mac.
# Nothing is deleted or changed. Output goes to the screen and to a file in your home folder.
#
# Usage:
#   ./mac_audit.sh            # normal run, no admin password needed
#   ./mac_audit.sh --sudo     # also sizes system folders (/private/var, /Library, ...); asks for your password
# The report is saved on your Desktop as mac_audit_<hostname>_<date>.txt
#
# Tip: run with   bash mac_audit.sh   if the file is not executable (chmod +x mac_audit.sh).

USE_SUDO=0
[ "$1" = "--sudo" ] && USE_SUDO=1

HOST=$(scutil --get LocalHostName 2>/dev/null || hostname -s)
STAMP=$(date +%Y-%m-%d)
OUT="$HOME/Desktop/mac_audit_${HOST}_${STAMP}.txt"
mkdir -p "$HOME/Desktop" 2>/dev/null

top() {
  # top N sizes of the paths given as arguments (spaces are fine)
  # usage: top N path...
  local n="$1"; shift
  du -sh "$@" 2>/dev/null | sort -h | tail -n "$n"
}

section() { echo; echo "=== $* ==="; }

run() {
{
echo "Mac audit for $HOST on $STAMP"
sw_vers 2>/dev/null
echo "Chip/arch: $(uname -m)"

section "Disk free (boot volume)"
df -h / | tail -n 1
echo "(Free space shown by Finder can be larger because purgeable space counts as free.)"

section "Home folder, largest items (visible and hidden)"
( cd "$HOME" && du -sh * .[!.]* 2>/dev/null | sort -h | tail -n 25 )

section "~/Library, largest items"
top 15 "$HOME"/Library/*

section "~/Library/Application Support, largest items"
top 20 "$HOME/Library/Application Support"/*

section "~/Library/Caches, largest items"
top 12 "$HOME/Library/Caches"/*

section "~/Library/Containers, largest items"
top 12 "$HOME/Library/Containers"/*

section "~/Library/Group Containers, largest items"
top 10 "$HOME/Library/Group Containers"/*

section "iPhone/iPad backups (MobileSync)"
du -sh "$HOME/Library/Application Support/MobileSync/Backup" 2>/dev/null || echo "none"

section "Downloads, Desktop, Documents, Music, Movies, Pictures"
top 10 "$HOME/Downloads" "$HOME/Desktop" "$HOME/Documents" "$HOME/Music" "$HOME/Movies" "$HOME/Pictures"

section "~/Documents, largest subfolders and files"
top 20 "$HOME"/Documents/* "$HOME"/Documents/.[!.]*

section "Largest individual files under ~/Documents (over 200 MB)"
find "$HOME/Documents" -type f -size +200M -exec du -h {} + 2>/dev/null | sort -h | tail -n 15

section "Time Machine local snapshots"
tmutil listlocalsnapshots / 2>/dev/null || echo "none or not permitted"

section "Time Machine destinations"
tmutil destinationinfo 2>/dev/null | grep -E "Name|Kind|Mount Point" || echo "none configured or not permitted"

section "Applications, sorted by size"
du -sh /Applications/* "$HOME"/Applications/* 2>/dev/null | sort -h

section "Applications: architecture (arm64 = native Apple silicon, x86_64 = Intel only)"
for app in /Applications/*.app "$HOME"/Applications/*.app; do
  [ -d "$app" ] || continue
  exe=$(defaults read "$app/Contents/Info" CFBundleExecutable 2>/dev/null)
  arch="?"
  if [ -n "$exe" ] && [ -f "$app/Contents/MacOS/$exe" ]; then
    arch=$(lipo -archs "$app/Contents/MacOS/$exe" 2>/dev/null || echo "?")
  fi
  printf "%-45s %s\n" "$(basename "$app")" "$arch"
done

section "Mac App Store apps (needs the 'mas' tool; skipped if absent)"
if command -v mas >/dev/null 2>&1; then mas list; else echo "mas not installed"; fi

section "Homebrew"
if command -v brew >/dev/null 2>&1; then
  echo "prefix: $(brew --prefix)"
  echo "-- formulae --"; brew list --formula 2>/dev/null
  echo "-- casks --";    brew list --cask 2>/dev/null
else
  echo "Homebrew not installed"
fi

section "Python / conda"
command -v python3 >/dev/null 2>&1 && python3 --version
if command -v conda >/dev/null 2>&1; then
  conda env list
  echo "(export each env with:  conda env export -n NAME > env-NAME.yml )"
else
  echo "conda not on PATH"
fi
for d in "$HOME/miniconda2" "$HOME/miniconda3" "$HOME/miniforge3" "$HOME/anaconda3" "$HOME/opt"; do
  [ -d "$d" ] && du -sh "$d" 2>/dev/null
done

section "Dotfiles and config worth saving (names only)"
ls -d "$HOME"/.zshrc "$HOME"/.zprofile "$HOME"/.bash_profile "$HOME"/.bashrc \
      "$HOME"/.gitconfig "$HOME"/.config 2>/dev/null

section "~/.ssh files (names only, contents are never read)"
ls -la "$HOME/.ssh" 2>/dev/null || echo "no ~/.ssh"

if [ "$USE_SUDO" = "1" ]; then
  section "System folders (sudo)"
  sudo du -shx /Applications /usr/local /opt /private/var /Library 2>/dev/null | sort -h
  section "/private/var, largest items (sudo)"
  sudo du -shx /private/var/* 2>/dev/null | sort -h | tail -n 8
else
  section "System folders"
  echo "skipped (run with --sudo to include /private/var, /Library, /usr/local)"
fi

echo
echo "Done. Report saved to: $OUT"
} 2>&1
}

run | tee "$OUT"
