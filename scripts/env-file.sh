# Xenithium · one setting from settings files, read and never run. Sourced by the scripts that need a value before
# any binary exists (docker.sh, make-hot-rank.sh); the server reads the same files with its own parser
# (src/settings/env_file.cpp), and this one unquotes as it does.

# env_file_value KEY FILE...: the value of the last `KEY=...` or `export KEY=...` line across the files (a later file
# wins); a missing file is skipped, no line prints nothing.
env_file_value() {
  local key=$1 file line value=""
  shift
  for file; do
    [[ -f $file ]] || continue
    while IFS= read -r line || [[ -n $line ]]; do
      line=${line%$'\r'}
      [[ $line =~ ^[[:space:]]*(export )?([[:alnum:]_]+)=(.*)$ && ${BASH_REMATCH[2]} == "$key" ]] || continue
      value=$(env_file_unquote "${BASH_REMATCH[3]}")
    done <"$file"
  done
  printf '%s' "$value"
}

# A value as written after `=`: '...' as it stands (a '\'' inside is one quote); "..." and a bare value with ~,
# $HOME and ${HOME} expanded; a bare value's ` # comment` dropped. Nothing is evaluated.
env_file_unquote() {
  local v=$1 sq="'\\''"
  v=${v#"${v%%[![:space:]]*}"}
  v=${v%"${v##*[![:space:]]}"}
  if [[ $v != [\'\"]* && $v == *" #"* ]]; then
    v=${v%%" #"*}
    v=${v%"${v##*[![:space:]]}"}
  fi
  if [[ ${#v} -ge 2 && $v == \'*\' ]]; then
    v=${v:1:${#v}-2}
    printf '%s' "${v//"$sq"/\'}"
    return
  fi
  [[ ${#v} -ge 2 && $v == \"*\" ]] && v=${v:1:${#v}-2}
  [[ $v == "~" || $v == "~/"* ]] && v=$HOME${v:1}
  v=${v//'${HOME}'/$HOME}
  printf '%s' "${v//'$HOME'/$HOME}"
}
