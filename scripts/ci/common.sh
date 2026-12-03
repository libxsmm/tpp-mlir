#!/usr/bin/env bash
#
# Common functions to all scripts
# Usage: source common.sh

# Find the git root directory
git_root() {
  if [ "$(command -v git)" ]; then
    git rev-parse --show-toplevel
  else
    echo "ERROR: missing prerequisites!"
    exit 1
  fi
}

# Find the current git commit SHA
git_commit() {
  if [ "$(command -v git)" ]; then
    git rev-parse HEAD
  else
    echo "ERROR: missing prerequisites!"
    exit 1
  fi
}

# Check if a program is in the PATH
check_program() {
  local PROG=${1}
  if ! which ${PROG} > /dev/null; then
    echo "ERROR: '${PROG}' not found!"
    exit 1
  fi
}

# Make sure CMake >= 3.31 (required by LLVM) is in the PATH.
# Installs it with uv into a temporary directory when missing or too old.
ensure_cmake() {
  local VERSION
  if VERSION=$(cmake --version 2> /dev/null) &&
     [[ "${VERSION}" =~ ^cmake[[:space:]]version[[:space:]]([0-9]+)\.([0-9]+)\.([0-9]+)($|[[:space:]]) ]] &&
     (( 10#${BASH_REMATCH[1]} > 3 || (10#${BASH_REMATCH[1]} == 3 && 10#${BASH_REMATCH[2]} >= 31) )); then
    echo "Using $(command -v cmake): ${VERSION%%$'\n'*}"
    return
  fi

  check_program uv
  local CMAKE_DIR
  CMAKE_DIR=$(mktemp -d "${TMPDIR:-/tmp}/tpp-cmake.XXXXXX") || exit 1
  # Dedicated bin dir so only the CMake executables end up on PATH.
  if ! UV_TOOL_DIR="${CMAKE_DIR}/tools" UV_TOOL_BIN_DIR="${CMAKE_DIR}/bin" \
       uv tool install 'cmake>=3.31,<4'; then
    echo "ERROR: failed to install CMake!"
    exit 1
  fi
  export PATH="${CMAKE_DIR}/bin:${PATH}"
  cmake --version
}

# Echoes and runs a program
echo_run() {
  local PROGRAM=$*
  echo "${PROGRAM}"
  ${PROGRAM}
}

# Get the LLVM version for this build
llvm_version() {
  local LLVM_VERSION_FILE=$(git_root)/build_tools/llvm_version.txt
  if [ ! -f "${LLVM_VERSION_FILE}" ]; then
    echo "ERROR: cannot find ${LLVM_VERSION_FILE} for ${PWD}!"
    exit 1
  fi
  local LLVM_VERSION=$(cat "${LLVM_VERSION_FILE}")
  if [ ! "${LLVM_VERSION}" ]; then
    echo "ERROR: cannot find LLVM version in ${LLVM_VERSION_FILE}!"
    exit 1
  fi
  echo "${LLVM_VERSION}"
}

# Wait for a file to appear on an existing directory
wait_for_file() {
  local DIR="${1}"
  local FILE="${1}/${2}"

  if [ ! -d ${DIR} ]; then
    echo "ERROR: Directory ${DIR} not found"
  fi
  echo "Waiting for ${FILE}..."
  while [ ! -f ${FILE} ]; do
    sleep 30
    echo "."
  done
  echo "Found"
}

# Check if Linux is of a particular distro
is_linux_distro() {
  local NAME="${1}"

  for file in /etc/os-release /etc/lsb-release /etc/redhat-release; do
    if [ -f "${file}" ] && grep -qi "${NAME}" ${file}; then
      echo "YES"
      return
    fi
  done
  echo "NO"
}
