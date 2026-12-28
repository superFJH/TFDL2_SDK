#!/bin/bash

base_dir=$(
  cd "$(dirname "$0")" || exit
  pwd
)
cd "${base_dir}" || exit

bash ../../install_tools.sh || exit 1

output_path=result/$1

rm -rf "${output_path}"
mkdir -p "${output_path}"
cp -r $(ls | grep -v result | xargs) "${output_path}"

cd "${output_path}" || exit

export LINUX_VERSION=$(cat /etc/issue | awk -F ' ' '{print $1}' | awk 'NR==1')
make tfacc2
