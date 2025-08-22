#!/usr/bin/env bash


# PATH="/home/pennycsdauthgr/Desktop/PhD/tools/cmake-3.25.1-linux-x86_64/bin:$PATH"
export CC=gcc 
export CXX=g++
cd llvm-project

cmake -S llvm -B ../build -G Ninja -DCMAKE_INSTALL_PREFIX=../llvm_install -DCMAKE_BUILD_TYPE=Release -DLLVM_ENABLE_PROJECTS="clang;lldb;polly;mlir"

cd ../build

cmake --build .


