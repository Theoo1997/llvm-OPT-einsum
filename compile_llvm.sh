#!/usr/bin/env bash

export CC=gcc 
export CXX=g++

cmake -S llvm -B ../build -G Ninja -DCMAKE_INSTALL_PREFIX=../llvm_install -DCMAKE_BUILD_TYPE=Debug -DLLVM_ENABLE_PROJECTS="clang;lldb;polly;mlir"

mkdir build 
mkdir ../llvm_install 

cd ./build

cmake --build . --target install


