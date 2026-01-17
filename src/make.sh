#!/bin/bash
nvcc -O3 generate_mbf7_pool_pipelined.cu time_ms.cpp -o generate_mbf7_pool_pipelined --std=c++17 -arch=sm_86 -lcurand -ccbin=g++-11 -lpthread
