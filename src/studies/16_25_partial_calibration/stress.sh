g++ -std=c++17 -O3 -march=native -mprefer-vector-width=512 -fno-math-errno -shared -fPIC stress.cpp -o stress.so
