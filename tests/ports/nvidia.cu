// Timing adapter for unmodified NVIDIA sample kernels. See examples/compute/cuda-samples/LICENSE.
#include "originals.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}

template<class T> auto device(size_t count, const T* src = nullptr) {
    T* ptr = nullptr;
    check(cudaMalloc(&ptr, count*sizeof(T)));
    std::unique_ptr<T, decltype(&cudaFree)> owner(ptr, cudaFree);
    if (src) check(cudaMemcpy(ptr, src, count*sizeof(T), cudaMemcpyHostToDevice));
    return owner;
}

static std::vector<float> readData(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    const auto size = f.tellg();
    if (size <= 0 || size > 4194304 || size % 4) throw std::runtime_error("Invalid input size");
    std::vector<float> a(static_cast<size_t>(size)/4);
    if (!f.seekg(0).read(reinterpret_cast<char*>(a.data()), size)) throw std::runtime_error(path);
    return a;
}

template<class T, class F>
static void measure(const std::string& path, int rounds, T* result, int count, F launch) {
    using Clock = std::chrono::steady_clock;
    std::vector<T> out(count);
    check(cudaDeviceSynchronize());
    for (int i=0; i<=rounds; ++i) {
        const auto start = Clock::now();
        launch();
        check(cudaGetLastError());
        check(cudaMemcpy(out.data(), result, sizeof(T), cudaMemcpyDeviceToHost));
        const auto stop = Clock::now();
        if (i) std::cout << std::chrono::duration_cast<std::chrono::microseconds>(stop-start).count() << '\n';
    }
    check(cudaMemcpy(out.data(), result, count*sizeof(T), cudaMemcpyDeviceToHost));
    const std::vector<float> values(out.begin(), out.end());
    std::ofstream file(path+".out", std::ios::binary);
    file.exceptions(std::ios::badbit | std::ios::failbit);
    file.write(reinterpret_cast<const char*>(values.data()), count*sizeof(float));
    file.close();
}

__global__ void naive(float* c, const float* a, const float* b, int m, int k, int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= m*n) return;
    const int row = i/n, col = i-row*n;
    float value = 0;
    for (int j=0; j<k; ++j) value += a[row*k+j]*b[j*n+col];
    c[i] = value;
}

int main(int argc, char** argv) try {
    if (argc < 4) throw std::invalid_argument("op path rounds [k n]");
    const std::string op = argv[1], path = argv[2];
    const int rounds = std::stoi(argv[3]);
    const auto a = readData(path+".a");
    const int size = static_cast<int>(a.size());
    if (op == "sum") {
        for (float x : a) if (!(std::abs(x)<=1024)) throw std::invalid_argument("sum input");
        const std::vector<int> input(a.begin(),a.end());
        const int blocks = std::min(1024, (size+255)/256);
        const auto x = device(size,input.data()), partial = device<int>(blocks), result = device<int>(1);
        measure(path,rounds,result.get(),1,[&] {
            reduce6<int,256,false><<<blocks,256,256*sizeof(int)>>>(x.get(),partial.get(),size);
            reduce6<int,256,false><<<1,256,256*sizeof(int)>>>(partial.get(),result.get(),blocks);
        });
    } else if (op == "hist") {
        if (size%4) throw std::invalid_argument("Packed length");
        for (float x : a) if (!(0<=x && x<=255)) throw std::invalid_argument("key");
        const std::vector<unsigned char> keys(a.begin(),a.end());
        constexpr int blocks = 240;
        const auto input = device(size,keys.data());
        const auto partial = device<uint>(blocks*256), bins = device<uint>(256);
        measure(path,rounds,bins.get(),256,[&] {
            histogram256Kernel<<<blocks,HISTOGRAM256_THREADBLOCK_SIZE>>>(
                partial.get(), reinterpret_cast<uint*>(input.get()), size/4);
            mergeHistogram256Kernel<<<256,MERGE_THREADBLOCK_SIZE>>>(bins.get(),partial.get(),blocks);
        });
    } else {
        if (argc!=6 || (op!="matrix" && op!="naive")) throw std::invalid_argument("op");
        const auto b = readData(path+".b");
        const int k = std::stoi(argv[4]), n = std::stoi(argv[5]);
        if (k<=0 || n<=0 || size%k || 1LL*k*n!=static_cast<long long>(b.size()) || 1LL*size/k*n>1048576)
            throw std::invalid_argument("shape");
        const int m = size/k;
        const auto x = device(a.size(),a.data()), y = device(b.size(),b.data()), z = device<float>(m*n);
        if (op=="matrix" && (k%32 || m%32 || n%32)) throw std::invalid_argument("partial tile");
        measure(path,rounds,z.get(),m*n,[&] {
            if (op=="naive") naive<<<(m*n+127)/128,128>>>(z.get(),x.get(),y.get(),m,k,n);
            else MatrixMulCUDA<32><<<dim3(n/32,m/32),dim3(32,32)>>>(z.get(),x.get(),y.get(),k,n);
        });
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
