// Include compatibility header first to stub out AMX builtins
#include "cuda_compat.h"

#include <iostream>
#include <fstream>
#include <thread>
#include <vector>
#include <atomic>
#include <mutex>
#include <algorithm>
#include <random>
#include <condition_variable>
#include <cuda_runtime.h>
#include <curand_kernel.h>
#include <thrust/device_ptr.h>
#include <thrust/shuffle.h>
#include <thrust/random.h>

#include "time_ms.h"

using namespace std;

typedef uint64_t mbf6;

struct mbf7_cpu {
    uint64_t high;
    uint64_t low;
};

struct mbf8_native {
    uint64_t d[4];
};

struct mbf9_native {
    uint64_t d[8];
};

mbf6** funclists;
int* funcsize;
int N6 = 0;

const mbf6 F6_MAX = (mbf6)(-1);

bool cmp6(mbf6* fl, int i, int j) {
    return ((~fl[i]) | fl[j]) == F6_MAX;
}

bool cmp7_fast(uint64_t h1, uint64_t l1, uint64_t h2, uint64_t l2) {
    return ((~h1) | h2) == F6_MAX && ((~l1) | l2) == F6_MAX;
}

bool cmp8_fast(const mbf8_native& f1, const mbf8_native& f2) {
    for (int i = 0; i < 4; i++) {
        if (((~f1.d[i]) | f2.d[i]) != F6_MAX)
            return false;
    }
    return true;
}

void uplevel(int init_level) {
    int i, j;
    int lsize = funcsize[init_level];
    int newsize = 0;
    for (i = 0; i < lsize; i++) {
        for (j = 0; j < lsize; j++) {
            if (cmp6(funclists[init_level], i, j))
                newsize++;
        }
    }
    funcsize[init_level + 1] = newsize;
    funclists[init_level + 1] = new mbf6[newsize];

    newsize = 0;
    int shift = 1 << init_level;
    for (i = 0; i < lsize; i++) {
        for (j = 0; j < lsize; j++) {
            if (cmp6(funclists[init_level], i, j)) {
                funclists[init_level + 1][newsize] = ((funclists[init_level][i]) << shift) | funclists[init_level][j];
                newsize++;
            }
        }
    }
}

__device__ bool dev_cmp6f(mbf6 f1, mbf6 f2) {
    return ((~f1) | f2) == 0xFFFFFFFFFFFFFFFFULL;
}

void shuffle_on_gpu(mbf6* d_funclists6, int N6, unsigned int seed) {
    thrust::device_ptr<mbf6> dev_ptr(d_funclists6);
    thrust::default_random_engine rng(seed);
    thrust::shuffle(dev_ptr, dev_ptr + N6, rng);
}

__global__ void generate_mbf7_pool(mbf6* funclists6, int N6, int seed_offset,
                                   mbf7_cpu* pool, int pool_size, int max_attempts) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;

    curandState state;
    curand_init(seed_offset + tid, 0, 0, &state);

    for (int idx = tid; idx < pool_size; idx += total_threads) {
        unsigned int r1 = curand(&state) % N6;
        unsigned int r2 = curand(&state) % N6;
        mbf6 f1, f2;
        bool found = false;
        for (int attempt = 0; attempt < max_attempts; attempt++) {
            f1 = funclists6[r1];
            f2 = funclists6[r2];
            if (dev_cmp6f(f1, f2)) {
                found = true;
                pool[idx].high = f1;
                pool[idx].low = f2;
                break;
            }
            if (dev_cmp6f(f2, f1)) {
                found = true;
                pool[idx].high = f2;
                pool[idx].low = f1;
                break;
            }
            r1 = (r1 + 1) % N6;
            r2 = (r2 + 1) % N6;
        }

        if (!found) {
            pool[idx].high = 2;
            pool[idx].low = 2;
        }
    }
}

// CPU processing worker (multi-threaded)
void process_chunk(mbf7_cpu* h_pool, int start_idx, int end_idx,
                   vector<mbf9_native>& local_results,
                   atomic<int>& global_count8) {

    mbf8_native f81, f82;
    int c8 = 0;
    int local_count8 = 0;

    mbf7_cpu pending;
    bool has_pending = false;

    for (int i = start_idx; i < end_idx; i++) {
        if (h_pool[i].high == 2 && h_pool[i].low == 2)
            continue;

        if (!has_pending) {
            pending = h_pool[i];
            has_pending = true;
        } else {
            bool cmp = false;
            mbf7_cpu f1cpu, f2cpu;

            if (cmp7_fast(pending.high, pending.low,
                          h_pool[i].high, h_pool[i].low)) {
               f1cpu = pending;
               f2cpu = h_pool[i];
               cmp = true;
            }

            if (cmp7_fast(h_pool[i].high, h_pool[i].low,
                          pending.high, pending.low)) {
               
               f1cpu = h_pool[i];
               f2cpu = pending;
               cmp = true;
            }

            if (cmp)
            {

                local_count8++;

                mbf8_native mbf8_val;
                mbf8_val.d[3] = f1cpu.high;
                mbf8_val.d[2] = f1cpu.low;
                mbf8_val.d[1] = f2cpu.high;
                mbf8_val.d[0] = f2cpu.low;

                if (c8 == 0) {
                    f81 = mbf8_val;
                } else {
                    f82 = mbf8_val;
                }
                c8++;

                if (c8 == 2) {
                    c8 = 0;

                    if (cmp8_fast(f81, f82)) {
                        mbf9_native mbf9_val;
                        mbf9_val.d[7] = f81.d[3];
                        mbf9_val.d[6] = f81.d[2];
                        mbf9_val.d[5] = f81.d[1];
                        mbf9_val.d[4] = f81.d[0];
                        mbf9_val.d[3] = f82.d[3];
                        mbf9_val.d[2] = f82.d[2];
                        mbf9_val.d[1] = f82.d[1];
                        mbf9_val.d[0] = f82.d[0];

                        local_results.push_back(mbf9_val);
                    } else if (cmp8_fast(f82, f81)) {
                        mbf9_native mbf9_val;
                        mbf9_val.d[7] = f82.d[3];
                        mbf9_val.d[6] = f82.d[2];
                        mbf9_val.d[5] = f82.d[1];
                        mbf9_val.d[4] = f82.d[0];
                        mbf9_val.d[3] = f81.d[3];
                        mbf9_val.d[2] = f81.d[2];
                        mbf9_val.d[1] = f81.d[1];
                        mbf9_val.d[0] = f81.d[0];

                        local_results.push_back(mbf9_val);
                    }
                }
            }
            has_pending = false;
        }
    }

    global_count8 += local_count8;
}

bool load_funclists_from_file(const char* filename) {
    ifstream infile(filename, ios::binary);
    if (!infile) {
        return false;
    }

    // Read N6
    infile.read((char*)&N6, sizeof(N6));

    // Read funcsize array
    funcsize = new int[7];
    infile.read((char*)funcsize, 7 * sizeof(int));

    // Allocate and read funclists[6]
    funclists = new mbf6*[7];
    for (int i = 0; i < 6; i++) {
        funclists[i] = nullptr;  // We only need funclists[6]
    }
    funclists[6] = new mbf6[N6];
    infile.read((char*)funclists[6], N6 * sizeof(mbf6));

    infile.close();
    return true;
}

void save_funclists_to_file(const char* filename) {
    ofstream outfile(filename, ios::binary);
    if (!outfile) {
        cerr << "Warning: Could not save funclists cache to " << filename << endl;
        return;
    }

    // Write N6
    outfile.write((char*)&N6, sizeof(N6));

    // Write funcsize array
    outfile.write((char*)funcsize, 7 * sizeof(int));

    // Write funclists[6]
    outfile.write((char*)funclists[6], N6 * sizeof(mbf6));

    outfile.close();
}

void initialize_funclists(const char* cache_filename) {
    if (load_funclists_from_file(cache_filename)) {
        cout << "Loaded funclists from cache: " << cache_filename << endl;
        cout << "N6 = " << N6 << endl;
    } else {
        cout << "Generating funclists (cache not found)..." << endl;
        funclists = new mbf6*[7];
        funclists[0] = new mbf6[2];
        funclists[0][0] = 0;
        funclists[0][1] = 1;
        funcsize = new int[7];
        funcsize[0] = 2;
        uplevel(0); uplevel(1); uplevel(2); uplevel(3); uplevel(4); uplevel(5);
        N6 = funcsize[6];

        cout << "N6 = " << N6 << endl;

        // Save to cache for next time
        save_funclists_to_file(cache_filename);
        cout << "Saved funclists to cache: " << cache_filename << endl;
    }
    // Note: Shuffle moved to GPU, done before each batch generation
}

int count_broken_entries(mbf7_cpu* pool, int pool_size) {
    int broken_count = 0;
    for (int i = 0; i < pool_size; i++) {
        if (pool[i].high == 2 && pool[i].low == 2) {
            broken_count++;
        }
    }
    return broken_count;
}

int add_diagonal_compensation(mbf7_cpu* pool, int pool_size, unsigned int seed, int* rejected_out = nullptr) {
    // Diagonal MBF7s (f,f) are underrepresented in the GPU pool, and not just by 2x.
    // The kernel's retry walk (r1+1, r2+1) keeps a diagonal start diagonal, so (f,f) is only
    // reached when the first draw has r1 == r2: about pool_size/N6 diagonals per batch (~8.6).
    // Strict pairs, by symmetry over the shuffle, stay uniform among themselves.
    // A uniform pool needs a fraction N6/C7 of the valid slots to be diagonal (~214 per batch).
    // We overwrite random valid slots with random (f,f); tries that land on broken slots are skipped.
    const double C7 = 2414682040998.0;                  // number of MBF7s, diagonal included
    const double valid = pool_size - count_broken_entries(pool, pool_size);
    const double target = valid * N6 / C7;              // diagonals a uniform pool would hold
    const double natural = (double)pool_size / N6;      // diagonals the kernel produced (expected)
    const double needed = (target - natural) / (1.0 - natural / valid);  // successful overwrites
    double expected_diagonal_additions = needed * pool_size / valid;     // tries (broken ones skipped)

    std::mt19937 diag_rng(seed);
    std::poisson_distribution<int> poisson(expected_diagonal_additions);
    int num_diagonal_to_add = poisson(diag_rng);

    int replaced_count = 0;
    int rejected_count = 0;

    // Use rejection sampling - pick random slots and skip broken ones
    for (int i = 0; i < num_diagonal_to_add; i++) {
        int slot = diag_rng() % pool_size;

        // Skip broken entries (rejection sampling)
        if (pool[slot].high == 2 && pool[slot].low == 2) {
            rejected_count++;
            continue;
        }

        int r = diag_rng() % N6;
        mbf6 f = funclists[6][r];
        pool[slot].high = f;
        pool[slot].low = f;
        replaced_count++;
    }

    if (rejected_out) {
        *rejected_out = rejected_count;
    }

    return replaced_count;
}

unsigned int get_random_seed() {
    FILE* urandom = fopen("/dev/urandom", "rb");
    unsigned int seed_offset;
    if (urandom && fread(&seed_offset, sizeof(seed_offset), 1, urandom) == 1) {
        fclose(urandom);
    } else {
        seed_offset = (unsigned int)time(NULL);
        if (urandom) fclose(urandom);
    }
    return seed_offset;
}

int main(int argc, char* argv[]) {
    if (argc < 4) {
        cout << "Usage: " << argv[0] << " <output_file> <num_iterations> <num_cpu_threads>" << endl;
        return 1;
    }

    int num_iterations = atoi(argv[2]);
    int num_cpu_threads = atoi(argv[3]);
    const int max_attempts = 50;

    cout << "Pipelined Configuration:" << endl;
    cout << "  Iterations: " << num_iterations << endl;
    cout << "  GPU max attempts: " << max_attempts << " (hardcoded)" << endl;
    cout << "  CPU threads: " << num_cpu_threads << endl;

    double setupStart = TimeMillis();

    // Build function lists - try to load from cache first
    double t1 = TimeMillis();
    initialize_funclists("funclists6.cache");
    double t2 = TimeMillis();
    cout << "  Funclists init time: " << (t2 - t1) << "s" << endl;

    // CUDA initialization and data transfer
    double t3 = TimeMillis();
    mbf6* d_funclists6;
    cudaMalloc(&d_funclists6, N6 * sizeof(mbf6));
    double t4 = TimeMillis();
    cout << "  CUDA malloc time: " << (t4 - t3) << "s" << endl;

    double t5 = TimeMillis();
    cudaMemcpy(d_funclists6, funclists[6], N6 * sizeof(mbf6), cudaMemcpyHostToDevice);
    double t6 = TimeMillis();
    cout << "  CUDA memcpy time: " << (t6 - t5) << "s" << endl;
    cout << "  (Shuffle will be done on GPU before each batch)" << endl;

    long long one_gb = 1024LL * 1024LL * 1024LL;
    int pool_size = one_gb / sizeof(mbf7_cpu);

    cout << "Pool size: " << pool_size << " MBF7s (1GB)" << endl;

    double setupEnd = TimeMillis();
    cout << "Total setup time: " << (setupEnd - setupStart) << "s" << endl;

    // Allocate double buffer for ping-pong
    mbf7_cpu* d_pool;
    mbf7_cpu* h_pool_A = new mbf7_cpu[pool_size];
    mbf7_cpu* h_pool_B = new mbf7_cpu[pool_size];
    cudaMalloc(&d_pool, pool_size * sizeof(mbf7_cpu));

    // Use CUDA streams for async copy
    cudaStream_t stream;
    cudaStreamCreate(&stream);

    ofstream outfile(argv[1], ios::binary);
    if (!outfile) {
        cerr << "Error: Cannot open output file " << argv[1] << endl;
        return 1;
    }

    // Statistics
    atomic<int> total_count8(0);
    atomic<int> total_count9(0);
    double total_gen_time = 0;
    double total_copy_time = 0;
    double total_proc_time = 0;

    int gpu_threads = 256;
    int gpu_blocks = 32;

    // Pipeline: overlap GPU generation with CPU processing
    double pipeline_start = TimeMillis();

    // Generate first batch
    unsigned int seed_offset = get_random_seed();

    double gen_start = TimeMillis();
    // Shuffle on GPU for randomness (CPU keeps original unshuffled array)
    shuffle_on_gpu(d_funclists6, N6, seed_offset);

    generate_mbf7_pool<<<gpu_blocks, gpu_threads, 0, stream>>>(
        d_funclists6, N6, seed_offset, d_pool, pool_size, max_attempts);
    cudaMemcpyAsync(h_pool_A, d_pool, pool_size * sizeof(mbf7_cpu),
                    cudaMemcpyDeviceToHost, stream);
    cudaStreamSynchronize(stream);
    double gen_end = TimeMillis();
    total_gen_time += (gen_end - gen_start);

    // Compensate for diagonal pair underrepresentation
    int broken_count = count_broken_entries(h_pool_A, pool_size);
    int rejected = 0;
    int diagonal_replaced = add_diagonal_compensation(h_pool_A, pool_size, seed_offset, &rejected);
    cout << "First batch stats:" << endl;
    cout << "  Broken (2,2) entries: " << broken_count << " (" << (100.0 * broken_count / pool_size) << "%)" << endl;
    cout << "  Added diagonal pairs: " << diagonal_replaced << ", rejected: " << rejected << endl;

    // Main pipelined loop
    for (int iter = 0; iter < num_iterations; iter++) {
        mbf7_cpu* current_pool = (iter % 2 == 0) ? h_pool_A : h_pool_B;
        mbf7_cpu* next_pool = (iter % 2 == 0) ? h_pool_B : h_pool_A;

        // Start GPU generation for NEXT batch (if not last iteration)
        double gen_start_iter = TimeMillis();
        if (iter < num_iterations - 1) {
            seed_offset = get_random_seed();

            // Shuffle on GPU for randomness (CPU keeps original unshuffled array)
            shuffle_on_gpu(d_funclists6, N6, seed_offset);

            generate_mbf7_pool<<<gpu_blocks, gpu_threads, 0, stream>>>(
                d_funclists6, N6, seed_offset, d_pool, pool_size, max_attempts);
            cudaMemcpyAsync(next_pool, d_pool, pool_size * sizeof(mbf7_cpu),
                            cudaMemcpyDeviceToHost, stream);
        }

        // Process CURRENT batch on CPU (in parallel with GPU generating next)
        double proc_start = TimeMillis();

        atomic<int> batch_count8(0);
        vector<thread> workers;
        vector<vector<mbf9_native>> thread_results(num_cpu_threads);

        int chunk_size = pool_size / num_cpu_threads;

        for (int t = 0; t < num_cpu_threads; t++) {
            int start = t * chunk_size;
            int end = (t == num_cpu_threads - 1) ? pool_size : (t + 1) * chunk_size;

            workers.emplace_back(process_chunk, current_pool, start, end,
                               ref(thread_results[t]), ref(batch_count8));
        }

        // Wait for CPU processing
        for (auto& worker : workers) {
            worker.join();
        }

        double proc_end = TimeMillis();

        // Wait for GPU to finish next batch
        if (iter < num_iterations - 1) {
            cudaStreamSynchronize(stream);
            double gen_end_iter = TimeMillis();
            total_gen_time += (gen_end_iter - gen_start_iter);

            // Add diagonal pairs to next_pool to compensate for underrepresentation
            if ((iter + 2) % 10 == 0) {
                int broken_iter = count_broken_entries(next_pool, pool_size);
                int rejected_iter = 0;
                int diagonal_replaced_iter = add_diagonal_compensation(next_pool, pool_size, seed_offset, &rejected_iter);
                cout << "  Next batch: Broken=" << broken_iter << " (" << (100.0 * broken_iter / pool_size)
                     << "%), Added=" << diagonal_replaced_iter << ", Rejected=" << rejected_iter << endl;
            } else {
                add_diagonal_compensation(next_pool, pool_size, seed_offset);
            }
        }

        total_proc_time += (proc_end - proc_start);

        // Collect and write results
        int batch_count9 = 0;
        for (auto& results : thread_results) {
            for (auto& mbf9_val : results) {
                outfile.write((char*)&mbf9_val, sizeof(mbf9_native));
                batch_count9++;
            }
        }

        total_count8 += batch_count8.load();
        total_count9 += batch_count9;

        if ((iter + 1) % 10 == 0) {
            cout << "Iteration " << (iter + 1) << "/" << num_iterations
                 << ": MBF8s=" << batch_count8.load() << ", MBF9s=" << batch_count9 << endl;
        }
    }

    double pipeline_end = TimeMillis();
    outfile.close();
    cudaStreamDestroy(stream);

    double total_time = pipeline_end - setupStart;
    double pipeline_time = pipeline_end - pipeline_start;

    // Summary
    cout << "\n=== Final Summary ===" << endl;
    cout << "Configuration: " << max_attempts << " attempts, " << num_cpu_threads << " CPU threads (PIPELINED)" << endl;
    cout << "Iterations: " << num_iterations << endl;
    cout << "Total time: " << total_time << " seconds" << endl;
    cout << "  Setup: " << (setupEnd - setupStart) << "s" << endl;
    cout << "  Pipeline: " << pipeline_time << "s" << endl;
    cout << "    GPU generation: " << total_gen_time << "s (overlapped)" << endl;
    cout << "    CPU processing: " << total_proc_time << "s (overlapped)" << endl;
    cout << "Total MBF8s: " << total_count8.load() << " (avg: " << (total_count8.load() / (double)num_iterations) << ")" << endl;
    cout << "Total MBF9s: " << total_count9.load() << " (avg: " << (total_count9.load() / (double)num_iterations) << ")" << endl;
    cout << "Throughput: " << (total_count9.load() / pipeline_time) << " MBF9/sec" << endl;
    cout << "Binary output: " << argv[1] << " (" << (total_count9.load() * 64) << " bytes)" << endl;

    // Cleanup
    cudaFree(d_funclists6);
    cudaFree(d_pool);
    delete[] h_pool_A;
    delete[] h_pool_B;

    for (int i = 0; i < 7; i++) {
        if (funclists[i] != nullptr) {
            delete[] funclists[i];
        }
    }
    delete[] funclists;
    delete[] funcsize;

    return 0;
}
