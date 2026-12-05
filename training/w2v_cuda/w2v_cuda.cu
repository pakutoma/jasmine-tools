// Skip-Gram Negative Sampling (Word2Vec) on NVIDIA Volta (SM70 / V100) GPU.
//
// Designed to match gensim Word2Vec(sg=1, vector_size=256, window=5, min_count=3,
// negative=5, ns_exponent=0.75, sample=1e-3, alpha=0.025, min_alpha=0.0001)
// while streaming .txt.gz corpora directly from NAS and restricting vocabulary
// to fixed_vocab.txt (mapping out-of-vocab tokens to <UNK> so kkcgo pack never panics).
//
// Build on V100 server:
//   nvcc -O3 -arch=sm_70 -std=c++17 -Xcompiler "-O3 -fopenmp" w2v_cuda.cu -o w2v_cuda -lz

#include <cuda_runtime.h>
#include <dirent.h>
#include <omp.h>
#include <sys/stat.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err__));                                 \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

#ifndef W2V_DIM
#define W2V_DIM 256
#endif
static constexpr int DIM = W2V_DIM;
static_assert(DIM > 0 && (DIM % 32) == 0, "W2V_DIM must be a positive multiple of 32");
static constexpr int ELEMS_PER_LANE = DIM / 32;  // 8 floats (256d) or 16 floats (512d) per warp lane
static constexpr int MAX_BATCH_TOKS = 2097152;   // 2M kept tokens per batch
static constexpr int MAX_BATCH_SENTS = 524288;   // 512K sentences per batch
static constexpr int NUM_BATCH_SLOTS = 4;
static constexpr int SLICE_TOKS = 16384;         // tokens per kernel launch

// ---------------------------------------------------------------------------
// Fast FNV-1a string hash table for fixed_vocab.txt
// ---------------------------------------------------------------------------

struct FixedVocab {
    std::vector<std::string> words;
    std::vector<int32_t> table;
    uint32_t mask = 0;
    int32_t unk_id = -1;

    static inline uint64_t fnv1a(const char* s, size_t len) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < len; ++i) {
            h ^= (uint8_t)s[i];
            h *= 1099511628211ULL;
        }
        return h;
    }

    void load(const std::string& path) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) {
            fprintf(stderr, "Failed to open vocab: %s\n", path.c_str());
            exit(1);
        }
        words.reserve(2200000);
        char buf[65536];
        while (fgets(buf, sizeof(buf), f)) {
            size_t len = strlen(buf);
            while (len > 0 && (buf[len - 1] == '\n' || buf[len - 1] == '\r')) {
                --len;
            }
            if (len == 0) continue;
            words.emplace_back(buf, len);
        }
        fclose(f);

        size_t cap = 1;
        while (cap < words.size() * 3) cap <<= 1;
        table.assign(cap, -1);
        mask = (uint32_t)(cap - 1);

        for (size_t i = 0; i < words.size(); ++i) {
            const std::string& w = words[i];
            uint32_t slot = (uint32_t)fnv1a(w.data(), w.size()) & mask;
            while (table[slot] >= 0 && words[table[slot]] != w) {
                slot = (slot + 1) & mask;
            }
            table[slot] = (int32_t)i;
            if (w == "<UNK>") unk_id = (int32_t)i;
        }
        if (unk_id < 0) {
            fprintf(stderr, "<UNK> missing in %s\n", path.c_str());
            exit(1);
        }
    }

    inline int32_t lookup(const char* s, size_t len) const {
        uint32_t slot = (uint32_t)fnv1a(s, len) & mask;
        while (true) {
            int32_t idx = table[slot];
            if (idx < 0) return unk_id;
            const std::string& w = words[idx];
            if (w.size() == len && memcmp(w.data(), s, len) == 0) return idx;
            slot = (slot + 1) & mask;
        }
    }
};

// ---------------------------------------------------------------------------
// Input file listing
// ---------------------------------------------------------------------------

static bool ends_with(const std::string& s, const std::string& suf) {
    return s.size() >= suf.size() &&
           s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

static std::vector<std::string> collect_inputs(const std::string& path, int max_files) {
    struct stat st;
    if (stat(path.c_str(), &st) != 0) {
        fprintf(stderr, "Cannot stat input: %s\n", path.c_str());
        exit(1);
    }
    std::vector<std::string> files;
    if (S_ISDIR(st.st_mode)) {
        DIR* d = opendir(path.c_str());
        if (!d) {
            fprintf(stderr, "Cannot open dir: %s\n", path.c_str());
            exit(1);
        }
        struct dirent* ent;
        while ((ent = readdir(d)) != nullptr) {
            std::string name = ent->d_name;
            if (ends_with(name, ".txt.gz") || ends_with(name, ".txt")) {
                files.push_back(path + "/" + name);
            }
        }
        closedir(d);
        std::sort(files.begin(), files.end());
    } else {
        files.push_back(path);
    }
    if (max_files > 0 && (int)files.size() > max_files) {
        files.resize(max_files);
    }
    if (files.empty()) {
        fprintf(stderr, "No input files found under %s\n", path.c_str());
        exit(1);
    }
    return files;
}

// ---------------------------------------------------------------------------
// Fast line reader over zlib gzFile
// ---------------------------------------------------------------------------

template <typename Fn>
static void stream_gz_lines(const std::string& path, uint64_t max_lines, Fn&& on_line) {
    gzFile gz = gzopen(path.c_str(), "rb");
    if (!gz) {
        fprintf(stderr, "Failed to gzopen: %s\n", path.c_str());
        exit(1);
    }
    gzbuffer(gz, 1 << 20);
    const size_t BUF_SZ = 4 << 20;
    std::vector<char> buf(BUF_SZ);
    std::string rem;
    rem.reserve(4096);
    uint64_t lines = 0;
    bool stop = false;

    while (!stop) {
        int n = gzread(gz, buf.data(), (unsigned int)BUF_SZ);
        if (n < 0) {
            int errnum = 0;
            fprintf(stderr, "gzread error in %s: %s\n", path.c_str(), gzerror(gz, &errnum));
            exit(1);
        }
        if (n == 0) break;

        size_t pos = 0;
        while (pos < (size_t)n) {
            const char* nl = (const char*)memchr(buf.data() + pos, '\n', (size_t)n - pos);
            if (!nl) {
                rem.append(buf.data() + pos, (size_t)n - pos);
                break;
            }
            size_t seg_len = (size_t)(nl - (buf.data() + pos));
            if (rem.empty()) {
                size_t l = seg_len;
                if (l > 0 && buf[pos + l - 1] == '\r') --l;
                on_line(buf.data() + pos, l);
            } else {
                rem.append(buf.data() + pos, seg_len);
                if (!rem.empty() && rem.back() == '\r') rem.pop_back();
                on_line(rem.data(), rem.size());
                rem.clear();
            }
            pos += seg_len + 1;
            ++lines;
            if (max_lines > 0 && lines >= max_lines) {
                stop = true;
                break;
            }
        }
    }
    if (!stop && !rem.empty()) {
        if (rem.back() == '\r') rem.pop_back();
        on_line(rem.data(), rem.size());
    }
    gzclose(gz);
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

static inline uint32_t xorshift_u32(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
}

// ---------------------------------------------------------------------------
// CUDA kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t dev_xorshift_u32(uint64_t& s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return (uint32_t)((s * 0x2545F4914F6CDD1DULL) >> 32);
}

__global__ void init_w_in_kernel(float* __restrict__ W_in, int V, uint64_t seed) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)V * DIM;
    if (idx >= total) return;
    uint64_t x = seed + idx * 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    x ^= x >> 31;
    // Uniform in [-0.5 / DIM, +0.5 / DIM] matching gensim / word2vec.c
    float u01 = (float)(x >> 40) * (1.0f / 16777216.0f);
    W_in[idx] = (u01 - 0.5f) / (float)DIM;
}

__global__ void sgns_slice_kernel(
    float* __restrict__ W_in,
    float* __restrict__ W_out,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ tok_sent,
    const int32_t* __restrict__ sent_offsets,
    const float* __restrict__ alias_prob,
    const int32_t* __restrict__ alias_idx,
    int V,
    int slice_start,
    int slice_len,
    int window,
    int negative,
    float lr,
    uint64_t seed_base,
    uint64_t global_tok_offset
) {
    const int warp_in_block = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warp_id = blockIdx.x * (blockDim.x >> 5) + warp_in_block;
    if (warp_id >= slice_len) return;

    const int idx = slice_start + warp_id;
    const int c = tokens[idx];
    const int sid = tok_sent[idx];
    const int s_begin = sent_offsets[sid];
    const int s_end = sent_offsets[sid + 1];

    uint64_t rng = 0;
    int dyn_w = window;
    if (lane == 0) {
        uint64_t x = seed_base ^ ((global_tok_offset + (uint64_t)idx) * 0x9e3779b97f4a7c15ULL);
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        rng = (x ^ (x >> 31)) | 1ULL;
        int b = (int)(dev_xorshift_u32(rng) % (uint32_t)window);
        dyn_w = window - b;
    }
    dyn_w = __shfl_sync(0xffffffff, dyn_w, 0);

    const int j_start = max(s_begin, idx - dyn_w);
    const int j_end = min(s_end - 1, idx + dyn_w);
    if (j_start >= j_end && j_start == idx) return;

    float u[ELEMS_PER_LANE];
    float acc_u[ELEMS_PER_LANE];
    const size_t c_base = (size_t)c * DIM;
    #pragma unroll
    for (int k = 0; k < ELEMS_PER_LANE; ++k) {
        u[k] = W_in[c_base + lane + k * 32];
        acc_u[k] = 0.0f;
    }

    for (int j = j_start; j <= j_end; ++j) {
        if (j == idx) continue;
        const int pos_w = tokens[j];

        for (int m = 0; m <= negative; ++m) {
            int target;
            float label;
            if (m == 0) {
                target = pos_w;
                label = 1.0f;
            } else {
                if (lane == 0) {
                    uint32_t r1 = dev_xorshift_u32(rng);
                    uint32_t r2 = dev_xorshift_u32(rng);
                    uint32_t a_i = r1 % (uint32_t)V;
                    float u01 = (float)(r2 >> 8) * (1.0f / 16777216.0f);
                    target = (u01 < alias_prob[a_i]) ? (int)a_i : alias_idx[a_i];
                }
                target = __shfl_sync(0xffffffff, target, 0);
                if (target == pos_w || target == c) continue;
                label = 0.0f;
            }

            const size_t t_base = (size_t)target * DIM;
            float v[ELEMS_PER_LANE];
            float psum = 0.0f;
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_LANE; ++k) {
                v[k] = W_out[t_base + lane + k * 32];
                psum += u[k] * v[k];
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                psum += __shfl_xor_sync(0xffffffff, psum, off);
            }

            float sig;
            if (psum > 6.0f) {
                sig = 1.0f;
            } else if (psum < -6.0f) {
                sig = 0.0f;
            } else {
                sig = 1.0f / (1.0f + __expf(-psum));
            }
            float g = (label - sig) * lr;

            #pragma unroll
            for (int k = 0; k < ELEMS_PER_LANE; ++k) {
                acc_u[k] += g * v[k];
                atomicAdd(&W_out[t_base + lane + k * 32], g * u[k]);
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < ELEMS_PER_LANE; ++k) {
        atomicAdd(&W_in[c_base + lane + k * 32], acc_u[k]);
    }
}

// ---------------------------------------------------------------------------
// Pinned batch ring buffer for CPU -> GPU streaming
// ---------------------------------------------------------------------------

struct BatchSlot {
    int32_t* tokens = nullptr;
    int32_t* tok_sent = nullptr;
    int32_t* sent_offsets = nullptr;
    int32_t n_toks = 0;
    int32_t n_sents = 0;
};

struct BatchQueue {
    std::mutex mu;
    std::condition_variable cv;
    std::deque<BatchSlot*> free_slots;
    std::deque<BatchSlot*> ready_slots;
    BatchSlot* active_fill = nullptr;
    bool done = false;

    void init(std::vector<BatchSlot>& slots) {
        for (size_t i = 0; i < slots.size(); ++i) {
            slots[i].n_toks = 0;
            slots[i].n_sents = 0;
            if (i == 0) {
                active_fill = &slots[i];
                active_fill->sent_offsets[0] = 0;
            } else {
                free_slots.push_back(&slots[i]);
            }
        }
        done = false;
    }

    void push_sentences(const std::vector<int32_t>& toks, const std::vector<int32_t>& sent_lens) {
        if (sent_lens.empty()) return;
        size_t s_idx = 0;
        size_t t_idx = 0;
        while (s_idx < sent_lens.size()) {
            std::unique_lock<std::mutex> lk(mu);
            while (active_fill == nullptr) {
                if (!free_slots.empty()) {
                    active_fill = free_slots.front();
                    free_slots.pop_front();
                    active_fill->n_toks = 0;
                    active_fill->n_sents = 0;
                    active_fill->sent_offsets[0] = 0;
                } else {
                    cv.wait(lk);
                }
            }
            BatchSlot* cur = active_fill;
            while (s_idx < sent_lens.size()) {
                int32_t slen = sent_lens[s_idx];
                if (cur->n_toks + slen > MAX_BATCH_TOKS || cur->n_sents + 1 > MAX_BATCH_SENTS) {
                    ready_slots.push_back(cur);
                    active_fill = nullptr;
                    cv.notify_all();
                    break;
                }
                int32_t base_t = cur->n_toks;
                int32_t sid = cur->n_sents;
                memcpy(cur->tokens + base_t, toks.data() + t_idx, (size_t)slen * sizeof(int32_t));
                for (int32_t k = 0; k < slen; ++k) {
                    cur->tok_sent[base_t + k] = sid;
                }
                cur->n_toks = base_t + slen;
                cur->n_sents = sid + 1;
                cur->sent_offsets[sid + 1] = cur->n_toks;
                t_idx += (size_t)slen;
                ++s_idx;
            }
        }
    }

    void finish_producers() {
        std::lock_guard<std::mutex> lk(mu);
        if (active_fill != nullptr && active_fill->n_toks > 0) {
            ready_slots.push_back(active_fill);
            active_fill = nullptr;
        }
        done = true;
        cv.notify_all();
    }

    BatchSlot* pop_ready() {
        std::unique_lock<std::mutex> lk(mu);
        while (ready_slots.empty() && !done) {
            cv.wait(lk);
        }
        if (ready_slots.empty()) return nullptr;
        BatchSlot* s = ready_slots.front();
        ready_slots.pop_front();
        return s;
    }

    void release_slot(BatchSlot* s) {
        std::lock_guard<std::mutex> lk(mu);
        s->n_toks = 0;
        s->n_sents = 0;
        free_slots.push_back(s);
        cv.notify_all();
    }
};

// ---------------------------------------------------------------------------
// Args & main
// ---------------------------------------------------------------------------

struct Config {
    std::string vocab_path;
    std::string input_path;
    std::string out_path;
    std::string out_ctx_path;
    int window = 5;
    int min_count = 3;
    int negative = 5;
    double ns_exponent = 0.75;
    double sample = 1e-3;
    double alpha = 0.025;
    double min_alpha = 0.0001;
    int epochs = 1;
    int threads = 12;
    int gpu = 0;
    uint64_t seed = 1;
    int max_files = 0;
    uint64_t max_lines_per_file = 0;
};

static Config parse_args(int argc, char** argv) {
    Config c;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing value for %s\n", name);
                exit(1);
            }
            return argv[++i];
        };
        if (a == "--vocab") c.vocab_path = need("--vocab");
        else if (a == "--input") c.input_path = need("--input");
        else if (a == "--out") c.out_path = need("--out");
        else if (a == "--out-ctx") c.out_ctx_path = need("--out-ctx");
        else if (a == "--window") c.window = std::stoi(need("--window"));
        else if (a == "--min-count") c.min_count = std::stoi(need("--min-count"));
        else if (a == "--negative") c.negative = std::stoi(need("--negative"));
        else if (a == "--ns-exponent") c.ns_exponent = std::stod(need("--ns-exponent"));
        else if (a == "--sample") c.sample = std::stod(need("--sample"));
        else if (a == "--alpha") c.alpha = std::stod(need("--alpha"));
        else if (a == "--min-alpha") c.min_alpha = std::stod(need("--min-alpha"));
        else if (a == "--epochs") c.epochs = std::stoi(need("--epochs"));
        else if (a == "--threads") c.threads = std::stoi(need("--threads"));
        else if (a == "--gpu") c.gpu = std::stoi(need("--gpu"));
        else if (a == "--seed") c.seed = std::stoull(need("--seed"));
        else if (a == "--max-files") c.max_files = std::stoi(need("--max-files"));
        else if (a == "--max-lines-per-file") c.max_lines_per_file = std::stoull(need("--max-lines-per-file"));
        else {
            fprintf(stderr, "Unknown arg: %s\n", a.c_str());
            exit(1);
        }
    }
    if (c.vocab_path.empty() || c.input_path.empty() || c.out_path.empty()) {
        fprintf(stderr, "Usage: w2v_cuda --vocab <fixed_vocab.txt> --input <dir|file> --out <vectors.tsv>\n");
        exit(1);
    }
    return c;
}

int main(int argc, char** argv) {
    Config cfg = parse_args(argc, argv);
    double t0 = omp_get_wtime();

    FixedVocab fvocab;
    fvocab.load(cfg.vocab_path);
    const size_t F = fvocab.words.size();
    auto files = collect_inputs(cfg.input_path, cfg.max_files);
    printf("Loaded fixed_vocab=%zu unk_id=%d files=%zu threads=%d gpu=%d dim=%d\n",
           F, fvocab.unk_id, files.size(), cfg.threads, cfg.gpu, DIM);
    fflush(stdout);

    // -----------------------------------------------------------------------
    // Pass 1: Frequency counting
    // -----------------------------------------------------------------------
    int n_threads = std::min(cfg.threads, (int)files.size());
    if (n_threads < 1) n_threads = 1;
    std::vector<std::vector<uint64_t>> thread_counts(n_threads, std::vector<uint64_t>(F, 0));
    std::atomic<uint64_t> total_lines{0};
    std::atomic<uint64_t> total_raw_tokens{0};
    std::atomic<uint64_t> total_oov_mapped{0};

    #pragma omp parallel num_threads(n_threads)
    {
        int tid = omp_get_thread_num();
        auto& lc = thread_counts[tid];
        uint64_t l_lines = 0, l_toks = 0, l_oov = 0;

        #pragma omp for schedule(dynamic, 1)
        for (int fi = 0; fi < (int)files.size(); ++fi) {
            stream_gz_lines(files[fi], cfg.max_lines_per_file, [&](const char* line, size_t len) {
                ++l_lines;
                size_t p = 0;
                while (p < len) {
                    while (p < len && line[p] == ' ') ++p;
                    if (p >= len) break;
                    size_t q = p;
                    while (q < len && line[q] != ' ') ++q;
                    int32_t fid = fvocab.lookup(line + p, q - p);
                    if (fid == fvocab.unk_id && !(q - p == 5 && memcmp(line + p, "<UNK>", 5) == 0)) {
                        ++l_oov;
                    }
                    ++lc[fid];
                    ++l_toks;
                    p = q;
                }
            });
        }
        total_lines += l_lines;
        total_raw_tokens += l_toks;
        total_oov_mapped += l_oov;
    }

    std::vector<uint64_t> global_counts(F, 0);
    for (int t = 0; t < n_threads; ++t) {
        for (size_t i = 0; i < F; ++i) global_counts[i] += thread_counts[t][i];
    }
    thread_counts.clear();
    thread_counts.shrink_to_fit();

    struct ActiveItem {
        uint32_t fid;
        uint64_t count;
    };
    std::vector<ActiveItem> active;
    active.reserve(F);
    uint64_t retain_total = 0;
    for (size_t i = 0; i < F; ++i) {
        if ((int64_t)global_counts[i] >= cfg.min_count) {
            active.push_back({(uint32_t)i, global_counts[i]});
            retain_total += global_counts[i];
        }
    }
    std::sort(active.begin(), active.end(), [](const ActiveItem& a, const ActiveItem& b) {
        if (a.count != b.count) return a.count > b.count;
        return a.fid < b.fid;
    });

    const int V = (int)active.size();
    if (V == 0) {
        fprintf(stderr, "No words passed min_count=%d\n", cfg.min_count);
        exit(1);
    }
    std::vector<int32_t> fixed_to_active(F, -1);
    std::vector<float> keep_prob(V, 1.0f);
    double threshold_count = cfg.sample * (double)retain_total;
    double expected_kept_per_epoch = 0.0;
    for (int i = 0; i < V; ++i) {
        fixed_to_active[active[i].fid] = i;
        double c = (double)active[i].count;
        double p = 1.0;
        if (cfg.sample > 0.0 && threshold_count > 0.0) {
            p = (std::sqrt(c / threshold_count) + 1.0) * (threshold_count / c);
            if (p > 1.0) p = 1.0;
        }
        keep_prob[i] = (float)p;
        expected_kept_per_epoch += c * p;
    }

    double t1 = omp_get_wtime();
    printf("Pass 1 done in %.1fs: lines=%llu raw_tokens=%llu oov_to_unk=%llu retain_total=%llu active_V=%d expected_kept=%.0f\n",
           t1 - t0, (unsigned long long)total_lines.load(), (unsigned long long)total_raw_tokens.load(),
           (unsigned long long)total_oov_mapped.load(), (unsigned long long)retain_total, V, expected_kept_per_epoch);
    fflush(stdout);

    // Build Vose Alias table for negative sampling
    std::vector<float> h_alias_prob(V);
    std::vector<int32_t> h_alias_idx(V);
    {
        std::vector<double> scaled(V);
        double sum_w = 0.0;
        for (int i = 0; i < V; ++i) {
            double w = std::pow((double)active[i].count, cfg.ns_exponent);
            scaled[i] = w;
            sum_w += w;
        }
        std::vector<int> small, large;
        small.reserve(V);
        large.reserve(V);
        for (int i = 0; i < V; ++i) {
            scaled[i] = scaled[i] * (double)V / sum_w;
            if (scaled[i] < 1.0) small.push_back(i);
            else large.push_back(i);
        }
        while (!small.empty() && !large.empty()) {
            int l = small.back(); small.pop_back();
            int g = large.back(); large.pop_back();
            h_alias_prob[l] = (float)scaled[l];
            h_alias_idx[l] = g;
            scaled[g] = (scaled[g] + scaled[l]) - 1.0;
            if (scaled[g] < 1.0) small.push_back(g);
            else large.push_back(g);
        }
        while (!large.empty()) {
            int g = large.back(); large.pop_back();
            h_alias_prob[g] = 1.0f;
            h_alias_idx[g] = g;
        }
        while (!small.empty()) {
            int l = small.back(); small.pop_back();
            h_alias_prob[l] = 1.0f;
            h_alias_idx[l] = l;
        }
    }

    // -----------------------------------------------------------------------
    // GPU allocation & initialization
    // -----------------------------------------------------------------------
    CUDA_CHECK(cudaSetDevice(cfg.gpu));
    float *d_W_in = nullptr, *d_W_out = nullptr, *d_alias_prob = nullptr;
    int32_t *d_alias_idx = nullptr;
    int32_t *d_tokens = nullptr, *d_tok_sent = nullptr, *d_sent_offsets = nullptr;

    CUDA_CHECK(cudaMalloc(&d_W_in, (size_t)V * DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W_out, (size_t)V * DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alias_prob, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_alias_idx, (size_t)V * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tokens, MAX_BATCH_TOKS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_sent, MAX_BATCH_TOKS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sent_offsets, (MAX_BATCH_SENTS + 1) * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpy(d_alias_prob, h_alias_prob.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_alias_idx, h_alias_idx.data(), (size_t)V * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_W_out, 0, (size_t)V * DIM * sizeof(float)));
    {
        size_t total_elems = (size_t)V * DIM;
        int blk = 256;
        int grd = (int)((total_elems + blk - 1) / blk);
        init_w_in_kernel<<<grd, blk>>>(d_W_in, V, splitmix64(cfg.seed));
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<BatchSlot> slots(NUM_BATCH_SLOTS);
    for (int i = 0; i < NUM_BATCH_SLOTS; ++i) {
        CUDA_CHECK(cudaMallocHost(&slots[i].tokens, MAX_BATCH_TOKS * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&slots[i].tok_sent, MAX_BATCH_TOKS * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&slots[i].sent_offsets, (MAX_BATCH_SENTS + 1) * sizeof(int32_t)));
    }

    // -----------------------------------------------------------------------
    // Pass 2: Training loop
    // -----------------------------------------------------------------------
    const double total_expected_kept = expected_kept_per_epoch * (double)cfg.epochs;
    uint64_t global_tok_trained = 0;
    double t_train0 = omp_get_wtime();

    for (int ep = 0; ep < cfg.epochs; ++ep) {
        BatchQueue queue;
        queue.init(slots);

        std::thread producer([&]() {
            #pragma omp parallel num_threads(n_threads)
            {
                int tid = omp_get_thread_num();
                uint64_t rng = splitmix64(cfg.seed + (uint64_t)ep * 1000003ULL + (uint64_t)tid * 999983ULL) | 1ULL;
                std::vector<int32_t> loc_toks;
                std::vector<int32_t> loc_slens;
                std::vector<int32_t> sent_buf;
                loc_toks.reserve(131072);
                loc_slens.reserve(32768);
                sent_buf.reserve(1024);

                #pragma omp for schedule(dynamic, 1)
                for (int fi = 0; fi < (int)files.size(); ++fi) {
                    stream_gz_lines(files[fi], cfg.max_lines_per_file, [&](const char* line, size_t len) {
                        sent_buf.clear();
                        size_t p = 0;
                        while (p < len) {
                            while (p < len && line[p] == ' ') ++p;
                            if (p >= len) break;
                            size_t q = p;
                            while (q < len && line[q] != ' ') ++q;
                            int32_t fid = fvocab.lookup(line + p, q - p);
                            int32_t aid = fixed_to_active[fid];
                            if (aid >= 0) {
                                float kp = keep_prob[aid];
                                if (kp >= 1.0f) {
                                    sent_buf.push_back(aid);
                                } else {
                                    float u01 = (float)(xorshift_u32(rng) >> 8) * (1.0f / 16777216.0f);
                                    if (u01 < kp) sent_buf.push_back(aid);
                                }
                            }
                            p = q;
                        }
                        if (sent_buf.size() >= 2) {
                            if (loc_toks.size() + sent_buf.size() > 131072 || loc_slens.size() >= 32768) {
                                queue.push_sentences(loc_toks, loc_slens);
                                loc_toks.clear();
                                loc_slens.clear();
                            }
                            loc_toks.insert(loc_toks.end(), sent_buf.begin(), sent_buf.end());
                            loc_slens.push_back((int32_t)sent_buf.size());
                        }
                    });
                }
                if (!loc_slens.empty()) {
                    queue.push_sentences(loc_toks, loc_slens);
                }
            }
            queue.finish_producers();
        });

        uint64_t ep_toks = 0;
        uint64_t ep_sents = 0;
        double last_log = omp_get_wtime();

        while (true) {
            BatchSlot* s = queue.pop_ready();
            if (!s) break;

            CUDA_CHECK(cudaMemcpyAsync(d_tokens, s->tokens, (size_t)s->n_toks * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_tok_sent, s->tok_sent, (size_t)s->n_toks * sizeof(int32_t), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpyAsync(d_sent_offsets, s->sent_offsets, (size_t)(s->n_sents + 1) * sizeof(int32_t), cudaMemcpyHostToDevice));

            int slice_start = 0;
            while (slice_start < s->n_toks) {
                int slice_len = std::min(SLICE_TOKS, s->n_toks - slice_start);
                double prog = std::min(1.0, (double)(global_tok_trained + (uint64_t)slice_start) / total_expected_kept);
                float lr = (float)std::max(cfg.min_alpha, cfg.alpha * (1.0 - prog) + cfg.min_alpha * prog);

                int threads_per_blk = 256;  // 8 warps
                int blocks = (slice_len + 7) / 8;
                sgns_slice_kernel<<<blocks, threads_per_blk>>>(
                    d_W_in, d_W_out,
                    d_tokens, d_tok_sent, d_sent_offsets,
                    d_alias_prob, d_alias_idx,
                    V, slice_start, slice_len,
                    cfg.window, cfg.negative, lr,
                    splitmix64(cfg.seed + (uint64_t)ep * 777ULL),
                    global_tok_trained + (uint64_t)slice_start
                );
                CUDA_CHECK(cudaGetLastError());
                slice_start += slice_len;
            }
            CUDA_CHECK(cudaDeviceSynchronize());

            global_tok_trained += (uint64_t)s->n_toks;
            ep_toks += (uint64_t)s->n_toks;
            ep_sents += (uint64_t)s->n_sents;
            queue.release_slot(s);

            double now = omp_get_wtime();
            if (now - last_log >= 15.0) {
                double pct = 100.0 * std::min(1.0, (double)global_tok_trained / total_expected_kept);
                double dt = now - t_train0;
                printf("  epoch %d/%d: %.1f%% kept_toks=%llu sents=%llu (%.2f Mtok/s, elapsed %.1fs)\n",
                       ep + 1, cfg.epochs, pct, (unsigned long long)ep_toks, (unsigned long long)ep_sents,
                       (double)global_tok_trained / (dt * 1e6), dt);
                fflush(stdout);
                last_log = now;
            }
        }
        producer.join();
        printf("Epoch %d/%d finished: kept_toks=%llu sents=%llu (elapsed %.1fs)\n",
               ep + 1, cfg.epochs, (unsigned long long)ep_toks, (unsigned long long)ep_sents,
               omp_get_wtime() - t_train0);
        fflush(stdout);
    }

    // -----------------------------------------------------------------------
    // Export vectors.tsv (W_in) and optionally vectors_out.tsv (W_out / ctx)
    // -----------------------------------------------------------------------
    auto export_tsv = [&](const std::string& path, const float* d_mat, const char* tag) -> size_t {
        std::vector<float> h_mat((size_t)V * DIM);
        CUDA_CHECK(cudaMemcpy(h_mat.data(), d_mat, (size_t)V * DIM * sizeof(float), cudaMemcpyDeviceToHost));

        double t_out0 = omp_get_wtime();
        FILE* out = fopen(path.c_str(), "wb");
        if (!out) {
            fprintf(stderr, "Failed to open output: %s\n", path.c_str());
            exit(1);
        }
        static char out_buf[8 << 20];
        setvbuf(out, out_buf, _IOFBF, sizeof(out_buf));

        std::atomic<size_t> nonfinite{0};
        std::atomic<size_t> zerovec{0};
        const int CHUNK_WORDS = 4096;
        for (int base = 0; base < V; base += CHUNK_WORDS * cfg.threads) {
            int end_base = std::min(V, base + CHUNK_WORDS * cfg.threads);
            int n_chunks = (end_base - base + CHUNK_WORDS - 1) / CHUNK_WORDS;
            std::vector<std::string> chunk_bufs(n_chunks);

            #pragma omp parallel for num_threads(cfg.threads) schedule(dynamic, 1)
            for (int ci = 0; ci < n_chunks; ++ci) {
                int s_idx = base + ci * CHUNK_WORDS;
                int e_idx = std::min(end_base, s_idx + CHUNK_WORDS);
                std::string& sb = chunk_bufs[ci];
                sb.reserve((size_t)(e_idx - s_idx) * (size_t)(DIM * 9 + 64));
                size_t loc_nf = 0, loc_zv = 0;
                char fbuf[32];
                for (int i = s_idx; i < e_idx; ++i) {
                    const std::string& w = fvocab.words[active[i].fid];
                    const float* row = h_mat.data() + (size_t)i * DIM;
                    double sq = 0.0;
                    for (int d = 0; d < DIM; ++d) {
                        if (!std::isfinite(row[d])) ++loc_nf;
                        sq += (double)row[d] * (double)row[d];
                    }
                    if (sq == 0.0) ++loc_zv;
                    sb.append(w);
                    sb.push_back('\t');
                    for (int d = 0; d < DIM; ++d) {
                        if (d > 0) sb.push_back(' ');
                        int flen = snprintf(fbuf, sizeof(fbuf), "%.5f", row[d]);
                        sb.append(fbuf, (size_t)flen);
                    }
                    sb.push_back('\n');
                }
                if (loc_nf) nonfinite += loc_nf;
                if (loc_zv) zerovec += loc_zv;
            }
            for (int ci = 0; ci < n_chunks; ++ci) {
                if (!chunk_bufs[ci].empty()) {
                    fwrite(chunk_bufs[ci].data(), 1, chunk_bufs[ci].size(), out);
                }
            }
        }
        fclose(out);

        printf("Wrote [%s] %s (%d vectors, dim=%d, nonfinite=%zu, zerovec=%zu) in %.1fs\n",
               tag, path.c_str(), V, DIM, nonfinite.load(), zerovec.load(), omp_get_wtime() - t_out0);
        return nonfinite.load();
    };

    size_t nf = export_tsv(cfg.out_path, d_W_in, "in");
    if (!cfg.out_ctx_path.empty()) {
        nf += export_tsv(cfg.out_ctx_path, d_W_out, "out/cooc");
    }
    printf("Total elapsed %.1fs\n", omp_get_wtime() - t0);

    for (int i = 0; i < NUM_BATCH_SLOTS; ++i) {
        cudaFreeHost(slots[i].tokens);
        cudaFreeHost(slots[i].tok_sent);
        cudaFreeHost(slots[i].sent_offsets);
    }
    cudaFree(d_tokens);
    cudaFree(d_tok_sent);
    cudaFree(d_sent_offsets);
    cudaFree(d_alias_prob);
    cudaFree(d_alias_idx);
    cudaFree(d_W_in);
    cudaFree(d_W_out);

    if (nf > 0) {
        fprintf(stderr, "ERROR: nonfinite values detected!\n");
        return 1;
    }
    return 0;
}
