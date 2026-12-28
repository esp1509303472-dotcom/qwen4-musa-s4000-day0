// Track H: zero-deadlock /dev/shm pinned zero-copy Custom AllReduce for MUSA S4000.
//
// Design:
//   * Pinned host UVA shared buffer (created by rank0 in /dev/shm, mmap'd by all
//     ranks, register with musaHostRegister(..., musaHostRegisterMapped | Portable),
//     device pointer obtained with musaHostGetDevicePointer).
//   * Fixed 32 blocks x 256 threads. No grid-wide barrier: each block syncs only
//     with the same block_id on peer ranks using 128B-aligned 64-bit flags.
//   * GPU-resident monotonic sequence d_block_seq[32], incremented by +2 inside
//     the kernel (graph-capture safe; no host scalar to freeze on replay).
//   * 8-slot ring buffer indexed by slot = seq & 7.
//   * Fixed accumulation order rank0 -> rank1 -> rank2 -> rank3 in FP32 then
//     round-to-nearest-even conversion to BF16, so all ranks produce bitwise
//     identical output.

#include <musa_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <ctime>
#include <unistd.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>

#define QCAR_BLOCKS      32u
#define QCAR_THREADS     256u
#define QCAR_WORLD       4u
#define QCAR_SLOTS       8u
#define QCAR_FLAG_LINE   128u
#define QCAR_MAX_ELEMS   (192u * 2048u)          // [192, 2048] BF16 = 768 KiB
#define QCAR_MAX_BYTES   (QCAR_MAX_ELEMS * 2u)
#define QCAR_HEADER_BYTES 4096u
#define QCAR_FLAGS_OFFSET QCAR_HEADER_BYTES
#define QCAR_FLAGS_BYTES (QCAR_SLOTS * QCAR_BLOCKS * QCAR_WORLD * QCAR_FLAG_LINE)
#define QCAR_DATA_OFFSET ((QCAR_HEADER_BYTES + QCAR_FLAGS_BYTES + 4095u) & ~4095u)
#define QCAR_DATA_BYTES  (QCAR_SLOTS * QCAR_WORLD * QCAR_MAX_BYTES)
#define QCAR_TOTAL_BYTES (QCAR_DATA_OFFSET + QCAR_DATA_BYTES)
#define QCAR_MAGIC       0x51434152u  // 'QCAR'
#define QCAR_VERSION     1u
#define QCAR_NUM_VEC_ITERS 6         // 256 threads * 8 elems * 6 = 12288 elems/block

typedef struct QCarHeader {
    volatile uint32_t magic;
    volatile uint32_t ready_count;
    volatile uint32_t failed;
    uint32_t version;
} QCarHeader;

typedef struct QCarHandle {
    void* host_ptr;
    size_t map_size;
    uint8_t* dev_ptr;
    uint32_t* d_block_seq;
    int rank;
    int world;
    int device_id;
    int file_fd;
    int valid;
    char path[256];
} QCarHandle;

static thread_local char g_last_error[512];

static void set_err(const char* msg) {
    snprintf(g_last_error, sizeof(g_last_error), "%s", msg);
}

static void set_err_errno(const char* msg) {
    snprintf(g_last_error, sizeof(g_last_error), "%s: errno=%d (%s)", msg, errno, strerror(errno));
}

extern "C" const char* qcar_last_error(void) {
    return g_last_error;
}

extern "C" int qcar_get_max_elems(void) { return (int)QCAR_MAX_ELEMS; }
extern "C" int qcar_get_total_bytes(void) { return (int)QCAR_TOTAL_BYTES; }
extern "C" int qcar_get_num_blocks(void) { return (int)QCAR_BLOCKS; }
extern "C" int qcar_get_num_slots(void) { return (int)QCAR_SLOTS; }

__device__ __forceinline__ uint8_t* qcar_flag_line(
    uint8_t* shm, uint32_t slot, uint32_t block, uint32_t rank)
{
    size_t idx = ((size_t)slot * QCAR_BLOCKS + block) * QCAR_WORLD + rank;
    return shm + QCAR_FLAGS_OFFSET + idx * QCAR_FLAG_LINE;
}

__device__ __forceinline__ uint16_t* qcar_rank_data(
    uint8_t* shm, uint32_t slot, uint32_t rank)
{
    size_t idx = (size_t)slot * QCAR_WORLD + rank;
    return reinterpret_cast<uint16_t*>(shm + QCAR_DATA_OFFSET + idx * QCAR_MAX_BYTES);
}


__device__ __forceinline__ uint4 qcar_load_u4_cv(const uint16_t* p) {
    return *reinterpret_cast<const uint4*>(p);
}

__device__ __forceinline__ void qcar_store_u4_wt(uint16_t* p, uint4 v) {
    *reinterpret_cast<uint4*>(p) = v;
}

__device__ __forceinline__ uint16_t qcar_load_u16_cv(const uint16_t* p) {
    return *p;
}

__device__ __forceinline__ void qcar_store_u16_wt(uint16_t* p, uint16_t v) {
    *p = v;
}

__device__ __forceinline__ float qcar_bf16_to_f32(uint16_t bits) {
    union { uint32_t u; float f; } x;
    x.u = (uint32_t)bits << 16;
    return x.f;
}

__device__ __forceinline__ uint16_t qcar_f32_to_bf16_rne(float f) {
    union { float f; uint32_t u; } x;
    x.f = f;
    uint32_t u = x.u;
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t qcar_sum_pair(
    uint32_t a, uint32_t b, uint32_t c, uint32_t d)
{
    // Fixed rank order 0 -> 1 -> 2 -> 3 in FP32, then RNE to BF16.
    float lo = qcar_bf16_to_f32((uint16_t)(a & 0xffffu));
    lo = lo + qcar_bf16_to_f32((uint16_t)(b & 0xffffu));
    lo = lo + qcar_bf16_to_f32((uint16_t)(c & 0xffffu));
    lo = lo + qcar_bf16_to_f32((uint16_t)(d & 0xffffu));
    float hi = qcar_bf16_to_f32((uint16_t)(a >> 16));
    hi = hi + qcar_bf16_to_f32((uint16_t)(b >> 16));
    hi = hi + qcar_bf16_to_f32((uint16_t)(c >> 16));
    hi = hi + qcar_bf16_to_f32((uint16_t)(d >> 16));
    uint32_t out_lo = (uint32_t)qcar_f32_to_bf16_rne(lo);
    uint32_t out_hi = (uint32_t)qcar_f32_to_bf16_rne(hi);
    return out_lo | (out_hi << 16);
}

__device__ __forceinline__ uint32_t qcar_sum_pair_scalar(
    uint16_t a, uint16_t b, uint16_t c, uint16_t d)
{
    float lo = qcar_bf16_to_f32(a);
    lo = lo + qcar_bf16_to_f32(b);
    lo = lo + qcar_bf16_to_f32(c);
    lo = lo + qcar_bf16_to_f32(d);
    return (uint32_t)qcar_f32_to_bf16_rne(lo);
}

__global__ __launch_bounds__(QCAR_THREADS) void qcar_allreduce_bf16_kernel(
    const uint16_t* __restrict__ input,
    uint16_t* __restrict__ output,
    uint8_t* __restrict__ shm,
    uint32_t* __restrict__ block_seq,
    uint32_t num_elems,
    uint32_t rank)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t block = blockIdx.x;

    __shared__ uint32_t s_seq;
    __shared__ uint32_t s_slot;
    if (tid == 0u) {
        volatile uint32_t* bseq = block_seq;
        uint32_t seq = bseq[block] + 2u;   // GPU-resident, +2 per invocation
        bseq[block] = seq;
        s_seq = seq;
        s_slot = seq & 7u;                  // 8-slot ring
    }
    __syncthreads();

    const uint32_t seq = s_seq;
    const uint32_t slot = s_slot;

    uint32_t chunk = (num_elems + QCAR_BLOCKS - 1u) / QCAR_BLOCKS;
    chunk = (chunk + 7u) & ~7u;
    const uint32_t start = block * chunk;
    uint32_t end = start + chunk;
    if (end > num_elems) end = num_elems;
    if (start >= num_elems) end = start;

    uint16_t* own = qcar_rank_data(shm, slot, rank);

    // Register cache of own rank data (up to 6 uint4 = 48 bf16 per thread).
    uint4 cache[QCAR_NUM_VEC_ITERS];

    #pragma unroll
    for (int it = 0; it < (int)QCAR_NUM_VEC_ITERS; ++it) {
        uint32_t idx = start + (tid + (uint32_t)it * QCAR_THREADS) * 8u;
        if (idx + 8u <= end) {
            uint4 v = *reinterpret_cast<const uint4*>(input + idx);
            cache[it] = v;
            qcar_store_u4_wt(own + idx, v);
        } else if (idx < end) {
            uint32_t lim = idx + 8u;
            if (lim > end) lim = end;
            for (uint32_t j = idx; j < lim; ++j) {
                qcar_store_u16_wt(own + j, (uint16_t)input[j]);
            }
        }
    }

    __threadfence_system();
    __syncthreads();

    if (tid == 0u) {
        __threadfence_system();
        volatile uint64_t* my_flag =
            reinterpret_cast<volatile uint64_t*>(qcar_flag_line(shm, slot, block, rank));
        *my_flag = (uint64_t)seq;
        __threadfence_system();

        // Point-to-point same-block-id sync only: zero cross-block deadlock.
        #pragma unroll
        for (uint32_t r = 0; r < QCAR_WORLD; ++r) {
            if (r != rank) {
                volatile uint64_t* f =
                    reinterpret_cast<volatile uint64_t*>(qcar_flag_line(shm, slot, block, r));
                while (*f < (uint64_t)seq) {
                    { long long c0 = clock64(); while (clock64() - c0 < 256) { } }
                }
            }
        }
        __threadfence_system();
    }
    __syncthreads();

    uint16_t* r0 = qcar_rank_data(shm, slot, 0u);
    uint16_t* r1 = qcar_rank_data(shm, slot, 1u);
    uint16_t* r2 = qcar_rank_data(shm, slot, 2u);
    uint16_t* r3 = qcar_rank_data(shm, slot, 3u);

    #pragma unroll
    for (int it = 0; it < (int)QCAR_NUM_VEC_ITERS; ++it) {
        uint32_t idx = start + (tid + (uint32_t)it * QCAR_THREADS) * 8u;
        if (idx + 8u <= end) {
            uint4 v0 = (rank == 0u) ? cache[it] : qcar_load_u4_cv(r0 + idx);
            uint4 v1 = (rank == 1u) ? cache[it] : qcar_load_u4_cv(r1 + idx);
            uint4 v2 = (rank == 2u) ? cache[it] : qcar_load_u4_cv(r2 + idx);
            uint4 v3 = (rank == 3u) ? cache[it] : qcar_load_u4_cv(r3 + idx);
            uint4 outv;
            outv.x = qcar_sum_pair(v0.x, v1.x, v2.x, v3.x);
            outv.y = qcar_sum_pair(v0.y, v1.y, v2.y, v3.y);
            outv.z = qcar_sum_pair(v0.z, v1.z, v2.z, v3.z);
            outv.w = qcar_sum_pair(v0.w, v1.w, v2.w, v3.w);
            *reinterpret_cast<uint4*>(output + idx) = outv;
        } else if (idx < end) {
            uint32_t lim = idx + 8u;
            if (lim > end) lim = end;
            for (uint32_t j = idx; j < lim; ++j) {
                uint16_t a = (rank == 0u) ? (uint16_t)input[j]
                    : (uint16_t)qcar_load_u16_cv(r0 + j);
                uint16_t b = (rank == 1u) ? (uint16_t)input[j]
                    : (uint16_t)qcar_load_u16_cv(r1 + j);
                uint16_t c = (rank == 2u) ? (uint16_t)input[j]
                    : (uint16_t)qcar_load_u16_cv(r2 + j);
                uint16_t d = (rank == 3u) ? (uint16_t)input[j]
                    : (uint16_t)qcar_load_u16_cv(r3 + j);
                output[j] = (uint16_t)qcar_sum_pair_scalar(a, b, c, d);
            }
        }
    }
}

extern "C" {

QCarHandle* qcar_init(int rank, int world, int device_id, const char* path) {
    if (world != (int)QCAR_WORLD) {
        set_err("qcar_init: world_size must be 4");
        return nullptr;
    }
    if (rank < 0 || rank >= world) {
        set_err("qcar_init: invalid rank");
        return nullptr;
    }
    if (!path || !path[0] || strlen(path) >= 256) {
        set_err("qcar_init: invalid shm path");
        return nullptr;
    }
    musaError_t merr = musaSetDevice(device_id);
    if (merr != musaSuccess) {
        snprintf(g_last_error, sizeof(g_last_error), "musaSetDevice failed: %d", (int)merr);
        return nullptr;
    }

    int fd = -1;
    void* host_ptr = MAP_FAILED;
    QCarHandle* h = nullptr;
    bool owns_file = false;

    if (rank == 0) {
        unlink(path);
        for (int attempt = 0; attempt < 50; ++attempt) {
            fd = open(path, O_CREAT | O_EXCL | O_RDWR, 0600);
            if (fd >= 0) break;
            if (errno == EEXIST) {
                unlink(path);
                continue;
            }
            break;
        }
        if (fd < 0) {
            set_err_errno("qcar_init: rank0 open failed");
            return nullptr;
        }
        owns_file = true;
        if (ftruncate(fd, (off_t)QCAR_TOTAL_BYTES) != 0) {
            set_err_errno("qcar_init: ftruncate failed");
            close(fd); unlink(path);
            return nullptr;
        }
        host_ptr = mmap(nullptr, QCAR_TOTAL_BYTES, PROT_READ | PROT_WRITE,
                        MAP_SHARED, fd, 0);
        if (host_ptr == MAP_FAILED) {
            set_err_errno("qcar_init: mmap failed");
            close(fd); unlink(path);
            return nullptr;
        }
        memset(host_ptr, 0, QCAR_TOTAL_BYTES);
        QCarHeader* hdr = reinterpret_cast<QCarHeader*>(host_ptr);
        hdr->version = QCAR_VERSION;
        hdr->ready_count = 0;
        __sync_synchronize();
        hdr->magic = QCAR_MAGIC;
        __sync_synchronize();
    } else {
        bool opened = false;
        for (int attempt = 0; attempt < 20000; ++attempt) {
            fd = open(path, O_RDWR);
            if (fd >= 0) {
                struct stat st;
                if (fstat(fd, &st) == 0 && st.st_size == (off_t)QCAR_TOTAL_BYTES) {
                    opened = true;
                    break;
                }
                close(fd);
                fd = -1;
            }
            usleep(500);
        }
        if (!opened) {
            set_err_errno("qcar_init: peer open timed out");
            return nullptr;
        }
        host_ptr = mmap(nullptr, QCAR_TOTAL_BYTES, PROT_READ | PROT_WRITE,
                        MAP_SHARED, fd, 0);
        if (host_ptr == MAP_FAILED) {
            set_err_errno("qcar_init: peer mmap failed");
            close(fd);
            return nullptr;
        }
        QCarHeader* hdr = reinterpret_cast<QCarHeader*>(host_ptr);
        bool ready = false;
        for (int attempt = 0; attempt < 20000; ++attempt) {
            if (hdr->magic == QCAR_MAGIC) {
                ready = true;
                break;
            }
            usleep(500);
        }
        if (!ready) {
            set_err("qcar_init: header magic timeout");
            munmap(host_ptr, QCAR_TOTAL_BYTES);
            close(fd);
            return nullptr;
        }
    }

    QCarHeader* hdr_init = reinterpret_cast<QCarHeader*>(host_ptr);
    merr = musaHostRegister(host_ptr, QCAR_TOTAL_BYTES,
                            musaHostRegisterMapped | musaHostRegisterPortable);
    if (merr != musaSuccess) {
        hdr_init->failed = 1u;
        snprintf(g_last_error, sizeof(g_last_error),
                 "musaHostRegister failed: %d (supported attr=%d)",
                 (int)merr, 0);
        if (host_ptr != MAP_FAILED) munmap(host_ptr, QCAR_TOTAL_BYTES);
        if (fd >= 0) close(fd);
        if (owns_file) unlink(path);
        return nullptr;
    }

    void* dev_ptr_void = nullptr;
    merr = musaHostGetDevicePointer(&dev_ptr_void, host_ptr, 0);
    if (merr != musaSuccess || dev_ptr_void == nullptr) {
        hdr_init->failed = 1u;
        snprintf(g_last_error, sizeof(g_last_error),
                 "musaHostGetDevicePointer failed: %d", (int)merr);
        musaHostUnregister(host_ptr);
        munmap(host_ptr, QCAR_TOTAL_BYTES);
        close(fd);
        if (owns_file) unlink(path);
        return nullptr;
    }

    QCarHeader* hdr = reinterpret_cast<QCarHeader*>(host_ptr);
    __sync_fetch_and_add(&hdr->ready_count, 1u);
    // Sync: all ranks mapped + registered + got device pointer.
    bool all_ready = false;
    for (int attempt = 0; attempt < 60000; ++attempt) {
        if (hdr->failed) {
            break;
        }
        if (hdr->ready_count == (uint32_t)world) {
            all_ready = true;
            break;
        }
        usleep(500);
    }
    if (!all_ready) {
        set_err("qcar_init: ready barrier timeout");
        musaHostUnregister(host_ptr);
        munmap(host_ptr, QCAR_TOTAL_BYTES);
        close(fd);
        if (owns_file) unlink(path);
        return nullptr;
    }
    if (rank == 0) {
        unlink(path);  // all ranks have mapped + registered; avoid /dev/shm leak
    }

    h = (QCarHandle*)calloc(1, sizeof(QCarHandle));
    if (!h) {
        set_err("qcar_init: calloc failed");
        musaHostUnregister(host_ptr);
        munmap(host_ptr, QCAR_TOTAL_BYTES);
        close(fd);
        return nullptr;
    }
    h->host_ptr = host_ptr;
    h->map_size = QCAR_TOTAL_BYTES;
    h->dev_ptr = reinterpret_cast<uint8_t*>(dev_ptr_void);
    h->rank = rank;
    h->world = world;
    h->device_id = device_id;
    h->file_fd = fd;
    h->valid = 1;
    snprintf(h->path, sizeof(h->path), "%s", path);

    merr = musaMalloc(reinterpret_cast<void**>(&h->d_block_seq),
                      QCAR_BLOCKS * sizeof(uint32_t));
    if (merr != musaSuccess || !h->d_block_seq) {
        snprintf(g_last_error, sizeof(g_last_error), "musaMalloc block_seq failed: %d", (int)merr);
        musaHostUnregister(host_ptr);
        munmap(host_ptr, QCAR_TOTAL_BYTES);
        close(fd);
        free(h);
        return nullptr;
    }
    merr = musaMemset(h->d_block_seq, 0, QCAR_BLOCKS * sizeof(uint32_t));
    if (merr != musaSuccess) {
        snprintf(g_last_error, sizeof(g_last_error), "musaMemset block_seq failed: %d", (int)merr);
        musaFree(h->d_block_seq);
        musaHostUnregister(host_ptr);
        munmap(host_ptr, QCAR_TOTAL_BYTES);
        close(fd);
        free(h);
        return nullptr;
    }

    return h;
}

int qcar_allreduce(QCarHandle* h, const void* input, void* output,
                   uint32_t num_elems, uint64_t stream_val) {
    if (!h || !h->valid) {
        set_err("qcar_allreduce: invalid handle");
        return -1;
    }
    if (num_elems == 0u) return 0;
    if (num_elems > QCAR_MAX_ELEMS) {
        snprintf(g_last_error, sizeof(g_last_error),
                 "qcar_allreduce: num_elems %u > max %u", num_elems, QCAR_MAX_ELEMS);
        return -2;
    }
    if (!input || !output) {
        set_err("qcar_allreduce: null input/output");
        return -3;
    }
    musaStream_t stream = reinterpret_cast<musaStream_t>(stream_val);
    qcar_allreduce_bf16_kernel<<<QCAR_BLOCKS, QCAR_THREADS, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(input),
        reinterpret_cast<uint16_t*>(output),
        h->dev_ptr,
        h->d_block_seq,
        num_elems,
        (uint32_t)h->rank);
    musaError_t err = musaGetLastError();
    if (err != musaSuccess) {
        snprintf(g_last_error, sizeof(g_last_error),
                 "qcar_allreduce kernel launch failed: %d", (int)err);
        return (int)err;
    }
    return 0;
}

int qcar_synchronize(void) {
    musaError_t err = musaDeviceSynchronize();
    if (err != musaSuccess) {
        snprintf(g_last_error, sizeof(g_last_error),
                 "qcar_synchronize failed: %d", (int)err);
        return (int)err;
    }
    return 0;
}

int qcar_destroy(QCarHandle* h) {
    if (!h) return 0;
    if (h->valid) {
        musaDeviceSynchronize();
        if (h->d_block_seq) {
            musaFree(h->d_block_seq);
            h->d_block_seq = nullptr;
        }
        if (h->host_ptr) {
            musaHostUnregister(h->host_ptr);
            munmap(h->host_ptr, h->map_size);
            h->host_ptr = nullptr;
        }
        if (h->file_fd >= 0) {
            close(h->file_fd);
            h->file_fd = -1;
        }
        h->valid = 0;
    }
    free(h);
    return 0;
}

} // extern "C"
