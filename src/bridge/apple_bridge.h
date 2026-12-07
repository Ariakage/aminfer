/*
 * apple_bridge.h — the only ABI between the Zig engine core and Apple
 * frameworks (ADR-0001). Plain C: opaque handles, fixed-width integers, POD
 * structs and status codes; no Objective-C types. Every function returns an
 * ami_status and writes results through out-parameters, which it sets to a
 * defined value (NULL / zero) on failure.
 */
#ifndef AMINFER_APPLE_BRIDGE_H
#define AMINFER_APPLE_BRIDGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AMI_PAGE_SIZE 16384u
#define AMI_MAX_BUFFER_BINDINGS 16u
#define AMI_MAX_TEXTURE_BINDINGS 16u
#define AMI_MAX_TEXTURE_DIM 16384u
#define AMI_KV_TILE_ROW_ALIGN_F16 32u
#define AMI_MAX_FRAMES_IN_FLIGHT 4u
#define AMI_UNIFORM_STRIDE 256u
#define AMI_UNIFORM_SLOTS_PER_FRAME 16384u
#define AMI_ANE_MAX_DIMS 5u
#define AMI_ANE_MAX_BINDINGS 16u
#define AMI_MAX_CPU_CORES 128u

typedef int32_t ami_status;

enum {
    AMI_OK = 0,
    AMI_ERR_INVALID_ARGUMENT = 1,
    AMI_ERR_NO_DEVICE = 2,
    AMI_ERR_OUT_OF_MEMORY = 3,
    AMI_ERR_LIBRARY = 4,
    AMI_ERR_PIPELINE = 5,
    AMI_ERR_BUFFER = 6,
    AMI_ERR_COMPUTE = 7,
    AMI_ERR_TIMEOUT = 8,
    AMI_ERR_UNSUPPORTED = 9,
    AMI_ERR_TILE = 10,
    AMI_ERR_ANE = 11,
    AMI_ERR_VISION = 12,
    AMI_ERR_TELEMETRY = 13,
    AMI_ERR_TTY = 14,
    AMI_STATUS_TLS_IDENTITY_INVALID = 15,
    AMI_STATUS_TLS_PASSPHRASE_REQUIRED = 16,
    AMI_STATUS_TLS_BIND_FAILED = 17,
};

enum {
    AMI_THERMAL_NOMINAL = 0,
    AMI_THERMAL_FAIR = 1,
    AMI_THERMAL_SERIOUS = 2,
    AMI_THERMAL_CRITICAL = 3,
};

enum {
    AMI_CPU_CLUSTER_UNKNOWN = 0,
    AMI_CPU_CLUSTER_E = 1,
    AMI_CPU_CLUSTER_P = 2,
};

enum {
    AMI_VISION_FMT_BGRA8 = 0,
    AMI_VISION_FMT_NV12 = 1,
    AMI_VISION_FMT_F16 = 2,
};

enum {
    AMI_VT_CODEC_H264 = 0,
    AMI_VT_CODEC_HEVC = 1,
};

enum {
    AMI_ANE_COMPUTE_CPU_AND_NE = 0,
    AMI_ANE_COMPUTE_ALL = 1,
    AMI_ANE_COMPUTE_CPU_ONLY = 2,
    AMI_ANE_COMPUTE_CPU_AND_GPU = 3,
};

enum {
    AMI_TEX_VIEW_RGBA16F = 0,
    AMI_TEX_VIEW_R16F = 1,
};

enum {
    AMI_KV_TILE_FLAG_NONE = 0u,
    AMI_KV_TILE_FLAG_ALIAS_BUFFER = 1u << 0,
    AMI_KV_TILE_FLAG_MLOCK = 1u << 1,
};

enum {
    AMI_CONST_U32 = 0,
    AMI_CONST_BOOL = 1,
};

enum {
    AMI_DISPATCH_THREADS = 0,
    AMI_DISPATCH_THREADGROUPS = 1,
};

/* Owns one id<MTLDevice>. */
typedef struct ami_device ami_device;

/* Owns one id<MTLLibrary>. */
typedef struct ami_library ami_library;

/* Owns one zero-copy id<MTLBuffer> wrapping caller-owned wired memory. */
typedef struct ami_buffer ami_buffer;

/*
 * Owns one IOSurface-backed CVPixelBuffer (OneComponent16Half), zero-copy
 * RGBA16Float and R16Float MTLTexture views, and an optional zero-copy
 * MTLBuffer alias over the same 16 KiB-aligned pages (ADR-0004).
 */
typedef struct ami_kv_tile ami_kv_tile;

/* Owns one id<MTLComputePipelineState>. */
typedef struct ami_pipeline ami_pipeline;

/* Owns the reusable multi-frame Metal 4 submission objects (ADR-0011). */
typedef struct ami_compute ami_compute;

typedef struct ami_device_info {
    char name[64];                             /* NUL-terminated, truncated */
    uint64_t recommended_max_working_set_size; /* bytes */
    uint64_t max_buffer_length;                /* bytes */
    uint32_t has_unified_memory;               /* 0 or 1 */
    uint32_t supports_metal4;                  /* 0 or 1 */
    uint32_t apple_gpu_family;                 /* highest MTLGPUFamilyAppleN, 0 if none */
    uint32_t ane_core_count;                   /* 0 when CoreML reports no Neural Engine */
    uint32_t supports_apple10;                 /* 0 or 1 (MTLGPUFamilyApple10 = 1010, M5+ NAX) */
    uint8_t gpu_apple_family;                  /* highest probed Apple GPU family (7..11, 0 if none) */
    uint8_t supports_apple9;                   /* 0 or 1 (MTLGPUFamilyApple9 = 1009, M3/M4) */
    uint8_t supports_apple11;                  /* 0 or 1 (MTLGPUFamilyApple11 = 1011) */
    uint8_t _pad0;
} ami_device_info;

/* Function constant entry for startup pipeline specialization (ADR-0014). */
typedef struct ami_fn_constant {
    uint32_t index;
    uint32_t type; /* AMI_CONST_U32 or AMI_CONST_BOOL */
    uint32_t value;
} ami_fn_constant;

/* Sub-range binding of a resident MTLBuffer at `buffer->gpuAddress + offset`. */
typedef struct ami_buffer_binding {
    const ami_buffer *buffer;
    uint64_t offset;
} ami_buffer_binding;

/* Binding of a resident KvTile's zero-copy MTLTexture view at `[[texture(i)]]`. */
typedef struct ami_texture_binding {
    const ami_kv_tile *tile;
    uint32_t view; /* AMI_TEX_VIEW_RGBA16F or AMI_TEX_VIEW_R16F */
    uint32_t reserved;
} ami_texture_binding;

/* Metadata and GPU resource handles of an IOSurface-backed KV tile. */
typedef struct ami_kv_tile_info {
    uint32_t row_f16;            /* width in fp16 elements (multiple of 32) */
    uint32_t rows;               /* height in rows (1..16384) */
    uint32_t bytes_per_row;      /* verified multiple of 64 */
    uint32_t has_alias_buffer;   /* 0 or 1 */
    uint32_t is_mlocked;         /* 0 or 1 */
    uint32_t reserved;
    uint64_t data_bytes;         /* rows * bytes_per_row */
    uint64_t alloc_bytes;        /* explicit 16 KiB-aligned allocation size */
    uint64_t surface_alloc_size; /* raw IOSurfaceGetAllocSize(surface) */
    uint64_t rgba_resource_id;   /* RGBA16Float MTLTexture.gpuResourceID._impl */
    uint64_t r16_resource_id;    /* R16Float MTLTexture.gpuResourceID._impl */
    uint64_t alias_gpu_address;  /* MTLBuffer.gpuAddress if alias created, else 0 */
} ami_kv_tile_info;

/* Opens the system default Metal device. */
ami_status ami_device_create(ami_device **out_device);
void ami_device_destroy(ami_device *device);
ami_status ami_device_query(const ami_device *device, ami_device_info *out_info);

/*
 * Loads a .metallib image without copying it; `bytes` must stay valid for the
 * library's lifetime (the engine passes its embedded, static metallib).
 */
ami_status ami_library_create(ami_device *device, const void *bytes, size_t length,
                              ami_library **out_library);
void ami_library_destroy(ami_library *library);

/* Sets *out_present to 1 when the library contains a function named `name`. */
ami_status ami_library_has_function(const ami_library *library, const char *name,
                                    uint32_t *out_present);

/*
 * Wraps caller-owned, 16 KiB-aligned memory in a shared MTLBuffer without
 * copying (ADR-0002). Both `ptr` and `length` must be multiples of
 * AMI_PAGE_SIZE and `length` must be non-zero. The caller keeps the backing
 * pages mapped until the buffer is removed from every residency set and
 * destroyed.
 */
ami_status ami_buffer_wrap(ami_device *device, void *ptr, size_t length,
                           ami_buffer **out_buffer);
void ami_buffer_destroy(ami_buffer *buffer);
uint64_t ami_buffer_gpu_address(const ami_buffer *buffer);

/*
 * Creates an IOSurface-backed fp16 CVPixelBuffer (OneComponent16Half) with
 * `row_f16` (multiple of 32, <= 16384) and `rows` (1..16384), explicit 16 KiB-
 * aligned kIOSurfaceAllocSize, zero-copy RGBA16Float (width = row_f16 / 4) and
 * R16Float (width = row_f16) MTLTexture views, and optional zero-copy MTLBuffer
 * alias (AMI_KV_TILE_FLAG_ALIAS_BUFFER) or mlock (AMI_KV_TILE_FLAG_MLOCK).
 */
ami_status ami_kv_tile_create(ami_device *device, uint32_t row_f16, uint32_t rows,
                              uint32_t flags, ami_kv_tile **out_tile);
void ami_kv_tile_destroy(ami_kv_tile *tile);
ami_status ami_kv_tile_query(const ami_kv_tile *tile, ami_kv_tile_info *out_info);
uint64_t ami_kv_tile_rgba_resource_id(const ami_kv_tile *tile);
uint64_t ami_kv_tile_r16_resource_id(const ami_kv_tile *tile);
/* Borrowed handle owned by `tile`; NULL unless AMI_KV_TILE_FLAG_ALIAS_BUFFER was set. */
ami_buffer *ami_kv_tile_alias_buffer(const ami_kv_tile *tile);

/* CPU lock/unlock for test setup and inspection; never used on the GPU hot path. */
ami_status ami_kv_tile_lock(ami_kv_tile *tile, uint32_t read_only,
                            void **out_base_ptr, size_t *out_bytes_per_row,
                            size_t *out_data_bytes);
ami_status ami_kv_tile_unlock(ami_kv_tile *tile, uint32_t read_only);

/*
 * Compiles a compute pipeline for `function_name` from `library` using the
 * Metal 4 compiler, optionally specializing with function constants (ADR-0014).
 * Startup only; never call on the hot path.
 */
ami_status ami_pipeline_create(ami_device *device, const ami_library *library,
                               const char *function_name, ami_pipeline **out_pipeline);
ami_status ami_pipeline_create_specialized(ami_device *device, const ami_library *library,
                                           const char *function_name,
                                           const ami_fn_constant *constants,
                                           size_t constant_count,
                                           ami_pipeline **out_pipeline);
void ami_pipeline_destroy(ami_pipeline *pipeline);
uint32_t ami_pipeline_max_threads_per_threadgroup(const ami_pipeline *pipeline);

/*
 * Creates a Metal 4 compute context with `frames_in_flight` reusable allocator /
 * command-buffer / argument-table / uniform-buffer slots (1..AMI_MAX_FRAMES_IN_FLIGHT),
 * a user residency set, and a shared event (ADR-0011).
 */
ami_status ami_compute_create(ami_device *device, ami_compute **out_compute);
ami_status ami_compute_create_with_frames(ami_device *device, uint32_t frames_in_flight,
                                          ami_compute **out_compute);
void ami_compute_destroy(ami_compute *compute);

/* Manages caller buffers and KV tiles in the context's user residency set. */
ami_status ami_compute_make_resident(ami_compute *compute, ami_buffer *const *buffers,
                                     size_t count);
ami_status ami_compute_remove_resident(ami_compute *compute, ami_buffer *const *buffers,
                                       size_t count);
ami_status ami_compute_make_tiles_resident(ami_compute *compute, ami_kv_tile *const *tiles,
                                           size_t count);
ami_status ami_compute_remove_tiles_resident(ami_compute *compute, ami_kv_tile *const *tiles,
                                             size_t count);
ami_status ami_compute_clear_residency(ami_compute *compute);

/*
 * Multi-dispatch Metal 4 frame encoding (zero heap allocation on the hot path).
 * Call sequence: begin_frame -> 1+ encode_dispatch -> commit_frame -> wait.
 *
 * Metal 4 hazard-tracking contract:
 *   MTL4CommandBuffer / MTL4ComputeCommandEncoder do not implicitly track
 *   read/write hazards across command buffers or across dispatches inside an
 *   encoder. To prevent cross-frame data races on shared buffers or KV tiles
 *   when overlapping frames in flight, `ami_compute_begin_frame` inspects the
 *   shared event and marks the opened frame when any earlier committed frame is
 *   still in flight; the first dispatch in that frame automatically emits a
 *   queue-level barrier (`barrierAfterQueueStages:MTLStageDispatch
 *   beforeStages:MTLStageDispatch visibilityOptions:MTL4VisibilityOptionDevice`).
 *   Within a single frame, callers remain responsible for passing
 *   `insert_barrier_before != 0` on dependent dispatches.
 */
ami_status ami_compute_begin_frame(ami_compute *compute, uint64_t timeout_ms,
                                   uint32_t *out_slot);
void ami_compute_abort_frame(ami_compute *compute);

/*
 * Encodes one compute dispatch into the active frame's encoder.
 * `bindings[0..binding_count)` bind to `[[buffer(0..binding_count-1)]]`.
 * When `uniform_len > 0`, `uniform_bytes` (<= AMI_UNIFORM_STRIDE) is copied
 * into the frame's preallocated uniform ring and bound at `[[buffer(binding_count)]]`.
 */
ami_status ami_compute_encode_dispatch(ami_compute *compute, const ami_pipeline *pipeline,
                                       const ami_buffer_binding *bindings, size_t binding_count,
                                       const void *uniform_bytes, size_t uniform_len,
                                       uint64_t grid_x, uint64_t grid_y, uint64_t grid_z,
                                       uint64_t tg_x, uint64_t tg_y, uint64_t tg_z,
                                       uint32_t dispatch_mode, uint32_t insert_barrier_before);

/*
 * Extended dispatch encoding that also binds `textures[0..texture_count)` to
 * `[[texture(0..texture_count-1)]]` in the frame's Metal 4 argument table.
 */
ami_status ami_compute_encode_dispatch_ex(ami_compute *compute, const ami_pipeline *pipeline,
                                          const ami_buffer_binding *bindings, size_t binding_count,
                                          const ami_texture_binding *textures, size_t texture_count,
                                          const void *uniform_bytes, size_t uniform_len,
                                          uint64_t grid_x, uint64_t grid_y, uint64_t grid_z,
                                          uint64_t tg_x, uint64_t tg_y, uint64_t tg_z,
                                          uint32_t dispatch_mode, uint32_t insert_barrier_before);

/* Matches Metal's `MTLDispatchThreadgroupsIndirectArguments` (12 bytes, 4-byte aligned). */
typedef struct ami_indirect_dispatch_args {
    uint32_t threadgroups_per_grid[3];
} ami_indirect_dispatch_args;

/*
 * Encodes an indirect compute threadgroup dispatch into the active Metal 4
 * frame (G20, ADR-0023). `indirect_buffer` must be resident and
 * `indirect_offset` must be 4-byte aligned with at least 12 bytes remaining.
 * Zero dynamic heap allocation.
 */
ami_status ami_mtl4_compute_dispatch_indirect(ami_compute *compute, const ami_pipeline *pipeline,
                                              const ami_buffer_binding *bindings,
                                              size_t binding_count,
                                              const void *uniform_bytes, size_t uniform_len,
                                              const ami_buffer *indirect_buffer,
                                              uint64_t indirect_offset,
                                              uint64_t tg_x, uint64_t tg_y, uint64_t tg_z,
                                              uint32_t insert_barrier_before);

ami_status ami_compute_commit_frame(ami_compute *compute, uint64_t *out_signal);
ami_status ami_compute_wait(ami_compute *compute, uint64_t signal, uint64_t timeout_ms);

/*
 * Waits with bounded retries until all committed frames on `compute` reach
 * their completion fence, or until `timeout_ms` elapses. `best_effort` performs
 * a bounded multi-step drain so callers tearing down after a timeout can
 * synchronize before releasing residency or unmapping NoCopy memory.
 */
ami_status ami_compute_wait_idle(ami_compute *compute, uint64_t timeout_ms);
void ami_compute_wait_idle_best_effort(ami_compute *compute);

/*
 * Convenience single-dispatch synchronous helper built on the reusable frame
 * path. `buffers[i]` binds to `[[buffer(i)]]`.
 */
ami_status ami_compute_dispatch_1d_sync(ami_compute *compute, const ami_pipeline *pipeline,
                                        ami_buffer *const *buffers, size_t buffer_count,
                                        uint64_t threads, uint64_t timeout_ms);

/* -------------------------------------------------------------------------
 * CoreML / Apple Neural Engine zero-copy IOSurface bridge (ADR-0004, D5, S4)
 * ------------------------------------------------------------------------- */

/* Owns one compiled & loaded CoreML MLModel and its MLComputePlan summary. */
typedef struct ami_ane_model ami_ane_model;

/* Owns one zero-copy MLMultiArray wrapping an IOSurface-backed KvTile. */
typedef struct ami_ane_tensor ami_ane_tensor;

/* Owns preallocated input MLDictionaryFeatureProvider + MLPredictionOptions outputBackings. */
typedef struct ami_ane_plan ami_ane_plan;

typedef struct ami_ane_binding {
    const char *name;
    const ami_ane_tensor *tensor;
} ami_ane_binding;

typedef struct ami_ane_model_info {
    uint32_t compute_units;
    uint32_t total_layers;
    uint32_t ane_preferred_layers;
    uint32_t gpu_preferred_layers;
    uint32_t cpu_preferred_layers;
    uint32_t reserved;
} ami_ane_model_info;

typedef struct ami_ane_predict_info {
    uint32_t outputs_zero_copy_matched;
    uint32_t outputs_total;
} ami_ane_predict_info;

/*
 * Compiles (.mlmodel / .mlpackage) and loads, or directly loads (.mlmodelc),
 * a CoreML model from disk with the requested compute units. Startup only.
 */
ami_status ami_ane_model_load_path(const char *path, uint32_t compute_units,
                                   ami_ane_model **out_model);

/*
 * Like ami_ane_model_load_path, optionally selecting a named function from a
 * multi-function CoreML model package/bundle (`function_name == NULL` or ""
 * selects the default function). Startup only.
 */
ami_status ami_ane_model_load_path_ex(const char *path, const char *function_name,
                                      uint32_t compute_units,
                                      ami_ane_model **out_model);

/*
 * Compiles and loads a CoreML .mlmodel protobuf directly from in-memory bytes
 * via MLModelAsset (zero temporary disk files). Startup only.
 */
ami_status ami_ane_model_load_spec_data(const void *spec_bytes, size_t spec_len,
                                        uint32_t compute_units,
                                        ami_ane_model **out_model);

void ami_ane_model_destroy(ami_ane_model *model);
ami_status ami_ane_model_query(const ami_ane_model *model, ami_ane_model_info *out_info);

/* Queries the input and output feature counts declared by `model`. */
ami_status ami_ane_model_io_counts(const ami_ane_model *model,
                                   uint32_t *out_input_count,
                                   uint32_t *out_output_count);

/*
 * Copies the NUL-terminated name of the `index`-th lexicographically sorted
 * input (`is_output == 0`) or output (`is_output != 0`) feature into `out_buf`.
 */
ami_status ami_ane_model_io_name(const ami_ane_model *model, uint32_t is_output,
                                 uint32_t index, char *out_buf, size_t out_cap);

/*
 * Wraps an IOSurface-backed KvTile's CVPixelBuffer (OneComponent16Half) as a
 * zero-copy fp16 MLMultiArray with `shape[0..rank)` (ADR-0004).
 * Requires shape[rank - 1] == tile.row_f16 and product(shape[0..rank-1]) == tile.rows.
 */
ami_status ami_ane_tensor_from_kv_tile(const ami_kv_tile *tile, const uint32_t *shape,
                                       size_t rank, ami_ane_tensor **out_tensor);
void ami_ane_tensor_destroy(ami_ane_tensor *tensor);

/*
 * Preallocates input feature provider and outputBackings MLPredictionOptions
 * so repeated ANE predictions execute with zero per-call dictionary creation.
 */
ami_status ami_ane_plan_create(const ami_ane_binding *inputs, size_t input_count,
                               const ami_ane_binding *outputs, size_t output_count,
                               ami_ane_plan **out_plan);
void ami_ane_plan_destroy(ami_ane_plan *plan);

/*
 * Runs synchronous CoreML prediction using preallocated zero-copy IOSurface
 * inputs and outputBackings. `out_info` (optional) reports zero-copy backing hits.
 */
ami_status ami_ane_model_predict(const ami_ane_model *model, const ami_ane_plan *plan,
                                 ami_ane_predict_info *out_info);

/* One-shot prediction convenience helper (builds a transient plan). */
ami_status ami_ane_model_predict_oneshot(const ami_ane_model *model,
                                         const ami_ane_binding *inputs, size_t input_count,
                                         const ami_ane_binding *outputs, size_t output_count,
                                         ami_ane_predict_info *out_info);

/* -------------------------------------------------------------------------
 * Apple Accelerate BLAS reference bridge (Spike S7 benchmark comparison,
 * ADR-0001: only apple_bridge.m may call Apple frameworks).
 * ------------------------------------------------------------------------- */

/*
 * Row-major FP32 GEMM via Accelerate `cblas_sgemm`:
 *   C[M, N] = alpha * A[M, K] * op(B) + beta * C[M, N]
 * where `op(B)` is `B[N, K]^T` when `transpose_b != 0` (row-major, ldb = K)
 * or `B[K, N]` when `transpose_b == 0` (row-major, ldb = N).
 */
ami_status ami_accelerate_sgemm(uint32_t m, uint32_t n, uint32_t k,
                                float alpha, const float *a, const float *b,
                                float beta, float *c, uint32_t transpose_b);

/* -------------------------------------------------------------------------
 * Zero-copy multimodal vision/video ingress bridge (M6.5 G14, ADR-0002/0004/0019)
 * ------------------------------------------------------------------------- */

/*
 * Owns one IOSurface-backed CVPixelBuffer (BGRA8Unorm, bi-planar NV12, or
 * OneComponent16Half) plus zero-copy per-plane MTLTexture views over the exact
 * same physical IOSurface pages (`texture.iosurface == CVPixelBufferGetIOSurface`).
 */
typedef struct ami_vision_frame ami_vision_frame;

/* Owns a hardware-encoded H.264 / HEVC clip of CMSampleBuffers for VT decode. */
typedef struct ami_vt_clip ami_vt_clip;

/* Owns one hardware-accelerated VideoToolbox VTDecompressionSession. */
typedef struct ami_vt_decode_session ami_vt_decode_session;

/* Binding of one zero-copy plane MTLTexture from a resident ami_vision_frame. */
typedef struct ami_vision_texture_binding {
    const ami_vision_frame *frame;
    uint32_t plane; /* 0 for BGRA8/F16/NV12-Y, 1 for NV12-CbCr */
    uint32_t reserved;
} ami_vision_texture_binding;

/* Physical-page and zero-copy texture metadata for an ami_vision_frame. */
typedef struct ami_vision_frame_info {
    uint32_t format;               /* AMI_VISION_FMT_BGRA8 / NV12 / F16 */
    uint32_t cv_pixel_format;      /* raw CoreVideo FourCC (32BGRA, 420f, 420v, L00h) */
    uint32_t width;                /* full frame width in pixels */
    uint32_t height;               /* full frame height in pixels */
    uint32_t plane_count;          /* 1 (BGRA8/F16) or 2 (NV12) */
    uint32_t is_full_range;        /* 1 for BGRA8/F16/420f, 0 for 420v */
    uint32_t zero_copy_verified;   /* 1 iff every plane texture.iosurface == pb IOSurface */
    uint32_t is_page_aligned;      /* 1 iff base_address and surface_alloc_size % 16 KiB == 0 */
    uint32_t iosurface_id;         /* IOSurfaceGetID(surface) */
    uint32_t vt_decoded;           /* 1 if produced by VideoToolbox decode, else 0 */
    uint64_t base_address;         /* (uintptr_t)IOSurfaceGetBaseAddress(surface) */
    uint64_t alloc_size;           /* requested 16 KiB-aligned size or surface_alloc_size */
    uint64_t surface_alloc_size;   /* raw IOSurfaceGetAllocSize(surface) */
    uint32_t plane_width[2];       /* per-plane width in texels */
    uint32_t plane_height[2];      /* per-plane height in texels */
    uint32_t plane_bytes_per_row[2];
    uint32_t plane_reserved[2];
    uint64_t plane_resource_id[2]; /* MTLTexture.gpuResourceID._impl */
    int64_t pts_value;             /* VideoToolbox presentation timestamp numerator */
    int32_t pts_timescale;         /* VideoToolbox presentation timestamp timescale */
    uint32_t reserved;
} ami_vision_frame_info;

/* CoreML / ANE zero-copy compatibility probe result for an ami_vision_frame. */
typedef struct ami_vision_ane_probe {
    uint32_t pixel_buffer_feature_ok;   /* 1 iff MLFeatureValue(pixelBuffer:) succeeds zero-copy */
    uint32_t multi_array_zero_copy_ok;  /* 1 iff MLMultiArray(pixelBuffer:shape:) succeeds zero-copy */
    uint32_t iosurface_identity_matched;/* 1 iff returned CVPixelBuffer shares identical IOSurfaceID */
    uint32_t reserved;
} ami_vision_ane_probe;

/* Metadata for a hardware-encoded VideoToolbox test/offline clip. */
typedef struct ami_vt_clip_info {
    uint32_t codec;                  /* AMI_VT_CODEC_H264 or AMI_VT_CODEC_HEVC */
    uint32_t width;
    uint32_t height;
    uint32_t frame_count;
    uint32_t fps;
    uint32_t using_hardware_encoder; /* 0 or 1 */
    uint64_t total_compressed_bytes;
} ami_vt_clip_info;

/* Metadata for a VideoToolbox hardware decompression session. */
typedef struct ami_vt_decode_session_info {
    uint32_t codec;                  /* AMI_VT_CODEC_H264 or AMI_VT_CODEC_HEVC */
    uint32_t output_format;          /* AMI_VISION_FMT_NV12 or AMI_VISION_FMT_BGRA8 */
    uint32_t width;
    uint32_t height;
    uint32_t using_hardware_decoder; /* 0 or 1 */
    uint32_t reserved;
} ami_vt_decode_session_info;

/*
 * Creates an IOSurface-backed CVPixelBuffer of `format` (BGRA8, NV12, or F16)
 * with explicit 16 KiB-multiple kIOSurfaceAllocSize and zero-copy per-plane
 * MTLTexture views (`BGRA8Unorm`, `R8Unorm` + `RG8Unorm`, or `R16Float`).
 */
ami_status ami_vision_frame_create(ami_device *device, uint32_t format,
                                   uint32_t width, uint32_t height,
                                   ami_vision_frame **out_frame);
void ami_vision_frame_destroy(ami_vision_frame *frame);
ami_status ami_vision_frame_query(const ami_vision_frame *frame,
                                  ami_vision_frame_info *out_info);
uint64_t ami_vision_frame_plane_resource_id(const ami_vision_frame *frame, uint32_t plane);

/* CPU lock/unlock for test setup and inspection; never used on the GPU hot path. */
ami_status ami_vision_frame_lock_plane(ami_vision_frame *frame, uint32_t plane,
                                       uint32_t read_only, void **out_base_ptr,
                                       size_t *out_bytes_per_row, uint32_t *out_height);
ami_status ami_vision_frame_unlock(ami_vision_frame *frame, uint32_t read_only);

/*
 * Probes zero-copy CoreML / ANE compatibility on `frame`'s IOSurface CVPixelBuffer:
 * checks MLFeatureValue(pixelBuffer:) and (for F16) MLMultiArray(pixelBuffer:shape:).
 */
ami_status ami_vision_frame_probe_ane(const ami_vision_frame *frame,
                                      ami_vision_ane_probe *out_probe);

/*
 * Wraps an F16 (`AMI_VISION_FMT_F16` / OneComponent16Half) vision frame's
 * IOSurface CVPixelBuffer as a zero-copy fp16 MLMultiArray (`ami_ane_tensor`).
 * Requires `shape[rank - 1] == frame.width` and `product(shape[0..rank-1]) == frame.height`
 * and 64-byte tight rows (`frame.plane_bytes_per_row[0] == frame.width * 2`).
 */
ami_status ami_ane_tensor_from_vision_frame(const ami_vision_frame *frame,
                                            const uint32_t *shape, size_t rank,
                                            ami_ane_tensor **out_tensor);

/* Manages vision frame zero-copy plane textures in a compute context's residency set. */
ami_status ami_compute_make_vision_frames_resident(ami_compute *compute,
                                                 ami_vision_frame *const *frames,
                                                 size_t count);
ami_status ami_compute_remove_vision_frames_resident(ami_compute *compute,
                                                   ami_vision_frame *const *frames,
                                                   size_t count);

/*
 * Metal 4 compute dispatch binding zero-copy vision plane textures
 * `vision_textures[0..vision_texture_count)` to `[[texture(0..vision_texture_count-1)]]`.
 */
ami_status ami_compute_encode_dispatch_vision(ami_compute *compute,
                                              const ami_pipeline *pipeline,
                                              const ami_buffer_binding *bindings,
                                              size_t binding_count,
                                              const ami_vision_texture_binding *vision_textures,
                                              size_t vision_texture_count,
                                              const void *uniform_bytes, size_t uniform_len,
                                              uint64_t grid_x, uint64_t grid_y, uint64_t grid_z,
                                              uint64_t tg_x, uint64_t tg_y, uint64_t tg_z,
                                              uint32_t dispatch_mode,
                                              uint32_t insert_barrier_before);

/*
 * Loads a local image file (.png / .jpg / etc.) via ImageIO CGImageSource directly
 * into a 16 KiB-aligned BGRA8 IOSurface-backed ami_vision_frame (zero intermediate copies
 * beyond CGImageSource decode into the IOSurface pages).
 */
ami_status ami_image_load_iosurface(ami_device *device, const char *path,
                                    ami_vision_frame **out_frame);

/*
 * Writes a BGRA8 ami_vision_frame to a local .png file via ImageIO CGImageDestination
 * (offline / test helper so tests verify real ImageIO without committed media blobs).
 */
ami_status ami_image_write_png(ami_vision_frame *frame, const char *path);

/*
 * Encodes a synthetic moving test pattern into a real hardware-compressed H.264 or HEVC
 * clip via VideoToolbox VTCompressionSession (zero committed media blobs).
 */
ami_status ami_vt_encode_test_clip(uint32_t codec, uint32_t width, uint32_t height,
                                   uint32_t frame_count, uint32_t fps,
                                   ami_vt_clip **out_clip);

/*
 * Encodes caller-provided ami_vision_frame(s) (BGRA8 or NV12, uniform width/height)
 * into a real hardware-compressed H.264 or HEVC clip via VideoToolbox.
 */
ami_status ami_vt_encode_frames(uint32_t codec, ami_vision_frame *const *frames,
                                uint32_t frame_count, uint32_t fps,
                                ami_vt_clip **out_clip);

void ami_vt_clip_destroy(ami_vt_clip *clip);
ami_status ami_vt_clip_query(const ami_vt_clip *clip, ami_vt_clip_info *out_info);

/*
 * Creates a hardware-accelerated VideoToolbox VTDecompressionSession configured with
 * kCVPixelBufferIOSurfacePropertiesKey + kCVPixelBufferMetalCompatibilityKey so decoded
 * H.264 / HEVC frames land directly in zero-copy IOSurface-backed CVPixelBuffers.
 * `output_format` must be AMI_VISION_FMT_NV12 or AMI_VISION_FMT_BGRA8.
 */
ami_status ami_vt_decode_session_create(ami_device *device, const ami_vt_clip *clip,
                                        uint32_t output_format,
                                        ami_vt_decode_session **out_session);
void ami_vt_decode_session_destroy(ami_vt_decode_session *session);
ami_status ami_vt_decode_session_query(const ami_vt_decode_session *session,
                                       ami_vt_decode_session_info *out_info);

/*
 * Decodes compressed frame `frame_index` from `clip` via VideoToolbox directly into a
 * zero-copy IOSurface-backed ami_vision_frame with Metal plane views (`0` host memcpy).
 */
ami_status ami_vt_decode_clip_frame(ami_vt_decode_session *session,
                                    const ami_vt_clip *clip, uint32_t frame_index,
                                    ami_vision_frame **out_frame);

#define AMI_VISION_MAX_BYTES_IMAGE_DIM 8192u
#define AMI_VISION_MAX_IMAGE_PIXELS 33554432ull
#define AMI_VISION_MAX_VIDEO_FRAMES 64u
#define AMI_VISION_MAX_TOTAL_SURFACE_BYTES (512ull * 1024ull * 1024ull)
#define AMI_VISION_MAX_DECODED_VIDEO_SAMPLES 2048u

/*
 * Decodes an in-memory image payload (PNG, JPEG, WebP, HEIC, GIF, BMP, TIFF)
 * via ImageIO CGImageSourceCreateWithData directly into a 16 KiB-aligned BGRA8
 * IOSurface-backed ami_vision_frame with zero temp files. Inspects image header
 * properties before pixel decode and enforces width, height in 1..8192 and
 * width * height <= 33554432 (32 MP / 128 MiB BGRA8).
 */
ami_status ami_image_decode_bytes_iosurface(ami_device *device,
                                            const uint8_t *bytes, size_t len,
                                            ami_vision_frame **out_frame);

/*
 * Encodes a BGRA8 ami_vision_frame into an in-memory PNG buffer (`*out_bytes`,
 * `*out_len`). Caller must release `*out_bytes` via `ami_vision_free_bytes`.
 */
ami_status ami_image_encode_png_alloc(ami_vision_frame *frame,
                                      uint8_t **out_bytes, size_t *out_len);

/*
 * Encodes 1 or more BGRA8 ami_vision_frame(s) into an in-memory image payload
 * for `uti` (e.g. "public.png", "public.jpeg", "com.compuserve.gif"). Caller
 * must release `*out_bytes` via `ami_vision_free_bytes`.
 */
ami_status ami_image_encode_uti_alloc(ami_vision_frame *const *frames,
                                      uint32_t frame_count, const char *uti,
                                      uint8_t **out_bytes, size_t *out_len);

/* Releases heap buffers allocated by `ami_image_encode_*_alloc` / `ami_vt_clip_export_mp4_bytes`. */
void ami_vision_free_bytes(void *bytes);

/*
 * Muxes a hardware-encoded H.264 or HEVC `ami_vt_clip` into a standard
 * ISO-BMFF (.mp4) byte buffer in memory (zero temp files). Caller must release
 * `*out_bytes` via `ami_vision_free_bytes`.
 */
ami_status ami_vt_clip_export_mp4_bytes(const ami_vt_clip *clip,
                                        uint8_t **out_bytes, size_t *out_len);

/*
 * Decodes up to `max_frames` (1..64, evenly sampled across total frame count
 * when clip has > max_frames frames, capped at 512 MiB cumulative IOSurface
 * bytes and 2048 VideoToolbox GOP samples) from an in-memory video/animated
 * payload (ISO-BMFF MP4/MOV H.264/HEVC, raw Annex-B H.264/HEVC, or multi-frame/
 * single ImageIO GIF/APNG/WebP/HEIC/AVIF/PNG/JPEG) directly into 16 KiB-aligned
 * IOSurface ami_vision_frames (NV12 or BGRA8) with zero temp files and zero
 * AVFoundation. `out_frames` must hold at least `max_frames` pointers.
 */
ami_status ami_video_decode_bytes_iosurface(ami_device *device,
                                            const uint8_t *bytes, size_t len,
                                            uint32_t max_frames,
                                            ami_vision_frame **out_frames,
                                            uint32_t *out_frame_count);

/* --------------------------------------------------------------------------
 * M7.5 C19: Rootless Apple Silicon Telemetry & Terminal Raw-Mode Helpers
 * -------------------------------------------------------------------------- */

typedef struct ami_cpu_core_ticks {
    uint64_t user;
    uint64_t system;
    uint64_t idle;
    uint64_t nice;
    uint32_t cluster_kind; /* AMI_CPU_CLUSTER_UNKNOWN / E / P from IODeviceTree */
    uint32_t reserved;
} ami_cpu_core_ticks;

typedef struct ami_telemetry_cpu_sample {
    uint32_t core_count;
    uint32_t reserved;
    double loadavg_1m;
    double loadavg_5m;
    double loadavg_15m;
    ami_cpu_core_ticks cores[AMI_MAX_CPU_CORES];
} ami_telemetry_cpu_sample;

typedef struct ami_telemetry_gpu_sample {
    uint32_t available;                /* 1 if IOAccelerator PerformanceStatistics read */
    uint32_t device_utilization_pct;   /* 0..100 ("Device Utilization %") */
    uint32_t renderer_utilization_pct; /* 0..100 ("Renderer Utilization %") */
    uint32_t tiler_utilization_pct;    /* 0..100 ("Tiler Utilization %") */
    uint32_t thermal_state;            /* AMI_THERMAL_NOMINAL..AMI_THERMAL_CRITICAL */
    uint32_t recovery_count;           /* "recoveryCount" */
    uint64_t in_use_system_memory;     /* bytes ("In use system memory") */
    uint64_t alloc_system_memory;      /* bytes ("Alloc system memory") */
    uint64_t driver_in_use_memory;     /* bytes ("In use system memory (driver)") */
    uint64_t tiled_scene_bytes;        /* bytes ("TiledSceneBytes") */
    char accelerator_class[64];        /* e.g. "AGXAcceleratorG16G" */
} ami_telemetry_gpu_sample;

typedef struct ami_telemetry_nvme_sample {
    uint32_t available;     /* 1 if >= 1 IOBlockStorageDriver Statistics read */
    uint32_t driver_count;  /* number of IOBlockStorageDriver services sampled */
    uint64_t bytes_read;    /* cumulative "Bytes (Read)" */
    uint64_t bytes_written; /* cumulative "Bytes (Write)" */
    uint64_t ops_read;      /* cumulative "Operations (Read)" */
    uint64_t ops_written;   /* cumulative "Operations (Write)" */
    uint64_t read_time_ns;  /* cumulative "Total Time (Read)" */
    uint64_t write_time_ns; /* cumulative "Total Time (Write)" */
} ami_telemetry_nvme_sample;

typedef struct ami_tty_raw_guard {
    uint64_t opaque[10]; /* holds struct termios on arm64-macos */
    int32_t fd;
    uint32_t active;
} ami_tty_raw_guard;

/*
 * Samples per-core Mach PROCESSOR_CPU_LOAD_INFO ticks (properly vm_deallocated
 * and mach_port_deallocated in C) plus 1/5/15m host load averages.
 */
ami_status ami_telemetry_sample_cpu(ami_telemetry_cpu_sample *out_sample);

/*
 * Samples rootless Apple Silicon GPU telemetry from IOKit IOAccelerator
 * ("PerformanceStatistics") and NSProcessInfo.processInfo.thermalState (`0` sudo).
 */
ami_status ami_telemetry_sample_gpu(ami_telemetry_gpu_sample *out_sample);

/*
 * Samples rootless cumulative NVMe/block storage read/write bytes and IOPS
 * across IOKit IOBlockStorageDriver ("Statistics") services (`0` sudo).
 */
ami_status ami_telemetry_sample_nvme(ami_telemetry_nvme_sample *out_sample);

/*
 * Per-process Mach `TASK_VM_INFO` + `proc_pid_rusage(RUSAGE_INFO_V6)` snapshot
 * (`Spike S9`, `C33`). Read in C against macOS SDK headers so `#pragma pack(push, 4)`
 * fields such as `ledger_swapins` and Mach revision counts stay ABI-safe across
 * macOS 26/27+ updates.
 */
typedef struct ami_task_vm_snapshot {
    uint64_t resident_size_bytes;
    uint64_t phys_footprint_bytes;
    uint64_t internal_bytes;
    uint64_t external_bytes;
    uint64_t compressed_bytes;
    uint64_t compressed_peak_bytes;
    uint64_t compressed_lifetime_bytes;
    uint64_t ledger_swapins_bytes;
    uint64_t wired_size_bytes;
    uint32_t decompressions;
    uint32_t page_size_bytes;
    uint32_t available;        /* 1 when TASK_VM_INFO captured cleanly, 0 otherwise */
    uint32_t rusage_available; /* 1 when proc_pid_rusage succeeded, 0 otherwise */
} ami_task_vm_snapshot;

/*
 * Captures current-process Mach `TASK_VM_INFO` (`count >= TASK_VM_INFO_REV6_COUNT`)
 * and `proc_pid_rusage(getpid(), RUSAGE_INFO_V6)` (`ri_wired_size`). Zeroes
 * `*out_snap` on entry and leaves `available == 0` on failure.
 */
ami_status ami_task_vm_snapshot_capture(ami_task_vm_snapshot *out_snap);

/* --------------------------------------------------------------------------
 * ADR-0030 item 4: macmon-class rootless power / frequency / temperature
 * telemetry (IOReport AppleCLPC energy counters + PMP power histograms,
 * CPU/GPU performance-state residencies, IOHID temperature sensors).
 *
 * Lifecycle: `ami_power_create` enumerates IOReport channels, synthesizes the
 * hidden per-chip AppleCLPC energy counters (macOS 26 and 27 series, with the
 * firmware table selected by the running OS; the macOS 26 table is
 * firmware-derived and hardware-unvalidated), subscribes once
 * and discovers IOHID sensors. `ami_power_sample` is non-blocking: it diffs
 * the previous baseline sample retained inside the sampler, computes watts /
 * frequency averages in-process and rotates the baseline. Call it from a
 * single monitor thread at a steady interval (e.g. 1 Hz); it is NOT
 * thread-safe and performs no heap allocation visible to the caller beyond
 * internal CoreFoundation bookkeeping. `ami_power_destroy` releases the
 * subscription and the retained baseline sample.
 *
 * Availability semantics (hard rule): a rail/frequency/temperature whose
 * counter is absent or unreadable reports its `*_available` flag as 0 and its
 * value as 0 — never a fabricated positive value. A rail that IS readable but
 * momentarily idle legitimately reports a small or zero watt value with
 * `*_available == 1`.
 * -------------------------------------------------------------------------- */

#define AMI_POWER_MAX_SENSORS 8u

/* Power rail indices in `rail_watts` / `rail_available`. */
enum {
    AMI_POWER_RAIL_CPU = 0,     /* AppleCLPC "CPU Energy" counter (all clusters) */
    AMI_POWER_RAIL_GPU = 1,     /* AppleCLPC "GPU Energy" counter */
    AMI_POWER_RAIL_ANE = 2,     /* AppleCLPC "ANE" counter */
    AMI_POWER_RAIL_DRAM = 3,    /* AppleCLPC "DRAM" counter */
    AMI_POWER_RAIL_DCS = 4,     /* AppleCLPC "DCS" counter (display cache SRAM) */
    AMI_POWER_RAIL_PACKAGE = 5, /* AppleCLPC "Package Energy" counter (SoC total) */
    AMI_POWER_RAIL_CPU_E = 6,   /* PMP "EACC0" power-histogram watts (efficiency cluster) */
    AMI_POWER_RAIL_CPU_P = 7,   /* PMP "PACC0" power-histogram watts (performance cluster) */
    AMI_POWER_RAIL_AVE = 8,     /* AppleCLPC "AVE" media engine (mJ unit, M6 family only) */
    AMI_POWER_RAIL_ISP = 9,     /* AppleCLPC "ISP" image signal processor (mJ unit, M6 family only) */
    AMI_POWER_RAIL_COUNT = 10,
};

typedef struct ami_power_snapshot {
    uint64_t window_ns;          /* measured delta window of this sample in ns */
    uint32_t rail_available[AMI_POWER_RAIL_COUNT]; /* 1 when the counter was readable */
    uint32_t freq_available;     /* bit0: ecpu table+residency, bit1: pcpu, bit2: gpu */
    uint32_t temp_available;     /* bit0: cpu sensors, bit1: gpu sensors */
    uint32_t reserved;
    double rail_watts[AMI_POWER_RAIL_COUNT];
    double ecpu_freq_mhz;        /* residency-weighted avg over active E-core states */
    double pcpu_freq_mhz;        /* residency-weighted avg over active P-core states */
    double gpu_freq_mhz;         /* residency-weighted avg over active GPU states */
    double ecpu_active_ratio;    /* 0..1 fraction of window E cores spent active */
    double pcpu_active_ratio;    /* 0..1 for P cores */
    double gpu_active_ratio;     /* 0..1 for the GPU */
    double cpu_temp_c;           /* mean of valid CPU-assigned IOHID sensors */
    double gpu_temp_c;           /* mean of valid GPU-assigned IOHID sensors */
    double soc_temp_max_c;       /* max of all valid SoC die IOHID sensors */
    uint32_t sensor_count;       /* valid SoC die sensors seen */
    uint32_t sensors_valid;      /* count of entries in `sensors` */
    struct {
        char name[32];
        double celsius;
    } sensors[AMI_POWER_MAX_SENSORS];
} ami_power_snapshot;

typedef struct ami_power ami_power;

/*
 * Creates the power sampler. Returns AMI_ERR_UNSUPPORTED when the OS or chip
 * exposes none of the known channels (e.g. a macOS series whose AppleCLPC
 * counter IDs are not in the compiled firmware tables — anything older than
 * macOS 26 or newer than 27), but still succeeds when only some
 * channels are missing — the corresponding `available` flags stay 0.
 */
ami_status ami_power_create(ami_power **out_power);

/*
 * Non-blocking sample: diffs against the internal baseline and fills
 * `out_snapshot` completely (zeroed first). The first call after create
 * primes the baseline and reports zeros with a zero window.
 */
ami_status ami_power_sample(ami_power *power, ami_power_snapshot *out_snapshot);

/* Releases the sampler, its subscription, baseline sample and HID client. */
void ami_power_destroy(ami_power *power);

/* Terminal raw-mode & window-size helpers (`termios` + `TIOCGWINSZ`). */
uint32_t ami_tty_isatty(int32_t fd);
ami_status ami_tty_get_winsize(int32_t fd, uint16_t *out_cols, uint16_t *out_rows);
ami_status ami_tty_enter_raw(int32_t fd, ami_tty_raw_guard *out_guard);
ami_status ami_tty_leave_raw(ami_tty_raw_guard *guard);

/*
 * Native TLS 1.2/1.3 listener bridge (`Network.framework` + `Security.framework`).
 * Accepts PEM (single or fullchain + unencrypted/encrypted PKCS#8/PKCS#1/SEC1
 * private key) or binary PKCS#12 (`.p12`/`.pfx`), imported strictly in-memory
 * (`kSecImportToMemoryOnly`) without touching any user Keychain. Completed
 * handshakes are exposed as non-blocking `AF_UNIX` `SOCK_STREAM` fds pumped
 * bidirectionally with backpressure over a `socketpair`.
 */
typedef struct ami_tls_listener ami_tls_listener;

typedef struct ami_tls_config {
    uint8_t host_ipv4[4];
    uint16_t port;                   /* 0 = ephemeral port */
    uint16_t backlog;                /* max queued accepted fds; 0 defaults to 128 */
    uint32_t max_pending_conns;      /* max concurrent handshaking conns; 0 defaults to 2 * backlog */
    uint32_t handshake_timeout_ms;   /* TLS handshake deadline in ms; 0 defaults to 5000 */
    const uint8_t *cert_bytes;       /* PEM cert/fullchain OR PKCS#12 (.p12/.pfx) DER */
    size_t cert_len;
    const uint8_t *key_bytes;        /* NULL/0 for .p12; PEM private key otherwise */
    size_t key_len;
    const uint8_t *passphrase_bytes; /* NULL/0 when unencrypted */
    size_t passphrase_len;
} ami_tls_config;

ami_status ami_tls_listener_create(const ami_tls_config *cfg,
                                   ami_tls_listener **out_listener);
void ami_tls_listener_destroy(ami_tls_listener *listener);
uint16_t ami_tls_listener_bound_port(const ami_tls_listener *listener);
int32_t ami_tls_listener_notify_fd(const ami_tls_listener *listener);
ami_status ami_tls_listener_pop_accepted_fd(ami_tls_listener *listener,
                                            int32_t *out_fd);
ami_status ami_tls_listener_pop_accepted_fd_with_peer(ami_tls_listener *listener,
                                                      int32_t *out_fd,
                                                      uint8_t out_peer_ipv4[4],
                                                      uint8_t *out_has_peer_ipv4);

/*
 * WARNING: INSECURE LOOPBACK TEST HELPER ONLY.
 * Connects a TLS client backed by `nw_connection_t` + `socketpair` with
 * server certificate verification DISABLED (`complete(true)` unconditionally).
 * Never use in production; use `ami_tls_client_connect_socketpair_verified`
 * whenever peer authenticity is required. Reports the negotiated TLS protocol
 * version (`0x0303` = TLS 1.2, `0x0304` = TLS 1.3).
 */
ami_status ami_tls_client_connect_socketpair_insecure_loopback(const uint8_t host_ipv4[4],
                                                               uint16_t port,
                                                               uint16_t min_tls_version,
                                                               uint16_t max_tls_version,
                                                               int32_t *out_client_fd,
                                                               uint16_t *out_tls_version);

/*
 * Legacy alias delegating to `ami_tls_client_connect_socketpair_insecure_loopback`.
 * Certificate verification is DISABLED; retained solely for existing loopback tests
 * and benchmarks.
 */
ami_status ami_tls_client_connect_socketpair(const uint8_t host_ipv4[4],
                                             uint16_t port,
                                             uint16_t min_tls_version,
                                             uint16_t max_tls_version,
                                             int32_t *out_client_fd,
                                             uint16_t *out_tls_version);

/*
 * Certificate-verifying TLS client backed by `nw_connection_t` + `socketpair`.
 * Evaluates peer X.509 trust inside `sec_protocol_options_set_verify_block`
 * via `SecTrustEvaluateWithError`. Pass `server_name` (NULL-terminated SNI /
 * hostname) or NULL to verify against `host_ipv4`. Pass `anchor_pem_bytes` /
 * `anchor_pem_len` to restrict trust anchors to caller-provided PEM cert(s),
 * or NULL / 0 to evaluate against the macOS system trust store.
 */
ami_status ami_tls_client_connect_socketpair_verified(const uint8_t host_ipv4[4],
                                                      uint16_t port,
                                                      const char *server_name,
                                                      const uint8_t *anchor_pem_bytes,
                                                      size_t anchor_pem_len,
                                                      uint16_t min_tls_version,
                                                      uint16_t max_tls_version,
                                                      int32_t *out_client_fd,
                                                      uint16_t *out_tls_version);

#ifdef __cplusplus
}
#endif

#endif /* AMINFER_APPLE_BRIDGE_H */
