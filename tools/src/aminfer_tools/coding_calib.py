"""W31 multi-language coding calibration corpus, router-trace collector, and executable evaluation suite.

Pure standard-library Python implementation (ADR-0001 / ADR-0028).
"""

from __future__ import annotations

import ast
import concurrent.futures
import functools
import json
import os
import pathlib
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from aminfer_tools.heat import ExpertHeatProfile, compute_expert_heat, write_heat_profile

CORPUS_VERSION = "w31-multilang-v1"
SPECIALIST_THRESHOLD_RATIO = 2.5

CALIB_LANGUAGES: tuple[str, ...] = (
    "python",
    "typescript",
    "rust",
    "cpp",
    "go",
    "zig",
    "sql",
    "shell",
    "metal",
)

_LANG_ALIASES: dict[str, tuple[str, ...]] = {
    "python": ("python", "py", "python3"),
    "typescript": ("typescript", "ts"),
    "rust": ("rust", "rs"),
    "cpp": ("cpp", "c++", "cxx", "hpp", "cc"),
    "go": ("go", "golang"),
    "zig": ("zig",),
    "sql": ("sql", "sqlite", "sqlite3"),
    "shell": ("zsh", "sh", "bash", "shell"),
    "metal": ("metal", "msl"),
}


@dataclass(frozen=True)
class CalibrationPrompt:
    prompt_id: str
    language: str
    mode: str
    title: str
    prompt: str
    corpus_version: str = CORPUS_VERSION

    def to_dict(self) -> dict[str, str]:
        return {
            "corpus_version": self.corpus_version,
            "prompt_id": self.prompt_id,
            "language": self.language,
            "mode": self.mode,
            "title": self.title,
            "prompt": self.prompt,
        }


def _make_prompt(
    prompt_id: str,
    language: str,
    mode: str,
    title: str,
    prompt: str,
) -> CalibrationPrompt:
    if language not in CALIB_LANGUAGES:
        raise ValueError(f"unsupported calibration language {language!r}")
    if mode not in ("direct", "think"):
        raise ValueError(f"unsupported prompt mode {mode!r}")
    return CalibrationPrompt(
        prompt_id=prompt_id,
        language=language,
        mode=mode,
        title=title,
        prompt=prompt,
    )


# Deterministic 90-prompt (10 prompts x 9 languages: 5 direct + 5 <think>) calibration corpus.
CALIBRATION_CORPUS: tuple[CalibrationPrompt, ...] = (
    # --- Python (10: 5 direct + 5 think) ---
    _make_prompt(
        "py-direct-01",
        "python",
        "direct",
        "TTL LRU cache with O(1) eviction",
        "Write a pure-stdlib Python 3.12 class `TTLLRUCache` supporting `get(key)` and `put(key, value, ttl_s)` in O(1) amortized time using an `OrderedDict` or doubly-linked list plus `time.monotonic`, evicting expired entries lazily and capacity overflow strictly in LRU order.",
    ),
    _make_prompt(
        "py-direct-02",
        "python",
        "direct",
        "Streaming LEB128 varint and length-prefixed frame decoder",
        "Implement a Python generator `decode_frames(chunks: Iterable[bytes]) -> Iterator[bytes]` that parses unsigned LEB128 varint lengths followed by exact payload bytes across arbitrary chunk boundaries without quadratic bytearray slicing.",
    ),
    _make_prompt(
        "py-direct-03",
        "python",
        "direct",
        "Bounded async worker semaphore with structured cancellation",
        "Write an `async def run_bounded(tasks, max_concurrency)` helper in Python `asyncio` using `asyncio.TaskGroup` and `asyncio.Semaphore` that preserves input result ordering, cancels pending work cleanly on first failure, and never leaks background tasks.",
    ),
    _make_prompt(
        "py-direct-04",
        "python",
        "direct",
        "Sweep-line interval union and point membership index",
        "Implement `IntervalIndex` in Python that merges overlapping half-open integer intervals `[start, end)` during construction and answers `contains(point: int) -> bool` and `overlap_count(start: int, end: int) -> int` in O(log N) via `bisect`.",
    ),
    _make_prompt(
        "py-direct-05",
        "python",
        "direct",
        "CRC32-protected append-only WAL compactor",
        "Write a pure-stdlib Python `compact_wal(src_path: Path, dst_path: Path) -> int` that streams `[u32 len][u32 crc32][payload]` records, verifies `zlib.crc32`, stops cleanly at a torn trailing record, deduplicates by JSON `id`, and atomically replaces `dst_path` with `os.replace`.",
    ),
    _make_prompt(
        "py-think-01",
        "python",
        "think",
        "Diagnose closure late-binding and mutable default bug",
        "Reason step-by-step inside `<think>...</think>` about why registering callbacks in a `for item in items` loop with `def cb(acc=[]): ...` shares state and captures the last `item`, then provide the corrected Python implementation using `functools.partial` or default argument binding.",
    ),
    _make_prompt(
        "py-think-02",
        "python",
        "think",
        "Eliminate O(N^2) bytes concat and GIL bottleneck in parser",
        "Think carefully inside `<think>...</think>` about why accumulating `buf += chunk` in a tight binary socket loop triggers quadratic copying and memory fragmentation in CPython, then write an O(N) `collections.deque[memoryview]` + `bytes.join` framing parser.",
    ),
    _make_prompt(
        "py-think-03",
        "python",
        "think",
        "Fix asyncio.Lock deadlock with ThreadPoolExecutor callback",
        "Analyze inside `<think>...</think>` why calling `loop.run_until_complete` or blocking on `Future.result()` from inside an async coroutine holding `asyncio.Lock` deadlocks the event loop, then show the lock-ordering and `loop.run_in_executor` fix.",
    ),
    _make_prompt(
        "py-think-04",
        "python",
        "think",
        "Debug __slots__ weakref and safe JSON state persistence",
        "Reason inside `<think>...</think>` about why adding `__slots__` without `'__weakref__'` breaks `weakref.WeakValueDictionary` caching, and implement a safe JSON-serialized snapshot round-trip without using `pickle`.",
    ),
    _make_prompt(
        "py-think-05",
        "python",
        "think",
        "Design zero-copy memoryview column scanner over mmap",
        "Think through the buffer lifetime and `BufferError` rules of Python `mmap` + `memoryview` slicing inside `<think>...</think>`, then write a context-managed binary columnar scanner that releases all views cleanly before closing `mmap`.",
    ),
    # --- TypeScript (10: 5 direct + 5 think) ---
    _make_prompt(
        "ts-direct-01",
        "typescript",
        "direct",
        "Mapped and conditional deep-readonly path accessor",
        "Write strict TypeScript utility types `DeepReadonly<T>` and `PathValue<T, P extends string>` along with a runtime `getByPath<T extends object, P extends string>(obj: T, path: P): PathValue<T, P>` helper handling nested objects and readonly arrays.",
    ),
    _make_prompt(
        "ts-direct-02",
        "typescript",
        "direct",
        "Generic DAG topological sorter with deterministic tie-breaking",
        "Implement `topoSort<T extends string | number>(nodes: readonly T[], edges: ReadonlyArray<readonly [T, T]>): { ok: true; order: T[] } | { ok: false; cycleNode: T }` in strict TypeScript using Kahn's algorithm with deterministic lexicographical tie-breaking.",
    ),
    _make_prompt(
        "ts-direct-03",
        "typescript",
        "direct",
        "Discriminated-union recursive-descent expression AST parser",
        "Write a strict TypeScript recursive-descent parser for arithmetic and boolean expressions producing a discriminated union AST (`Literal | Unary | Binary`) and returning `Result<Expr, { offset: number; message: string }>` without exceptions.",
    ),
    _make_prompt(
        "ts-direct-04",
        "typescript",
        "direct",
        "Type-safe finite state machine with template-literal events",
        "Implement a generic `createMachine<S extends string, E extends string>` builder in TypeScript that enforces valid `(state, event) -> nextState` transitions at compile time and rejects unknown transitions cleanly.",
    ),
    _make_prompt(
        "ts-direct-05",
        "typescript",
        "direct",
        "Zero-allocation Uint8Array UTF-8 line scanner",
        "Write a TypeScript `scanLines(bytes: Uint8Array, onLine: (slice: Uint8Array, lineNo: number) => void): void` function handling LF and CRLF without intermediate string allocations until explicitly decoded.",
    ),
    _make_prompt(
        "ts-think-01",
        "typescript",
        "think",
        "Resolve function parameter contravariance in EventEmitter",
        "Reason inside `<think>...</think>` about why storing generic listener callbacks in a covariant map fails under `strictFunctionTypes`, and fix `TypedEmitter<Events extends Record<string, unknown>>` using mapped tuple parameters and variance-safe handler sets.",
    ),
    _make_prompt(
        "ts-think-02",
        "typescript",
        "think",
        "Break TS2589 infinite recursive conditional type instantiation",
        "Think step-by-step inside `<think>...</think>` about why a recursive `FlattenPaths<T>` mapped type hits TypeScript depth error TS2589 on circular AST interfaces, then fix it with a tuple depth-counter accumulator `Prev`.",
    ),
    _make_prompt(
        "ts-think-03",
        "typescript",
        "think",
        "Audit exactOptionalPropertyTypes and union narrowing edge case",
        "Analyze inside `<think>...</think>` how `exactOptionalPropertyTypes: true` distinguishes missing keys from `{ key: undefined }` during object spreading, and refactor a config merger helper to pass strict typechecking.",
    ),
    _make_prompt(
        "ts-think-04",
        "typescript",
        "think",
        "Eliminate structural typing confusion with branded IDs",
        "Reason inside `<think>...</think>` about why two `type UserId = string` and `type OrderId = string` aliases are silently interchangeable in TypeScript, then implement `Brand<K, T>` using `unique symbol` nominal tags and runtime type guards.",
    ),
    _make_prompt(
        "ts-think-05",
        "typescript",
        "think",
        "Design exhaustive discriminated union reducer with never guard",
        "Think inside `<think>...</think>` about how adding a new action variant silently compiles unless exhaustiveness is checked, and implement an `assertNever(x: never): never` switch reducer over a typed streaming SSE event union.",
    ),
    # --- Rust (10: 5 direct + 5 think) ---
    _make_prompt(
        "rs-direct-01",
        "rust",
        "direct",
        "Zero-copy borrowed slice ring buffer with explicit lifetimes",
        "Write a Rust struct `RingSlice<'a, T>` wrapping a split borrowed slice pair `(&'a [T], &'a [T])` with `push_window` / `iter(&self) -> impl Iterator<Item = &'a T>` and bounds-checked `get(&self, idx: usize) -> Option<&'a T>` without heap allocation.",
    ),
    _make_prompt(
        "rs-direct-02",
        "rust",
        "direct",
        "Borrow-safe arena graph BFS without Rc or RefCell",
        "Implement an arena-indexed directed graph `ArenaGraph` in Rust using `Vec<Node>` indices (`usize`) and write `shortest_path(&self, src: usize, dst: usize) -> Option<Vec<usize>>` via BFS without any `Rc` or `RefCell`.",
    ),
    _make_prompt(
        "rs-direct-03",
        "rust",
        "direct",
        "Lock-free SPSC ring index pair with Acquire/Release ordering",
        "Write a safe Rust SPSC bounded queue `SpscQueue<T>` using `UnsafeCell<MaybeUninit<T>>` with cache-line-padded `AtomicUsize` head/tail cursors, `Ordering::Acquire`/`Release` synchronization, and `Drop` cleanup of unread slots.",
    ),
    _make_prompt(
        "rs-direct-04",
        "rust",
        "direct",
        "Zero-allocation sorted-slice merge iterator",
        "Implement `MergeSorted<'a, T: Ord>` in Rust implementing `Iterator<Item = &'a T>` over two borrowed sorted slices `&'a [T]` without allocating intermediate vectors.",
    ),
    _make_prompt(
        "rs-direct-05",
        "rust",
        "direct",
        "Page-aligned byte slice header parser with Result errors",
        "Write a safe Rust parser `parse_page_aligned_header(buf: &[u8]) -> Result<HeaderView<'_>, ParseError>` verifying 16 KiB alignment (`(buf.as_ptr() as usize) % 16384 == 0`), magic bytes, and checked slice bounds without `unsafe`.",
    ),
    _make_prompt(
        "rs-think-01",
        "rust",
        "think",
        "Resolve E0499/E0502 mutable borrow overlap in parser",
        "Reason inside `<think>...</think>` about why returning `&'a str` from `&'a mut self` inside a `while let Some(tok) = self.next_token()` loop triggers borrow-checker error E0499, then refactor using split-borrow cursor state.",
    ),
    _make_prompt(
        "rs-think-02",
        "rust",
        "think",
        "Analyze lifetime invariance under &mut &'a T",
        "Think carefully inside `<think>...</think>` about why `fn assign<'a>(dst: &mut &'a str, src: &'a str)` makes `'a` invariant in `dst` and rejects shorter local borrows, then show how two distinct lifetimes `'long, 'short` with `'long: 'short` fix the API.",
    ),
    _make_prompt(
        "rs-think-03",
        "rust",
        "think",
        "Fix Ordering::Relaxed visibility race in ring-buffer publish",
        "Analyze inside `<think>...</think>` why publishing `tail.store(next, Ordering::Relaxed)` allows a consumer on Apple Silicon ARM64 to observe stale uninitialized slot memory, and fix the `Release`/`Acquire` happens-before pair.",
    ),
    _make_prompt(
        "rs-think-04",
        "rust",
        "think",
        "Ensure Pin<&mut Self> soundness for self-referential state",
        "Reason inside `<think>...</think>` about why moving a struct after taking an internal pointer causes UB unless marked `!Unpin` via `PhantomPinned`, and demonstrate safe index-based state machine design avoiding raw self-pointers.",
    ),
    _make_prompt(
        "rs-think-05",
        "rust",
        "think",
        "Explain MutexGuard across .await and Send bound error",
        "Think inside `<think>...</think>` about why holding `std::sync::MutexGuard` across an `.await` point makes an async future `!Send` and risks thread deadlock, then rewrite the critical section with scoped cloning before `.await`.",
    ),
    # --- C++ (10: 5 direct + 5 think) ---
    _make_prompt(
        "cpp-direct-01",
        "cpp",
        "direct",
        "C++20 concept-constrained RAII ring span",
        "Write a C++20 class template `template <std::copy_constructible T> class RingSpan` backed by `std::span<T>` with explicit `push_back`, `pop_front`, and `constexpr` capacity checks, free of raw `new`/`delete`.",
    ),
    _make_prompt(
        "cpp-direct-02",
        "cpp",
        "direct",
        "Consteval CRC-32 lookup table and FNV-1a compile-time hash",
        "Write C++20 `consteval` generators for a 256-entry IEEE CRC-32 table `std::array<uint32_t, 256>` and a `consteval uint64_t fnv1a_64(std::string_view)` hash usable inside `static_assert` and `switch`.",
    ),
    _make_prompt(
        "cpp-direct-03",
        "cpp",
        "direct",
        "Zero-copy std::span little-endian binary reader",
        "Implement a C++20 `SpanReader` over `std::span<const std::byte>` using `std::bit_cast` and `std::endian` to safely read `uint16_t`, `uint32_t`, and `uint64_t` values without unaligned UB or strict-aliasing violations.",
    ),
    _make_prompt(
        "cpp-direct-04",
        "cpp",
        "direct",
        "Cache-line-aligned lock-free SPSC queue",
        "Write a C++20 `template <typename T, size_t N> requires (std::has_single_bit(N)) class SpscRing` with `alignas(64)` separated atomic head/tail indices and `std::memory_order_acquire`/`release` operations.",
    ),
    _make_prompt(
        "cpp-direct-05",
        "cpp",
        "direct",
        "Move-only POSIX file descriptor wrapper with noexcept swap",
        "Implement a C++20 RAII `UniqueFd` wrapper managing a POSIX file descriptor with deleted copy operations, `noexcept` move constructor/assignment, `reset()`, and `release()`.",
    ),
    _make_prompt(
        "cpp-think-01",
        "cpp",
        "think",
        "Diagnose dangling std::string_view from temporary range",
        "Reason inside `<think>...</think>` about why returning `std::string_view` bound to a temporary `std::string` or `std::views::transform` rvalue causes use-after-free, and fix the lifetime signature cleanly.",
    ),
    _make_prompt(
        "cpp-think-02",
        "cpp",
        "think",
        "Fix strict-aliasing UB in float bit-punning with bit_cast",
        "Analyze inside `<think>...</think>` why `*reinterpret_cast<const uint32_t*>(&f)` violates C++ strict aliasing under `-O2`, then rewrite IEEE-754 bf16/fp16 conversion using `std::bit_cast` and `std::memcpy`.",
    ),
    _make_prompt(
        "cpp-think-03",
        "cpp",
        "think",
        "Resolve C++20 concept subsumption ambiguity",
        "Think carefully inside `<think>...</think>` about why two constrained function overloads using raw boolean expressions `requires (is_integral_v<T> && sizeof(T) == 4)` fail partial ordering subsumption, and fix them using named `concept` composition.",
    ),
    _make_prompt(
        "cpp-think-04",
        "cpp",
        "think",
        "Audit false sharing and acquire-release ordering on ARM64",
        "Reason inside `<think>...</think>` about how sharing one 64-byte Apple Silicon cache line between producer `tail_` and consumer `head_` degrades throughput and why `relaxed` breaks data visibility, then write the corrected layout.",
    ),
    _make_prompt(
        "cpp-think-05",
        "cpp",
        "think",
        "Explain missing noexcept on move constructor forcing copy",
        "Think inside `<think>...</think>` about why `std::vector::resize` falls back to copying instead of moving elements when the user move constructor lacks `noexcept`, and fix the class with `noexcept(std::is_nothrow_move_constructible_v<...>)`.",
    ),
    # --- Go (10: 5 direct + 5 think) ---
    _make_prompt(
        "go-direct-01",
        "go",
        "direct",
        "Bounded worker pool with context cancellation and ordered output",
        "Write a generic Go function `ParallelMap[T, R any](ctx context.Context, items []T, workers int, fn func(context.Context, T) (R, error)) ([]R, error)` that limits concurrency to `workers`, cancels remaining workers on first error, and preserves input slice order.",
    ),
    _make_prompt(
        "go-direct-02",
        "go",
        "direct",
        "Fan-out fan-in streaming pipeline with clean close ownership",
        "Implement a Go pipeline `MergeSorted[T cmp.Ordered](ctx context.Context, chans ...<-chan T) <-chan T` (or fan-in multiplexer with `select` on `ctx.Done()`) that closes the output channel exactly once when all inputs drain or context cancels.",
    ),
    _make_prompt(
        "go-direct-03",
        "go",
        "direct",
        "Singleflight request coalescer using Mutex and wait channel",
        "Write a generic `Group[K comparable, V any]` in Go stdlib that deduplicates concurrent `Do(key K, fn func() (V, error))` calls for the same key so only one caller executes `fn` while waiters block on a shared done channel.",
    ),
    _make_prompt(
        "go-direct-04",
        "go",
        "direct",
        "Timer-leak-free token-bucket rate limiter with context wait",
        "Implement a thread-safe `Limiter` in Go supporting `Wait(ctx context.Context) error` using `time.NewTimer` with explicit `Stop()` and channel drain on cancellation so aborted waits never leak timers.",
    ),
    _make_prompt(
        "go-direct-05",
        "go",
        "direct",
        "sync.Pool backed binary length-prefixed frame codec",
        "Write a Go frame writer/reader using `sync.Pool` for `*bytes.Buffer` scratch buffers, resetting capacity caps before returning buffers to the pool so oversized spikes don't pin heap memory permanently.",
    ),
    _make_prompt(
        "go-think-01",
        "go",
        "think",
        "Diagnose goroutine leak on early return with unbuffered chan",
        "Reason inside `<think>...</think>` about why returning early from a `select` on `ctx.Done()` leaves sender goroutines blocked forever on an unbuffered `errCh <- err`, and fix it using buffered channels plus `ctx.Done()` select guards.",
    ),
    _make_prompt(
        "go-think-02",
        "go",
        "think",
        "Audit slice backing-array data race across concurrent appends",
        "Analyze inside `<think>...</think>` why passing a subslice with spare capacity `base[:k]` to multiple goroutines calling `append` causes a silent data race, and fix it using full slice expressions `base[:k:k]`.",
    ),
    _make_prompt(
        "go-think-03",
        "go",
        "think",
        "Fix closed-channel busy-spin 100% CPU bug in select loop",
        "Think carefully inside `<think>...</think>` about why reading a closed channel in a `for { select { case v, ok := <-ch: ... } }` loop without setting `ch = nil` spins at 100% CPU, and show the nil-channel disabling pattern.",
    ),
    _make_prompt(
        "go-think-04",
        "go",
        "think",
        "Diagnose WaitGroup.Add race inside spawned goroutine",
        "Reason inside `<think>...</think>` about why calling `wg.Add(1)` inside `go func() { wg.Add(1); defer wg.Done() ... }()` races with `wg.Wait()`, and fix it along with proper `defer cancel()` ordering.",
    ),
    _make_prompt(
        "go-think-05",
        "go",
        "think",
        "Design deadlock-free lock ordering for atomic shard transfer",
        "Think inside `<think>...</think>` about AB-BA mutex deadlocks when transferring balance or cache entries between two `Shard` structs concurrently, and implement canonical ID-ordered lock acquisition in Go.",
    ),
    # --- Zig (10: 5 direct + 5 think) ---
    _make_prompt(
        "zig-direct-01",
        "zig",
        "direct",
        "Comptime generic bounded stack with explicit error set",
        "Write a Zig 0.17 generic type `pub fn BoundedStack(comptime T: type, comptime cap: usize) type` with explicit `error{ Overflow, Underflow }`, `push`, `pop`, `peek`, and `len` methods without heap allocation.",
    ),
    _make_prompt(
        "zig-direct-02",
        "zig",
        "direct",
        "SIMD @Vector(8, f32) dot product with scalar tail",
        "Implement `pub fn dotF32(a: []const f32, b: []const f32) f32` in Zig 0.17 using `@Vector(8, f32)` `@mulAdd` accumulation with `@reduce(.Add, acc)` and a clean scalar tail loop after `std.debug.assert(a.len == b.len)`.",
    ),
    _make_prompt(
        "zig-direct-03",
        "zig",
        "direct",
        "Page-aligned 16 KiB buffer pair with errdefer rollback",
        "Write a Zig 0.17 struct `AlignedWorkspace` allocating two `16384`-byte page-aligned buffers via `allocator.alignedAlloc(u8, .fromByteUnits(16384), ...)` using `errdefer` so partial allocation failure never leaks memory.",
    ),
    _make_prompt(
        "zig-direct-04",
        "zig",
        "direct",
        "Tagged union bytecode dispatcher using inline else",
        "Implement a small Zig 0.17 stack VM over `const Op = union(enum) { push: i64, add, sub, mul, dup };` using comptime-checked `switch` / `inline` dispatch returning `error{ StackUnderflow, StackOverflow }!i64`.",
    ),
    _make_prompt(
        "zig-direct-05",
        "zig",
        "direct",
        "Zero-allocation CSV field tokenizer with explicit ParseError",
        "Write a Zig 0.17 streaming CSV line iterator `FieldIter` returning `[]const u8` slices over an input line without allocating, propagating `error{ UnterminatedQuote }` cleanly on malformed quoted fields.",
    ),
    _make_prompt(
        "zig-think-01",
        "zig",
        "think",
        "Diagnose dangling pointer to stack array slice in Zig",
        "Reason inside `<think>...</think>` about why returning a `[]const u8` slice backed by a local stack array `var buf: [64]u8 = undefined;` from a Zig helper function produces undefined garbage, and fix it via caller-provided buffer or `std.ArrayList`.",
    ),
    _make_prompt(
        "zig-think-02",
        "zig",
        "think",
        "Audit errdefer LIFO order on multi-resource init failure",
        "Think carefully inside `<think>...</think>` about `errdefer` LIFO execution order when step 3 fails after opening a file descriptor and mapping aligned buffers in Zig 0.17, and write a leak-free `init`/`deinit` pair.",
    ),
    _make_prompt(
        "zig-think-03",
        "zig",
        "think",
        "Fix @alignCast panic on unaligned byte slice reinterpret",
        "Analyze inside `<think>...</think>` why `@as([*]const u32, @ptrCast(@alignCast(bytes.ptr)))` panics in `ReleaseSafe` when `bytes` comes from an unaligned network frame, and fix it with `std.mem.readInt(u32, ..., .little)`.",
    ),
    _make_prompt(
        "zig-think-04",
        "zig",
        "think",
        "Tame comptime eval branch quota in unrolled kernel",
        "Reason inside `<think>...</think>` about why an overly large `inline for` loop over 1024 elements hits Zig's `eval_branch_quota` and bloats instruction cache, and show how `comptime` chunking (`tile = 8`) balances performance and compile time.",
    ),
    _make_prompt(
        "zig-think-05",
        "zig",
        "think",
        "Eliminate catch {} error swallowing in tensor loader",
        "Think inside `<think>...</think>` about why `catch {}` hides alignment, EOF, and CRC corruption bugs in bare-metal loaders, and refactor a header parser to return a descriptive Zig error union with `std.debug.assert` invariants.",
    ),
    # --- SQL (10: 5 direct + 5 think) ---
    _make_prompt(
        "sql-direct-01",
        "sql",
        "direct",
        "Gaps-and-islands session grouping with ROW_NUMBER",
        "Given SQLite table `events(user_id TEXT, seq INTEGER, state TEXT)`, write a SQL query using `ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY seq)` minus `ROW_NUMBER() OVER (PARTITION BY user_id, state ORDER BY seq)` to collapse consecutive identical-state runs into `(user_id, state, start_seq, end_seq, run_len)`.",
    ),
    _make_prompt(
        "sql-direct-02",
        "sql",
        "direct",
        "Hierarchical tree aggregation using WITH RECURSIVE",
        "Given `org(id INTEGER PRIMARY KEY, parent_id INTEGER, name TEXT, budget REAL)`, write a SQLite `WITH RECURSIVE` CTE returning each node's `depth`, root-to-leaf `path`, and total subtree budget rolled up from descendants.",
    ),
    _make_prompt(
        "sql-direct-03",
        "sql",
        "direct",
        "Rolling 3-row moving sum and dense rank per partition",
        "Given `metrics(svc TEXT, day INTEGER, latency_ms INTEGER)`, write a SQLite query computing each row's 3-day rolling sum via `SUM(latency_ms) OVER (PARTITION BY svc ORDER BY day ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)` and per-service `DENSE_RANK()` by latency.",
    ),
    _make_prompt(
        "sql-direct-04",
        "sql",
        "direct",
        "Latest record deduplication with deterministic tie-breaking",
        "Given `snapshots(tenant_id TEXT, entity_id TEXT, updated_at INTEGER, rev INTEGER, payload TEXT)`, write a SQL query returning only the single latest row per `(tenant_id, entity_id)` ordered by `(updated_at DESC, rev DESC)` using `ROW_NUMBER()`.",
    ),
    _make_prompt(
        "sql-direct-05",
        "sql",
        "direct",
        "Cohort step-to-step latency using LAG window function",
        "Given `funnel(req_id TEXT, stage INTEGER, ts_ms INTEGER)`, write a SQL query using `LAG(ts_ms) OVER (PARTITION BY req_id ORDER BY stage)` to compute elapsed milliseconds between consecutive stages and aggregate `AVG`/`MAX` delta per stage.",
    ),
    _make_prompt(
        "sql-think-01",
        "sql",
        "think",
        "Diagnose RANGE vs ROWS window frame bug on duplicate keys",
        "Reason inside `<think>...</think>` about why omitting `ROWS BETWEEN` causes `SUM(amount) OVER (ORDER BY day)` to default to `RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW` and group peer ties together, then write the deterministic `ROWS` fix.",
    ),
    _make_prompt(
        "sql-think-02",
        "sql",
        "think",
        "Explain NOT IN NULL trap returning zero rows",
        "Analyze inside `<think>...</think>` about SQL three-valued logic (`TRUE`, `FALSE`, `UNKNOWN`) explaining why `WHERE id NOT IN (SELECT parent_id FROM items)` returns empty results if a single `parent_id` is `NULL`, and rewrite using `NOT EXISTS`.",
    ),
    _make_prompt(
        "sql-think-03",
        "sql",
        "think",
        "Design index-backed keyset pagination avoiding OFFSET scan",
        "Think carefully inside `<think>...</think>` about why `LIMIT 50 OFFSET 100000` degrades linearly, and design a composite covering index `(tenant_id, created_at DESC, id DESC)` plus tuple comparison `(created_at, id) < (?, ?)` keyset query.",
    ),
    _make_prompt(
        "sql-think-04",
        "sql",
        "think",
        "Fix LEFT JOIN predicate in WHERE turning into INNER JOIN",
        "Reason inside `<think>...</think>` about why filtering `RIGHT_TABLE.status = 'active'` inside `WHERE` discards unmatched `NULL` outer-join rows, and show the corrected query moving the filter into the `LEFT JOIN ... ON` clause.",
    ),
    _make_prompt(
        "sql-think-05",
        "sql",
        "think",
        "Prevent infinite recursion cycle in WITH RECURSIVE graph query",
        "Analyze inside `<think>...</think>` how cyclic `edges(src, dst)` cause `WITH RECURSIVE` to hang or hit recursion limits, and write a SQLite query maintaining a comma-delimited `,node,` path string with `instr(path, ',' || dst || ',') = 0`.",
    ),
    # --- Shell (10: 5 direct + 5 think) ---
    _make_prompt(
        "sh-direct-01",
        "shell",
        "direct",
        "Deterministic zsh CSV request-latency aggregator",
        "Write a `/bin/zsh` script with `emulate -L zsh` and `LC_ALL=C` that reads `service,status,latency_ms` lines, counts HTTP 200 responses and sums latency per service using associative arrays, and prints `service,ok_count,total_ms` sorted by service.",
    ),
    _make_prompt(
        "sh-direct-02",
        "shell",
        "direct",
        "Atomic temp-file config writer with signal trap cleanup",
        "Write a POSIX/zsh shell function `atomic_write_file target_path` reading stdin into `mktemp` in the destination directory, setting `trap` on `EXIT INT TERM` to remove orphan temp files, and committing with `mv -f`.",
    ),
    _make_prompt(
        "sh-direct-03",
        "shell",
        "direct",
        "Safe getopts CLI wrapper passing array arguments without eval",
        "Write a `/bin/zsh` wrapper script parsing `-m <model>`, `-n <tokens>`, and repeated `-D <k=v>` options via `getopts` into a zsh array `extra_args` and invoking the target command directly via `\"${extra_args[@]}\"` without `eval`.",
    ),
    _make_prompt(
        "sh-direct-04",
        "shell",
        "direct",
        "awk + LC_ALL=C sort p95 latency summary from structured logs",
        "Write a POSIX shell pipeline using `awk` and `LC_ALL=C sort -n` that extracts `dur_ms=<num>` values from access logs, computes total count, min, p50, p95, and max deterministically without external tools.",
    ),
    _make_prompt(
        "sh-direct-05",
        "shell",
        "direct",
        "Null-delimited find + while read handler for weird filenames",
        "Write a `/bin/zsh` script safely processing `.amf` files whose paths contain spaces, tabs, or newlines using `find ... -print0 | while IFS= read -r -d '' path; do ... done` and checksum verification.",
    ),
    _make_prompt(
        "sh-think-01",
        "shell",
        "think",
        "Contrast zsh vs POSIX sh word-splitting and SH_WORD_SPLIT",
        "Reason inside `<think>...</think>` about why `args=\"-a -b\"; cmd $args` behaves differently between `zsh` (no word splitting by default) and POSIX `sh`/`bash`, then rewrite the script safely using arrays and `emulate -L zsh`.",
    ),
    _make_prompt(
        "sh-think-02",
        "shell",
        "think",
        "Diagnose lost variable mutation in piped subshell while loop",
        "Analyze inside `<think>...</think>` why `cat file | while read -r line; do total=$((total + 1)); done; echo $total` prints `0` in POSIX `sh`/`bash`, and fix it using process substitution or input redirection `< file`.",
    ),
    _make_prompt(
        "sh-think-03",
        "shell",
        "think",
        "Audit eval command injection and replace with array dispatch",
        "Think carefully inside `<think>...</think>` about how `eval \"cmd $user_input\"` allows arbitrary shell injection via `;` or `$()`, then show the hardened array + `printf`/`print -r --` refactor.",
    ),
    _make_prompt(
        "sh-think-04",
        "shell",
        "think",
        "Handle grep exit code 1 cleanly under set -euo pipefail",
        "Reason inside `<think>...</think>` about why `set -euo pipefail` aborts scripts when `grep -c` finds zero matching lines (exit status 1 vs error status 2), and write a helper distinguishing no-match from I/O errors.",
    ),
    _make_prompt(
        "sh-think-05",
        "shell",
        "think",
        "Explain locale collation differences and LC_ALL=C determinism",
        "Think inside `<think>...</think>` about how `en_US.UTF-8` collation folds punctuation and case differently from byte-wise ASCII sorting, breaking reproducible manifests, and show how scoping `LC_ALL=C` restores determinism.",
    ),
    # --- Metal Shading Language (10: 5 direct + 5 think) ---
    _make_prompt(
        "metal-direct-01",
        "metal",
        "direct",
        "Metal 4 simdgroup_float8x8 tiled GEMM kernel",
        "Write a Metal 4 (`-std=metal4.0`) compute kernel using `simdgroup_float8x8`, `simdgroup_load`, `simdgroup_multiply_accumulate`, and `simdgroup_store` over `threadgroup float` `16x16` shared tiles with `threadgroup_barrier(mem_flags::mem_threadgroup)`.",
    ),
    _make_prompt(
        "metal-direct-02",
        "metal",
        "direct",
        "Bank-conflict-padded threadgroup parallel reduction kernel",
        "Write a Metal 4 compute kernel reducing an input `device const float*` buffer to per-threadgroup sums using `threadgroup float scratch[256 + 8]`, `simd_sum`, and `threadgroup_barrier(mem_flags::mem_threadgroup)` with zero compiler warnings.",
    ),
    _make_prompt(
        "metal-direct-03",
        "metal",
        "direct",
        "Vectorized Q4 affine group=64 dequant dot-product kernel",
        "Write a Metal 4 kernel `q4_g64_gemv` unpacking 4-bit quantized weights (`uchar`), applying per-group `half` scale and bias (`w = q * scale + bias`), multiplying against `half4` activations, and reducing lanes with `simd_sum` into a `float` accumulator.",
    ),
    _make_prompt(
        "metal-direct-04",
        "metal",
        "direct",
        "Two-pass numerically stable softmax using simd_max and simd_sum",
        "Write a Metal 4 row-wise softmax compute kernel over `device const half*` using `float` accumulators, `simd_max` across the SIMD group, `threadgroup` cross-warp reduction, `exp(x - max_val)`, and `simd_sum` normalization.",
    ),
    _make_prompt(
        "metal-direct-05",
        "metal",
        "direct",
        "Fused RMSNorm + SwiGLU gate*up activation kernel",
        "Write a Metal 4 compute kernel computing per-row RMSNorm in `float` (`rsqrt(mean_sq + eps)`), multiplying normalized activations by `weight`, and emitting `silu(gate) * up` using `fma`.",
    ),
    _make_prompt(
        "metal-think-01",
        "metal",
        "think",
        "Diagnose missing threadgroup_barrier race in tiled kernel",
        "Reason inside `<think>...</think>` about why threads in different SIMD groups reading `threadgroup` shared tiles before a `threadgroup_barrier(mem_flags::mem_threadgroup)` observe torn zeroed/stale elements on Apple GPU, then show the synchronized kernel.",
    ),
    _make_prompt(
        "metal-think-02",
        "metal",
        "think",
        "Fix barrier deadlock inside divergent if (tid < N) branch",
        "Analyze inside `<think>...</think>` why placing `threadgroup_barrier(mem_flags::mem_threadgroup)` inside `if (tid < valid_len)` hangs the GPU command buffer when tail threads diverge, and rewrite with predicated loads and uniform barrier execution.",
    ),
    _make_prompt(
        "metal-think-03",
        "metal",
        "think",
        "Audit simdgroup_matrix threadgroup alignment and stride rules",
        "Think carefully inside `<think>...</think>` about `simdgroup_load`/`simdgroup_store` element stride requirements and `threadgroup` 16-byte alignment constraints on Apple Silicon, and provide a properly padded `stride = K_TILE + 8` kernel.",
    ),
    _make_prompt(
        "metal-think-04",
        "metal",
        "think",
        "Prevent half overflow in RMSNorm sum-of-squares reduction",
        "Reason inside `<think>...</think>` about why accumulating `x * x` across `hidden_size = 4096` in `half` saturates above `65504.0` to `inf` -> `NaN` in `rsqrt`, and rewrite the reduction in `float` before casting back to `half`.",
    ),
    _make_prompt(
        "metal-think-05",
        "metal",
        "think",
        "Design coalesced memory layout for M=1 skinny decode GEMV",
        "Think inside `<think>...</think>` about why assigning one thread per output row with strided `K` reads destroys Apple GPU cache-line coalescing in `M=1` decode, and design a SIMD-group-per-row contiguous `K`-innermost GEMV kernel.",
    ),
)

assert len(CALIBRATION_CORPUS) == 90, f"expected 90 prompts, got {len(CALIBRATION_CORPUS)}"


def _normalize_language_filter(languages: Sequence[str] | None) -> tuple[str, ...] | None:
    if languages is None:
        return None
    out: list[str] = []
    for raw in languages:
        for part in str(raw).split(","):
            lang = part.strip().lower()
            if not lang:
                continue
            if lang not in CALIB_LANGUAGES:
                raise ValueError(
                    f"unknown language {lang!r}; expected one of {CALIB_LANGUAGES}"
                )
            if lang not in out:
                out.append(lang)
    if not out:
        raise ValueError("languages filter must not be empty when specified")
    return tuple(out)


def get_calibration_corpus(
    *,
    languages: Sequence[str] | None = None,
    mode: str | None = None,
    limit: int | None = None,
) -> tuple[CalibrationPrompt, ...]:
    """Return filtered deterministic multi-language coding calibration prompts."""
    allowed_langs = _normalize_language_filter(languages)
    if mode is not None and mode not in ("direct", "think"):
        raise ValueError(f"mode must be 'direct' or 'think', got {mode!r}")
    if limit is not None and limit < 0:
        raise ValueError(f"limit must be non-negative, got {limit}")

    items = [
        p
        for p in CALIBRATION_CORPUS
        if (allowed_langs is None or p.language in allowed_langs)
        and (mode is None or p.mode == mode)
    ]
    if limit is not None:
        items = items[:limit]
    return tuple(items)


def export_calibration_corpus_jsonl(
    output_path: pathlib.Path,
    *,
    corpus: Sequence[CalibrationPrompt] = CALIBRATION_CORPUS,
    max_prompts: int | None = None,
    languages: Sequence[str] | None = None,
    mode: str | None = None,
    limit: int | None = None,
) -> int:
    """Write the versioned multi-language coding calibration corpus as JSONL atomically.

    Writes one JSON object per line (`prompt_id`, `language`, `mode`, `title`,
    `prompt`, `corpus_version`) so `aminfer collect-imatrix --corpus-jsonl
    <path.jsonl>` can consume the `w31-multilang-v1` corpus directly. Returns
    the number of prompts written.
    """
    prompts: tuple[CalibrationPrompt, ...] = tuple(corpus)
    if languages is not None:
        allowed = _normalize_language_filter(languages)
        assert allowed is not None
        prompts = tuple(p for p in prompts if p.language in allowed)
    if mode is not None:
        if mode not in ("direct", "think"):
            raise ValueError(f"mode must be 'direct' or 'think', got {mode!r}")
        prompts = tuple(p for p in prompts if p.mode == mode)
    cap = max_prompts if max_prompts is not None else limit
    if cap is not None:
        if cap < 0:
            raise ValueError(f"max_prompts must be non-negative, got {cap}")
        prompts = prompts[:cap]
    out = pathlib.Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.name + ".partial")
    lines = [json.dumps(p.to_dict(), ensure_ascii=False) for p in prompts]
    payload = ("\n".join(lines) + "\n") if lines else ""
    try:
        partial.write_text(payload, encoding="utf-8")
        os.replace(partial, out)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    return len(prompts)


def collect_router_traces(
    aminfer_bin: pathlib.Path,
    model_path: pathlib.Path,
    output_trace_path: pathlib.Path,
    *,
    heat_output_path: pathlib.Path | None = None,
    config_path: pathlib.Path | None = None,
    tokenizer_path: pathlib.Path | None = None,
    languages: Sequence[str] | None = None,
    mode: str | None = None,
    limit: int | None = None,
    prompts: Sequence[CalibrationPrompt] | None = None,
    max_tokens: int = 32,
    temperature: float = 0.0,
    seed: int | None = None,
    loop_cd: bool = False,
    max_loops: int | None = None,
    extra_decode_args: Sequence[str] = (),
    cold_experts_per_layer: int | None = None,
    wired_budget_mib: float | None = None,
    top_k: int | None = None,
    model_id: str | None = None,
    group_size: int = 64,
    timeout_s: float = 120.0,
) -> ExpertHeatProfile:
    """Run `aminfer decode --dump-router-trace` across prompts and compute `ExpertHeatProfile`."""
    bin_path = pathlib.Path(aminfer_bin)
    mdl_path = pathlib.Path(model_path)
    out_trace = pathlib.Path(output_trace_path)
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")
    if timeout_s <= 0.0:
        raise ValueError(f"timeout_s must be positive, got {timeout_s}")

    selected_prompts = (
        tuple(prompts)
        if prompts is not None
        else get_calibration_corpus(languages=languages, mode=mode, limit=limit)
    )
    if not selected_prompts:
        raise ValueError("no calibration prompts selected for collect_router_traces")

    out_trace.parent.mkdir(parents=True, exist_ok=True)
    partial_trace = out_trace.with_name(out_trace.name + ".partial")
    tagged_lines: list[str] = []

    with tempfile.TemporaryDirectory(prefix="aminfer_w31_trace_") as tmp_dir:
        tmp_root = pathlib.Path(tmp_dir)
        for idx, item in enumerate(selected_prompts):
            step_trace = tmp_root / f"trace_{idx:03d}_{item.prompt_id}.jsonl"
            cmd = [
                str(bin_path),
                "decode",
                "-m",
                str(mdl_path),
                "--prompt",
                item.prompt,
                "--max-tokens",
                str(max_tokens),
                "--temperature",
                str(temperature),
                "--dump-router-trace",
                str(step_trace),
            ]
            if config_path is not None:
                cmd.extend(["--config", str(config_path)])
            if tokenizer_path is not None:
                cmd.extend(["--tokenizer", str(tokenizer_path)])
            if seed is not None:
                cmd.extend(["--seed", str(seed)])
            if loop_cd:
                cmd.append("--loop-cd")
            if max_loops is not None:
                cmd.extend(["--max-loops", str(max_loops)])
            cmd.extend(str(a) for a in extra_decode_args)

            proc = subprocess.run(
                cmd,
                shell=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout_s,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"aminfer decode --dump-router-trace failed for {item.prompt_id} "
                    f"(exit {proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
                )
            if not step_trace.is_file():
                raise RuntimeError(
                    f"aminfer decode did not create router trace file {step_trace} for {item.prompt_id}"
                )
            for raw_line in step_trace.read_text(encoding="utf-8").splitlines():
                stripped = raw_line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                if not isinstance(rec, dict):
                    raise ValueError(f"malformed router trace record in {step_trace}: {stripped!r}")
                rec["language"] = item.language
                rec["prompt_id"] = item.prompt_id
                rec["mode"] = item.mode
                rec["corpus_version"] = item.corpus_version
                tagged_lines.append(json.dumps(rec, ensure_ascii=False))

    if not tagged_lines:
        raise RuntimeError(
            f"aminfer decode emitted 0 router trace records across {len(selected_prompts)} prompt(s)"
        )

    try:
        partial_trace.write_text("\n".join(tagged_lines) + "\n", encoding="utf-8")
        os.replace(partial_trace, out_trace)
    except BaseException:
        partial_trace.unlink(missing_ok=True)
        raise

    profile = compute_expert_heat(
        mdl_path,
        calibration_jsonl=out_trace,
        top_k=top_k,
        cold_experts_per_layer=cold_experts_per_layer,
        wired_budget_mib=wired_budget_mib,
        model_id=model_id,
        group_size=group_size,
    )
    if heat_output_path is not None:
        write_heat_profile(profile, heat_output_path)
    return profile


# ---------------------------------------------------------------------------
# Multi-Language Executable Compile-and-Run Coding Suite + T=0.6 expr_eval
# ---------------------------------------------------------------------------


def strip_thinking_blocks(text: str) -> str:
    """Remove `<think>...</think>` reasoning spans (including pre-filled `...</think>`)."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    if "</think>" in cleaned.lower():
        m = re.search(r"</think>", cleaned, flags=re.IGNORECASE)
        if m is not None:
            cleaned = cleaned[m.end() :]
    return cleaned.strip()


_TRAILING_EOS_RE = re.compile(
    r"(?:\s*(?:<\|endoftext\|>|<\|im_end\|>|<\|eot_id\|>|<｜end▁of▁sentence｜>))+\s*$",
    flags=re.DOTALL,
)


def extract_code_block(text: str, language: str) -> str:
    """Extract code for `language` after stripping `<think>...</think>` blocks and trailing EOS markers."""
    cleaned = _TRAILING_EOS_RE.sub("", strip_thinking_blocks(text)).strip()
    aliases = _LANG_ALIASES.get(language.lower(), (language.lower(),))
    fenced = list(
        re.finditer(
            r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```",
            cleaned,
            flags=re.DOTALL,
        )
    )
    if fenced:
        lang_matches = [
            _TRAILING_EOS_RE.sub("", m.group(2)).strip()
            for m in fenced
            if m.group(1).strip().lower() in aliases
        ]
        if lang_matches:
            return lang_matches[-1]
        return _TRAILING_EOS_RE.sub("", fenced[-1].group(2)).strip()
    return cleaned


def parse_vm_stat_swapouts() -> int | None:
    """Query macOS `vm_stat` and return cumulative `Swapouts` page count if available."""
    try:
        proc = subprocess.run(
            ["vm_stat"],
            shell=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=5.0,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    m = re.search(r"Swapouts:\s+(\d+)\.", proc.stdout)
    return int(m.group(1)) if m is not None else None


def parse_decode_stdout(stdout: str) -> tuple[str, int | None]:
    """Extract `(decoded_text, decode_swapouts_delta)` from `aminfer decode` stdout."""
    swapouts_delta: int | None = None
    m_sw = re.search(r"^decode\.swapouts_delta\s+(\d+)\s*$", stdout, flags=re.MULTILINE)
    if m_sw is not None:
        swapouts_delta = int(m_sw.group(1))

    m_txt = re.search(r"^decode\.text\s{22}(.*)$", stdout, flags=re.MULTILINE | re.DOTALL)
    if m_txt is not None:
        return m_txt.group(1).rstrip("\n"), swapouts_delta
    m_txt_loose = re.search(r"^decode\.text\s+(.*)$", stdout, flags=re.MULTILINE | re.DOTALL)
    if m_txt_loose is not None:
        return m_txt_loose.group(1).rstrip("\n"), swapouts_delta
    return stdout.strip(), swapouts_delta


@dataclass(frozen=True)
class CodingEvalTask:
    task_id: str
    language: str
    mode: str
    temperature: float
    seed: int | None
    prompt: str
    reference_solution: str

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "language": self.language,
            "mode": self.mode,
            "temperature": self.temperature,
            "seed": self.seed,
            "prompt": self.prompt,
        }


@dataclass(frozen=True)
class CodingTaskResult:
    task_id: str
    language: str
    mode: str
    temperature: float
    seed: int | None
    passed: bool
    elapsed_s: float
    swapouts_delta: int | None
    error: str | None = None
    stdout: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "task_id": self.task_id,
            "language": self.language,
            "mode": self.mode,
            "temperature": self.temperature,
            "seed": self.seed,
            "passed": self.passed,
            "elapsed_s": round(self.elapsed_s, 4),
            "swapouts_delta": self.swapouts_delta,
            "error": self.error,
            "stdout": self.stdout,
        }


@dataclass(frozen=True)
class CodingSuiteReport:
    corpus_version: str
    mode: str
    total_tasks: int
    passed_tasks: int
    failed_tasks: int
    all_passed: bool
    swapouts_delta: int
    no_swap_passed: bool
    elapsed_s: float
    results: tuple[CodingTaskResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "corpus_version": self.corpus_version,
            "mode": self.mode,
            "total_tasks": self.total_tasks,
            "passed_tasks": self.passed_tasks,
            "failed_tasks": self.failed_tasks,
            "all_passed": self.all_passed,
            "swapouts_delta": self.swapouts_delta,
            "no_swap_passed": self.no_swap_passed,
            "elapsed_s": round(self.elapsed_s, 4),
            "results": [r.to_dict() for r in self.results],
        }


MULTILANG_EVAL_TASKS: tuple[CodingEvalTask, ...] = (
    CodingEvalTask(
        task_id="py_merge_intervals",
        language="python",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that sorts and merges overlapping or touching closed integer intervals `[a, b]` (for example "
            "`[(1, 3), (3, 5)] -> [(1, 5)]`). Return only the Python code."
        ),
        reference_solution=(
            "def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:\n"
            "    if not intervals:\n"
            "        return []\n"
            "    ordered = sorted(intervals, key=lambda item: (item[0], item[1]))\n"
            "    merged: list[tuple[int, int]] = [ordered[0]]\n"
            "    for start, end in ordered[1:]:\n"
            "        prev_start, prev_end = merged[-1]\n"
            "        if start <= prev_end:\n"
            "            merged[-1] = (prev_start, max(prev_end, end))\n"
            "        else:\n"
            "            merged.append((start, end))\n"
            "    return merged\n"
        ),
    ),
    CodingEvalTask(
        task_id="ts_topo_sort",
        language="typescript",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write a TypeScript module exporting `export function topoSort(numNodes: number, edges: Array<[number, number]>): number[] | null` "
            "that returns the lexicographically smallest valid topological ordering of `0..numNodes-1` (where edge `[u, v]` means `u` precedes `v`), "
            "or `null` if a cycle exists. Return only TypeScript code."
        ),
        reference_solution=(
            "export function topoSort(numNodes: number, edges: Array<[number, number]>): number[] | null {\n"
            "  const adj: number[][] = Array.from({ length: numNodes }, () => []);\n"
            "  const indeg = new Int32Array(numNodes);\n"
            "  for (const [u, v] of edges) {\n"
            "    adj[u].push(v);\n"
            "    indeg[v] += 1;\n"
            "  }\n"
            "  const ready: number[] = [];\n"
            "  for (let i = 0; i < numNodes; i += 1) {\n"
            "    if (indeg[i] === 0) ready.push(i);\n"
            "  }\n"
            "  const out: number[] = [];\n"
            "  while (ready.length > 0) {\n"
            "    ready.sort((a, b) => a - b);\n"
            "    const cur = ready.shift()!;\n"
            "    out.push(cur);\n"
            "    for (const nxt of adj[cur]) {\n"
            "      indeg[nxt] -= 1;\n"
            "      if (indeg[nxt] === 0) ready.push(nxt);\n"
            "    }\n"
            "  }\n"
            "  return out.length === numNodes ? out : null;\n"
            "}\n"
        ),
    ),
    CodingEvalTask(
        task_id="rs_byte_cursor",
        language="rust",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write Rust code (without crate attributes) defining `pub struct ByteCursor<'a> { buf: &'a [u8], pos: usize }` "
            "with `pub fn new(buf: &'a [u8]) -> Self`, `pub fn read_u16_le(&mut self) -> Option<u16>`, and "
            "`pub fn split_tail(&self) -> &'a [u8]` returning the unread tail slice tied to `'a`. Return only Rust code."
        ),
        reference_solution=(
            "pub struct ByteCursor<'a> {\n"
            "    buf: &'a [u8],\n"
            "    pos: usize,\n"
            "}\n\n"
            "impl<'a> ByteCursor<'a> {\n"
            "    pub fn new(buf: &'a [u8]) -> Self {\n"
            "        Self { buf, pos: 0 }\n"
            "    }\n\n"
            "    pub fn read_u16_le(&mut self) -> Option<u16> {\n"
            "        if self.pos + 2 > self.buf.len() {\n"
            "            return None;\n"
            "        }\n"
            "        let val = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);\n"
            "        self.pos += 2;\n"
            "        Some(val)\n"
            "    }\n\n"
            "    pub fn split_tail(&self) -> &'a [u8] {\n"
            "        &self.buf[self.pos..]\n"
            "    }\n"
            "}\n"
        ),
    ),
    CodingEvalTask(
        task_id="cpp_ring_span",
        language="cpp",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write C++20 header definitions (no `main()`) implementing a `std::integral`-constrained `constexpr` "
            "`template <std::integral T> constexpr T clamp_range(T v, T lo, T hi)` and a `RingSpan<T>` class over "
            "`std::span<T>` with `bool push(const T& v)`, `bool pop(T& out)`, and `size_t size() const`. Return only C++20 code."
        ),
        reference_solution=(
            "#include <concepts>\n"
            "#include <cstddef>\n"
            "#include <span>\n\n"
            "template <std::integral T>\n"
            "constexpr T clamp_range(T v, T lo, T hi) {\n"
            "    return v < lo ? lo : (v > hi ? hi : v);\n"
            "}\n\n"
            "template <typename T>\n"
            "class RingSpan {\n"
            "public:\n"
            "    explicit constexpr RingSpan(std::span<T> storage) : buf_(storage) {}\n\n"
            "    constexpr bool push(const T& v) {\n"
            "        if (count_ == buf_.size()) return false;\n"
            "        buf_[tail_] = v;\n"
            "        tail_ = (tail_ + 1) % buf_.size();\n"
            "        ++count_;\n"
            "        return true;\n"
            "    }\n\n"
            "    constexpr bool pop(T& out) {\n"
            "        if (count_ == 0) return false;\n"
            "        out = buf_[head_];\n"
            "        head_ = (head_ + 1) % buf_.size();\n"
            "        --count_;\n"
            "        return true;\n"
            "    }\n\n"
            "    constexpr std::size_t size() const noexcept { return count_; }\n\n"
            "private:\n"
            "    std::span<T> buf_;\n"
            "    std::size_t head_ = 0;\n"
            "    std::size_t tail_ = 0;\n"
            "    std::size_t count_ = 0;\n"
            "};\n"
        ),
    ),
    CodingEvalTask(
        task_id="go_worker_pool",
        language="go",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write a Go `package main` file (without `func main()`) implementing "
            "`func ParallelMap[T any, R any](ctx context.Context, items []T, workers int, fn func(context.Context, T) (R, error)) ([]R, error)` "
            "that runs at most `workers` goroutines, cancels on the first error, and returns results in input order. Return only Go code."
        ),
        reference_solution=(
            "package main\n\n"
            "import (\n"
            "    \"context\"\n"
            "    \"sync\"\n"
            ")\n\n"
            "func ParallelMap[T any, R any](ctx context.Context, items []T, workers int, fn func(context.Context, T) (R, error)) ([]R, error) {\n"
            "    out := make([]R, len(items))\n"
            "    if len(items) == 0 {\n"
            "        return out, nil\n"
            "    }\n"
            "    if workers <= 0 {\n"
            "        workers = 1\n"
            "    }\n"
            "    if workers > len(items) {\n"
            "        workers = len(items)\n"
            "    }\n"
            "    runCtx, cancel := context.WithCancel(ctx)\n"
            "    defer cancel()\n\n"
            "    jobs := make(chan int)\n"
            "    var errOnce sync.Once\n"
            "    var firstErr error\n"
            "    var wg sync.WaitGroup\n"
            "    for w := 0; w < workers; w++ {\n"
            "        wg.Add(1)\n"
            "        go func() {\n"
            "            defer wg.Done()\n"
            "            for idx := range jobs {\n"
            "                if runCtx.Err() != nil {\n"
            "                    return\n"
            "                }\n"
            "                res, err := fn(runCtx, items[idx])\n"
            "                if err != nil {\n"
            "                    errOnce.Do(func() {\n"
            "                        firstErr = err\n"
            "                        cancel()\n"
            "                    })\n"
            "                    return\n"
            "                }\n"
            "                out[idx] = res\n"
            "            }\n"
            "        }()\n"
            "    }\n"
            "sendLoop:\n"
            "    for i := range items {\n"
            "        select {\n"
            "        case <-runCtx.Done():\n"
            "            break sendLoop\n"
            "        case jobs <- i:\n"
            "        }\n"
            "    }\n"
            "    close(jobs)\n"
            "    wg.Wait()\n"
            "    if firstErr != nil {\n"
            "        return nil, firstErr\n"
            "    }\n"
            "    if err := ctx.Err(); err != nil {\n"
            "        return nil, err\n"
            "    }\n"
            "    return out, nil\n"
            "}\n"
        ),
    ),
    CodingEvalTask(
        task_id="zig_comptime_stack",
        language="zig",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write a Zig 0.17 file implementing `pub fn BoundedStack(comptime T: type, comptime cap: usize) type` "
            "returning a struct with `pub const Error = error{ Overflow, Underflow };`, `items: [cap]T = undefined`, "
            "`len: usize = 0`, `pub fn push(self: *Self, v: T) Error!void`, and `pub fn pop(self: *Self) Error!T`. Return only Zig code."
        ),
        reference_solution=(
            "pub fn BoundedStack(comptime T: type, comptime cap: usize) type {\n"
            "    return struct {\n"
            "        const Self = @This();\n"
            "        pub const Error = error{ Overflow, Underflow };\n\n"
            "        items: [cap]T = undefined,\n"
            "        len: usize = 0,\n\n"
            "        pub fn push(self: *Self, v: T) Error!void {\n"
            "            if (self.len >= cap) return error.Overflow;\n"
            "            self.items[self.len] = v;\n"
            "            self.len += 1;\n"
            "        }\n\n"
            "        pub fn pop(self: *Self) Error!T {\n"
            "            if (self.len == 0) return error.Underflow;\n"
            "            self.len -= 1;\n"
            "            return self.items[self.len];\n"
            "        }\n"
            "    };\n"
            "}\n"
        ),
    ),
    CodingEvalTask(
        task_id="sql_window_rollup",
        language="sql",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Given SQLite table `ledger(acct TEXT, seq INTEGER, amount INTEGER)`, write a single SQL `SELECT` query "
            "returning `(acct, seq, running_sum, rn)` where `running_sum` is the cumulative `SUM(amount)` per `acct` "
            "ordered by `seq` (`ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW`), `rn` is `ROW_NUMBER()` per `acct` "
            "ordered by `amount DESC, seq ASC`, and rows are ordered by `acct ASC, seq ASC`. Return only the SQL query."
        ),
        reference_solution=(
            "SELECT\n"
            "    acct,\n"
            "    seq,\n"
            "    SUM(amount) OVER (PARTITION BY acct ORDER BY seq ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS running_sum,\n"
            "    ROW_NUMBER() OVER (PARTITION BY acct ORDER BY amount DESC, seq ASC) AS rn\n"
            "FROM ledger\n"
            "ORDER BY acct ASC, seq ASC;\n"
        ),
    ),
    CodingEvalTask(
        task_id="shell_csv_agg",
        language="shell",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write a `/bin/zsh` script taking an input CSV path as `$1` with lines `service,status,latency_ms` (no header). "
            "For rows with `status == 200`, aggregate per-service `ok_count` and `total_latency_ms`, and print "
            "`service,ok_count,total_latency_ms` sorted lexicographically by `service`. Return only the zsh script."
        ),
        reference_solution=(
            "#!/bin/zsh\n"
            "emulate -L zsh\n"
            "set -euo pipefail\n"
            "export LC_ALL=C\n"
            "typeset -A counts\n"
            "typeset -A totals\n"
            "while IFS=, read -r svc status_code lat; do\n"
            "  [[ -z \"$svc\" ]] && continue\n"
            "  if [[ \"$status_code\" == \"200\" ]]; then\n"
            "    counts[$svc]=$(( ${counts[$svc]:-0} + 1 ))\n"
            "    totals[$svc]=$(( ${totals[$svc]:-0} + lat ))\n"
            "  fi\n"
            "done < \"$1\"\n"
            "for svc in ${(ko)counts}; do\n"
            "  print -r -- \"${svc},${counts[$svc]},${totals[$svc]}\"\n"
            "done\n"
        ),
    ),
    CodingEvalTask(
        task_id="metal_tiled_kernel",
        language="metal",
        mode="greedy",
        temperature=0.0,
        seed=None,
        prompt=(
            "Write a warning-free Metal 4 (`-std=metal4.0 -Wall -Wextra -Werror`) compute kernel `tiled_scale_add` "
            "taking `device const float* x [[buffer(0)]]`, `device float* y [[buffer(1)]]`, `constant float& alpha [[buffer(2)]]`, "
            "`constant uint& n [[buffer(3)]]`, `uint gid [[thread_position_in_grid]]`, and `uint tid [[thread_index_in_threadgroup]]`, "
            "staging into `threadgroup float tile[64]` with `threadgroup_barrier(mem_flags::mem_threadgroup)` and writing `y[gid] = fma(alpha, tile[tid], 1.0f)` for `gid < n`. "
            "Return only Metal Shading Language code."
        ),
        reference_solution=(
            "#include <metal_stdlib>\n"
            "using namespace metal;\n\n"
            "kernel void tiled_scale_add(\n"
            "    device const float* x [[buffer(0)]],\n"
            "    device float* y [[buffer(1)]],\n"
            "    constant float& alpha [[buffer(2)]],\n"
            "    constant uint& n [[buffer(3)]],\n"
            "    uint gid [[thread_position_in_grid]],\n"
            "    uint tid [[thread_index_in_threadgroup]]\n"
            ") {\n"
            "    threadgroup float tile[64];\n"
            "    tile[tid] = (gid < n) ? x[gid] : 0.0f;\n"
            "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            "    if (gid < n) {\n"
            "        y[gid] = fma(alpha, tile[tid], 1.0f);\n"
            "    }\n"
            "}\n"
        ),
    ),
    CodingEvalTask(
        task_id="py_think_expr_eval",
        language="python",
        mode="think",
        temperature=0.6,
        seed=42,
        prompt=(
            "Think step-by-step inside `<think>...</think>` and then write a pure-Python recursive-descent parser "
            "function `def expr_eval(expr: str) -> float:` supporting binary `+`, `-`, `*`, `/`, unary `+`/`-`, "
            "nested parentheses `(...)`, integer and floating literals, and arbitrary whitespace without calling `eval` or `exec`. "
            "Output your reasoning in `<think>...</think>` followed by a ```python code block."
        ),
        reference_solution=(
            "<think>\n"
            "Grammar:\n"
            "expr   := term (('+' | '-') term)*\n"
            "term   := unary (('*' | '/') unary)*\n"
            "unary  := ('+' | '-') unary | primary\n"
            "primary := NUMBER | '(' expr ')'\n"
            "</think>\n"
            "```python\n"
            "def expr_eval(expr: str) -> float:\n"
            "    n = len(expr)\n"
            "    pos = 0\n\n"
            "    def skip_ws() -> None:\n"
            "        nonlocal pos\n"
            "        while pos < n and expr[pos].isspace():\n"
            "            pos += 1\n\n"
            "    def parse_expr() -> float:\n"
            "        nonlocal pos\n"
            "        val = parse_term()\n"
            "        while True:\n"
            "            skip_ws()\n"
            "            if pos < n and expr[pos] in ('+', '-'):\n"
            "                op = expr[pos]\n"
            "                pos += 1\n"
            "                rhs = parse_term()\n"
            "                val = val + rhs if op == '+' else val - rhs\n"
            "            else:\n"
            "                return val\n\n"
            "    def parse_term() -> float:\n"
            "        nonlocal pos\n"
            "        val = parse_unary()\n"
            "        while True:\n"
            "            skip_ws()\n"
            "            if pos < n and expr[pos] in ('*', '/'):\n"
            "                op = expr[pos]\n"
            "                pos += 1\n"
            "                rhs = parse_unary()\n"
            "                val = val * rhs if op == '*' else val / rhs\n"
            "            else:\n"
            "                return val\n\n"
            "    def parse_unary() -> float:\n"
            "        nonlocal pos\n"
            "        skip_ws()\n"
            "        if pos < n and expr[pos] in ('+', '-'):\n"
            "            op = expr[pos]\n"
            "            pos += 1\n"
            "            v = parse_unary()\n"
            "            return -v if op == '-' else v\n"
            "        return parse_primary()\n\n"
            "    def parse_primary() -> float:\n"
            "        nonlocal pos\n"
            "        skip_ws()\n"
            "        if pos < n and expr[pos] == '(':\n"
            "            pos += 1\n"
            "            v = parse_expr()\n"
            "            skip_ws()\n"
            "            if pos >= n or expr[pos] != ')':\n"
            "                raise ValueError('missing closing parenthesis')\n"
            "            pos += 1\n"
            "            return v\n"
            "        start = pos\n"
            "        saw_digit = False\n"
            "        saw_dot = False\n"
            "        while pos < n:\n"
            "            ch = expr[pos]\n"
            "            if ch.isdigit():\n"
            "                saw_digit = True\n"
            "                pos += 1\n"
            "            elif ch == '.' and not saw_dot:\n"
            "                saw_dot = True\n"
            "                pos += 1\n"
            "            else:\n"
            "                break\n"
            "        if not saw_digit:\n"
            "            raise ValueError(f'unexpected token at {pos}')\n"
            "        return float(expr[start:pos])\n\n"
            "    res = parse_expr()\n"
            "    skip_ws()\n"
            "    if pos != n:\n"
            "        raise ValueError(f'trailing characters at {pos}')\n"
            "    return res\n"
            "```\n"
        ),
    ),
)

_FORBIDDEN_AST_CALLS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "open",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "input",
        "attrgetter",
        "methodcaller",
        "get_type_hints",
        "make_dataclass",
    }
)
_FORBIDDEN_AST_NAME_LOADS = frozenset(
    {
        "eval",
        "exec",
        "compile",
        "__import__",
        "__builtins__",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "attrgetter",
        "methodcaller",
        "get_type_hints",
        "make_dataclass",
    }
)
_ALLOWED_PYTHON_MODULES = frozenset(
    {
        "__future__",
        "abc",
        "array",
        "bisect",
        "cmath",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "graphlib",
        "heapq",
        "itertools",
        "json",
        "math",
        "numbers",
        "queue",
        "random",
        "re",
        "statistics",
        "string",
        "struct",
        "typing",
    }
)
_FORBIDDEN_AST_ATTRS = frozenset(
    {
        "__import__",
        "__builtins__",
        "__globals__",
        "__closure__",
        "__code__",
        "__subclasses__",
        "__bases__",
        "__mro__",
        "__class__",
        "__dict__",
        "__getattribute__",
        "__setattr__",
        "__delattr__",
        "__loader__",
        "__spec__",
        "__reduce__",
        "__reduce_ex__",
        "__wrapped__",
        "sys",
        "_sys",
        "os",
        "_os",
        "io",
        "_io",
        "posix",
        "nt",
        "builtins",
        "bltns",
        "inspect",
        "types",
        "operator",
        "warnings",
        "contextlib",
        "codecs",
        "threading",
        "_thread",
        "copyreg",
        "modules",
        "open",
        "input",
        "getattr",
        "setattr",
        "delattr",
        "globals",
        "locals",
        "vars",
        "breakpoint",
        "eval",
        "exec",
        "compile",
        "_getframe",
        "_current_frames",
        "_current_exceptions",
        "_evaluate",
        "gi_frame",
        "gi_code",
        "gi_yieldfrom",
        "cr_frame",
        "cr_code",
        "cr_await",
        "ag_frame",
        "ag_code",
        "ag_await",
        "tb_frame",
        "tb_next",
        "f_builtins",
        "f_globals",
        "f_locals",
        "f_back",
        "f_code",
        "func_globals",
        "func_code",
        "attrgetter",
        "methodcaller",
        "get_type_hints",
        "make_dataclass",
    }
)
_FORBIDDEN_AST_ATTR_CALLS = frozenset(
    {
        "system",
        "popen",
        "popen2",
        "popen3",
        "popen4",
        "spawn",
        "spawnl",
        "spawnle",
        "spawnlp",
        "spawnlpe",
        "spawnv",
        "spawnve",
        "spawnvp",
        "spawnvpe",
        "execl",
        "execle",
        "execlp",
        "execlpe",
        "execv",
        "execve",
        "execvp",
        "execvpe",
        "fork",
        "forkpty",
        "kill",
        "killpg",
        "import_module",
        "load_module",
        "exec_module",
        "create_dynamic",
        "locate",
        "resolve_name",
        "attrgetter",
        "methodcaller",
        "get_type_hints",
        "make_dataclass",
        "eval",
        "exec",
        "compile",
        "__import__",
        "Popen",
        "check_output",
        "check_call",
        "getoutput",
        "getstatusoutput",
        "rmtree",
        "unlink",
        "rmdir",
        "makedirs",
        "mkdir",
        "chmod",
        "chown",
        "symlink",
        "dlopen",
        "CDLL",
        "PyDLL",
        "create_connection",
        "create_server",
    }
)


def _is_allowed_python_module(mod_name: str) -> bool:
    if not mod_name:
        return False
    parts = mod_name.split(".")
    if any(not p or p.startswith("_") for p in parts if p != "__future__"):
        return False
    top = parts[0]
    if top not in _ALLOWED_PYTHON_MODULES:
        return False
    if top == "collections":
        return len(parts) == 1 or parts == ["collections", "abc"]
    return len(parts) == 1


def _verify_no_forbidden_python_calls(code: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_allowed_python_module(alias.name):
                    return f"forbidden import {alias.name!r} in solution"
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                return "forbidden relative import in solution"
            mod_name = node.module or ""
            if not _is_allowed_python_module(mod_name):
                return f"forbidden import from {mod_name!r} in solution"
            for alias in node.names:
                if (
                    alias.name == "*"
                    or alias.name.startswith("_")
                    or alias.name in _FORBIDDEN_AST_CALLS
                    or alias.name in _FORBIDDEN_AST_ATTRS
                    or alias.name in _FORBIDDEN_AST_ATTR_CALLS
                ):
                    return f"forbidden imported symbol {alias.name!r} in solution"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_AST_ATTRS or (node.attr.startswith("__") and node.attr.endswith("__")):
                return f"forbidden attribute access {node.attr!r} in solution"
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in _FORBIDDEN_AST_NAME_LOADS:
                return f"forbidden dynamic symbol {node.id!r} in solution"
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_AST_CALLS:
                return f"forbidden dynamic call {node.func.id!r} in solution"
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_AST_ATTR_CALLS:
                return f"forbidden attribute call {node.func.attr!r} in solution"
    return None


def _verify_safe_sqlite_sql(sql: str) -> str | None:
    """Reject sqlite3 leading dot meta-commands outside SQL string literals and comments."""
    n = len(sql)
    i = 0
    line_no = 1
    at_line_start = True
    in_single = False
    in_double = False
    in_backtick = False
    in_bracket = False
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
                line_no += 1
                at_line_start = True
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            if ch == "\n":
                line_no += 1
            i += 1
            continue

        if in_single:
            if ch == "'":
                if nxt == "'":
                    i += 2
                    continue
                in_single = False
            elif ch == "\n":
                line_no += 1
            i += 1
            continue

        if in_double:
            if ch == '"':
                if nxt == '"':
                    i += 2
                    continue
                in_double = False
            elif ch == "\n":
                line_no += 1
            i += 1
            continue

        if in_backtick:
            if ch == "`":
                if nxt == "`":
                    i += 2
                    continue
                in_backtick = False
            elif ch == "\n":
                line_no += 1
            i += 1
            continue

        if in_bracket:
            if ch == "]":
                in_bracket = False
            elif ch == "\n":
                line_no += 1
            i += 1
            continue

        if at_line_start:
            if ch in (" ", "\t", "\f", "\v"):
                i += 1
                continue
            if ch == "\r":
                i += 1
                continue
            if ch == "\n":
                line_no += 1
                i += 1
                continue
            if ch == ".":
                return f"forbidden sqlite meta-command at line {line_no}"
            at_line_start = False

        if ch == "\n":
            line_no += 1
            at_line_start = True
            i += 1
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "`":
            in_backtick = True
            i += 1
            continue
        if ch == "[":
            in_bracket = True
            i += 1
            continue
        if ch == "-" and nxt == "-":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        i += 1
    return None


def _scrubbed_eval_env(work: pathlib.Path) -> dict[str, str]:
    """Build a credential-free subprocess environment with caches/HOME/TMPDIR inside `work`."""
    work_res = pathlib.Path(work).resolve()
    home_dir = work_res / ".eval_home"
    tmp_dir = work_res / ".eval_tmp"
    gocache_dir = work_res / ".eval_gocache"
    gopath_dir = work_res / ".eval_gopath"
    zig_local_dir = work_res / ".eval_zig_local"
    zig_global_dir = work_res / ".eval_zig_global"
    xdg_cache_dir = work_res / ".eval_xdg_cache"
    for d in (home_dir, tmp_dir, gocache_dir, gopath_dir, zig_local_dir, zig_global_dir, xdg_cache_dir):
        d.mkdir(parents=True, exist_ok=True)

    env: dict[str, str] = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin:/usr/sbin:/sbin:/usr/local/bin:/opt/homebrew/bin"),
        "HOME": str(home_dir),
        "TMPDIR": str(tmp_dir),
        "TEMP": str(tmp_dir),
        "TMP": str(tmp_dir),
        "XDG_CACHE_HOME": str(xdg_cache_dir),
        "GOCACHE": str(gocache_dir),
        "GOPATH": str(gopath_dir),
        "GOTELEMETRY": "off",
        "ZIG_LOCAL_CACHE_DIR": str(zig_local_dir),
        "ZIG_GLOBAL_CACHE_DIR": str(zig_global_dir),
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
    }
    orig_home = os.environ.get("HOME")
    rustup_home = os.environ.get("RUSTUP_HOME")
    if not rustup_home and orig_home and (pathlib.Path(orig_home) / ".rustup").is_dir():
        rustup_home = str(pathlib.Path(orig_home) / ".rustup")
    if rustup_home:
        env["RUSTUP_HOME"] = rustup_home
    cargo_home = os.environ.get("CARGO_HOME")
    if not cargo_home and orig_home and (pathlib.Path(orig_home) / ".cargo").is_dir():
        cargo_home = str(pathlib.Path(orig_home) / ".cargo")
    if cargo_home:
        env["CARGO_HOME"] = cargo_home
    for key in ("DEVELOPER_DIR", "SDKROOT", "BUN_INSTALL"):
        val = os.environ.get(key)
        if val:
            env[key] = val
    return env


def _is_safe_readonly_toolchain_dir(cand: pathlib.Path, work_res: pathlib.Path) -> bool:
    """Reject broad user/temp/volume roots so toolchain grants never expose host secrets."""
    try:
        res = cand.resolve()
    except OSError:
        return False
    if not res.is_dir():
        return False
    parts = res.parts
    # Reject root and shallow user-home, mounted-volume, or system-temp parent directories.
    if len(parts) <= 2:
        return False
    if parts[1] in ("Users", "Volumes") and len(parts) <= 3:
        return False
    if res in (
        pathlib.Path("/private/tmp"),
        pathlib.Path("/private/var"),
        pathlib.Path("/private/var/folders"),
    ):
        return False
    orig_home = os.environ.get("HOME")
    if orig_home:
        try:
            if res == pathlib.Path(orig_home).resolve():
                return False
        except OSError:
            pass
    # Never grant read-all to a proper ancestor of `work_res` (e.g. a shared temp parent containing sibling secrets).
    if res != work_res and res in work_res.parents:
        return False
    return True


def _build_macos_sandbox_profile(
    work: pathlib.Path,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Build a macOS Seatbelt profile isolating network, signals, writes, and host secret reads."""
    raw_p = str(work)
    work_res = pathlib.Path(work).resolve()
    res_p = str(work_res)

    def _esc(val: str) -> str:
        return val.replace("\\", "\\\\").replace('"', '\\"')

    write_roots: list[str] = [raw_p] if raw_p == res_p else [raw_p, res_p]

    read_roots_set: set[str] = set(write_roots)
    static_read_prefixes = (
        "/System",
        "/usr",
        "/bin",
        "/sbin",
        "/Library",
        "/AppleInternal",
        "/dev",
        "/etc",
        "/private/etc",
        "/var/db",
        "/private/var/db",
        "/var/select",
        "/private/var/select",
        "/var/run/com.apple.security.cryptexd",
        "/private/var/run/com.apple.security.cryptexd",
        "/Library/Apple",
        "/Applications/Xcode.app",
        "/Applications/Xcode-beta.app",
        "/opt/homebrew",
        "/usr/local",
        "/opt/local",
        "/nix",
    )
    read_roots_set.update(static_read_prefixes)

    dyn_candidates: list[str] = [
        sys.prefix,
        sys.base_prefix,
        sys.exec_prefix,
        sys.base_exec_prefix,
    ]
    eff = env or {}
    for key in ("RUSTUP_HOME", "BUN_INSTALL", "DEVELOPER_DIR", "SDKROOT"):
        val = eff.get(key) or os.environ.get(key)
        if val:
            dyn_candidates.append(val)
    cargo_val = eff.get("CARGO_HOME") or os.environ.get("CARGO_HOME")
    if cargo_val:
        dyn_candidates.append(str(pathlib.Path(cargo_val) / "bin"))
    orig_home = os.environ.get("HOME")
    if orig_home:
        hp = pathlib.Path(orig_home)
        for rel in (".rustup", ".cargo/bin", ".bun", ".local/share/uv"):
            dyn_candidates.append(str(hp / rel))

    for raw_cand in dyn_candidates:
        cp = pathlib.Path(raw_cand)
        if _is_safe_readonly_toolchain_dir(cp, work_res):
            read_roots_set.add(str(cp))
            read_roots_set.add(str(cp.resolve()))

    write_subpaths = "\n".join(f'    (subpath "{_esc(p)}")' for p in write_roots)
    read_subpaths = "\n".join(f'    (subpath "{_esc(p)}")' for p in sorted(read_roots_set))
    return "\n".join(
        [
            "(version 1)",
            "(allow default)",
            "(deny network*)",
            "(deny signal (target others))",
            "(allow signal (target same-sandbox))",
            "(deny file-read*)",
            "(allow file-read-metadata)",
            "(allow file-read*",
            '    (literal "/")',
            read_subpaths,
            ")",
            "(deny file-write*)",
            "(allow file-write*",
            write_subpaths,
            '    (literal "/dev/null")',
            '    (literal "/dev/zero")',
            '    (literal "/dev/dtracehelper")',
            '    (literal "/dev/random")',
            '    (literal "/dev/urandom")',
            ")",
        ]
    )


def _kill_and_reap_process_group(pgid: int) -> None:
    try:
        os.killpg(pgid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        return
    # Wait briefly for reparented background children in `pgid` to be reaped by the kernel.
    for _ in range(25):
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            return
        time.sleep(0.002)


def _run_subprocess(
    cmd: Sequence[str],
    *,
    cwd: pathlib.Path,
    timeout_s: float,
    stdin_text: str | None = None,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cwd_path = pathlib.Path(cwd)
    eff_env = dict(env) if env is not None else _scrubbed_eval_env(cwd_path)
    exec_cmd = [str(c) for c in cmd]
    if sys.platform == "darwin":
        sb_bin = shutil.which("sandbox-exec") or ("/usr/bin/sandbox-exec" if os.path.exists("/usr/bin/sandbox-exec") else None)
        if sb_bin is not None:
            profile = _build_macos_sandbox_profile(cwd_path, env=eff_env)
            exec_cmd = [sb_bin, "-p", profile, *exec_cmd]

    proc = subprocess.Popen(
        exec_cmd,
        cwd=str(cwd_path),
        stdin=subprocess.PIPE if stdin_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        start_new_session=True,
        env=eff_env,
    )
    try:
        stdout, stderr = proc.communicate(input=stdin_text, timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        _kill_and_reap_process_group(proc.pid)
        out_rem = ""
        err_rem = ""
        try:
            out_rem, err_rem = proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            if proc.stdout is not None:
                proc.stdout.close()
            if proc.stderr is not None:
                proc.stderr.close()
            proc.wait()
        else:
            proc.wait()
        raise subprocess.TimeoutExpired(
            exec_cmd,
            timeout_s,
            output=out_rem,
            stderr=err_rem,
        ) from exc
    finally:
        _kill_and_reap_process_group(proc.pid)
        if proc.poll() is None:
            if proc.stdin is not None and not proc.stdin.closed:
                proc.stdin.close()
            if proc.stdout is not None and not proc.stdout.closed:
                proc.stdout.close()
            if proc.stderr is not None and not proc.stderr.closed:
                proc.stderr.close()
            proc.wait()
    return subprocess.CompletedProcess(
        args=exec_cmd,
        returncode=int(proc.returncode),
        stdout=stdout,
        stderr=stderr,
    )


@functools.lru_cache(maxsize=1)
def _resolve_metal_compiler_prefix() -> tuple[str, ...]:
    if sys.platform == "darwin":
        try:
            metal_bin = subprocess.check_output(
                ["xcrun", "-sdk", "macosx", "--find", "metal"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
            ).strip()
            sdk_path = subprocess.check_output(
                ["xcrun", "--sdk", "macosx", "--show-sdk-path"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=10.0,
            ).strip()
            if metal_bin and pathlib.Path(metal_bin).is_file():
                prefix = [metal_bin]
                if sdk_path and pathlib.Path(sdk_path).is_dir():
                    prefix.extend(["-isysroot", sdk_path])
                return tuple(prefix)
        except (OSError, subprocess.SubprocessError):
            pass
    return ("xcrun", "-sdk", "macosx", "metal")


def _evaluate_extracted_task(
    task: CodingEvalTask,
    raw_output: str,
    *,
    task_timeout_s: float = 20.0,
) -> tuple[bool, str | None, str]:
    code = extract_code_block(raw_output, task.language)
    if not code:
        return False, "empty extracted code block", ""

    with tempfile.TemporaryDirectory(prefix=f"aminfer_eval_{task.task_id}_") as td:
        work = pathlib.Path(td)
        try:
            if task.task_id == "py_merge_intervals":
                err_ast = _verify_no_forbidden_python_calls(code)
                if err_ast is not None:
                    return False, err_ast, ""
                harness = (
                    "\nassert merge_intervals([]) == []\n"
                    "assert merge_intervals([(1, 3), (3, 5), (6, 8), (7, 10)]) == [(1, 5), (6, 10)]\n"
                    "assert merge_intervals([(5, 7), (1, 2), (2, 6)]) == [(1, 7)]\n"
                    "assert merge_intervals([(1, 10), (2, 3), (4, 5)]) == [(1, 10)]\n"
                    "print('PY_MERGE_OK')\n"
                )
                sol = work / "sol.py"
                sol.write_text(code + "\n" + harness, encoding="utf-8")
                proc = _run_subprocess(["python3", str(sol)], cwd=work, timeout_s=task_timeout_s)
                if proc.returncode != 0 or "PY_MERGE_OK" not in proc.stdout:
                    return False, proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}", proc.stdout
                return True, None, proc.stdout.strip()

            if task.task_id == "py_think_expr_eval":
                err_ast = _verify_no_forbidden_python_calls(code)
                if err_ast is not None:
                    return False, err_ast, ""
                harness = (
                    "\nimport math\n"
                    "assert math.isclose(expr_eval('1 + 2 * 3'), 7.0)\n"
                    "assert math.isclose(expr_eval('-(3 + 4) * 2'), -14.0)\n"
                    "assert math.isclose(expr_eval('-5 + 10 / 2'), 0.0)\n"
                    "assert math.isclose(expr_eval('((10 - 3) * -2) + 4'), -10.0)\n"
                    "assert math.isclose(expr_eval('-(-3) + ---2'), 1.0)\n"
                    "assert math.isclose(expr_eval('2 * (3 + 4 * (5 - 2))'), 30.0)\n"
                    "assert math.isclose(expr_eval('  1.5 * 4 - 0.5 '), 5.5)\n"
                    "print('EXPR_EVAL_OK')\n"
                )
                sol = work / "expr_sol.py"
                sol.write_text(code + "\n" + harness, encoding="utf-8")
                proc = _run_subprocess(["python3", str(sol)], cwd=work, timeout_s=task_timeout_s)
                if proc.returncode != 0 or "EXPR_EVAL_OK" not in proc.stdout:
                    return False, proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}", proc.stdout
                return True, None, proc.stdout.strip()

            if task.task_id == "ts_topo_sort":
                (work / "solution.ts").write_text(code + "\n", encoding="utf-8")
                driver = (
                    "import { topoSort } from './solution.ts';\n"
                    "const eq = (a: number[] | null, b: number[] | null) => JSON.stringify(a) === JSON.stringify(b);\n"
                    "if (!eq(topoSort(4, [[1, 0], [2, 0], [3, 1], [3, 2]]), [3, 1, 2, 0])) throw new Error('case1');\n"
                    "if (!eq(topoSort(4, [[0, 2], [1, 2], [1, 3]]), [0, 1, 2, 3])) throw new Error('case2');\n"
                    "if (topoSort(2, [[0, 1], [1, 0]]) !== null) throw new Error('cycle');\n"
                    "if (!eq(topoSort(0, []), [])) throw new Error('empty');\n"
                    "console.log('TS_OK');\n"
                )
                (work / "driver.ts").write_text(driver, encoding="utf-8")
                proc = _run_subprocess(["bun", "run", str(work / "driver.ts")], cwd=work, timeout_s=task_timeout_s)
                if proc.returncode != 0 or "TS_OK" not in proc.stdout:
                    return False, proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}", proc.stdout
                return True, None, proc.stdout.strip()

            if task.task_id == "rs_byte_cursor":
                (work / "solution.rs").write_text(code + "\n", encoding="utf-8")
                driver = (
                    "mod solution;\n"
                    "use solution::ByteCursor;\n"
                    "fn main() {\n"
                    "    let raw = [0x34u8, 0x12, 0xcd, 0xab, 0x99];\n"
                    "    let mut cur = ByteCursor::new(&raw);\n"
                    "    assert_eq!(cur.read_u16_le(), Some(0x1234));\n"
                    "    assert_eq!(cur.read_u16_le(), Some(0xabcd));\n"
                    "    assert_eq!(cur.read_u16_le(), None);\n"
                    "    assert_eq!(cur.split_tail(), &[0x99]);\n"
                    "    println!(\"RUST_OK\");\n"
                    "}\n"
                )
                driver_rs = work / "driver.rs"
                driver_rs.write_text(driver, encoding="utf-8")
                bin_rs = work / "rs_bin"
                comp = _run_subprocess(
                    ["rustc", "-O", str(driver_rs), "-o", str(bin_rs)],
                    cwd=work,
                    timeout_s=task_timeout_s,
                )
                if comp.returncode != 0:
                    return False, comp.stderr.strip() or comp.stdout.strip() or f"rustc exit {comp.returncode}", comp.stdout
                run_p = _run_subprocess([str(bin_rs)], cwd=work, timeout_s=task_timeout_s)
                if run_p.returncode != 0 or "RUST_OK" not in run_p.stdout:
                    return False, run_p.stderr.strip() or run_p.stdout.strip() or f"exit {run_p.returncode}", run_p.stdout
                return True, None, run_p.stdout.strip()

            if task.task_id == "cpp_ring_span":
                (work / "solution.hpp").write_text(code + "\n", encoding="utf-8")
                driver = (
                    "#include <array>\n"
                    "#include <cassert>\n"
                    "#include <iostream>\n"
                    "#include \"solution.hpp\"\n"
                    "static_assert(clamp_range(15, 0, 10) == 10);\n"
                    "static_assert(clamp_range(-5, 0, 10) == 0);\n"
                    "int main() {\n"
                    "    std::array<int, 3> buf{};\n"
                    "    RingSpan<int> r(buf);\n"
                    "    assert(r.push(10) && r.push(20) && r.push(30) && !r.push(40));\n"
                    "    int out = 0;\n"
                    "    assert(r.pop(out) && out == 10);\n"
                    "    assert(r.push(40) && r.size() == 3);\n"
                    "    assert(r.pop(out) && out == 20);\n"
                    "    assert(r.pop(out) && out == 30);\n"
                    "    assert(r.pop(out) && out == 40);\n"
                    "    assert(!r.pop(out) && r.size() == 0);\n"
                    "    std::cout << \"CPP_OK\\n\";\n"
                    "    return 0;\n"
                    "}\n"
                )
                driver_cpp = work / "driver.cpp"
                driver_cpp.write_text(driver, encoding="utf-8")
                bin_cpp = work / "cpp_bin"
                comp = _run_subprocess(
                    ["clang++", "-std=c++20", "-O2", "-Wall", "-Wextra", str(driver_cpp), "-o", str(bin_cpp)],
                    cwd=work,
                    timeout_s=task_timeout_s,
                )
                if comp.returncode != 0:
                    return False, comp.stderr.strip() or comp.stdout.strip() or f"clang++ exit {comp.returncode}", comp.stdout
                run_p = _run_subprocess([str(bin_cpp)], cwd=work, timeout_s=task_timeout_s)
                if run_p.returncode != 0 or "CPP_OK" not in run_p.stdout:
                    return False, run_p.stderr.strip() or run_p.stdout.strip() or f"exit {run_p.returncode}", run_p.stdout
                return True, None, run_p.stdout.strip()

            if task.task_id == "go_worker_pool":
                (work / "go.mod").write_text("module eval\n\ngo 1.21\n", encoding="utf-8")
                (work / "solution.go").write_text(code + "\n", encoding="utf-8")
                driver = (
                    "package main\n\n"
                    "import (\n"
                    "    \"context\"\n"
                    "    \"errors\"\n"
                    "    \"fmt\"\n"
                    "    \"sync/atomic\"\n"
                    ")\n\n"
                    "func main() {\n"
                    "    var active atomic.Int32\n"
                    "    var maxSeen atomic.Int32\n"
                    "    res, err := ParallelMap(context.Background(), []int{1, 2, 3, 4, 5, 6}, 2, func(ctx context.Context, v int) (int, error) {\n"
                    "        cur := active.Add(1)\n"
                    "        for {\n"
                    "            prev := maxSeen.Load()\n"
                    "            if cur <= prev || maxSeen.CompareAndSwap(prev, cur) { break }\n"
                    "        }\n"
                    "        defer active.Add(-1)\n"
                    "        return v * v, nil\n"
                    "    })\n"
                    "    if err != nil || len(res) != 6 || res[0] != 1 || res[5] != 36 || maxSeen.Load() > 2 {\n"
                    "        panic(\"parallel map mismatch\")\n"
                    "    }\n"
                    "    wantErr := errors.New(\"boom\")\n"
                    "    _, err2 := ParallelMap(context.Background(), []int{1, 2, 3, 4}, 2, func(ctx context.Context, v int) (int, error) {\n"
                    "        if v == 2 { return 0, wantErr }\n"
                    "        return v, nil\n"
                    "    })\n"
                    "    if !errors.Is(err2, wantErr) {\n"
                    "        panic(\"expected error propagation\")\n"
                    "    }\n"
                    "    fmt.Println(\"GO_OK\")\n"
                    "}\n"
                )
                (work / "driver.go").write_text(driver, encoding="utf-8")
                proc = _run_subprocess(
                    ["go", "run", "solution.go", "driver.go"],
                    cwd=work,
                    timeout_s=task_timeout_s,
                )
                if proc.returncode != 0 or "GO_OK" not in proc.stdout:
                    return False, proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}", proc.stdout
                return True, None, proc.stdout.strip()

            if task.task_id == "zig_comptime_stack":
                (work / "solution.zig").write_text(code + "\n", encoding="utf-8")
                driver = (
                    "const std = @import(\"std\");\n"
                    "const sol = @import(\"solution.zig\");\n"
                    "pub fn main() !void {\n"
                    "    const S = sol.BoundedStack(i32, 2);\n"
                    "    var st: S = .{};\n"
                    "    try std.testing.expectError(error.Underflow, st.pop());\n"
                    "    try st.push(11);\n"
                    "    try st.push(22);\n"
                    "    try std.testing.expectError(error.Overflow, st.push(33));\n"
                    "    try std.testing.expectEqual(@as(i32, 22), try st.pop());\n"
                    "    try std.testing.expectEqual(@as(i32, 11), try st.pop());\n"
                    "    try std.testing.expectError(error.Underflow, st.pop());\n"
                    "    std.debug.print(\"ZIG_OK\\n\", .{});\n"
                    "}\n"
                )
                (work / "driver.zig").write_text(driver, encoding="utf-8")
                proc = _run_subprocess(
                    ["zig", "run", str(work / "driver.zig")],
                    cwd=work,
                    timeout_s=task_timeout_s,
                )
                combined = proc.stdout + proc.stderr
                if proc.returncode != 0 or "ZIG_OK" not in combined:
                    return False, proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}", combined.strip()
                return True, None, "ZIG_OK"

            if task.task_id == "sql_window_rollup":
                err_sql = _verify_safe_sqlite_sql(code)
                if err_sql is not None:
                    return False, err_sql, ""
                setup_sql = (
                    "CREATE TABLE ledger(acct TEXT, seq INTEGER, amount INTEGER);\n"
                    "INSERT INTO ledger VALUES\n"
                    "  ('a', 1, 10),\n"
                    "  ('a', 2, 25),\n"
                    "  ('a', 3, 25),\n"
                    "  ('b', 1, -5),\n"
                    "  ('b', 2, 15);\n"
                )
                proc = _run_subprocess(
                    ["sqlite3", "-safe", "-batch", "-noheader", "-separator", "|", ":memory:"],
                    cwd=work,
                    timeout_s=task_timeout_s,
                    stdin_text=setup_sql + code.rstrip(";") + ";\n",
                )
                expected = "a|1|10|3\na|2|35|1\na|3|60|2\nb|1|-5|2\nb|2|10|1"
                got = "\n".join(ln.strip() for ln in proc.stdout.splitlines() if ln.strip())
                if proc.returncode != 0 or got != expected:
                    return False, proc.stderr.strip() or f"expected {expected!r}, got {got!r}", got
                return True, None, got

            if task.task_id == "shell_csv_agg":
                csv_path = work / "events.csv"
                csv_path.write_text(
                    "gpu,200,12\nane,500,99\ngpu,200,8\ncpu,200,5\nane,200,15\ncpu,404,3\n",
                    encoding="utf-8",
                )
                sh_path = work / "agg.zsh"
                sh_path.write_text(code + "\n", encoding="utf-8")
                proc = _run_subprocess(
                    ["/bin/zsh", str(sh_path), str(csv_path)],
                    cwd=work,
                    timeout_s=task_timeout_s,
                )
                expected = "ane,1,15\ncpu,1,5\ngpu,2,20"
                got = "\n".join(ln.strip() for ln in proc.stdout.splitlines() if ln.strip())
                if proc.returncode != 0 or got != expected:
                    return False, proc.stderr.strip() or f"expected {expected!r}, got {got!r}", got
                return True, None, got

            if task.task_id == "metal_tiled_kernel":
                m_path = work / "kernel.metal"
                m_path.write_text(code + "\n", encoding="utf-8")
                air_path = work / "kernel.air"
                mod_cache = work / ".eval_metal_modcache"
                mod_cache.mkdir(parents=True, exist_ok=True)
                proc = _run_subprocess(
                    [
                        *_resolve_metal_compiler_prefix(),
                        f"-fmodules-cache-path={mod_cache}",
                        "-std=metal4.0",
                        "-mmacosx-version-min=26.0",
                        "-Wall",
                        "-Wextra",
                        "-Werror",
                        "-c",
                        str(m_path),
                        "-o",
                        str(air_path),
                    ],
                    cwd=work,
                    timeout_s=task_timeout_s,
                )
                if proc.returncode != 0 or not air_path.is_file():
                    return False, proc.stderr.strip() or proc.stdout.strip() or f"metal exit {proc.returncode}", proc.stdout
                return True, None, "METAL_OK"

            return False, f"unknown task_id {task.task_id!r}", ""
        except subprocess.TimeoutExpired:
            return False, f"timeout after {task_timeout_s:.1f}s", ""


def run_multilang_coding_suite(
    *,
    self_test: bool = False,
    aminfer_bin: pathlib.Path | None = None,
    model_path: pathlib.Path | None = None,
    config_path: pathlib.Path | None = None,
    tokenizer_path: pathlib.Path | None = None,
    loop_cd: bool = False,
    max_loops: int | None = None,
    max_tokens: int = 1024,
    languages: Sequence[str] | None = None,
    task_timeout_s: float = 20.0,
    infer_timeout_s: float = 180.0,
    output_path: pathlib.Path | None = None,
    workers: int | None = None,
    extra_decode_args: Sequence[str] = (),
) -> CodingSuiteReport:
    """Execute the 10-task multi-language compile-and-run coding + T=0.6 expr_eval suite."""
    if not self_test and (aminfer_bin is None or model_path is None):
        raise ValueError("specify either self_test=True or both aminfer_bin and model_path")
    if task_timeout_s <= 0.0:
        raise ValueError(f"task_timeout_s must be positive, got {task_timeout_s}")

    allowed_langs = _normalize_language_filter(languages)
    selected_tasks = tuple(
        t for t in MULTILANG_EVAL_TASKS
        if allowed_langs is None or t.language in allowed_langs
    )
    if not selected_tasks:
        raise ValueError("no evaluation tasks selected")

    suite_t0 = time.monotonic()
    results: list[CodingTaskResult] = []
    max_swap_delta = 0

    if self_test:
        vm_before = parse_vm_stat_swapouts()
        eff_workers = workers if (workers is not None and workers > 0) else min(4, len(selected_tasks))

        def _run_ref(t: CodingEvalTask) -> CodingTaskResult:
            t0 = time.monotonic()
            ok, err, out_txt = _evaluate_extracted_task(
                t, t.reference_solution, task_timeout_s=task_timeout_s
            )
            return CodingTaskResult(
                task_id=t.task_id,
                language=t.language,
                mode=t.mode,
                temperature=t.temperature,
                seed=t.seed,
                passed=ok,
                elapsed_s=time.monotonic() - t0,
                swapouts_delta=0,
                error=err,
                stdout=out_txt,
            )

        if eff_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=eff_workers) as pool:
                results = list(pool.map(_run_ref, selected_tasks))
        else:
            results = [_run_ref(t) for t in selected_tasks]
        vm_after = parse_vm_stat_swapouts()
        if vm_before is not None and vm_after is not None:
            # Record host swapouts during self-test telemetry; hard zero-swap gate applies to aminfer inference runs.
            _ = max(0, vm_after - vm_before)
    else:
        assert aminfer_bin is not None and model_path is not None
        bin_p = pathlib.Path(aminfer_bin)
        mdl_p = pathlib.Path(model_path)
        for task in selected_tasks:
            t0 = time.monotonic()
            vm_before = parse_vm_stat_swapouts()
            cmd = [
                str(bin_p),
                "decode",
                "-m",
                str(mdl_p),
                "--prompt",
                task.prompt,
                "--max-tokens",
                str(max_tokens),
                "--temperature",
                f"{task.temperature:.2f}",
            ]
            if config_path is not None:
                cmd.extend(["--config", str(config_path)])
            if tokenizer_path is not None:
                cmd.extend(["--tokenizer", str(tokenizer_path)])
            if task.seed is not None:
                cmd.extend(["--seed", str(task.seed)])
            if loop_cd:
                cmd.append("--loop-cd")
            if max_loops is not None:
                cmd.extend(["--max-loops", str(max_loops)])

            try:
                if extra_decode_args:
                    cmd.extend(str(a) for a in extra_decode_args)
                proc = subprocess.run(
                    cmd,
                    shell=False,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=infer_timeout_s,
                )
            except subprocess.TimeoutExpired:
                results.append(
                    CodingTaskResult(
                        task_id=task.task_id,
                        language=task.language,
                        mode=task.mode,
                        temperature=task.temperature,
                        seed=task.seed,
                        passed=False,
                        elapsed_s=time.monotonic() - t0,
                        swapouts_delta=None,
                        error=f"aminfer decode timeout after {infer_timeout_s:.1f}s",
                    )
                )
                continue

            vm_after = parse_vm_stat_swapouts()
            host_swap_delta = (
                max(0, vm_after - vm_before)
                if (vm_before is not None and vm_after is not None)
                else 0
            )
            if proc.returncode != 0:
                max_swap_delta = max(max_swap_delta, host_swap_delta)
                results.append(
                    CodingTaskResult(
                        task_id=task.task_id,
                        language=task.language,
                        mode=task.mode,
                        temperature=task.temperature,
                        seed=task.seed,
                        passed=False,
                        elapsed_s=time.monotonic() - t0,
                        swapouts_delta=host_swap_delta,
                        error=f"aminfer decode exit {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}",
                    )
                )
                continue

            decoded_text, dec_swap = parse_decode_stdout(proc.stdout)
            task_swap = dec_swap if dec_swap is not None else host_swap_delta
            if dec_swap is not None and host_swap_delta > dec_swap:
                task_swap = host_swap_delta
            max_swap_delta = max(max_swap_delta, task_swap)

            ok, err, out_txt = _evaluate_extracted_task(
                task, decoded_text, task_timeout_s=task_timeout_s
            )
            if task_swap != 0:
                ok = False
                err = (f"{err}; " if err else "") + f"swapouts_delta={task_swap} != 0"
            results.append(
                CodingTaskResult(
                    task_id=task.task_id,
                    language=task.language,
                    mode=task.mode,
                    temperature=task.temperature,
                    seed=task.seed,
                    passed=ok,
                    elapsed_s=time.monotonic() - t0,
                    swapouts_delta=task_swap,
                    error=err,
                    stdout=out_txt,
                )
            )

    passed_count = sum(1 for r in results if r.passed)
    failed_count = len(results) - passed_count
    no_swap_passed = max_swap_delta == 0
    report = CodingSuiteReport(
        corpus_version=CORPUS_VERSION,
        mode="self_test" if self_test else "model_eval",
        total_tasks=len(results),
        passed_tasks=passed_count,
        failed_tasks=failed_count,
        all_passed=(failed_count == 0 and no_swap_passed),
        swapouts_delta=max_swap_delta,
        no_swap_passed=no_swap_passed,
        elapsed_s=time.monotonic() - suite_t0,
        results=tuple(results),
    )

    if output_path is not None:
        out_p = pathlib.Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        partial = out_p.with_name(out_p.name + ".partial")
        try:
            partial.write_text(json.dumps(report.to_dict(), indent=2) + "\n", encoding="utf-8")
            os.replace(partial, out_p)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise

    return report
