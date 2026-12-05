// ESE5320 Project - encoder host code: CDC, dedup and LZW on the ARM cores, SHA-256 on the FPGA
//
// Flow:  Ethernet packets -> CDC (ARM) -> SHA-256 (FPGA kernel, OpenCL) -> dedup (ARM)
//                                                 -+-> duplicate header
//                                                  +-> LZW (ARM) -> output buffer -> file
//
// Threads and cores. Core 0 runs none of them: it is left to the kernel's network receive work (the USB/Ethernet
// interrupts land there), which otherwise kept interrupting the receive thread.
//   main thread (core 3): recvfrom + CDC -> Ring1. CDC builds each chunk directly in a Ring1 slot.
//   SHA thread  (core 1): batches Ring1 chunks for the FPGA, dedups the digests in chunk order -> Ring2.
//   LZW threads (cores 2 and 3, nice 5): encode Ring2 chunks. Records are appended to the output strictly in chunk
//               order, so the output does not depend on which thread finishes first. At nice 5 the LZW thread on
//               core 3 gives way to the main thread.
//   The main and SHA threads also encode waiting Ring2 chunks whenever they would otherwise block (Ring1 full,
//   waiting for CDC, Ring2 full), and both join the final drain after the last datagram.
// Ring1 slots are released only after their chunk's output record is written: LZW reads each chunk in place.
// SHA batching: one kernel call hashes up to SHA_BATCH_MAX_CHUNKS chunks (layout in sha_kernel.h), built directly in
// a mapped 192 KB input buffer that is migrated whole. Two buffer pairs alternate. Every submit ends with q.flush(),
// which in XRT's OpenCL returns only once the batch has completed, so one batch is on the FPGA at a time (without
// the flush, the board crashed at client -s 102).
// Kernel: sha_kernel.cpp (sha256_kernel). Build: see Makefile / u96_v2.cfg.
// Usage:  ./encoder [-b blocksize] [compressed output file] [xclbin]
//         defaults: blocksize 8192 (must match the client's -b), output_cpu.bin, encoder.xclbin

#include "encoder.h"
#include "xcl2.hpp"          // OpenCL utility layer (includes CL/cl2.hpp)

#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <iostream>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <pthread.h>
#include <sys/resource.h>   // setpriority (LZW thread priority)
#include <sys/syscall.h>    // SYS_gettid
#include <sched.h>
#include "server.h"
#include "stopwatch.h"
#include "sha_kernel.h"

#include <arm_neon.h>      // NEON intrinsics for neon_hash16
#include <algorithm>       // std::min in cdc_push
#include <cstring>         // std::memcpy in cdc_push

#ifndef NUM_ELEMENTS
#define NUM_ELEMENTS 16384
#endif

#define DONE_BIT_L (1 << 7)
#define DONE_BIT_H (1 << 15)

#define CODE_LENGTH 13                  // ceil(log2(MAX_CHUNK)); must match decoder
#define MAX_CHUNK   8192
#define MIN_CHUNK   2048
#define CDC_WINDOW  16
#define CDC_MASK    0x7FF               // ~2 KiB expected past MIN_CHUNK => ~4 KiB average
#define CDC_PRIME   31u
static_assert(CDC_WINDOW == 16, "neon_hash16 assumes a 16-byte CDC window (one uint8x16_t load)");
static_assert(CDC_MASK <= 0xFFFF, "the NEON scan keeps only the low 16 bits of the rolling hash");
#define CDC_SCAN_BLOCK 256              // bytes copied then scanned per step past MIN_CHUNK (multiple of 8)

typedef std::vector<uint8_t> bytes;

// ---------------------------------------------------------------- configuration
#define CORE_MAIN        3              // main thread: recvfrom + CDC
#define CORE_SHA         1              // SHA thread: FPGA batches + dedup
#define CORE_LZW0        2              // dedicated LZW threads (core 0 is left to network interrupts)
#define CORE_LZW1        3
#define LZW_NICE         5              // LZW threads give way to the main / SHA threads sharing their core
#define SHA_IN_BUF_BYTES (192 * 1024)   // FPGA input buffer per pair: less to migrate per call than the full
                                        // SHA_BATCH_IN_BYTES; a batch closes once an 8 KB chunk might not fit
static_assert(SHA_IN_BUF_BYTES >= SHA_BATCH_HDR_WORDS * 4 + MAX_CHUNK_SIZE && SHA_IN_BUF_BYTES <= SHA_BATCH_IN_BYTES,
              "SHA_IN_BUF_BYTES must hold the batch header plus one largest chunk");

// ---------------------------------------------------------------- statistics / timers
static uint64_t Total_chunks = 0, Dup_chunks = 0;
static uint64_t Dup_bytes = 0, Uniq_bytes = 0, Lzw_out_bytes = 0;
static stopwatch Push_timer;            // main thread: cdc_push (CDC + hand-off to Ring1)
static stopwatch Ring_full_timer;       // main thread: hand-off to Ring1, incl. waiting on a full Ring1
static stopwatch Sha_stage_timer;       // SHA thread: busy time (copy-in, FPGA call, digests, dedup)
static stopwatch Sha_copyin_timer;      // SHA thread: copying chunks from Ring1 into the batch buffer
static stopwatch Sha_submit_timer;      // SHA thread: migrate + kernel + read-back (q.flush() waits for the batch)
static stopwatch Dedup_timer;           // SHA thread: dedup hash-table lookups / inserts

// ---------------------------------------------------------------- output buffer
static bytes Output;                    // appended only by Ring2's in-order drain (under Ring2's lock)

// ================================================================ SHA-256 on the FPGA (OpenCL)
#define NBUF 2                          // input/output buffer pairs, used alternately

struct FpgaSha {
	cl::CommandQueue q;
	cl::Kernel       krnl[NBUF];        // krnl[k]: in_buf[k] / out_buf[k] set once at init, num_chunks per call
	cl::Buffer       in_buf[NBUF], out_buf[NBUF];
	uint8_t*         in_ptr[NBUF]  = {NULL, NULL};   // host mapping of in_buf  (length header + chunk data)
	uint8_t*         out_ptr[NBUF] = {NULL, NULL};   // host mapping of out_buf (32 bytes per chunk)
	cl::Event        in_ev[NBUF], krnl_ev[NBUF], out_ev[NBUF];
	uint64_t         kernel_ns = 0;     // sum of kernel execution times (profiling info)
	uint64_t         calls = 0;         // kernel calls (batches)
	uint64_t         chunks = 0;        // chunks hashed on the FPGA
};
static FpgaSha* Fpga = NULL;

static void opencl_init(const char* xclbin_name) {
	cl_int err;
	auto devices = xcl::get_xil_devices();
	auto fileBuf = xcl::read_binary_file(xclbin_name);
	cl::Program::Binaries bins{{fileBuf.data(), fileBuf.size()}};
	cl::Device device = devices[0];
	cl::Context context;
	OCL_CHECK(err, context = cl::Context(device, NULL, NULL, NULL, &err));

	// Out-of-order queue; explicit event dependencies keep each batch's migrate -> kernel -> migrate in order.
	Fpga->q = cl::CommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE | CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE, &err);
	if (err != CL_SUCCESS) {                  // braces needed: OCL_CHECK expands to two statements
		printf("out-of-order queue not available (error %d): using an in-order queue\n", err);
		OCL_CHECK(err, Fpga->q = cl::CommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &err));
	}

	cl::Program program(context, {device}, bins, NULL, &err);
	if (err != CL_SUCCESS) {
		printf("Failed to program the device with %s\n", xclbin_name);
		exit(EXIT_FAILURE);
	}

	// Each batch is built directly in a mapped input buffer, which is migrated whole before the kernel runs.
	// Kernel arguments: 0 = input_data, 1 = output_digest (set once here), 2 = num_chunks (set per call).
	for (int b = 0; b < NBUF; b++) {
		OCL_CHECK(err, Fpga->in_buf[b]  = cl::Buffer(context, CL_MEM_READ_ONLY,  SHA_IN_BUF_BYTES,    NULL, &err));
		OCL_CHECK(err, Fpga->out_buf[b] = cl::Buffer(context, CL_MEM_WRITE_ONLY, SHA_BATCH_OUT_BYTES, NULL, &err));
		Fpga->in_ptr[b]  = (uint8_t*) Fpga->q.enqueueMapBuffer(Fpga->in_buf[b],  CL_TRUE, CL_MAP_READ | CL_MAP_WRITE, 0, SHA_IN_BUF_BYTES);
		Fpga->out_ptr[b] = (uint8_t*) Fpga->q.enqueueMapBuffer(Fpga->out_buf[b], CL_TRUE, CL_MAP_READ, 0, SHA_BATCH_OUT_BYTES);
		OCL_CHECK(err, Fpga->krnl[b] = cl::Kernel(program, "sha256_kernel", &err));
		OCL_CHECK(err, err = Fpga->krnl[b].setArg(0, Fpga->in_buf[b]));
		OCL_CHECK(err, err = Fpga->krnl[b].setArg(1, Fpga->out_buf[b]));
	}
}

static void opencl_shutdown() {
	cl_int err;
	for (int b = 0; b < NBUF; b++) {
		OCL_CHECK(err, err = Fpga->q.enqueueUnmapMemObject(Fpga->in_buf[b],  Fpga->in_ptr[b]));
		OCL_CHECK(err, err = Fpga->q.enqueueUnmapMemObject(Fpga->out_buf[b], Fpga->out_ptr[b]));
	}
	OCL_CHECK(err, err = Fpga->q.finish());
	delete Fpga;
	Fpga = NULL;
}

static void add_kernel_time(const cl::Event& kev) {
	cl_int err;
	cl_ulong t0 = 0, t1 = 0;
	OCL_CHECK(err, err = kev.getProfilingInfo(CL_PROFILING_COMMAND_START, &t0));
	OCL_CHECK(err, err = kev.getProfilingInfo(CL_PROFILING_COMMAND_END, &t1));
	Fpga->kernel_ns += (t1 - t0);
	Fpga->calls++;
}

// One batch per buffer pair: chunk c of the batch is in_ptr[k] + off[c], len[c] bytes; its digest comes back at
// out_ptr[k] + 32 * c.
struct ShaBatch {
	uint32_t n = 0;                                // chunks in the batch
	uint32_t data_words = 0;                       // words of chunk data used so far (after the length header)
	uint32_t off[SHA_BATCH_MAX_CHUNKS];            // byte offset of each chunk in in_ptr[k]
	uint32_t len[SHA_BATCH_MAX_CHUNKS];            // length of each chunk in bytes
	uint32_t slot[SHA_BATCH_MAX_CHUNKS];           // Ring1 slot holding the chunk (LZW reads it there; freed by Ring2)
};

// Append one chunk to batch k (buffer pair k): length into the header, data word aligned after the previous chunk.
static void batch_add(ShaBatch& B, int k, const uint8_t* d, uint32_t len) {
	uint32_t off = (SHA_BATCH_HDR_WORDS + B.data_words) * 4;
	memcpy(Fpga->in_ptr[k] + off, d, len);
	((uint32_t*) Fpga->in_ptr[k])[B.n] = len;
	B.off[B.n] = off;
	B.len[B.n] = len;
	B.n++;
	B.data_words += (len + 3) / 4;
}

// Hash the n chunks in in_ptr[k]: migrate the buffer in, run the kernel, migrate the digests back. q.flush() returns
// only once all of that has completed (XRT), so the digests are in out_ptr[k] when this returns.
static void fpga_submit(int k, uint32_t n) {
	cl_int err;
	OCL_CHECK(err, err = Fpga->krnl[k].setArg(2, n));
	OCL_CHECK(err, err = Fpga->q.enqueueMigrateMemObjects({Fpga->in_buf[k]}, 0, NULL, &Fpga->in_ev[k]));
	std::vector<cl::Event> after_in{Fpga->in_ev[k]};
	OCL_CHECK(err, err = Fpga->q.enqueueTask(Fpga->krnl[k], &after_in, &Fpga->krnl_ev[k]));
	std::vector<cl::Event> after_krnl{Fpga->krnl_ev[k]};
	OCL_CHECK(err, err = Fpga->q.enqueueMigrateMemObjects({Fpga->out_buf[k]}, CL_MIGRATE_MEM_OBJECT_HOST,
			&after_krnl, &Fpga->out_ev[k]));
	OCL_CHECK(err, err = Fpga->q.flush());
}

// Batch k is complete (see fpga_submit); confirm on its last event and record its kernel time.
static void fpga_wait(int k, uint32_t n) {
	cl_int err;
	OCL_CHECK(err, err = Fpga->out_ev[k].wait());
	add_kernel_time(Fpga->krnl_ev[k]);
	Fpga->chunks += n;
}

// Digest of chunk c of the finished batch in buffer pair k.
static void batch_digest(int k, uint32_t c, uint8_t out[32]) {
	memcpy(out, Fpga->out_ptr[k] + SHA256_DIGEST_SIZE * c, SHA256_DIGEST_SIZE);
}

// ================================================================ dedup
struct Digest {
	uint8_t b[32];
	bool operator==(const Digest& o) const { return memcmp(b, o.b, 32) == 0; }
};
struct DigestHash {                       // digest bytes are already uniformly random
	size_t operator()(const Digest& d) const { size_t h; memcpy(&h, d.b, sizeof h); return h; }
};
static std::unordered_map<Digest, uint32_t, DigestHash> Seen;
static uint32_t Next_index = 0;           // index among LZW (unique) chunks only

// returns index of earlier identical chunk, or -1
static int64_t dedup_lookup(const Digest& d) {
	auto it = Seen.find(d);
	return (it == Seen.end()) ? -1 : (int64_t) it->second;
}
static void dedup_insert(const Digest& d) { Seen[d] = Next_index++; }

// ================================================================ LZW
// Each LZW thread has its own dictionary and statistics (struct LzwWorker), so threads share nothing while encoding.
#define LZW_MAX_CODES   (1 << CODE_LENGTH)      // codes 0..8191
#define LZW_OUT_MAX     (4 + (CODE_LENGTH * MAX_CHUNK + 7) / 8)   // 13316 bytes
#define NUM_LZW_WORKERS 2                       // dedicated LZW threads, on CORE_LZW0 and CORE_LZW1
// Helpers: the SHA thread and the main thread encode waiting Ring2 chunks whenever they would otherwise block (see
// help_wait), and both join the drain at the end. Each has its own LzwWorker.
#define NUM_LZW_HELPERS 2
#define LZW_HELPER_SHA  (NUM_LZW_WORKERS + 0)   // Lzw_workers[] index used by the SHA thread
#define LZW_HELPER_MAIN (NUM_LZW_WORKERS + 1)   // Lzw_workers[] index used by the main (CDC) thread
#define LZW_NUM_ALL     (NUM_LZW_WORKERS + NUM_LZW_HELPERS)
#define LZW_HELP_POLL_US 100                    // a helper with nothing to encode re-checks Ring2 this often

// Dictionary: open-addressed hash table (linear probing) with 32-bit entries, small enough to stay mostly in the
// A53's L1 data cache. Key = prefix << 8 | byte (21 bits). h = (key * odd) mod 2^21 is a bijection, so a key is
// identified by its home slot (top `bits` bits of h) plus the low rbits = 21 - bits bits of h. An entry stores those
// low bits and its probe distance d from home; at distance d from our home slot, an entry is ours iff both match:
//   [12..0] code (>= 256, so 0 = empty slot) | [18..13] probe distance d | [31..19] low rbits bits of h
// Sizing: a chunk uses next_pow2(len) << LZW_SIZE_ADJ slots. A chunk adds at most len - 1 entries, so with the
// default LZW_SIZE_ADJ = 1 the load stays <= 0.5. LZW_SIZE_ADJ = 0 (half the table; real data adds ~0.45 entries per
// byte) can be tried for speed: a chunk that then passes half full doubles its table, and the output is unchanged.
// Skipping an insert never breaks the stream (the encoder just never emits that code), so the rare entry whose probe
// distance would overflow 6 bits is simply not stored.
#define LZW_KEY_BITS       21
#define LZW_DIST_BITS      6
#define LZW_DIST_MAX       ((1u << LZW_DIST_BITS) - 1)
#define LZW_REM_SHIFT      (CODE_LENGTH + LZW_DIST_BITS)        // 19
#define LZW_TABLE_BITS_MIN 9                    // 512 slots; rbits <= 12 keeps the entry within 32 bits
#define LZW_TABLE_BITS_MAX 14                   // 16384 slots: an 8 KB chunk adds <= 7936 entries, load <= 0.49
#define LZW_TABLE_SIZE     (1 << LZW_TABLE_BITS_MAX)
#ifndef LZW_SIZE_ADJ
#define LZW_SIZE_ADJ       1
#endif
static_assert(CODE_LENGTH == 13 && MAX_CHUNK <= 8192, "packed LZW entry assumes 13-bit codes and 21-bit keys");
static_assert(LZW_REM_SHIFT + LZW_KEY_BITS - LZW_TABLE_BITS_MIN <= 32, "LZW entry does not fit in 32 bits");

struct LzwWorker {                              // everything one LZW thread owns
	alignas(64) uint32_t table[LZW_TABLE_SIZE]; // 64 KB; a chunk uses (and clears) only the first 2^bits slots
	alignas(64) uint32_t spill[LZW_TABLE_SIZE / 2];   // rehash scratch (table doubling, LZW_SIZE_ADJ <= 0 only)
	uint64_t  uniq_bytes = 0, out_bytes = 0;    // summed into Uniq_bytes / Lzw_out_bytes after join()
	stopwatch lzw_timer;                        // lzw_encode only
	stopwatch stage_timer;                      // busy: encode + hand the record back to Ring2 (in-order append)
	uint64_t  chunks = 0;                       // records produced (unique + duplicate)
};
static LzwWorker Lzw_workers[LZW_NUM_ALL];     // dedicated workers first, then the helpers

static inline uint32_t lzw_hash(uint32_t key) { return (key * 0x9E3779B1u) & ((1u << LZW_KEY_BITS) - 1); }

// Probe for key. Hit: returns its code (>= 0). Miss: returns -1 with *slot = the empty slot where key belongs and
// *ins = the entry to store there (without the code), or *slot = ~0u if the probe distance would overflow.
// Per-chunk values come in as arguments (kept in registers): put_code writes through a uint8_t*, which may alias
// anything, so reading them from W inside the loop would force a reload after every output byte.
static inline int32_t lzw_find(const uint32_t* T, uint32_t rbits, uint32_t mask, uint32_t key,
                               uint32_t* slot, uint32_t* ins) {
	const uint32_t h = lzw_hash(key);
	uint32_t s = h >> rbits;
	uint32_t want = (h & ((1u << rbits) - 1)) << LZW_REM_SHIFT;          // our tag at distance 0
	for (;;) {
		const uint32_t e = T[s];
		if (e == 0)                     { *slot = s; *ins = want; return -1; }   // empty: miss
		if ((e & ~0x1FFFu) == want)     return (int32_t) (e & 0x1FFF);         // tag and distance match: hit
		if ((want & (LZW_DIST_MAX << CODE_LENGTH)) == (LZW_DIST_MAX << CODE_LENGTH)) { *slot = ~0u; return -1; }
		want += 1u << CODE_LENGTH;                                              // next slot: distance + 1
		s = (s + 1) & mask;
	}
}

// Double the table from 2^bits to 2^(bits + 1) slots and re-insert every entry. Returns the number of entries kept.
static uint32_t lzw_grow(LzwWorker& W, uint32_t bits) {
	const uint32_t old_n = 1u << bits, old_mask = old_n - 1, old_rbits = LZW_KEY_BITS - bits;
	const uint32_t rbits = old_rbits - 1, mask = 2 * old_n - 1;
	memcpy(W.spill, W.table, old_n * sizeof(uint32_t));
	memset(W.table, 0, 2 * old_n * sizeof(uint32_t));
	uint32_t kept = 0;
	for (uint32_t i = 0; i < old_n; i++) {
		const uint32_t e = W.spill[i];
		if (e == 0) continue;
		const uint32_t d    = (e >> CODE_LENGTH) & LZW_DIST_MAX;
		const uint32_t home = (i - d) & old_mask;
		const uint32_t h    = (home << old_rbits) | (e >> LZW_REM_SHIFT);     // the key's full 21-bit hash
		uint32_t s = h >> rbits, nd = 0;
		while (W.table[s] != 0 && nd < LZW_DIST_MAX) { s = (s + 1) & mask; nd++; }   // keys are unique: find a hole
		if (W.table[s] != 0) continue;                                               // distance overflow: drop it
		W.table[s] = ((h & ((1u << rbits) - 1)) << LZW_REM_SHIFT) | (nd << CODE_LENGTH) | (e & 0x1FFF);
		kept++;
	}
	return kept;
}

struct BitWriter { uint8_t* out; uint32_t pos; uint32_t acc; int nbits; };

static inline void put_code(BitWriter& w, uint32_t code) {   // MSB-first packing
	w.acc = (w.acc << CODE_LENGTH) | code;
	w.nbits += CODE_LENGTH;
	while (w.nbits >= 8) {
		w.out[w.pos++] = (w.acc >> (w.nbits - 8)) & 0xFF;
		w.nbits -= 8;
	}
	w.acc &= (1u << w.nbits) - 1;
}

// Writes [32b header][packed codes] to out (>= LZW_OUT_MAX bytes). Returns total bytes written.
static uint32_t lzw_encode(LzwWorker& W, const uint8_t* in, uint32_t len, uint8_t* out) {
	if (len == 0) return 0;
	int b = 32 - __builtin_clz(len) - ((len & (len - 1)) == 0) + LZW_SIZE_ADJ;   // ceil(log2(len)) + adj
	if (b < LZW_TABLE_BITS_MIN) b = LZW_TABLE_BITS_MIN;
	if (b > LZW_TABLE_BITS_MAX) b = LZW_TABLE_BITS_MAX;
	uint32_t bits  = b;
	uint32_t rbits = LZW_KEY_BITS - bits;
	uint32_t mask  = (1u << bits) - 1;
	uint32_t limit = (bits < LZW_TABLE_BITS_MAX) ? (1u << bits) / 2 : ~0u;   // grow once more than half full
	uint32_t used  = 0;
	uint32_t* const T = W.table;
	memset(T, 0, (1u << bits) * sizeof(uint32_t));     // clear only the slots this chunk uses (also warms L1)

	BitWriter w = {out, 4, 0, 0};                 // leave 4 bytes for the header
	uint32_t next_code = 256;
	uint32_t prefix = in[0];

	for (uint32_t i = 1; i < len; i++) {
		uint32_t c = in[i];
		uint32_t key = (prefix << 8) | c;
		uint32_t slot, ins;
		int32_t r = lzw_find(T, rbits, mask, key, &slot, &ins);
		if (r >= 0) {
			prefix = r;
		} else {
			put_code(w, prefix);
			if (next_code < LZW_MAX_CODES) {      // dictionary full: stop adding (decoder never refers past it)
				if (slot != ~0u) {                // ~0u: probe distance overflow, not stored (never emitted)
					T[slot] = ins | next_code;
					if (++used > limit) {           // more than half full (only with LZW_SIZE_ADJ <= 0): double
						used  = lzw_grow(W, bits);
						bits++; rbits--; mask = 2 * mask + 1;
						limit = (bits < LZW_TABLE_BITS_MAX) ? (1u << bits) / 2 : ~0u;
					}
				}
				next_code++;
			}
			prefix = c;
		}
	}
	put_code(w, prefix);
	if (w.nbits > 0) w.out[w.pos++] = (w.acc << (8 - w.nbits)) & 0xFF;   // pad to byte

	uint32_t header = (w.pos - 4) << 1;           // bit0 = 0: LZW chunk, bits 31..1 = length in bytes
	for (int i = 0; i < 4; i++) out[i] = (header >> (8 * i)) & 0xFF;
	return w.pos;
}

// ================================================================ per-chunk path

// SHA thread: decide duplicate / unique from the digest. Must run in chunk order (Next_index).
static bool dedup_chunk(const Digest& dg, uint32_t len, uint32_t* dup_idx) {
	Total_chunks++;

	Dedup_timer.start();
	int64_t idx = dedup_lookup(dg);
	if (idx < 0) dedup_insert(dg);
	Dedup_timer.stop();

	if (idx >= 0) {
		Dup_chunks++;
		Dup_bytes += len;
		*dup_idx = (uint32_t) idx;
		return true;
	}
	return false;
}

// LZW thread: build the chunk's output record in out (>= LZW_OUT_MAX bytes); returns its length.
// Ring2 appends the records to Output in chunk order.
static uint32_t lzw_record(LzwWorker& W, const uint8_t* d, uint32_t len, bool dup, uint32_t dup_idx, uint8_t* out) {
	if (dup) {
		uint32_t v = (dup_idx << 1) | 1;          // bit0 = 1: duplicate of LZW chunk dup_idx
		for (int i = 0; i < 4; i++) out[i] = (v >> (8 * i)) & 0xFF;   // little endian (matches decoder on ARM/x86)
		return 4;
	}
	W.lzw_timer.start();
	uint32_t n = lzw_encode(W, d, len, out);
	W.lzw_timer.stop();
	W.uniq_bytes += len;
	W.out_bytes += n;
	return n;
}

// ================================================================ Chunk Ring buffer

#define RING_SIZE 1024                     // > 2 * SHA_BATCH_MAX_CHUNKS (see the static_assert below Ring1)

static bool lzw_help(LzwWorker* W);         // encode one waiting Ring2 chunk with W's dictionary; false if none waiting

// Wait on cv until pred() holds. With a helper, encode waiting LZW chunks instead of sleeping. The lock is released
// while encoding, because lzw_help takes Ring2's lock and may release Ring1 slots. With nothing to encode, sleep at
// most LZW_HELP_POLL_US before looking again: new LZW work does not signal this condition variable.
template <class Pred>
static void help_wait(std::unique_lock<std::mutex>& lock, std::condition_variable& cv, Pred pred, LzwWorker* helper) {
	while (!pred()) {
		if (helper != nullptr) {
			lock.unlock();
			const bool helped = lzw_help(helper);
			lock.lock();
			if (!helped) cv.wait_for(lock, std::chrono::microseconds(LZW_HELP_POLL_US), pred);
		} else {
			cv.wait(lock, pred);
		}
	}
}

struct RingWaitStats {
	size_t peak = 0;
	size_t full_waits = 0;
	std::chrono::steady_clock::duration full_wait_time{};

	void wait_for_space(const size_t& count, std::unique_lock<std::mutex>& lock,
	                    std::condition_variable& available, LzwWorker* helper = nullptr) {
		peak = std::max(peak, count);
		if (count < RING_SIZE) return;
		++full_waits;
		const auto start = std::chrono::steady_clock::now();
		help_wait(lock, available, [&] { return count < RING_SIZE; }, helper);   // time includes any LZW helping
		full_wait_time += std::chrono::steady_clock::now() - start;
	}

	void print(const char* name) const {
		const double ms = std::chrono::duration<double, std::milli>(full_wait_time).count();
		printf("%s full waits: %.2f ms across %zu waits | peak %zu/%d chunks\n",
		       name, ms, full_waits, peak, RING_SIZE);
	}
};

struct ChunkSlot {                       // Ring1: CDC -> SHA thread
	uint8_t data[MAX_CHUNK];
	uint32_t len = 0;
};

struct ChunkReadBatch {
	size_t first;
	size_t count;
};

struct ChunkRing {
	ChunkSlot slots[RING_SIZE];
	size_t head = 0;                    // oldest slot not yet released
	size_t rd = 0;                      // next slot to hand to the SHA thread
	size_t tail = 0;                    // producer write index
	size_t count = 0;                   // slots in use: committed and not yet released (includes acquired ones)
	size_t acquired = 0;                // slots handed to the SHA thread and not yet released (in a batch, in Ring2, or in LZW)
	bool   done = false;
	std::mutex mtx;
	std::condition_variable cv_not_empty;
	std::condition_variable cv_not_full;
	RingWaitStats producer_waits;

	// called by the producer (CDC) after filling slots[tail]; while Ring1 is full (LZW is behind: slots are
	// released only after their records are in Output) the producer encodes waiting chunks as `helper`
	void commit_and_advance(LzwWorker* helper = nullptr) {
		std::unique_lock<std::mutex> lock(mtx);
		const bool was_empty = count == acquired;   // the SHA thread may be waiting for a not-yet-acquired chunk
		tail = (tail + 1) % RING_SIZE;
		count++;
		if (was_empty) cv_not_empty.notify_one();
		producer_waits.wait_for_space(count, lock, cv_not_full, helper);
	}

	// Hands the SHA thread up to limit chunks it has not been given yet. They stay owned (not reusable by CDC)
	// until release_read(): LZW reads unique chunks straight from their Ring1 slot, and Ring2 releases slots in
	// chunk order once their output records are in Output. An empty batch means the producer is done.
	// While waiting for CDC, the consumer encodes waiting LZW chunks as `helper`.
	ChunkReadBatch acquire_read(size_t limit, LzwWorker* helper = nullptr) {
		std::unique_lock<std::mutex> lock(mtx);
		help_wait(lock, cv_not_empty, [&] { return count > acquired || done; }, helper);
		const size_t n = std::min(count - acquired, limit);
		const ChunkReadBatch b = {rd, n};
		rd = (rd + n) % RING_SIZE;
		acquired += n;
		return b;
	}

	// Releases the `consumed` oldest acquired slots so CDC can reuse them (callers release in chunk order).
	void release_read(size_t consumed) {
		bool was_full;
		{
			std::lock_guard<std::mutex> lock(mtx);
			was_full = count == RING_SIZE;
			head = (head + consumed) % RING_SIZE;
			count -= consumed;
			acquired -= consumed;
		}
		if (was_full) cv_not_full.notify_one();
	}

	// called by the producer when no more chunks will come
	void finish() {
		{
			std::lock_guard<std::mutex> lock(mtx);
			done = true;
		}
		cv_not_empty.notify_all();
	}

};

// The SHA thread can hold one batch being filled plus one in flight; every other acquired slot is in Ring2 / LZW and
// will be released, so CDC can always make progress.
static_assert(RING_SIZE > 2 * SHA_BATCH_MAX_CHUNKS, "Ring1 must hold more than the two batches the SHA thread can own");
static ChunkRing Ring1;                  // CDC (main thread)        -> SHA + dedup (SHA thread)

// Ring2: SHA thread -> NUM_LZW_WORKERS LZW threads, records leave in chunk order.
// Slot life cycle: the SHA thread fills slots[tail] and commits it; a worker claims it (claim_next), encodes
// into its out[] and calls finish_slot; finish_slot appends every finished slot at the front (head) to Output,
// in order, and only then frees it. A slot is never reused before its record is in Output.
struct Ring2Slot {
	const uint8_t* data = nullptr;        // the chunk, still in its Ring1 slot (released once this record is in Output)
	uint32_t len = 0;
	bool     dup = false;                 // chunk is a duplicate (LZW does not read data)
	uint32_t dup_idx = 0;                 // index of the earlier LZW chunk
	uint8_t  out[LZW_OUT_MAX + 16];       // this chunk's output record, written by the worker that claimed it
	uint32_t out_len = 0;
	bool     encoded = false;             // out[] complete (set under mtx)
};

struct LzwRing {
	Ring2Slot slots[RING_SIZE];
	size_t head = 0;                    // oldest slot whose record is not yet in Output
	size_t claim = 0;                   // next committed slot to hand to a worker
	size_t tail = 0;                    // producer write index
	size_t count = 0;                   // slots in use: committed and not yet appended to Output
	size_t unclaimed = 0;               // committed slots no worker has taken yet
	bool   done = false;
	std::mutex mtx;
	std::condition_variable cv_work;      // workers: a slot was committed, or done
	std::condition_variable cv_not_full;  // producer: a slot was freed
	RingWaitStats producer_waits;

	// producer (SHA thread) after filling slots[tail]; same interface as ChunkRing
	void commit_and_advance(LzwWorker* helper = nullptr) {
		std::unique_lock<std::mutex> lock(mtx);
		slots[tail].encoded = false;
		tail = (tail + 1) % RING_SIZE;
		count++;
		unclaimed++;
		cv_work.notify_one();
		producer_waits.wait_for_space(count, lock, cv_not_full, helper);
	}

	// worker: take the next committed slot; -1 when the producer is done and nothing is left
	int claim_next() {
		std::unique_lock<std::mutex> lock(mtx);
		cv_work.wait(lock, [&] { return unclaimed > 0 || done; });
		if (unclaimed == 0) return -1;
		int i = (int) claim;
		claim = (claim + 1) % RING_SIZE;
		unclaimed--;
		return i;
	}

	// helper: take the next committed slot if one is waiting; never blocks. -1 if none.
	int try_claim() {
		std::lock_guard<std::mutex> lock(mtx);
		if (unclaimed == 0) return -1;
		int i = (int) claim;
		claim = (claim + 1) % RING_SIZE;
		unclaimed--;
		return i;
	}

	// worker: slots[i].out is ready. Append every finished slot at the front to Output (chunk order), free them.
	void finish_slot(int i) {
		std::unique_lock<std::mutex> lock(mtx);
		slots[i].encoded = true;
		size_t freed = 0;
		while (count > 0 && slots[head].encoded) {
			const Ring2Slot& s = slots[head];
			Output.insert(Output.end(), s.out, s.out + s.out_len);
			head = (head + 1) % RING_SIZE;
			count--;
			freed++;
		}
		if (freed) cv_not_full.notify_one();
		lock.unlock();
		// Ring2 chunk i is Ring1's i-th acquired chunk, so the records just appended free that many Ring1 slots.
		// Releases only move Ring1's head by a count, so two workers releasing in either order is fine.
		if (freed) Ring1.release_read(freed);
	}

	// producer: no more chunks
	void finish() {
		{
			std::lock_guard<std::mutex> lock(mtx);
			done = true;
		}
		cv_work.notify_all();
	}
};
static LzwRing Ring2;

// Encode claimed Ring2 slot idx with W's dictionary and hand the record back (in-order append to Output).
static void lzw_run_slot(LzwWorker& W, int idx) {
	W.stage_timer.start();
	Ring2Slot& s = Ring2.slots[idx];
	s.out_len = lzw_record(W, s.data, s.len, s.dup, s.dup_idx, s.out);
	W.chunks++;
	Ring2.finish_slot(idx);               // may append other threads' records too
	W.stage_timer.stop();
}

static bool lzw_help(LzwWorker* W) {     // call with no ring lock held
	if (W == nullptr) return false;
	const int idx = Ring2.try_claim();
	if (idx < 0) return false;
	lzw_run_slot(*W, idx);
	return true;
}

// ---- backlog when the last datagram is read: which stage still has work
static size_t ring1_backlog() {           // chunks CDC has handed off that the SHA thread has not taken into a batch
	std::lock_guard<std::mutex> l(Ring1.mtx);
	return Ring1.count - Ring1.acquired;
}
static size_t ring2_backlog() {           // chunks the SHA thread has handed off that no LZW thread has started
	std::lock_guard<std::mutex> l(Ring2.mtx);
	return Ring2.unclaimed;
}

// ================================================================ CDC
// Streaming: state persists across packets so chunks may span packet boundaries.
static uint8_t* Chunk_buf = nullptr;          // points at Ring1.slots[Ring1.tail].data, which CDC owns until commit
static uint32_t Chunk_len = 0;
static uint32_t Roll = 0;
static uint32_t Prime_pow_w = 1;              // CDC_PRIME^CDC_WINDOW

alignas(16) static uint32_t Prime_pows[CDC_WINDOW];   // Prime_pows[i] = CDC_PRIME^(CDC_WINDOW-1-i)
// NEON scan constants, mod 2^16: Scan_pows[l] = CDC_PRIME^(l+1); Scan_p16 = CDC_PRIME^CDC_WINDOW
alignas(16) static uint16_t Scan_pows[8];
static uint16_t Scan_p16 = 0;

static void cdc_init() {
	Prime_pow_w = 1;
	for (int i = 0; i < CDC_WINDOW; i++) Prime_pow_w *= CDC_PRIME;

	uint32_t p = 1;
	for (int i = CDC_WINDOW - 1; i >= 0; i--) {
		Prime_pows[i] = p;
		p *= CDC_PRIME;
	}
	p = 1;
	for (int l = 0; l < 8; l++) {
		p *= CDC_PRIME;
		Scan_pows[l] = (uint16_t) p;
	}
	Scan_p16 = (uint16_t) Prime_pow_w;

	Chunk_len = 0;
	Roll = 0;
	Chunk_buf = Ring1.slots[Ring1.tail].data; // build the first chunk directly in the first free Ring1 slot
}

static void cdc_emit() {
	// the chunk was built directly in slots[tail] (no copy): record its length and hand it off
	Ring1.slots[Ring1.tail].len = Chunk_len;
	Ring_full_timer.start();
	Ring1.commit_and_advance(&Lzw_workers[LZW_HELPER_MAIN]);   // while Ring1 is full: help LZW; then slots[tail] is free
	Ring_full_timer.stop();
	Chunk_buf = Ring1.slots[Ring1.tail].data; // build the next chunk in the new free slot
	Chunk_len = 0;
	Roll = 0;
}


// Compute 16-byte window hash at ptr[0..15] using NEON SIMD
static inline uint32_t neon_hash16(const uint8_t* ptr) {
	uint8x16_t bytes = vld1q_u8(ptr); // 16bytes load from ptr
	uint16x8_t lo16  = vmovl_u8(vget_low_u8(bytes)); // 128 bits of 8 uint16 elements, each 0 extended from 8 to 16
	uint16x8_t hi16  = vmovl_u8(vget_high_u8(bytes));

	uint32x4_t b0 = vmovl_u16(vget_low_u16(lo16)); 
	uint32x4_t b1 = vmovl_u16(vget_high_u16(lo16));
	uint32x4_t b2 = vmovl_u16(vget_low_u16(hi16));
	uint32x4_t b3 = vmovl_u16(vget_high_u16(hi16));

	uint32x4_t acc = vmulq_u32(b0, vld1q_u32(&Prime_pows[0]));
	acc = vmlaq_u32(acc, b1, vld1q_u32(&Prime_pows[4]));
	acc = vmlaq_u32(acc, b2, vld1q_u32(&Prime_pows[8]));
	acc = vmlaq_u32(acc, b3, vld1q_u32(&Prime_pows[12]));

	return vaddvq_u32(acc);
}

// Scan positions p = start .. start+m-1 of buf for a chunk boundary. buf[start .. start+m) is already copied in
// and buf[p - CDC_WINDOW] is part of the chunk (start >= MIN_CHUNK). *h is the hash of the window ending at
// start-1 on entry and at the last position examined on return. Returns the offset of the first position whose
// hash has (hash & CDC_MASK) == 0, or m if there is none.
// Only the low bits of the hash decide boundaries, and arithmetic mod 2^32 keeps the low 16 bits exact, so the NEON
// path works in 16-bit lanes (8 positions per step) and finds exactly the same boundaries as the scalar loop.
static inline uint32_t cdc_scan(const uint8_t* buf, uint32_t start, uint32_t m, uint32_t* h) {
	uint32_t r = *h;
	uint32_t k = 0;
	const uint16x8_t zero  = vdupq_n_u16(0);
	const uint16x8_t maskv = vdupq_n_u16((uint16_t) CDC_MASK);
	const uint16x8_t powv  = vld1q_u16(Scan_pows);              // P^1 .. P^8
	const uint16_t   p1 = Scan_pows[0], p2 = Scan_pows[1], p4 = Scan_pows[3];
	for (; k + 8 <= m; k += 8) {
		const uint8_t* x = buf + start + k;
		// d[l] = x[l] - P^16 * x[l - 16]: what position l adds to the hash beyond P * (previous hash)
		uint16x8_t s = vmlsq_n_u16(vmovl_u8(vld1_u8(x)), vmovl_u8(vld1_u8(x - CDC_WINDOW)), Scan_p16);
		// prefix combine in 3 steps: lane l becomes sum_{j<=l} P^(l-j) * d[j]
		s = vmlaq_n_u16(s, vextq_u16(zero, s, 7), p1);
		s = vmlaq_n_u16(s, vextq_u16(zero, s, 6), p2);
		s = vmlaq_n_u16(s, vextq_u16(zero, s, 4), p4);
		// hash at position l = P^(l+1) * (hash before this step) + lane l
		const uint16x8_t hv = vmlaq_u16(s, vdupq_n_u16((uint16_t) r), powv);
		const uint16x8_t hit = vceqq_u16(vandq_u16(hv, maskv), zero);
		if (vmaxvq_u16(hit)) {                // boundary in this step: first matching lane
			const uint64_t bits = vget_lane_u64(vreinterpret_u64_u8(vmovn_u16(hit)), 0);
			const uint32_t l = (uint32_t) __builtin_ctzll(bits) / 8;
			uint16_t lanes[8];
			vst1q_u16(lanes, hv);
			*h = lanes[l];
			return k + l;
		}
		r = vgetq_lane_u16(hv, 7);
	}
	for (; k < m; k++) {                      // scalar: the last < 8 positions
		const uint32_t p = start + k;
		r = r * CDC_PRIME + buf[p] - Prime_pow_w * buf[p - CDC_WINDOW];
		if ((r & CDC_MASK) == 0) { *h = r; return k; }
	}
	*h = r;
	return m;
}

static void cdc_push(const uint8_t* in, uint32_t n) {
	uint32_t i = 0;

	while (i < n) {
		if (Chunk_len < MIN_CHUNK) {
			uint32_t take = std::min(n - i, MIN_CHUNK - Chunk_len);
			std::memcpy(Chunk_buf + Chunk_len, in + i, take);
			Chunk_len += take;
			i += take;

			// Once we hit MIN_CHUNK, compute the 16-byte window hash with NEON
			if (Chunk_len == MIN_CHUNK) {
				Roll = neon_hash16(Chunk_buf + MIN_CHUNK - CDC_WINDOW);
				if ((Roll & CDC_MASK) == 0) {
					cdc_emit();
				}
			}
			continue;
		}

		// Past MIN_CHUNK: copy a block into the chunk, then scan it from cache. Bytes copied past a boundary
		// (< CDC_SCAN_BLOCK) are simply re-read from `in` for the next chunk.
		uint32_t m = std::min(n - i, MAX_CHUNK - Chunk_len);
		if (m > CDC_SCAN_BLOCK) m = CDC_SCAN_BLOCK;
		std::memcpy(Chunk_buf + Chunk_len, in + i, m);
		const uint32_t k = cdc_scan(Chunk_buf, Chunk_len, m, &Roll);
		if (k < m) {                          // boundary at offset k: the chunk ends with that byte
			Chunk_len += k + 1;
			i += k + 1;
			cdc_emit();
		} else {
			Chunk_len += m;
			i += m;
			if (Chunk_len == MAX_CHUNK) cdc_emit();
		}
	}
}

static void cdc_flush() {
	if (Chunk_len > 0) cdc_emit();
}

// ================================================================ pipeline stages 2 and 3
// Ownership (no locks needed beyond the rings; main reads everything after join()):
//   SHA thread: OpenCL queue (Fpga), Seen, Next_index, Total/Dup counters, its timers
//   LZW threads: their own LzwWorker (dictionary, counters, timers) and the Ring2 slot they claimed;
//                Output is appended only inside Ring2.finish_slot (under Ring2's lock)

// Dedicated LZW thread (id < NUM_LZW_WORKERS, at nice LZW_NICE), or a helper (main / SHA thread) after its own
// stage is done: encode Ring2 chunks until Ring2 is finished and empty.
static void lzw_worker(int id) {
	LzwWorker& W = Lzw_workers[id];
	if (id < NUM_LZW_WORKERS) {
		const pid_t tid = (pid_t) syscall(SYS_gettid);
		if (setpriority(PRIO_PROCESS, (id_t) tid, LZW_NICE) != 0) perror("setpriority (LZW thread)");
	}
	for (;;) {
		int idx = Ring2.claim_next();
		if (idx < 0) break;                   // Ring2 finished and every chunk claimed
		lzw_run_slot(W, idx);
	}
}

// SHA thread. Iteration i: fill batch i (buffer pair i%2) from Ring1 until it holds SHA_BATCH_MAX_CHUNKS chunks, the
// next chunk might not fit in the buffer, or Ring1 is finished; submit it (returns once it has completed); then dedup
// batch i-1 and hand its chunks to LZW. Buffer pair i%2 is free when batch i is filled: batch i-2 was collected in
// iteration i-1.
static ShaBatch Batch[NBUF];

static void collect_batch(int k) {           // dedup batch k in chunk order, push its chunks to Ring2
	const ShaBatch& B = Batch[k];
	Sha_stage_timer.start();
	fpga_wait(k, B.n);
	Sha_stage_timer.stop();
	for (uint32_t c = 0; c < B.n; c++) {
		Sha_stage_timer.start();
		Digest dg;
		batch_digest(k, c, dg.b);
		Ring2Slot& out = Ring2.slots[Ring2.tail];   // always free: commit_and_advance() waits until it is
		out.len = B.len[c];
		out.dup = dedup_chunk(dg, out.len, &out.dup_idx);
		out.data = Ring1.slots[B.slot[c]].data;   // no copy: LZW reads the chunk in Ring1 (released after its record)
		Sha_stage_timer.stop();
		Ring2.commit_and_advance(&Lzw_workers[LZW_HELPER_SHA]);   // while Ring2 is full: help LZW
	}
}

static void sha_worker() {
	int k = 0;                                // buffer pair for the next batch
	int prev = -1;                            // buffer pair of the previous batch, or -1
	bool finished = false;
	while (!finished) {
		ShaBatch& B = Batch[k];
		B.n = 0;
		B.data_words = 0;
		while (B.n < SHA_BATCH_MAX_CHUNKS) {  // fill the batch
			// take only chunks that surely fit in the rest of the input buffer (each is at most MAX_CHUNK_SIZE bytes)
			const size_t used = (SHA_BATCH_HDR_WORDS + (size_t) B.data_words) * 4;
			const size_t fit  = (SHA_IN_BUF_BYTES - used) / MAX_CHUNK_SIZE;
			if (fit == 0) break;              // buffer nearly full: submit this batch
			const size_t want = std::min<size_t>(SHA_BATCH_MAX_CHUNKS - B.n, fit);
			const ChunkReadBatch ready = Ring1.acquire_read(want, &Lzw_workers[LZW_HELPER_SHA]);
			if (ready.count == 0) { finished = true; break; }
			Sha_stage_timer.start();
			Sha_copyin_timer.start();
			for (size_t i = 0; i < ready.count; i++) {
				const uint32_t idx = (uint32_t) ((ready.first + i) % RING_SIZE);
				B.slot[B.n] = idx;                // batch_add increments B.n
				batch_add(B, k, Ring1.slots[idx].data, Ring1.slots[idx].len);
			}
			Sha_copyin_timer.stop();
			Sha_stage_timer.stop();
			// the Ring1 slots stay owned: LZW reads unique chunks there, and Ring2 releases them in order
		}
		const bool submitted = B.n > 0;
		if (submitted) {
			Sha_stage_timer.start();
			Sha_submit_timer.start();
			fpga_submit(k, B.n);
			Sha_submit_timer.stop();
			Sha_stage_timer.stop();
		}
		if (prev >= 0) collect_batch(prev);   // previous batch: dedup + hand to LZW
		prev = submitted ? k : -1;
		k = (k + 1) % NBUF;
	}
	if (prev >= 0) collect_batch(prev);       // last batch
	Ring2.finish();                           // tell the LZW threads no more chunks are coming
	lzw_worker(LZW_HELPER_SHA);               // then help finish the chunks still waiting for LZW
}

static void pin_to_cpu(pthread_t t, int cpu) {    // as in HW3 Utilities.cpp
	cpu_set_t cpuset;
	CPU_ZERO(&cpuset);
	CPU_SET(cpu, &cpuset);
	int rc = pthread_setaffinity_np(t, sizeof(cpu_set_t), &cpuset);
	if (rc != 0) printf("pthread_setaffinity_np(cpu %d) failed: %d\n", cpu, rc);
}

// ================================================================ main / input
void handle_input(int argc, char* argv[], int* blocksize, const char** outname, const char** xclbin) {
	int x;
	extern char *optarg;
	extern int optind;

	while ((x = getopt(argc, argv, ":b:")) != -1) {
		switch (x) {
		case 'b':
			*blocksize = atoi(optarg);
			printf("blocksize is set to %d optarg\n", *blocksize);
			break;
		case '?':
			printf("unknown option -%c (ignored)\n", optopt);
			break;
		case ':':
			printf("-%c without parameter\n", optopt);
			break;
		}
	}
	if (optind < argc) *outname = argv[optind];   // one argument: compressed output file
	if (optind + 1 < argc) *xclbin = argv[optind + 1];   // optional: xclbin path
}

int main(int argc, char* argv[]) {
	stopwatch ethernet_timer;
	std::chrono::steady_clock::time_point first_rx, last_rx;
	size_t r1_at_last = 0, r2_at_last = 0;   // ring backlogs when the last datagram is read
	unsigned char* input = NULL;              // one packet buffer: cdc_push consumes each packet before the next recvfrom
	int done = 0;
	int length = 0;
	uint64_t bytes_in = 0;
	ESE532_Server server;

	int blocksize = BLOCKSIZE;
	const char* outname = "output_cpu.bin";
	const char* xclbin = "encoder.xclbin";       // expected next to the executable
	handle_input(argc, argv, &blocksize, &outname, &xclbin);

	input = (unsigned char*) malloc(sizeof(unsigned char) * (NUM_ELEMENTS + HEADER));
	if (input == NULL) {
		std::cout << "aborting " << std::endl;
		return 1;
	}

	Fpga = new FpgaSha();
	opencl_init(xclbin);                      // program FPGA, create buffers (not part of the timed run)

	Output.reserve((size_t) 1 << 28);   // 256 MiB up front: avoids a mid-run realloc/copy stall
	cdc_init();
	server.setup_server(blocksize);

	std::thread sha_thread(sha_worker);       // stage 2: SHA + dedup
	std::vector<std::thread> lzw_threads;     // stage 3: LZW + output
	for (int i = 0; i < NUM_LZW_WORKERS; i++) lzw_threads.emplace_back(lzw_worker, i);
	const int core_lzw[NUM_LZW_WORKERS] = {CORE_LZW0, CORE_LZW1};
	pin_to_cpu(pthread_self(), CORE_MAIN);    // this thread: recvfrom + CDC
	pin_to_cpu(sha_thread.native_handle(), CORE_SHA);
	for (int i = 0; i < NUM_LZW_WORKERS; i++) pin_to_cpu(lzw_threads[i].native_handle(), core_lzw[i]);

	bool first_packet = true;
	while (!done) {
		if (!first_packet) ethernet_timer.start();
		server.get_packet(input);
		if (!first_packet) ethernet_timer.stop();

		done = input[1] & DONE_BIT_L;
		length = input[0] | (input[1] << 8);
		length &= ~DONE_BIT_H;

		if (first_packet || done) {           // clock reads only for the first and the last datagram
			const auto t0 = std::chrono::steady_clock::now();
			if (first_packet) {
				first_rx = t0;
				first_packet = false;
			}
			if (done) {
				last_rx = t0;
				r1_at_last = ring1_backlog(); // before this datagram's CDC
				r2_at_last = ring2_backlog();
			}
		}
		Push_timer.start();
		cdc_push(&input[HEADER], length);     // CDC -> SHA -> dedup -> LZW
		Push_timer.stop();
		bytes_in += length;
	}
	Push_timer.start();
	cdc_flush();                              // last (possibly short) chunk
	Push_timer.stop();
	Ring1.finish();                           // no more chunks: SHA thread drains Ring1, then finishes Ring2
	lzw_worker(LZW_HELPER_MAIN);              // the main thread is free now: help LZW until Ring2 is finished and empty
	sha_thread.join();
	for (auto& t : lzw_threads) t.join();     // LZW threads drain Ring2 and exit
	const auto pipeline_end = std::chrono::steady_clock::now();
	const double receive_ms = std::chrono::duration<double, std::milli>(last_rx - first_rx).count();
	const double drain_ms = std::chrono::duration<double, std::milli>(pipeline_end - last_rx).count();
	const double total_ms = receive_ms + drain_ms;
	for (int i = 0; i < LZW_NUM_ALL; i++) {
		Uniq_bytes    += Lzw_workers[i].uniq_bytes;
		Lzw_out_bytes += Lzw_workers[i].out_bytes;
	}

	FILE *outfd = fopen(outname, "wb");
	if (outfd == NULL) { printf("cannot open %s\n", outname); return 1; }
	size_t bytes_written = fwrite(Output.data(), 1, Output.size(), outfd);
	int close_err = fclose(outfd);
	if (bytes_written != Output.size() || close_err != 0)
		printf("ERROR: short write to %s: wrote %zu of %zu bytes (disk full?)\n",
		       outname, bytes_written, Output.size());

	// ---------------- report
	printf("--------------- Compression ---------------\n");
	printf("input bytes            : %llu\n", (unsigned long long) bytes_in);
	printf("output bytes           : %zu (ratio %.3f)\n", bytes_written,
	       bytes_written ? (double) bytes_in / bytes_written : 0.0);
	printf("chunks                 : %llu total, %llu duplicate (%llu duplicate bytes)\n",
	       (unsigned long long) Total_chunks, (unsigned long long) Dup_chunks, (unsigned long long) Dup_bytes);
	printf("LZW                    : %llu unique bytes -> %llu bytes incl. headers (ratio %.3f)\n",
	       (unsigned long long) Uniq_bytes, (unsigned long long) Lzw_out_bytes,
	       Lzw_out_bytes ? (double) Uniq_bytes / Lzw_out_bytes : 0.0);

	const double ring1_full_ms = std::chrono::duration<double, std::milli>(Ring1.producer_waits.full_wait_time).count();
	const double ring2_full_ms = std::chrono::duration<double, std::milli>(Ring2.producer_waits.full_wait_time).count();
	const float handoff_ms   = Ring_full_timer.latency();                   // includes the Ring1-full waits
	const float cdc_ms       = Push_timer.latency() - handoff_ms;           // main thread, CDC only
	const float sha_stage_ms = Sha_stage_timer.latency();                   // SHA thread busy (excl. LZW helping)
	const float copy_ms = Sha_copyin_timer.latency(), submit_ms = Sha_submit_timer.latency();
	const float dedup_ms = Dedup_timer.latency();
	const float help_main_ms = Lzw_workers[LZW_HELPER_MAIN].stage_timer.latency();
	const float help_sha_ms  = Lzw_workers[LZW_HELPER_SHA].stage_timer.latency();
	float compute_ms = std::max(cdc_ms + help_main_ms, sha_stage_ms + help_sha_ms);   // busiest thread bounds throughput
	for (int i = 0; i < NUM_LZW_WORKERS; i++) compute_ms = std::max(compute_ms, Lzw_workers[i].stage_timer.latency());

	printf("--------------- Time breakdown (ms) ---------------\n");
	printf("main thread (core %d)   : CDC %.2f | recvfrom %.2f | Ring1 full %.2f (%zu waits) | LZW helping %.2f\n",
	       CORE_MAIN, cdc_ms, ethernet_timer.latency(), ring1_full_ms, Ring1.producer_waits.full_waits, help_main_ms);
	printf("SHA thread  (core %d)   : busy %.2f = copy-in %.2f + FPGA submit %.2f (%.0f us/call) + dedup %.2f + other %.2f"
	       " | LZW helping %.2f\n", CORE_SHA, sha_stage_ms, copy_ms, submit_ms,
	       Fpga->calls ? submit_ms * 1e3 / Fpga->calls : 0.0, dedup_ms,
	       sha_stage_ms - copy_ms - submit_ms - dedup_ms, help_sha_ms);
	for (int i = 0; i < NUM_LZW_WORKERS; i++)
		printf("LZW thread  (core %d)   : LZW %.2f | busy %.2f | %llu chunks\n", core_lzw[i],
		       Lzw_workers[i].lzw_timer.latency(), Lzw_workers[i].stage_timer.latency(),
		       (unsigned long long) Lzw_workers[i].chunks);
	printf("rings                  : Ring1 peak %zu/%d | Ring2 peak %zu/%d, full %.2f ms\n",
	       Ring1.producer_waits.peak, RING_SIZE, Ring2.producer_waits.peak, RING_SIZE, ring2_full_ms);
	printf("FPGA                   : %llu kernel calls, %.1f chunks/call, kernel execution %.2f ms (%.0f us/call)\n",
	       (unsigned long long) Fpga->calls, Fpga->calls ? (double) Fpga->chunks / Fpga->calls : 0.0,
	       Fpga->kernel_ns / 1e6, Fpga->calls ? Fpga->kernel_ns / 1e3 / Fpga->calls : 0.0);
	printf("receive span           : %.2f ms | drain after last datagram %.2f ms | backlog at last datagram: "
	       "Ring1 %zu chunks waiting for SHA, Ring2 %zu waiting for LZW\n", receive_ms, drain_ms, r1_at_last, r2_at_last);

	std::cout << "--------------- Key Throughputs ---------------" << std::endl;
	if (receive_ms > 0)
		std::cout << "App receive throughput      : "
				<< (bytes_in * 8 / 1000.0) / receive_ms << " Mb/s." << std::endl;
	if (compute_ms > 0)
		std::cout << "Stage busy-time rate estimate: "
				<< (bytes_in * 8 / 1000000.0) / (compute_ms / 1000.0) << " Mb/s." << std::endl;
	if (total_ms > 0)
		std::cout << "End-to-end throughput      : "
				<< (bytes_in * 8 / 1000.0) / total_ms << " Mb/s." << std::endl;

	opencl_shutdown();
	free(input);
	return 0;
}
