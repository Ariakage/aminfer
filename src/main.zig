//! aminfer command-line entry point.

const std = @import("std");
const Io = std.Io;
const aminfer = @import("aminfer");

const usage =
    \\usage: aminfer [-1ABCEeHhjlMNPRqSV] <command> [options]
    \\       aminfer monitor [-1hj] [-i ms] [-s host:port] [-t path.theme] [--cols n] [--rows n]
    \\       aminfer power [-1hj] [--json] [--table] [-i ms] [-n count]
    \\       aminfer chat [-CHhqNSV] -m path.amf [-c config.json] [-D dir] [-k tok.json]
    \\                    [-L name=path.amlora] [-n tokens] [-s prompt] [-t temp] [-W mib]
    \\       aminfer decode [-AEehlNRSV] -m path.amf -p prompt [-c config.json] [-k tok.json]
    \\                      [-n tokens] [-t temp] [-W mib] [options]
    \\       aminfer collect-imatrix -m path.amf -o out.dat [--corpus-jsonl calib.jsonl | -p prompt] [options]
    \\       aminfer spec-decode [-AEehlNPRSV] -m path.amf -p prompt [-c config.json]
    \\                           [-d draft.amf] [-k tok.json] [-M mode] [-n tokens] [-t temp] [options]
    \\       aminfer serve [-ABEhMNPSV] -m path.amf [-a key] [-c config.json] [-D dir]
    \\                     [-H host] [-k tok.json] [-L name=path.amlora] [-p port] [-u sock] [options]
    \\       aminfer bench-decode [-AEhlNRSV] -m path.amf [-c config.json] [-W mib] [options]
    \\       aminfer peer-worker [-hRV] -l ip:port -m path.amf -c config.json -r rank -w world_size
    \\       aminfer probe [-hN] [--prefill-matmul-backend auto|simdgroup|nax] [--bus-bandwidth-gbs F]
    \\       aminfer ls [-h] [dir]
    \\       aminfer inspect [-h] <path.amf>
    \\       aminfer verify-amf [-h] <path.amf>
    \\
    \\posix boolean flags (clusterable, e.g. -1j, -CHqNSV, -AEelNRSV, -ABEhMNPSV):
    \\  -1  render one monitor frame and exit (--once)
    \\  -A  disable A2 ANE cross-layer expert predictor (--no-ane-predictor)
    \\  -B  disable C15 ChatML message-boundary PrefixCache checkpoints (--message-boundary-cache off)
    \\  -C  disable ANSI color/dimming in chat (--no-color)
    \\  -E  enable D12 token-adaptive recurrent loop early exit (--loop-early-exit)
    \\  -e  ignore EOS token during generation (--ignore-eos)
    \\  -H  hide <think>...</think> reasoning blocks in chat (--hide-think)
    \\  -h  print command usage / help (--help)
    \\  -j  emit one JSON telemetry snapshot in monitor (--json)
    \\  -l  send shutdown control frame to cluster peers on exit (--shutdown-peers)
    \\  -M  disable C15 adaptive background prefill chunk narrowing (--adaptive-prefill-narrow off)
    \\  -N  require Apple10+ GPU NAX backend (--strict-nax) or disable thinking in chat (--no-think)
    \\  -P  disable D7 expert-byte-budget draft tree pruning (--no-prune)
    \\  -R  require Thunderbolt 5 RDMA cluster transport (--strict-tb5-rdma)
    \\  -q  suppress post-turn throughput summary in chat (--no-stats)
    \\  -S  enforce strict R9 live non-anonymous RAM admission (--strict-live-ram)
    \\  -V  skip .amf CRC-32 payload verification (--no-verify-crc)
    \\
    \\commands:
    \\  probe             print the kernel, chip profile, Metal, NAX and Neural Engine facts of this machine
    \\                    [-hN] [--prefill-matmul-backend auto|simdgroup|nax] [--strict-nax] [--bus-bandwidth-gbs F]
    \\  ls [dir]          scan a directory of .amf models without mlocking weights (W18)
    \\  inspect <path>    print header, metadata, dtype breakdown, wired estimate and tier fit of an .amf file (W18)
    \\  monitor           start the rootless btop-style TrueColor TUI hardware & inference monitor (C19)
    \\                    [-1hj] [-t|--theme <path.theme>] [-i|--interval-ms N] [-1|--once] [-j|--json] [-s|--server <host:port>]
    \\  power             sample rootless macmon-class power/frequency/temperature telemetry (C31)
    \\                    [-1hj] [-1|--once] [-j|--json] [--table] [-i|--interval-ms N] [-n|--count N]
    \\  chat              start the plain scrolling CLI chat REPL or stdin pipe mode (C20, W24)
    \\                    [-CHhqNSV] -m|--model <path.amf> [-c|--config <path>] [-k|--tokenizer <path>] [-s|--system <text>]
    \\                    [-d|--draft-amf <path> --draft-config <path>] [--dmtp-amf <path> --dmtp-config <path>]
    \\                    [-M|--draft-mode l1|eagle3|eagle2|mtp|small|self-recurrent|dspark|dflare|dflash|dflash2|dfly2|dmtp]
    \\                    [-L|--lora <name>=<path.amlora>] [-N|--no-think] [-H|--hide-think] [-C|--no-color] [-q|--no-stats]
    \\                    [--reasoning-effort <none|no_think|minimal|low|medium|high|xhigh|max|0.0..0.99>]
    \\                    [--act-quant <none|emulate|mxfp8_g32|fp8_g128|nvfp4_g16|fouroversix_mae>]
    \\                    [-n|--max-tokens N] [-t|--temperature T] [--top-k N] [--top-p F] [--min-p F]
    \\                    [--repetition-penalty F] [--presence-penalty F] [--frequency-penalty F]
    \\                    [--loop-cd|--no-loop-cd] [--loop-cd-max-alpha F] [--loop-cd-beta F]
    \\                    [--loop-cd-exclude-thinking [true|false]] [--no-loop-cd-exclude-thinking]
    \\                    [--ple-amf <path>] [--ple-dir <dir>] [--max-loops N]
    \\                    [--seed N] [--image <path>] [--video <path>]
    \\                    [--max-seq-len N] [--prefix-cache-chunks N] [-D|--disk-prefix-cache <dir>]
    \\                    [--cold-slots N] [--cold-media <sidecar.cold.amf>] [--cold-expert-min-weight <float>] [--io-backend auto|aio|pread]
    \\                    [--no-two-stage-moe] [--no-g18-fusion]
    \\                    [--top-k N] [--no-prune] [--no-spec-gate] [-t|--temperature T]
    \\                    [-W|--wired-cap-mib N] [-S|--strict-live-ram] [-V|--no-verify-crc]
    \\  verify-amf <path> validate an .amf v0 file's alignment, CRCs and wired budget fit
    \\  quality-gate      run W24 f64 KL divergence, top-1 agreement and greedy rollout parity gate vs BF16/FP16 reference
    \\                    [-h] [--ref <ref.amf> --cand <cand.amf>] [-c|--config <path>] [-k|--tokenizer <path>]
    \\                    [--act-quant <none|emulate|mxfp8_g32|fp8_g128|nvfp4_g16|fouroversix_mae>]
    \\                    [--cold-expert-min-weight <float>] [--steps N] [--no-synthetic]
    \\                    [--multilang-coding] [--require-zero-q2] [--thinking-eval]
    \\                    [--ref-cold-media <sidecar.cold.amf>] [--cand-cold-media <sidecar.cold.amf>] [--ple-dir <dir>]
    \\  bench             run full M1–M8.1 benchmark suites
    \\  bench-m1          run M1 C9 kernel bandwidth calibration and Spike S2 hot-path probe
    \\  bench-m2          run M2 Spike S1, G3 MoE, G4 GQA and end-to-end .amf decode benchmarks
    \\  bench-m25         run M2.5 native FP16/BF16 GEMV/GEMM calibration and BF16 .amf decode
    \\  bench-m3          run M3 Spikes S4/S5, D5 gate, L1 SAM latency and synthetic spec decode
    \\  bench-m4          run M4 Spikes S3/S6, A2 predictor, A1/G6 hybrid prefill, cold NVMe & D4
    \\  bench-m45         run M4.5 Spike S7 SME2 microkernels, C13 GPU+SME2 bus gate & L2 router cal
    \\  bench-m5          run M5 G13 q2/hetero-MoE, C6 F_NOCACHE ngram, D8 PEARL & C7/C8 kqueue server
    \\  bench-m6          run M6 G7/G8/G9/G10, C10 PLE, scale-qwen4-512e+MTP, D12 & D13 cpu_sme2
    \\  bench-m65         run M6.5 G14 HW VideoToolbox vision, R5 32K q8 KV, R8 PrefixCache & C14 batch/ngram
    \\                    [-h] [--models-dir <dir>]
    \\  bench-m68         run M6.8 G16 canary/Apple10, G15 wide prefill/tail-pruning A/B, C15 QoS/boundary & R9 live-RAM
    \\                    [-h] [--models-dir <dir>]
    \\  bench-m69         run M6.9 C16 ChipProfile, G17 NAX metallib/fallback/demotion gates & Apple10+ Spike S8 sweep
    \\                    [-hN] [--prefill-matmul-backend auto|simdgroup|nax] [--strict-nax] [--bus-bandwidth-gbs F]
    \\  bench-m7          run M7 R7/G11 MLA+CSA2 FP4, G10 Mega-mHC, C10 Engram, W11/D10 deepseek41 CED+DSpark & X1-X3 cluster
    \\                    [--bus-bandwidth-gbs F]
    \\  bench-m75         run M7.5 W18 single-file AMF, W19 multi-LoRA, C22 grammar bitmask, C19 monitor, C21 embed/rerank, R10 DiskPrefixCache & C17 C-ABI SDK suite
    \\                    [-h] [--models-dir <dir>]
    \\  bench-m78         run M7.8 G18 fusion/canary, G19 MMA FlashAttn, G20 indirect MoE, G21 248K sampler+C22 spec, C23 NEON, C24 SME2 luti2 & G22/W20 ViT suite
    \\                    [-h] [--skip-real] [--bus-bandwidth-gbs F] [--models-dir <dir>]
    \\  bench-m81         run M8.1 W21/W22/W24 multi-format G23 GEMV+prefill, G24 act-quant, C25 SME2, Inkling2/Hy4 tokenizer+template, C18 HTTP/SSE & W24 KL gate
    \\                    [-h] [--skip-real] [--bus-bandwidth-gbs F] [--models-dir <dir>]
    \\  bench-m82         run M8.2 Inkling 2 & Hy4 G25 fused kernels, 40/48 SWA KV, IndexCache/IndexPool, LatentMoE, C26 SME2+FP8 Engram, D14 DFlare/DFly2 parity & speedup
    \\  bench-m825        run M8.25 single-frame Inkling 2 parity gate, W8 48-step router-trace capture, and live 24 GB M4 Option A vs Option B A/B benchmark (--models-dir)
    \\                    [-h] [--skip-real] [--bus-bandwidth-gbs F] [--models-dir <dir>]
    \\  bench-m83         run M8.3 C28 /v1/models/{id} LoRA discovery & native Network.framework TLS 1.2/1.3 HTTPS benchmark
    \\                    [-h] [--json]
    \\  bench-m95         run M9.5 W30 universal GraphModel/M82Runtime multi-LoRA & DoRA zero-flush benchmark
    \\                    [-h] [--json]
    \\  bench-m96         run M9.6 C29 OpenAI/Anthropic parity, FIM completions, CORS/HTTPS & Base64 vision/video benchmark
    \\                    [-h] [--json]
    \\  bench-m97         run M9.7 Inkling 2 23L ViT (CLS/pos-embed/LayerScale/2D-RoPE/GELU) GPU vs CPU parity benchmark
    \\                    [-h] [--json]
    \\  bench-m98         run M9.8 Inkling 2 LoopCD, short-suffix expert-grouped SRAM-MMA & 32K+ global Split-KV benchmark
    \\                    [-h] [--json] [--models-dir <dir>]
    \\  bench-m99         run M9.9 W31 multi-language router-trace, zero-q2 vs q2 coding KL & thinking-eval benchmark
    \\                    [-h] [--json] [--models-dir <dir>]
    \\  bench-m91         run M9.1 MiMo-V2.6 & Qwen3.5 G26 192/128 SWA, D15 3L MTP/DFlash+D7 & W30 parity benchmark
    \\                    [-h] [--json]
    \\  bench-m92         run M9.2 GLM-5 (glm_moe_dsa & glm5_next) G27/D15/W30 parity & throughput benchmark
    \\                    [-h] [--json] [--models-dir <dir>]
    \\  bench-m93         run M9.3 Ling-3.1 (bailing_hybrid) W27/G28/D15/C27/W30 & W24 KL calibration suite
    \\                    [-h] [--json] [--models-dir <dir>]
    \\  bench-m94         run M9.4 W28 real-HF header gate, Qwen3.8 & DeepSeek-V4.1 24 GB M4 parity suite
    \\                    [-h] [--json] [--models-dir <dir>]
    \\  peer-worker       start a zero-allocation kqueue expert-parallel peer worker (M7 X1-X3)
    \\                    [-hRV] -l|--listen <ip:port> -m|--amf <path> -c|--config <path> -r|--rank N -w|--world-size N
    \\                    [--partition contiguous|round-robin] [--cluster-transport auto|tcp|rdma]
    \\                    [-R|--strict-tb5-rdma] [--cluster-psk <secret|env:VAR>] [--max-requests N] [-n|--max-tokens N]
    \\                    [-W|--wired-cap-mib N] [-V|--no-verify-crc]
    \\  bench-a2          evaluate real-checkpoint A2 ANE cross-layer expert predictor recall/lead-time
    \\                    [-hV] -m|--amf <path> [-c|--config <path>] [-k|--tokenizer <path>] [-p|--prompt <text>]
    \\                    [--capture-steps N] [--lookahead N] [--ane-predictor <path>] [-V|--no-verify-crc]
    \\  bench-a2-graph    evaluate A2 cross-layer predictor recall on graph-runtime (qwen4-family) models
    \\                    [-hV] -m|--amf <path> [-c|--config <path>] [-k|--tokenizer <path>] [-p|--prompt <text>]
    \\                    [--capture-steps N] [--lookahead N] [--cold-media <sidecar.cold.amf>]
    \\                    [--capture-out <bin>] [--capture-in <bin>] [-V|--no-verify-crc]
    \\  bench-decode      benchmark end-to-end greedy decode on a specific .amf + config.json
    \\                    [-AEhlNRSV] -m|--amf <path> [-c|--config <path>] [--scale-layers N] [--prefill-tokens N]
    \\                    [--decode-steps N] [--cold-experts-per-layer N] [--heat-profile <path>]
    \\                    [--cold-slots N] [--cold-media <sidecar.cold.amf>] [--cold-expert-min-weight <float>] [-W|--wired-cap-mib N] [--io-backend auto|aio|pread]
    \\                    [--prefill-mode auto|gpu|hybrid] [--gpu-prefill-mode wide|tree64]
    \\                    [--prefill-matmul-backend auto|simdgroup|nax] [-N|--strict-nax] [--bus-bandwidth-gbs F]
    \\                    [-S|--strict-live-ram] [--ane-predictor <path>] [--ane-admit-ranks <1..3>] [--ane-policy auto|always|off]
    \\                    [--kv-retire-q8-after-chunks N]
    \\                    [--ple-amf <path>] [--ple-dir <dir>] [--max-loops N] [--loop-adapter-amf <path>]
    \\                    [-E|--loop-early-exit] [--peer <ip:port>] [--rank N] [--world-size N]
    \\                    [--partition contiguous|round-robin] [--cluster-transport auto|tcp|rdma]
    \\                    [--no-two-stage-moe] [--no-g18-fusion]
    \\                    [-R|--strict-tb5-rdma] [--cluster-psk <secret|env:VAR>] [-l|--shutdown-peers] [-A|--no-ane-predictor] [-V|--no-verify-crc]
    \\  decode            run end-to-end native BPE encode -> greedy/stochastic .amf decode -> BPE decode
    \\                    [-AEehlNRSV] -m|--amf <path> [-c|--config <path>] [-k|--tokenizer <path>]
    \\                    -p|--prompt <text> [-n|--max-tokens N] [-t|--temperature T] [--seed N] [-e|--ignore-eos]
    \\                    [--sme-router auto|sme2|gpu] [--kv-retire-q8-after-chunks N]
    \\                    [--image <path.png>] [--vt-test-video hevc|h264]
    \\                    [--ple-amf <path>] [--ple-dir <dir>] [--max-loops N] [--loop-adapter-amf <path>]
    \\                    [--loop-cd|--no-loop-cd] [--loop-cd-max-alpha F] [--loop-cd-beta F]
    \\                    [--loop-cd-exclude-thinking [true|false]] [--no-loop-cd-exclude-thinking]
    \\                    [-E|--loop-early-exit] [--peer <ip:port>] [--rank N] [--world-size N]
    \\                    [--partition contiguous|round-robin] [--cluster-transport auto|tcp|rdma]
    \\                    [-R|--strict-tb5-rdma] [--cluster-psk <secret|env:VAR>] [-l|--shutdown-peers]
    \\                    [--cold-experts-per-layer N] [--heat-profile <path>] [--cold-slots N]
    \\                    [--cold-expert-min-weight <float>] [-W|--wired-cap-mib N] [--io-backend auto|aio|pread]
    \\                    [--prefill-mode auto|gpu|hybrid] [--gpu-prefill-mode wide|tree64]
    \\                    [--prefill-matmul-backend auto|simdgroup|nax] [-N|--strict-nax] [--bus-bandwidth-gbs F]
    \\                    [--act-quant <none|emulate|mxfp8_g32|fp8_g128|nvfp4_g16|fouroversix_mae>]
    \\                    [--reasoning-effort <none|no_think|minimal|low|medium|high|xhigh|max|0.0..0.99>]
    \\                    [--dump-router-trace <path.jsonl>] [--dump-imatrix <path.dat>]
    \\                    [-S|--strict-live-ram] [--ane-predictor <path>] [--ane-admit-ranks <1..3>] [--ane-policy auto|always|off]
    \\                    [--no-two-stage-moe] [--no-g18-fusion] [-A|--no-ane-predictor] [-V|--no-verify-crc]
    \\  collect-imatrix   run the native offline W35 imatrix collector over a calibration corpus -> llama.cpp .dat
    \\                    [-hV] -m|--amf <path.amf> -o|--output <path.dat> [-c|--config <path>] [-k|--tokenizer <path>]
    \\                    [--corpus-jsonl <path.jsonl> | -p|--prompt <text>] [--raw-prompt]
    \\                    [--ple-amf <path>] [--ple-dir <dir>] [--cold-media <sidecar.cold.amf>] [--cold-slots N]
    \\                    [--io-backend auto|ecore-pread|aio-kqueue] [--chunk-size N] [--max-prompts N]
    \\                    [--max-tokens-per-prompt N] [--max-seq-len N] [--shrinkage-prior F]
    \\                    [--no-per-expert-ffn-in] [--dump-hessian <path.ahes>] [--hessian-max-dim N]
    \\                    [--summary-json <path.json>] [-W|--wired-cap-mib N] [-V|--no-verify-crc]
    \\  spec-decode       run speculative decoding (L1 SAM + C6 N-gram + EAGLE/MTP/Small/Self-Recurrent/DSpark/DFlare/DFly2/DMTP)
    \\                    [-AEehlNPRSV] -m|--amf <path> [-c|--config <path>] [-k|--tokenizer <path>] -p|--prompt <text>
    \\                    [-d|--draft-amf <path> --draft-config <path>] [--dmtp-amf <path> --dmtp-config <path>]
    \\                    [-M|--draft-mode l1|eagle3|eagle2|mtp|small|self-recurrent|dspark|dflare|dflash|dflash2|dfly2|dmtp]
    \\                    [--placement auto|gpu|ane|sme2] [--kv-retire-q8-after-chunks N]
    \\                    [--ple-amf <path>] [--ple-dir <dir>] [--max-loops N] [--loop-adapter-amf <path>]
    \\                    [--loop-cd|--no-loop-cd] [--loop-cd-max-alpha F] [--loop-cd-beta F]
    \\                    [--loop-cd-exclude-thinking [true|false]] [--no-loop-cd-exclude-thinking]
    \\                    [-E|--loop-early-exit] [--peer <ip:port>] [--rank N] [--world-size N]
    \\                    [--partition contiguous|round-robin] [--cluster-transport auto|tcp|rdma]
    \\                    [-R|--strict-tb5-rdma] [--cluster-psk <secret|env:VAR>] [-l|--shutdown-peers]
    \\                    [--sme-router auto|sme2|gpu] [--pearl auto|on|off] [--pearl-min-target-ms F]
    \\                    [--ngram-nvme <path>] [--ngram-cache-pages N]
    \\                    [--max-tree-nodes N] [--max-draft-depth N] [--branch-width N]
    \\                    [--top-k N] [-P|--no-prune] [--no-spec-gate] [-t|--temperature T] [--seed N]
    \\                    [--cold-experts-per-layer N] [--heat-profile <path>] [--cold-slots N]
    \\                    [--cold-expert-min-weight <float>] [-W|--wired-cap-mib N] [--io-backend auto|aio|pread]
    \\                    [--prefill-mode auto|gpu|hybrid] [--gpu-prefill-mode wide|tree64]
    \\                    [--prefill-matmul-backend auto|simdgroup|nax] [-N|--strict-nax] [--bus-bandwidth-gbs F]
    \\                    [--act-quant <none|emulate|mxfp8_g32|fp8_g128|nvfp4_g16|fouroversix_mae>]
    \\                    [--reasoning-effort <none|no_think|minimal|low|medium|high|xhigh|max|0.0..0.99>]
    \\                    [-S|--strict-live-ram] [--ane-predictor <path>] [--ane-admit-ranks <1..3>] [--ane-policy auto|always|off]
    \\                    [--no-two-stage-moe] [--no-g18-fusion]
    \\                    [-A|--no-ane-predictor] [-n|--max-tokens N] [-e|--ignore-eos] [-V|--no-verify-crc]
    \\  serve             start the zero-allocation kqueue HTTP/1.1 + SSE inference server (C7, C8, C14, C15, C18, C21, C22, C28, W19, W24)
    \\                    [-ABEhMNPSVq] -m|--amf <path> [-c|--config <path>] [-k|--tokenizer <path>]
    \\                    [-H|--host 127.0.0.1] [-p|--port 8080] [-u|--unix-socket <path>] [-a|--api-key <secret>]
    \\                    [--log-level off|error|info|debug] [-q|--quiet]
    \\                    [--allow-public-no-auth] [--allow-any-host] [--cors-allow-origin <origin|none>] [--max-media-bytes N]
    \\                    [--max-request-bytes N] [--max-prompt-bytes N]
    \\                    [--tls-cert <path>] [--tls-key <path>] [--tls-key-passphrase <secret>] [--tls-passphrase-env <ENV>]
    \\                    [--model-id <id>] [-L|--lora <name>=<path.amlora>] [-D|--disk-prefix-cache <dir> (continuous batching or serial GraphModel/M82Runtime/SpecEngine)]
    \\                    [--vision-sidecar <path.amf>]
    \\                    [--max-seq-len N] [--max-conns N] [--max-active-requests N]
    \\                    [--max-response-bytes N] [--http-read-timeout-ms N]
    \\                    [--act-quant <none|emulate|mxfp8_g32|fp8_g128|nvfp4_g16|fouroversix_mae>]
    \\                    [--batch-mode auto|continuous|serial] [--prefix-cache-chunks N]
    \\                    [--decode-share F] [-M|--adaptive-prefill-narrow on|off]
    \\                    [-B|--message-boundary-cache on|off]
    \\                    [--kv-retire-q8-after-chunks N] [--ngram-pack <domain>=<path.ang>]
    \\                    [-d|--draft-amf <path> --draft-config <path>] [--dmtp-amf <path> --dmtp-config <path>]
    \\                    [--draft-mode l1|eagle3|eagle2|mtp|small|self-recurrent|dspark|dflare|dflash|dflash2|dfly2|dmtp]
    \\                    [--placement auto|gpu|ane|sme2]
    \\                    [--ple-amf <path>] [--ple-dir <dir>] [--max-loops N] [--loop-adapter-amf <path>]
    \\                    [--loop-cd|--no-loop-cd] [--loop-cd-max-alpha F] [--loop-cd-beta F]
    \\                    [--loop-cd-exclude-thinking [true|false]] [--no-loop-cd-exclude-thinking]
    \\                    [-E|--loop-early-exit]
    \\                    [--sme-router auto|sme2|gpu] [--pearl auto|on|off] [--pearl-min-target-ms F]
    \\                    [--ngram-nvme <path>] [--ngram-cache-pages N]
    \\                    [--max-tree-nodes N] [--max-draft-depth N] [--branch-width N]
    \\                    [--top-k N] [-P|--no-prune] [--no-spec-gate]
    \\                    [--cold-experts-per-layer N] [--heat-profile <path>] [--cold-slots N]
    \\                    [--cold-expert-min-weight <float>] [-W|--wired-cap-mib N] [--io-backend auto|aio|pread]
    \\                    [--prefill-mode auto|gpu|hybrid] [--gpu-prefill-mode wide|tree64]
    \\                    [--prefill-matmul-backend auto|simdgroup|nax] [-N|--strict-nax] [--bus-bandwidth-gbs F]
    \\                    [-S|--strict-live-ram] [--ane-predictor <path>] [--ane-admit-ranks <1..3>] [--ane-policy auto|always|off]
    \\                    [--no-two-stage-moe] [--no-g18-fusion] [-A|--no-ane-predictor] [-V|--no-verify-crc]
    \\
;

fn hasHelpFlag(args: []const [:0]const u8) bool {
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) return true;
        if (arg.len >= 2 and arg[0] == '-' and arg[1] != '-') {
            for (arg[1..]) |ch| {
                if (ch == 'h') return true;
            }
        }
    }
    return false;
}

pub fn main(init: std.process.Init) !void {
    const arena = init.arena.allocator();
    const args = try init.minimal.args.toSlice(arena);
    var buffer: [8192]u8 = undefined;
    var stdout: Io.File.Writer = .init(.stdout(), init.io, &buffer);
    const out = &stdout.interface;
    if (args.len >= 2 and std.mem.eql(u8, args[1], "probe")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try probe(args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "ls")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runLs(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "inspect")) {
        if (args.len != 3 or hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runInspect(arena, args[2], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "monitor")) {
        try out.flush();
        try runMonitor(arena, args[2..]);
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "power")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runPower(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "chat")) {
        try out.flush();
        try runChat(arena, args[2..]);
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "verify-amf")) {
        if (args.len != 3 or hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try verifyAmf(arena, args[2], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "quality-gate")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runQualityGate(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "collect-imatrix")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runCollectImatrix(arena, args[2..], out);
        }
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench")) {
        try runBenchAll(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m1")) {
        try runBenchM1(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m2")) {
        try runBenchM2(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m25")) {
        try runBenchM25(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m3")) {
        try runBenchM3(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m4")) {
        try runBenchM4(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m45")) {
        try runBenchM45(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m5")) {
        try runBenchM5(arena, out);
    } else if (args.len == 2 and std.mem.eql(u8, args[1], "bench-m6")) {
        try runBenchM6(arena, out);
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m65")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM65(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m68")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM68(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m69")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM69(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m7")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM7(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m75")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM75(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m78")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM78(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m81")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM81(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m82")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM82(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m825")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM825(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m83")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM83(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m95")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM95(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m96")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM96(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m97")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM97(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m98")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM98(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m99")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM99(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m91")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM91(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m92")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM92(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m93")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM93(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-m94")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchM94(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "peer-worker")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runPeerWorker(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-a2")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchA2(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-a2-graph")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchA2Graph(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "bench-decode")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runBenchDecode(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "decode")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runDecode(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "spec-decode")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runSpecDecode(arena, args[2..], out);
        }
    } else if (args.len >= 2 and std.mem.eql(u8, args[1], "serve")) {
        if (hasHelpFlag(args[2..])) {
            try out.writeAll(usage);
        } else {
            try runServe(arena, args[2..], out);
        }
    } else {
        try out.writeAll(usage);
    }
    try out.flush();
}

fn parseIoBackend(str: []const u8) error{InvalidIoBackend}!aminfer.aio.IoBackend {
    if (std.mem.eql(u8, str, "auto")) return .auto;
    if (std.mem.eql(u8, str, "aio") or std.mem.eql(u8, str, "kqueue_aio") or std.mem.eql(u8, str, "aio-kqueue")) return .kqueue_aio;
    if (std.mem.eql(u8, str, "pread") or std.mem.eql(u8, str, "ecore_pread") or std.mem.eql(u8, str, "ecore-pread")) return .ecore_pread;
    return error.InvalidIoBackend;
}

fn parseVtCodec(str: []const u8) error{InvalidVtCodec}!aminfer.metal.VtCodec {
    if (std.mem.eql(u8, str, "hevc") or std.mem.eql(u8, str, "h265")) return .hevc;
    if (std.mem.eql(u8, str, "h264") or std.mem.eql(u8, str, "avc")) return .h264;
    return error.InvalidVtCodec;
}

fn parseOnOff(str: []const u8) error{InvalidOnOff}!bool {
    if (std.mem.eql(u8, str, "on") or std.mem.eql(u8, str, "true") or std.mem.eql(u8, str, "1")) return true;
    if (std.mem.eql(u8, str, "off") or std.mem.eql(u8, str, "false") or std.mem.eql(u8, str, "0")) return false;
    return error.InvalidOnOff;
}

/// Auto-sizes optional `.ang` N-gram LRU cache pages (`P1-B`, ADR-0020) against
/// live `HOST_VM_INFO64` non-anonymous reclaimable RAM minus safety margin while
/// preserving the single-page operational minimum.
fn scaleOptionalNgramCachePages(
    requested_pages: usize,
    budget_override: ?aminfer.budget.Budget,
    already_wired_bytes: u64,
    strict_live_ram: bool,
) !usize {
    if (requested_pages <= 1) return requested_pages;
    const base_budget = budget_override orelse blk: {
        const facts = try aminfer.sysinfo.Facts.read();
        const dev = try aminfer.metal.Device.open();
        defer dev.close();
        const info = try dev.info();
        break :blk aminfer.budget.Budget.fromHost(facts, info, .{});
    };
    const rem_limit: u64 = if (base_budget.enforce_process_ledger) blk: {
        const accounted = @max(aminfer.budget.currentProcessWiredBytes(), already_wired_bytes);
        break :blk if (base_budget.limit_bytes > accounted) base_budget.limit_bytes - accounted else 0;
    } else blk: {
        break :blk if (base_budget.limit_bytes > already_wired_bytes) base_budget.limit_bytes - already_wired_bytes else 0;
    };
    const rem_budget: aminfer.budget.Budget = .{
        .limit_bytes = rem_limit,
        .binding_limit = base_budget.binding_limit,
        .raw_limit_bytes = rem_limit,
        .enforce_process_ledger = false,
    };
    const snap = try aminfer.vmstat.Snapshot.capture();
    const min_bytes: u64 = aminfer.page.APPLE_PAGE_SIZE;
    const extra_pages: usize = requested_pages - 1;
    const extra_bytes: u64 = @as(u64, extra_pages) * aminfer.page.APPLE_PAGE_SIZE;
    const plan = try rem_budget.planWithLiveRam(
        min_bytes,
        extra_bytes,
        snap.liveZeroSwapReclaimableBytes(),
        .{ .strict_live_ram = strict_live_ram },
    );
    const granted_extra: usize = aminfer.budget.scaleOptionalCount(
        extra_pages,
        aminfer.page.APPLE_PAGE_SIZE,
        plan.granted_optional_cache_bytes,
        0,
    );
    return 1 + granted_extra;
}

const ServeBatchMode = enum {
    auto,
    continuous,
    serial,

    fn parse(str: []const u8) error{InvalidBatchMode}!ServeBatchMode {
        if (std.mem.eql(u8, str, "auto")) return .auto;
        if (std.mem.eql(u8, str, "continuous")) return .continuous;
        if (std.mem.eql(u8, str, "serial")) return .serial;
        return error.InvalidBatchMode;
    }

    fn label(self: ServeBatchMode) []const u8 {
        return switch (self) {
            .auto => "auto",
            .continuous => "continuous",
            .serial => "serial",
        };
    }
};

const NgramPackArg = struct {
    domain: []const u8,
    path: [:0]const u8,
};

fn parseNgramPackArg(arg: [:0]const u8) error{InvalidNgramPackSpec}!NgramPackArg {
    const eq_idx = std.mem.indexOfScalar(u8, arg, '=') orelse return error.InvalidNgramPackSpec;
    if (eq_idx == 0 or eq_idx + 1 >= arg.len) return error.InvalidNgramPackSpec;
    const domain = arg[0..eq_idx];
    if (!aminfer.ngram_nvme.isValidDomainId(domain)) return error.InvalidNgramPackSpec;
    const path: [:0]const u8 = arg[eq_idx + 1 .. :0];
    return .{
        .domain = domain,
        .path = path,
    };
}

const LoraSpecArg = struct {
    name: []const u8,
    path: [:0]const u8,
};

fn parseLoraSpecArg(arg: [:0]const u8) error{InvalidLoraSpec}!LoraSpecArg {
    const eq_idx = std.mem.indexOfScalar(u8, arg, '=') orelse return error.InvalidLoraSpec;
    if (eq_idx == 0 or eq_idx + 1 >= arg.len) return error.InvalidLoraSpec;
    const name = arg[0..eq_idx];
    if (name.len > aminfer.lora.MAX_ADAPTER_NAME_LEN) return error.InvalidLoraSpec;
    for (name) |c| {
        const ok = (c >= 'a' and c <= 'z') or
            (c >= 'A' and c <= 'Z') or
            (c >= '0' and c <= '9') or
            c == '_' or c == '-' or c == '.';
        if (!ok) return error.InvalidLoraSpec;
    }
    const path: [:0]const u8 = arg[eq_idx + 1 .. :0];
    return .{
        .name = name,
        .path = path,
    };
}

fn computeLoraPoolBytes(specs: []const LoraSpecArg) !usize {
    if (specs.len == 0) return aminfer.lora.DEFAULT_LORA_POOL_BYTES;
    var aligned_sum: usize = 0;
    for (specs) |ls| {
        const fd = std.c.open(ls.path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.OpenFailed;
        defer _ = std.c.close(fd);
        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0 or st.size <= 0) return error.OpenFailed;
        const aligned = try aminfer.page.alignUp(@intCast(st.size));
        aligned_sum = std.math.add(usize, aligned_sum, aligned) catch return error.PoolCapExceeded;
    }
    if (aligned_sum > aminfer.lora.MAX_LORA_POOL_BYTES) return error.PoolCapExceeded;
    const headroom: usize = @max(@as(usize, 2 * 1024 * 1024), aligned_sum / 4);
    const with_headroom = try aminfer.page.alignUp(@max(aminfer.lora.DEFAULT_LORA_POOL_BYTES, aligned_sum + headroom));
    return @min(aminfer.lora.MAX_LORA_POOL_BYTES, with_headroom);
}

fn resolveServeGraphUseContinuous(
    batch_mode: ServeBatchMode,
    m82_family: aminfer.m82_runtime.M82Family,
    has_kda_or_dsa: bool,
    has_vision_sidecar: bool,
    use_spec: bool,
    max_active_requests: usize,
) error{InvalidFlagCombination}!bool {
    const is_unsupported = (m82_family != .none) or has_kda_or_dsa;
    return switch (batch_mode) {
        .serial => false,
        .continuous => blk: {
            if (use_spec or is_unsupported) return error.InvalidFlagCombination;
            break :blk true;
        },
        .auto => (!use_spec and !is_unsupported and !has_vision_sidecar and max_active_requests > 1),
    };
}

const ResolvedMetadataPair = struct {
    config: aminfer.amf.ResolvedMetadata,
    tokenizer: aminfer.amf.ResolvedMetadata,
    amf_header_crc32: u32,
    amf_dir_crc32: u32,

    fn deinit(self: *ResolvedMetadataPair, allocator: std.mem.Allocator) void {
        self.tokenizer.deinit(allocator);
        self.config.deinit(allocator);
    }
};

/// Resolves `config.json` and `tokenizer.json` with `ADR-0022` `W18` precedence:
///   1. Explicit CLI flag (`--config` / `--tokenizer`)
///   2. Embedded cold metadata (`__meta.config_json` / `__meta.tokenizer_json`) inside `amf_path`
///   3. Sidecar `config.json` / `tokenizer.json` next to `amf_path`
fn resolveConfigAndTokenizerAlloc(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    explicit_config_path: ?[:0]const u8,
    explicit_tokenizer_path: ?[:0]const u8,
) !ResolvedMetadataPair {
    var amf_file = try aminfer.amf.AmfFile.open(allocator, amf_path);
    defer amf_file.close(allocator);

    var cfg_meta = try aminfer.amf.resolveConfigJsonAlloc(
        allocator,
        &amf_file,
        amf_path,
        if (explicit_config_path) |p| @as([]const u8, p) else null,
    );
    errdefer cfg_meta.deinit(allocator);

    const tok_meta = try aminfer.amf.resolveTokenizerJsonAlloc(
        allocator,
        &amf_file,
        amf_path,
        if (explicit_tokenizer_path) |p| @as([]const u8, p) else null,
    );
    return .{
        .config = cfg_meta,
        .tokenizer = tok_meta,
        .amf_header_crc32 = amf_file.parsed.header.header_crc32,
        .amf_dir_crc32 = amf_file.parsed.header.directory_crc32,
    };
}

fn resolveConfigOnlyAlloc(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    explicit_config_path: ?[:0]const u8,
) !aminfer.amf.ResolvedMetadata {
    var amf_file = try aminfer.amf.AmfFile.open(allocator, amf_path);
    defer amf_file.close(allocator);
    return aminfer.amf.resolveConfigJsonAlloc(
        allocator,
        &amf_file,
        amf_path,
        if (explicit_config_path) |p| @as([]const u8, p) else null,
    );
}

fn writeRetiredKvStats(
    prefix: []const u8,
    retired_chunks: u32,
    events: u64,
    active_bytes: u64,
    retired_bytes: u64,
    out: *Io.Writer,
) !void {
    try out.print(
        \\{s}.retired_kv_chunks         {d} (events={d})
        \\{s}.kv_wired_mib              active={d:.2} retired_q8={d:.2}
        \\
    , .{
        prefix,
        retired_chunks,
        events,
        prefix,
        @as(f64, @floatFromInt(active_bytes)) / (1024.0 * 1024.0),
        @as(f64, @floatFromInt(retired_bytes)) / (1024.0 * 1024.0),
    });
}

/// Zero-allocation domain `.ang` lookup on the user-content tail of a tokenized
/// prompt (stripping trailing ChatML role/end tokens so real corpus 4-grams hit).
fn queryNgramPromptTail(
    reg: *aminfer.ngram_nvme.DomainNgramRegistry,
    tok: *const aminfer.tokenizer.Tokenizer,
    domain: []const u8,
    prompt_tokens: []const u32,
    err_counter: *u64,
) void {
    if (prompt_tokens.len < 2) return;
    const im_end = tok.addedTokenId("<|im_end|>");
    var end: usize = prompt_tokens.len;
    // Locate the final user `<|im_end|>` boundary when ChatML framing is present.
    if (im_end) |end_id| {
        var idx: usize = prompt_tokens.len;
        while (idx > 0) {
            idx -= 1;
            if (prompt_tokens[idx] == end_id) {
                end = idx;
                break;
            }
        }
    }
    while (end > 0 and tok.isSpecialToken(prompt_tokens[end - 1])) {
        end -= 1;
    }
    if (end < 2) end = prompt_tokens.len;
    const dom_opt: ?[]const u8 = if (domain.len > 0) domain else null;
    var tmp_cont: [aminfer.ngram_nvme.MAX_CONT_LEN]u32 = undefined;
    if (reg.queryDomain(dom_opt, prompt_tokens[0..end], &tmp_cont)) |_| {} else |_| {
        err_counter.* += 1;
    }
}

fn buildBudgetOverride(wired_cap_mib: ?u64) !?aminfer.budget.Budget {
    const cap_mib = wired_cap_mib orelse return null;
    if (cap_mib == 0) return error.InvalidBudgetCap;
    const facts = try aminfer.sysinfo.Facts.read();
    const device = try aminfer.metal.Device.open();
    defer device.close();
    const info = try device.info();
    return aminfer.budget.Budget.fromHost(facts, info, .{
        .configured_cap = cap_mib << 20,
    });
}

/// Checks an additional allocation (`additional_bytes`) against `budget_override` (or
/// host wired budget) without double-counting `already_wired_bytes` when
/// `enforce_process_ledger` already includes live `WiredRegion`s (`F5`).
fn checkAdditionalWiredPlan(
    budget_override: ?aminfer.budget.Budget,
    already_wired_bytes: u64,
    additional_bytes: u64,
) !void {
    const b = budget_override orelse blk: {
        const facts = try aminfer.sysinfo.Facts.read();
        const device = try aminfer.metal.Device.open();
        defer device.close();
        const info = try device.info();
        break :blk aminfer.budget.Budget.fromHost(facts, info, .{});
    };
    if (b.enforce_process_ledger) {
        const live = aminfer.budget.currentProcessWiredBytes();
        const unaccounted = if (already_wired_bytes > live) already_wired_bytes - live else 0;
        try b.checkPlan(unaccounted + additional_bytes);
    } else {
        try b.checkPlan(already_wired_bytes + additional_bytes);
    }
}

/// Resolves an explicit `--cluster-psk` (`<secret>` or `env:VAR`) or `AMINFER_CLUSTER_PSK`
/// environment variable (`L5`). Rejects empty strings so misconfigurations fail loudly.
fn resolveClusterPskSlice(cli_psk: ?[]const u8) !?[]const u8 {
    if (cli_psk) |raw| {
        if (raw.len == 0) return error.InvalidFlagValue;
        if (std.mem.startsWith(u8, raw, "env:")) {
            const var_name = raw["env:".len..];
            if (var_name.len == 0 or var_name.len >= 256) return error.InvalidFlagValue;
            if (std.mem.indexOfScalar(u8, var_name, 0) != null) return error.InvalidFlagValue;
            var env_z: [256]u8 = undefined;
            @memcpy(env_z[0..var_name.len], var_name);
            env_z[var_name.len] = 0;
            const val_c = std.c.getenv(@ptrCast(&env_z)) orelse return error.MissingClusterPskEnv;
            const val = std.mem.span(val_c);
            if (val.len == 0) return error.InvalidFlagValue;
            return val;
        }
        return raw;
    }
    if (std.c.getenv("AMINFER_CLUSTER_PSK")) |val_c| {
        const val = std.mem.span(val_c);
        if (val.len == 0) return error.InvalidFlagValue;
        return val;
    }
    return null;
}

fn writeColdExpertStats(prefix: []const u8, stats: aminfer.qwen3.ColdExpertStats, out: *Io.Writer) !void {
    const ct = stats.cache_telemetry;
    try out.print(
        \\{s}.cold_experts              {d}
        \\{s}.cold_slots                {d}
        \\{s}.cold_io_backend           {s}
        \\{s}.cold_ane_predictor        {s} (uses_ne={s}, compile_ms={d:.1})
        \\{s}.cold_hot_hits             {d}
        \\{s}.cold_cache_hits           {d}
        \\{s}.cold_prefetch_hits        {d}
        \\{s}.cold_sync_misses          {d}
        \\{s}.cold_prefetch_hit_rate    {d:.3}
        \\{s}.cold_hit_rate             {d:.3}
        \\
    , .{
        prefix,                                           stats.total_cold_experts,
        prefix,                                           stats.slot_count,
        prefix,                                           stats.io_backend.label(),
        prefix,                                           if (stats.ane_predictor_active) "on" else "off",
        if (stats.ane_predictor_uses_ne) "yes" else "no", stats.ane_predictor_compile_ms,
        prefix,                                           ct.hot_hits,
        prefix,                                           ct.cache_hits,
        prefix,                                           ct.prefetch_hits,
        prefix,                                           ct.sync_misses,
        prefix,                                           ct.prefetchHitRate(),
        prefix,                                           ct.coldHitRate(),
    });
    try out.print(
        \\{s}.cold_bytes_read           {d}
        \\{s}.cold_evictions            {d}
        \\{s}.cold_unused_prefetched    {d}
        \\{s}.cold_unused_prefetched_resident {d}
        \\{s}.cold_session_promotions   {d}
        \\{s}.cold_promoted_hits        {d}
        \\{s}.cold_probation_evictions  {d}
        \\{s}.cold_skipped_min_weight   {d}
        \\{s}.cold_prefetch_wait_us     {d:.1}
        \\{s}.cold_sync_miss_wait_us    {d:.1}
        \\{s}.cold_acquire_wall_us      {d:.1}
        \\
    , .{
        prefix, ct.bytes_read,
        prefix, ct.evictions,
        prefix, ct.unused_prefetched_experts,
        prefix, ct.unused_prefetched_resident,
        prefix, ct.session_promotions,
        prefix, ct.promoted_hits,
        prefix, ct.probation_evictions,
        prefix, ct.cold_skipped_min_weight,
        prefix, ct.prefetchWaitUs(),
        prefix, ct.syncMissWaitUs(),
        prefix, ct.acquireWallUs(),
    });
}

fn writeDecodePhaseTimings(prefix: []const u8, pt: aminfer.graph.DecodePhaseTimings, out: *Io.Writer) !void {
    try out.print(
        \\{s}.phase.flush_frame_us           {d:.1}
        \\{s}.phase.flush_frame_count        {d}
        \\{s}.phase.prepare_ple_us           {d:.1}
        \\{s}.phase.prepare_ple_count        {d}
        \\{s}.phase.acquire_cold_us          {d:.1}
        \\{s}.phase.acquire_cold_count       {d}
        \\{s}.phase.drain_ane_us             {d:.1}
        \\{s}.phase.drain_ane_count          {d}
        \\{s}.phase.drain_ane_overlapped     {d}
        \\{s}.phase.drain_ane_poll_hits      {d}
        \\{s}.phase.ane_active_layers        {d}
        \\{s}.phase.ane_bypass_layers        {d}
        \\{s}.phase.ane_bypass_transitions   {d}
        \\{s}.phase.early_ple_frame_commits  {d}
        \\{s}.phase.two_stage_moe_overlaps   {d}
        \\{s}.phase.two_stage_moe_wait_us    {d:.1}
        \\
    , .{
        prefix, pt.flushFrameUs(),
        prefix, pt.flush_frame_count,
        prefix, pt.preparePleUs(),
        prefix, pt.prepare_ple_count,
        prefix, pt.acquireColdUs(),
        prefix, pt.acquire_cold_count,
        prefix, pt.drainAneUs(),
        prefix, pt.drain_ane_count,
        prefix, pt.drain_ane_overlapped_count,
        prefix, pt.drain_ane_poll_hits,
        prefix, pt.ane_active_layers,
        prefix, pt.ane_bypass_layers,
        prefix, pt.ane_bypass_transitions,
        prefix, pt.early_ple_frame_commits,
        prefix, pt.two_stage_moe_overlaps,
        prefix, pt.twoStageMoeWaitUs(),
    });
}

fn writeLoadPhaseTimings(prefix: []const u8, lt: aminfer.amf.LoadTimings, out: *Io.Writer) !void {
    try out.print(
        \\{s}.load.total_ms                {d:.3}
        \\{s}.load.open_ms                 {d:.3}
        \\{s}.load.mlock_ms                {d:.3}
        \\{s}.load.pread_ms                {d:.3}
        \\{s}.load.crc_ms                  {d:.3}
        \\{s}.load.setup_ms                {d:.3}
        \\{s}.load.bytes_read              {d}
        \\{s}.load.coalesced_reads         {d}
        \\{s}.load.workers                 {d}
        \\{s}.load.verify_crcs             {s}
        \\
    , .{
        prefix, lt.totalMs(),
        prefix, lt.openMs(),
        prefix, lt.mlockMs(),
        prefix, lt.preadMs(),
        prefix, lt.crcMs(),
        prefix, lt.setupMs(),
        prefix, lt.bytes_read,
        prefix, lt.coalesced_reads,
        prefix, lt.worker_threads,
        prefix, if (lt.verify_crcs) "on" else "off",
    });
}

fn parseColdExpertMinWeight(raw: []const u8) !f32 {
    const val = std.fmt.parseFloat(f32, raw) catch return error.InvalidFlagValue;
    if (!std.math.isFinite(val) or val < 0.0 or val >= 1.0) return error.InvalidFlagValue;
    return val;
}

fn parseAneAdmitRanks(raw: []const u8) !u32 {
    if (raw.len == 0) return error.InvalidFlagValue;
    const val = std.fmt.parseInt(u32, raw, 10) catch return error.InvalidFlagValue;
    if (val < 1 or val > 3) return error.InvalidFlagValue;
    return val;
}

fn tryParseAneAdmitRanksFlag(args: []const [:0]const u8, idx: *usize, out: *u32, explicit_out: *bool) !bool {
    const flag = args[idx.*];
    if (std.mem.eql(u8, flag, "--ane-admit-ranks")) {
        idx.* += 1;
        if (idx.* >= args.len) return error.MissingFlagValue;
        out.* = try parseAneAdmitRanks(args[idx.*]);
        explicit_out.* = true;
        return true;
    }
    if (std.mem.startsWith(u8, flag, "--ane-admit-ranks=")) {
        out.* = try parseAneAdmitRanks(flag["--ane-admit-ranks=".len..]);
        explicit_out.* = true;
        return true;
    }
    return false;
}

fn tryParseAnePolicyFlag(
    args: []const [:0]const u8,
    idx: *usize,
    out: *aminfer.graph.AnePolicy,
    explicit_out: *bool,
) !bool {
    const flag = args[idx.*];
    if (std.mem.eql(u8, flag, "--ane-policy")) {
        idx.* += 1;
        if (idx.* >= args.len) return error.MissingFlagValue;
        out.* = try aminfer.graph.AnePolicy.parse(args[idx.*]);
        explicit_out.* = true;
        return true;
    }
    if (std.mem.startsWith(u8, flag, "--ane-policy=")) {
        out.* = try aminfer.graph.AnePolicy.parse(flag["--ane-policy=".len..]);
        explicit_out.* = true;
        return true;
    }
    return false;
}

fn resolveAnePolicyFlags(
    enable_ane_predictor: *bool,
    ane_policy: *aminfer.graph.AnePolicy,
    ane_policy_explicit: bool,
) !void {
    if (!enable_ane_predictor.* and ane_policy_explicit and ane_policy.* != .off) {
        return error.InvalidFlagCombination;
    }
    if (!enable_ane_predictor.*) {
        ane_policy.* = .off;
    } else if (ane_policy.* == .off) {
        enable_ane_predictor.* = false;
    }
}

fn validateNonGraphAneAdmitRanks(ane_admit_ranks_explicit: bool) !void {
    if (ane_admit_ranks_explicit) return error.UnsupportedAneAdmitRanks;
}

fn validateNonGraphAneFlags(ane_admit_ranks_explicit: bool, ane_policy_explicit: bool) !void {
    try validateNonGraphAneAdmitRanks(ane_admit_ranks_explicit);
    if (ane_policy_explicit) return error.UnsupportedAnePolicy;
}

/// H2 fail-closed guard (`M9.18.1` / `M9.22` / `M9.25`): `R10` `DiskPrefixCache`
/// is wired into continuous-batching `serve` (`Qwen3BatchRuntime` /
/// `GraphBatchRuntime`), `Qwen3 chat`, and serial `GraphModel` / `M82Runtime` /
/// `SpecEngine` `serve` / `chat`. Refuse `--disk-prefix-cache` / `-D` upfront
/// for the remaining unwired serial `Qwen3Model` `serve` path rather than
/// silently ignoring it.
fn validateDiskPrefixCacheFlag(disk_prefix_cache_dir: ?[]const u8) error{DiskPrefixCacheNotWired}!void {
    if (disk_prefix_cache_dir != null) {
        if (!@import("builtin").is_test) {
            std.debug.print(
                "error: --disk-prefix-cache (-D) requires continuous batching in `serve` (not wired for `chat` or `serve --batch-mode serial`)\n",
                .{},
            );
        }
        return error.DiskPrefixCacheNotWired;
    }
}

fn writeServeDiskPrefixStats(out: *Io.Writer, dps_opt: anytype) !void {
    const dps = dps_opt orelse return;
    try out.print(
        \\serve.disk_prefix_spills_completed            {d}
        \\serve.disk_prefix_reloads_hit                 {d}
        \\serve.disk_prefix_reloads_miss                {d}
        \\serve.disk_prefix_bytes_written               {d}
        \\serve.disk_prefix_bytes_read                  {d}
        \\serve.disk_prefix_spills_rejected_low_hits    {d}
        \\serve.disk_prefix_spills_rejected_daily_budget {d}
        \\serve.disk_prefix_dir_evictions               {d}
        \\serve.disk_prefix_orphans_cleaned             {d}
        \\
    , .{
        dps.spills_completed,
        dps.reloads_hit,
        dps.reloads_miss,
        dps.bytes_written,
        dps.bytes_read,
        dps.spills_rejected_low_hits,
        dps.spills_rejected_daily_budget,
        dps.dir_evictions,
        dps.orphans_cleaned,
    });
}

fn readFileAllocPosix(allocator: std.mem.Allocator, path: [:0]const u8, max_bytes: usize) ![]u8 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);

    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.FileStatFailed;
    if (st.size < 0) return error.InvalidFileSize;
    const size: usize = @intCast(st.size);
    if (size > max_bytes) return error.FileTooLarge;

    const buf = try allocator.alloc(u8, size);
    errdefer allocator.free(buf);

    var done: usize = 0;
    while (done < size) {
        const rc = std.c.read(fd, buf.ptr + done, size - done);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.FileReadFailed;
        }
        if (rc == 0) return error.UnexpectedEof;
        done += @intCast(rc);
    }
    return buf;
}

fn hashFileSha256Posix(path: [:0]const u8, max_bytes: usize) ![32]u8 {
    const fd = std.c.open(path.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return error.FileOpenFailed;
    defer _ = std.c.close(fd);

    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0) return error.FileStatFailed;
    if (st.size <= 0) return error.InvalidFileSize;
    const size: usize = @intCast(st.size);
    if (size > max_bytes) return error.FileTooLarge;

    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    var buf: [16384]u8 = undefined;
    var done: usize = 0;
    while (done < size) {
        const want = @min(buf.len, size - done);
        const rc = std.c.read(fd, &buf, want);
        if (rc < 0) {
            if (std.c.errno(rc) == .INTR) continue;
            return error.FileReadFailed;
        }
        if (rc == 0) return error.UnexpectedEof;
        const n: usize = @intCast(rc);
        hasher.update(buf[0..n]);
        done += n;
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

/// Estimates wired memory needed by an external draft `.amf` plus SME2/GPU draft
/// workspace (`file_bytes + 96 MiB`, or `256 MiB + 96 MiB` if `stat` fails) so
/// `GraphModel`'s auto-sized `ExpertSlotPool` never overshoots zero-swap RAM.
fn estimateExternalDraftReserveBytes(draft_path_opt: ?[]const u8) u64 {
    const raw_path = draft_path_opt orelse return 0;
    if (raw_path.len == 0) return 0;
    const fallback_bytes: u64 = 256 * 1024 * 1024;
    const workspace_bytes: u64 = 96 * 1024 * 1024;
    if (raw_path.len >= 4096) return fallback_bytes +| workspace_bytes;
    var path_buf: [4096]u8 = undefined;
    @memcpy(path_buf[0..raw_path.len], raw_path);
    path_buf[raw_path.len] = 0;
    const path_z: [*:0]const u8 = path_buf[0..raw_path.len :0];
    const fd = std.c.open(path_z, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return fallback_bytes +| workspace_bytes;
    defer _ = std.c.close(fd);
    var st: std.c.Stat = undefined;
    if (std.c.fstat(fd, &st) != 0 or st.size < 0 or (st.mode & std.c.S.IFMT) != std.c.S.IFREG) {
        return fallback_bytes +| workspace_bytes;
    }
    const file_bytes: u64 = @intCast(st.size);
    return file_bytes +| workspace_bytes;
}

fn estimateCombinedDraftReserveBytes(first_opt: ?[]const u8, second_opt: ?[]const u8) u64 {
    return estimateExternalDraftReserveBytes(first_opt) +| estimateExternalDraftReserveBytes(second_opt);
}

fn tryParseDmtpDraftFlag(
    args: []const [:0]const u8,
    idx: *usize,
    dmtp_amf_path: *?[:0]const u8,
    dmtp_config_path: *?[:0]const u8,
) error{ MissingFlagValue, InvalidFlagValue }!bool {
    const flag = args[idx.*];
    if (std.mem.eql(u8, flag, "--dmtp-amf")) {
        idx.* += 1;
        if (idx.* >= args.len) return error.MissingFlagValue;
        if (args[idx.*].len == 0 or std.mem.indexOfScalar(u8, args[idx.*], 0) != null) return error.InvalidFlagValue;
        dmtp_amf_path.* = args[idx.*];
        return true;
    } else if (std.mem.startsWith(u8, flag, "--dmtp-amf=")) {
        const val: [:0]const u8 = flag["--dmtp-amf=".len..];
        if (val.len == 0 or std.mem.indexOfScalar(u8, val, 0) != null) return error.InvalidFlagValue;
        dmtp_amf_path.* = val;
        return true;
    } else if (std.mem.eql(u8, flag, "--dmtp-config")) {
        idx.* += 1;
        if (idx.* >= args.len) return error.MissingFlagValue;
        if (args[idx.*].len == 0 or std.mem.indexOfScalar(u8, args[idx.*], 0) != null) return error.InvalidFlagValue;
        dmtp_config_path.* = args[idx.*];
        return true;
    } else if (std.mem.startsWith(u8, flag, "--dmtp-config=")) {
        const val: [:0]const u8 = flag["--dmtp-config=".len..];
        if (val.len == 0 or std.mem.indexOfScalar(u8, val, 0) != null) return error.InvalidFlagValue;
        dmtp_config_path.* = val;
        return true;
    }
    return false;
}

fn validateDmtpFlagCombination(
    draft_mode: ?aminfer.draft.DraftMode,
    dmtp_amf_path: ?[:0]const u8,
    dmtp_config_path: ?[:0]const u8,
) error{InvalidFlagCombination}!void {
    if ((dmtp_amf_path != null or dmtp_config_path != null) and draft_mode != null and draft_mode.? != .dmtp) {
        return error.InvalidFlagCombination;
    }
}

const M6GraphCliFlags = struct {
    ple_amf_paths: [16][:0]const u8 = @splat(""),
    ple_amf_count: usize = 0,
    ple_dir: ?[]const u8 = null,
    max_loops: ?u32 = null,
    loop_adapter_amf_path: ?[:0]const u8 = null,
    vision_sidecar_path: ?[:0]const u8 = null,
    vision_cache_mib: u32 = 32,
    loop_early_exit: bool = false,
    no_two_stage_moe: bool = false,
    no_g18_fusion: bool = false,

    fn pleSlice(self: *const M6GraphCliFlags) []const [:0]const u8 {
        return self.ple_amf_paths[0..self.ple_amf_count];
    }

    fn appendPle(self: *M6GraphCliFlags, path: [:0]const u8) error{ TooManyPleShards, InvalidFlagCombination }!void {
        if (self.ple_dir != null) return error.InvalidFlagCombination;
        if (self.ple_amf_count >= self.ple_amf_paths.len) return error.TooManyPleShards;
        self.ple_amf_paths[self.ple_amf_count] = path;
        self.ple_amf_count += 1;
    }

    fn setPleDir(self: *M6GraphCliFlags, dir: []const u8) error{ InvalidFlagValue, InvalidFlagCombination }!void {
        if (dir.len == 0 or std.mem.indexOfScalar(u8, dir, 0) != null) return error.InvalidFlagValue;
        if (self.ple_amf_count > 0) return error.InvalidFlagCombination;
        self.ple_dir = dir;
    }

    fn tryParseFlag(self: *M6GraphCliFlags, args: []const [:0]const u8, i: *usize) !bool {
        const flag = args[i.*];
        if (std.mem.eql(u8, flag, "--ple-amf")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            try self.appendPle(args[i.*]);
            return true;
        } else if (std.mem.eql(u8, flag, "--ple-dir")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            try self.setPleDir(args[i.*]);
            return true;
        } else if (std.mem.startsWith(u8, flag, "--ple-dir=")) {
            try self.setPleDir(flag["--ple-dir=".len..]);
            return true;
        } else if (std.mem.eql(u8, flag, "--max-loops")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            const v = try std.fmt.parseInt(u32, args[i.*], 10);
            if (v == 0) return error.InvalidFlagValue;
            self.max_loops = v;
            return true;
        } else if (std.mem.startsWith(u8, flag, "--max-loops=")) {
            const v = try std.fmt.parseInt(u32, flag["--max-loops=".len..], 10);
            if (v == 0) return error.InvalidFlagValue;
            self.max_loops = v;
            return true;
        } else if (std.mem.eql(u8, flag, "--loop-adapter-amf")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.loop_adapter_amf_path = args[i.*];
            return true;
        } else if (std.mem.eql(u8, flag, "--vision-sidecar")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.vision_sidecar_path = args[i.*];
            return true;
        } else if (std.mem.eql(u8, flag, "--vision-cache-mib")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.vision_cache_mib = try std.fmt.parseInt(u32, args[i.*], 10);
            return true;
        } else if (std.mem.startsWith(u8, flag, "--vision-cache-mib=")) {
            self.vision_cache_mib = try std.fmt.parseInt(u32, flag["--vision-cache-mib=".len..], 10);
            return true;
        } else if (std.mem.eql(u8, flag, "--loop-early-exit")) {
            self.loop_early_exit = true;
            return true;
        } else if (std.mem.eql(u8, flag, "--no-two-stage-moe")) {
            self.no_two_stage_moe = true;
            return true;
        } else if (std.mem.eql(u8, flag, "--no-g18-fusion")) {
            self.no_g18_fusion = true;
            return true;
        }
        return false;
    }
};

/// Applies `M9.15` (`G31`/`C5`) runtime A/B ablation toggles on a loaded `GraphModel`,
/// preserving `true` defaults when `--no-two-stage-moe` / `--no-g18-fusion` are omitted.
fn applyM6GraphRuntimeFlags(model: *aminfer.graph.GraphModel, m6: M6GraphCliFlags) void {
    model.enable_two_stage_moe_overlap = !m6.no_two_stage_moe;
    model.enable_g18_fusion = !m6.no_g18_fusion;
}

const M69CliFlags = struct {
    prefill_backend_mode: aminfer.dequant.PrefillBackendMode = .auto,
    strict_nax: bool = false,
    bus_bandwidth_gbs: ?f64 = null,

    fn tryParseFlag(self: *M69CliFlags, args: []const [:0]const u8, i: *usize) !bool {
        const flag = args[i.*];
        if (std.mem.eql(u8, flag, "--prefill-matmul-backend")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.prefill_backend_mode = aminfer.dequant.PrefillBackendMode.parse(args[i.*]) orelse
                return error.InvalidPrefillMatmulBackend;
            return true;
        } else if (std.mem.eql(u8, flag, "--strict-nax") or std.mem.eql(u8, flag, "-N")) {
            self.strict_nax = true;
            return true;
        } else if (std.mem.eql(u8, flag, "--bus-bandwidth-gbs")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            const v = try std.fmt.parseFloat(f64, args[i.*]);
            if (!std.math.isFinite(v) or v <= 0.0) return error.InvalidBusBandwidthGbs;
            self.bus_bandwidth_gbs = v;
            return true;
        }
        return false;
    }
};

fn parseM69Args(args: []const [:0]const u8) !M69CliFlags {
    var m69: M69CliFlags = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (try m69.tryParseFlag(args, &i)) continue;
        const flag = args[i];
        if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-') {
            for (flag[1..]) |ch| {
                switch (ch) {
                    'N' => m69.strict_nax = true,
                    'h' => {},
                    else => return error.UnknownFlag,
                }
            }
            continue;
        }
        return error.UnknownFlag;
    }
    return m69;
}

const M81CliFlags = struct {
    act_quant_policy: aminfer.quant_formats.ActQuantPolicy = .none,
    reasoning_effort: ?aminfer.chat_template.ReasoningEffort = null,
    max_response_bytes: ?usize = null,
    http_read_timeout_ms: u32 = 30_000,

    fn tryParseFlag(self: *M81CliFlags, args: []const [:0]const u8, i: *usize, allow_http_flags: bool) !bool {
        const flag = args[i.*];
        if (std.mem.eql(u8, flag, "--act-quant")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.act_quant_policy = aminfer.quant_formats.ActQuantPolicy.parse(args[i.*]) orelse
                return error.InvalidActQuantPolicy;
            return true;
        } else if (std.mem.startsWith(u8, flag, "--act-quant=")) {
            const val = flag["--act-quant=".len..];
            self.act_quant_policy = aminfer.quant_formats.ActQuantPolicy.parse(val) orelse
                return error.InvalidActQuantPolicy;
            return true;
        } else if (std.mem.eql(u8, flag, "--reasoning-effort")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.reasoning_effort = try aminfer.chat_template.ReasoningEffort.parseCliArg(args[i.*]);
            return true;
        } else if (std.mem.startsWith(u8, flag, "--reasoning-effort=")) {
            const val = flag["--reasoning-effort=".len..];
            self.reasoning_effort = try aminfer.chat_template.ReasoningEffort.parseCliArg(val);
            return true;
        } else if (allow_http_flags and std.mem.eql(u8, flag, "--max-response-bytes")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            const n = try std.fmt.parseInt(usize, args[i.*], 10);
            if (n == 0) return error.InvalidFlagValue;
            self.max_response_bytes = n;
            return true;
        } else if (allow_http_flags and std.mem.startsWith(u8, flag, "--max-response-bytes=")) {
            const val = flag["--max-response-bytes=".len..];
            const n = try std.fmt.parseInt(usize, val, 10);
            if (n == 0) return error.InvalidFlagValue;
            self.max_response_bytes = n;
            return true;
        } else if (allow_http_flags and std.mem.eql(u8, flag, "--http-read-timeout-ms")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            const n = try std.fmt.parseInt(u32, args[i.*], 10);
            if (n == 0) return error.InvalidFlagValue;
            self.http_read_timeout_ms = n;
            return true;
        } else if (allow_http_flags and std.mem.startsWith(u8, flag, "--http-read-timeout-ms=")) {
            const val = flag["--http-read-timeout-ms=".len..];
            const n = try std.fmt.parseInt(u32, val, 10);
            if (n == 0) return error.InvalidFlagValue;
            self.http_read_timeout_ms = n;
            return true;
        }
        return false;
    }
};

const LoopCdCliFlags = struct {
    enabled: bool = false,
    max_alpha: f32 = 0.5,
    beta: f32 = 0.1,
    exclude_thinking: bool = true,

    fn parseAlpha(raw: []const u8) !f32 {
        const v = std.fmt.parseFloat(f32, raw) catch return error.InvalidFlagValue;
        if (!std.math.isFinite(v) or v < 0.0 or v > 4.0) return error.InvalidFlagValue;
        return v;
    }

    fn parseBeta(raw: []const u8) !f32 {
        const v = std.fmt.parseFloat(f32, raw) catch return error.InvalidFlagValue;
        if (!std.math.isFinite(v) or v <= 0.0 or v > 1.0) return error.InvalidFlagValue;
        return v;
    }

    fn parseBoolOpt(raw: []const u8) ?bool {
        if (std.mem.eql(u8, raw, "true") or std.mem.eql(u8, raw, "on") or std.mem.eql(u8, raw, "1")) return true;
        if (std.mem.eql(u8, raw, "false") or std.mem.eql(u8, raw, "off") or std.mem.eql(u8, raw, "0")) return false;
        return null;
    }

    fn tryParseFlag(self: *LoopCdCliFlags, args: []const [:0]const u8, i: *usize) !bool {
        const flag = args[i.*];
        if (std.mem.eql(u8, flag, "--loop-cd")) {
            self.enabled = true;
            return true;
        } else if (std.mem.eql(u8, flag, "--no-loop-cd")) {
            self.enabled = false;
            return true;
        } else if (std.mem.eql(u8, flag, "--loop-cd-max-alpha")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.max_alpha = try parseAlpha(args[i.*]);
            return true;
        } else if (std.mem.startsWith(u8, flag, "--loop-cd-max-alpha=")) {
            self.max_alpha = try parseAlpha(flag["--loop-cd-max-alpha=".len..]);
            return true;
        } else if (std.mem.eql(u8, flag, "--loop-cd-beta")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.beta = try parseBeta(args[i.*]);
            return true;
        } else if (std.mem.startsWith(u8, flag, "--loop-cd-beta=")) {
            self.beta = try parseBeta(flag["--loop-cd-beta=".len..]);
            return true;
        } else if (std.mem.eql(u8, flag, "--loop-cd-exclude-thinking")) {
            if (i.* + 1 < args.len) {
                if (parseBoolOpt(args[i.* + 1])) |b| {
                    i.* += 1;
                    self.exclude_thinking = b;
                    return true;
                } else if (!std.mem.startsWith(u8, args[i.* + 1], "-")) {
                    return error.InvalidFlagValue;
                }
            }
            self.exclude_thinking = true;
            return true;
        } else if (std.mem.startsWith(u8, flag, "--loop-cd-exclude-thinking=")) {
            self.exclude_thinking = parseBoolOpt(flag["--loop-cd-exclude-thinking=".len..]) orelse return error.InvalidFlagValue;
            return true;
        } else if (std.mem.eql(u8, flag, "--no-loop-cd-exclude-thinking")) {
            self.exclude_thinking = false;
            return true;
        }
        return false;
    }
};

fn loopCdConfigFromCli(flags: LoopCdCliFlags, max_loops: ?u32) aminfer.loop_cd.LoopCdConfig {
    return .{
        .enabled = flags.enabled,
        .max_alpha = flags.max_alpha,
        .beta = flags.beta,
        .exclude_thinking = flags.exclude_thinking,
        .max_loops_override = max_loops orelse 0,
        .adaptive_alpha = true,
    };
}

fn loopCdConfigFromHttp(p: aminfer.server.LoopCdRequestParams) aminfer.loop_cd.LoopCdConfig {
    return .{
        .enabled = p.enabled,
        .max_alpha = p.max_alpha,
        .beta = p.beta,
        .exclude_thinking = p.exclude_thinking,
        .max_loops_override = p.max_loops,
        .adaptive_alpha = true,
    };
}

fn loopCdConfigFromTurn(req: *const aminfer.chat_repl.TurnRequest) aminfer.loop_cd.LoopCdConfig {
    return .{
        .enabled = req.loop_cd,
        .max_alpha = req.loop_cd_max_alpha,
        .beta = req.loop_cd_beta,
        .exclude_thinking = req.loop_cd_exclude_thinking,
        .max_loops_override = req.max_loops,
        .adaptive_alpha = true,
    };
}

fn tokenBytesForLoopCd(tok: *const aminfer.tokenizer.Tokenizer, tid: u32) ?[]const u8 {
    if (tid >= tok.vocabSize()) return null;
    return tok.tokenBytes(tid) catch |err| switch (err) {
        error.UnknownTokenId, error.BufferTooSmall => null,
    };
}

fn tokenBytesForSpecLoopCd(ctx: ?*const anyopaque, token_id: u32) ?[]const u8 {
    const tok: *const aminfer.tokenizer.Tokenizer = @ptrCast(@alignCast(ctx orelse return null));
    return tokenBytesForLoopCd(tok, token_id);
}

fn observeGraphLoopCdToken(
    model: *aminfer.graph.GraphModel,
    tok: *const aminfer.tokenizer.Tokenizer,
    tid: u32,
) void {
    if (tokenBytesForLoopCd(tok, tid)) |tb| {
        model.observeLoopCdBytes(tb);
    }
}

fn seedGraphLoopCdFromTokenIds(
    model: *aminfer.graph.GraphModel,
    tok: *const aminfer.tokenizer.Tokenizer,
    ids: []const u32,
) void {
    model.seedLoopCdPromptBytes("");
    for (ids) |tid| observeGraphLoopCdToken(model, tok, tid);
}

fn seedSpecLoopCdFromTokenIds(
    eng: *aminfer.engine.SpecEngine,
    tok: *const aminfer.tokenizer.Tokenizer,
    ids: []const u32,
) void {
    var tr = aminfer.loop_cd.LoopCdThinkTracker.init();
    tr.reset();
    for (ids) |tid| {
        tr.observeTokenBytes(tokenBytesForLoopCd(tok, tid));
    }
    eng.setLoopCdSeededState(tr.snapshot());
}

fn resolveChatTemplateForAmf(
    allocator: std.mem.Allocator,
    amf_path: [:0]const u8,
    tok: *const aminfer.tokenizer.Tokenizer,
) !aminfer.chat_template.ChatTemplate {
    if (aminfer.amf.AmfFile.open(allocator, amf_path)) |opened| {
        var amf_file = opened;
        defer amf_file.close(allocator);
        if (aminfer.amf.resolveChatTemplateJsonAlloc(allocator, &amf_file, amf_path, null)) |resolved| {
            var r = resolved;
            defer r.deinit(allocator);
            if (aminfer.chat_template.ChatTemplate.fromSpecJson(r.bytes)) |tpl| {
                return tpl;
            } else |err| switch (err) {
                error.BufferTooSmall,
                error.InvalidJson,
                error.InvalidSpec,
                error.UnsupportedDialect,
                error.InvalidReasoningEffort,
                error.UnsupportedContent,
                error.MissingToolName,
                error.DepthExceeded,
                => {},
            }
        } else |err| switch (err) {
            error.OutOfMemory => return error.OutOfMemory,
            error.MetadataNotFound, error.OpenFailed => {},
            else => {},
        }
    } else |err| switch (err) {
        error.OutOfMemory => return error.OutOfMemory,
        else => {},
    }
    return aminfer.chat_template.ChatTemplate.fromTokenizer(tok);
}

fn renderPromptWithChatTemplateAlloc(
    allocator: std.mem.Allocator,
    tpl: *const aminfer.chat_template.ChatTemplate,
    user_prompt: []const u8,
    effort: aminfer.chat_template.ReasoningEffort,
) ![]u8 {
    const cap: usize = @max(@as(usize, 4096), user_prompt.len * 2 + 2048);
    const buf = try allocator.alloc(u8, cap);
    errdefer allocator.free(buf);
    var fw = aminfer.chat_template.FixedWriter.init(buf);
    var renderer = aminfer.chat_template.PromptRenderer.init(
        tpl,
        &fw,
        .{
            .reasoning_effort = effort,
            .add_generation_prompt = true,
        },
        false,
        0,
    );
    try renderer.begin();
    const parts = [_]aminfer.chat_template.ContentPart{.{ .text = user_prompt }};
    try renderer.pushMessage(.{
        .role = .user,
        .parts = &parts,
    }, 0);
    try renderer.finish();
    const out_slice = try allocator.dupe(u8, fw.written());
    allocator.free(buf);
    return out_slice;
}

fn renderAndTokenizePromptWithTemplateAndBytesAlloc(
    allocator: std.mem.Allocator,
    tpl: *const aminfer.chat_template.ChatTemplate,
    tok: *const aminfer.tokenizer.Tokenizer,
    user_prompt: []const u8,
    effort: aminfer.chat_template.ReasoningEffort,
) !struct { ids: []u32, bytes: []u8, starts_in_think: bool } {
    const cap: usize = @max(@as(usize, 4096), user_prompt.len * 2 + 2048);
    const buf = try allocator.alloc(u8, cap);
    errdefer allocator.free(buf);
    var fw = aminfer.chat_template.FixedWriter.init(buf);
    var spans_buf: [64]aminfer.chat_template.PromptSpan = undefined;
    var rec = aminfer.chat_template.PromptSpanRecorder.init(&spans_buf);
    var renderer = aminfer.chat_template.PromptRenderer.initWithSink(
        tpl,
        &fw,
        .{
            .reasoning_effort = effort,
            .add_generation_prompt = true,
        },
        false,
        0,
        rec.sink(),
    );
    try renderer.begin();
    const parts = [_]aminfer.chat_template.ContentPart{.{ .text = user_prompt }};
    try renderer.pushMessage(.{
        .role = .user,
        .parts = &parts,
    }, 0);
    try renderer.finish();

    const prompt_bytes = fw.written();
    const max_ids: usize = @max(@as(usize, 64), prompt_bytes.len + 16);
    var scratch = try aminfer.tokenizer.EncodeScratch.init(allocator, @max(@as(usize, 8192), prompt_bytes.len * 2));
    defer scratch.deinit(allocator);
    const tmp_ids = try allocator.alloc(u32, max_ids);
    defer allocator.free(tmp_ids);
    const ids = try aminfer.chat_template.encodePromptSpansWithScratch(
        tok,
        &scratch,
        prompt_bytes,
        rec.slice(),
        tmp_ids,
    );
    const dup_ids = try allocator.dupe(u32, ids);
    errdefer allocator.free(dup_ids);
    const dup_bytes = try allocator.dupe(u8, prompt_bytes);
    allocator.free(buf);
    return .{ .ids = dup_ids, .bytes = dup_bytes, .starts_in_think = renderer.starts_in_think };
}

/// Renders and role-isolated tokenizes a single user prompt with `PromptSpanRecorder` (`F13`)
/// so untrusted `user_prompt` text cannot inject `<|im_start|>` / control tokens.
fn renderAndTokenizePromptWithTemplateAlloc(
    allocator: std.mem.Allocator,
    tpl: *const aminfer.chat_template.ChatTemplate,
    tok: *const aminfer.tokenizer.Tokenizer,
    user_prompt: []const u8,
    effort: aminfer.chat_template.ReasoningEffort,
) ![]u32 {
    const res = try renderAndTokenizePromptWithTemplateAndBytesAlloc(allocator, tpl, tok, user_prompt, effort);
    allocator.free(res.bytes);
    return res.ids;
}

const ParsedHostPort = struct {
    host: [4]u8,
    port: u16,
};

fn parseHostPort(text: []const u8) !ParsedHostPort {
    const colon = std.mem.lastIndexOfScalar(u8, text, ':') orelse return error.InvalidPeerAddress;
    const host_s = text[0..colon];
    const port_s = text[colon + 1 ..];
    const host = aminfer.transport.parseIpv4(host_s) catch return error.InvalidPeerAddress;
    const port = std.fmt.parseInt(u16, port_s, 10) catch return error.InvalidPeerAddress;
    if (port == 0) return error.InvalidPeerAddress;
    return .{ .host = host, .port = port };
}

fn parsePartitionStrategy(text: []const u8) !aminfer.expert_parallel.PartitionStrategy {
    if (std.mem.eql(u8, text, "contiguous") or std.mem.eql(u8, text, "contiguous_by_rank")) {
        return .contiguous_by_rank;
    }
    if (std.mem.eql(u8, text, "round-robin") or std.mem.eql(u8, text, "round_robin")) {
        return .round_robin;
    }
    return error.InvalidPartitionStrategy;
}

fn parseClusterTransport(text: []const u8) !aminfer.transport.TransportKind {
    if (std.mem.eql(u8, text, "auto")) return .auto;
    if (std.mem.eql(u8, text, "tcp") or std.mem.eql(u8, text, "tb4_tcp")) return .tb4_tcp;
    if (std.mem.eql(u8, text, "rdma") or std.mem.eql(u8, text, "tb5_rdma")) return .tb5_rdma;
    return error.InvalidClusterTransport;
}

const M7ClusterCliFlags = struct {
    peer_specs: [aminfer.expert_parallel.MAX_WORLD_SIZE - 1][]const u8 = undefined,
    peer_count: usize = 0,
    rank: u16 = 0,
    world_size: u16 = 0,
    partition: aminfer.expert_parallel.PartitionStrategy = .contiguous_by_rank,
    transport_kind: aminfer.transport.TransportKind = .auto,
    strict_tb5_rdma: bool = false,
    shutdown_peers: bool = false,
    cluster_psk: ?[]const u8 = null,

    fn hasPeers(self: M7ClusterCliFlags) bool {
        return self.peer_count > 0;
    }

    fn effectiveTransport(self: M7ClusterCliFlags) aminfer.transport.TransportKind {
        return if (self.strict_tb5_rdma) .tb5_rdma else self.transport_kind;
    }

    fn effectivePsk(self: M7ClusterCliFlags) !?[]const u8 {
        return resolveClusterPskSlice(self.cluster_psk);
    }

    fn effectiveWorldSize(self: M7ClusterCliFlags) u16 {
        if (self.world_size > 0) return self.world_size;
        return @intCast(self.peer_count + 1);
    }

    fn tryParseFlag(self: *M7ClusterCliFlags, args: []const [:0]const u8, i: *usize) !bool {
        const flag = args[i.*];
        if (std.mem.eql(u8, flag, "--peer")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            if (self.peer_count >= self.peer_specs.len) return error.TooManyPeers;
            // Validate peer syntax eagerly (`ip:port` or `rank=ip:port`).
            const spec = args[i.*];
            if (std.mem.indexOfScalar(u8, spec, '=')) |eq| {
                _ = std.fmt.parseInt(u16, spec[0..eq], 10) catch return error.InvalidPeerAddress;
                _ = try parseHostPort(spec[eq + 1 ..]);
            } else {
                _ = try parseHostPort(spec);
            }
            self.peer_specs[self.peer_count] = spec;
            self.peer_count += 1;
            return true;
        } else if (std.mem.eql(u8, flag, "--rank")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.rank = try std.fmt.parseInt(u16, args[i.*], 10);
            return true;
        } else if (std.mem.eql(u8, flag, "--world-size")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            const ws = try std.fmt.parseInt(u16, args[i.*], 10);
            if (ws == 0 or ws > aminfer.expert_parallel.MAX_WORLD_SIZE) return error.InvalidWorldSize;
            self.world_size = ws;
            return true;
        } else if (std.mem.eql(u8, flag, "--partition")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.partition = try parsePartitionStrategy(args[i.*]);
            return true;
        } else if (std.mem.eql(u8, flag, "--cluster-transport")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            self.transport_kind = try parseClusterTransport(args[i.*]);
            return true;
        } else if (std.mem.eql(u8, flag, "--strict-tb5-rdma")) {
            self.strict_tb5_rdma = true;
            return true;
        } else if (std.mem.eql(u8, flag, "--shutdown-peers")) {
            self.shutdown_peers = true;
            return true;
        } else if (std.mem.eql(u8, flag, "--cluster-psk")) {
            i.* += 1;
            if (i.* >= args.len) return error.MissingFlagValue;
            if (args[i.*].len == 0) return error.InvalidFlagValue;
            self.cluster_psk = args[i.*];
            return true;
        }
        return false;
    }

    fn resolveEndpoints(self: *const M7ClusterCliFlags, out_buf: *[aminfer.expert_parallel.MAX_WORLD_SIZE - 1]aminfer.expert_parallel.PeerEndpoint) ![]const aminfer.expert_parallel.PeerEndpoint {
        const ws = self.effectiveWorldSize();
        if (self.rank >= ws) return error.InvalidRank;
        if (self.peer_count != ws - 1) return error.PeerCountMismatch;
        var next_rank: u16 = 0;
        for (0..self.peer_count) |idx| {
            const spec = self.peer_specs[idx];
            if (std.mem.indexOfScalar(u8, spec, '=')) |eq| {
                const r = std.fmt.parseInt(u16, spec[0..eq], 10) catch return error.InvalidPeerAddress;
                const hp = try parseHostPort(spec[eq + 1 ..]);
                out_buf[idx] = .{ .rank = r, .host = hp.host, .port = hp.port };
            } else {
                if (next_rank == self.rank) next_rank += 1;
                const hp = try parseHostPort(spec);
                out_buf[idx] = .{ .rank = next_rank, .host = hp.host, .port = hp.port };
                next_rank += 1;
            }
        }
        return out_buf[0..self.peer_count];
    }
};

const ClusterCoordinatorCtx = struct {
    store: aminfer.graph.LoadedCpuMoeStore,
    coordinator: aminfer.expert_parallel.ExpertParallelCoordinator,
    shutdown_peers: bool,

    fn initAlloc(
        allocator: std.mem.Allocator,
        amf_path: [:0]const u8,
        gcfg: aminfer.graph.GraphConfig,
        m7: M7ClusterCliFlags,
        max_tokens: u16,
        budget_override: ?aminfer.budget.Budget,
        verify_crcs: bool,
    ) !*ClusterCoordinatorCtx {
        var ep_buf: [aminfer.expert_parallel.MAX_WORLD_SIZE - 1]aminfer.expert_parallel.PeerEndpoint = undefined;
        const peers = try m7.resolveEndpoints(&ep_buf);
        const ws = m7.effectiveWorldSize();
        const plan = try aminfer.expert_parallel.ExpertPartitionPlan.init(
            ws,
            m7.rank,
            @intCast(gcfg.num_hidden_layers),
            @intCast(gcfg.num_experts),
            m7.partition,
        );
        const ctx = try allocator.create(ClusterCoordinatorCtx);
        errdefer allocator.destroy(ctx);
        ctx.store = try aminfer.graph.LoadedCpuMoeStore.loadFromFileWithVerifyCrc(allocator, amf_path, gcfg, plan, budget_override, verify_crcs);
        errdefer ctx.store.deinit(allocator);
        const eff_psk = try m7.effectivePsk();
        const top_k_cap: u32 = @max(gcfg.num_experts_per_tok, @max(gcfg.encoder_moe_top_k, gcfg.decoder_moe_top_k));
        ctx.coordinator = try aminfer.expert_parallel.ExpertParallelCoordinator.init(.{
            .plan = plan,
            .peers = peers,
            .hidden_size = gcfg.hidden_size,
            .max_tokens = max_tokens,
            .max_assignments = @as(u32, max_tokens) * @max(@as(u32, 1), top_k_cap),
            .local_backend = ctx.store.backend(),
            .transport_kind = m7.effectiveTransport(),
            .psk = eff_psk,
        });
        ctx.shutdown_peers = m7.shutdown_peers;
        return ctx;
    }

    fn deinit(self: *ClusterCoordinatorCtx, allocator: std.mem.Allocator) void {
        if (self.shutdown_peers) {
            self.coordinator.shutdownPeers() catch |err| {
                std.debug.print("warning: cluster peer shutdown failed: {s}\n", .{@errorName(err)});
            };
        }
        self.coordinator.deinit();
        self.store.deinit(allocator);
        allocator.destroy(self);
    }
};

fn transportKindLabel(k: aminfer.transport.TransportKind) []const u8 {
    return switch (k) {
        .auto => "auto",
        .tb4_tcp => "tb4_tcp",
        .tb5_rdma => "tb5_rdma",
    };
}

fn partitionLabel(p: aminfer.expert_parallel.PartitionStrategy) []const u8 {
    return switch (p) {
        .contiguous_by_rank => "contiguous",
        .round_robin => "round-robin",
    };
}

fn isSafeRelativeModelPath(rel: []const u8) bool {
    if (rel.len == 0) return false;
    if (std.mem.indexOfScalar(u8, rel, 0) != null) return false;
    if (std.mem.indexOfScalar(u8, rel, '\\') != null) return false;
    if (std.fs.path.isAbsolute(rel)) return false;
    var it = std.mem.splitScalar(u8, rel, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) return false;
        if (std.mem.eql(u8, seg, "..")) return false;
    }
    return true;
}

fn isPathWithinRealDir(base_real: []const u8, cand_real: []const u8) bool {
    if (std.mem.eql(u8, cand_real, base_real)) return true;
    if (cand_real.len <= base_real.len) return false;
    if (!std.mem.startsWith(u8, cand_real, base_real)) return false;
    return std.mem.eql(u8, base_real, "/") or cand_real[base_real.len] == '/';
}

/// Validates that `base_dir/rel_path` stays strictly inside `base_dir` even across symlinks (`F18`).
/// Returns `true` if the resolved file exists and is inside `base_dir`, `false` if absent/missing dir,
/// and an error if a symlink points outside `base_dir` or is dangling.
fn validateRelativeUnderDir(base_dir: []const u8, rel_path: []const u8) !bool {
    var base_z_buf: [4096]u8 = undefined;
    if (base_dir.len + 1 > base_z_buf.len) return error.InvalidModelFilePath;
    @memcpy(base_z_buf[0..base_dir.len], base_dir);
    base_z_buf[base_dir.len] = 0;

    var base_real_buf: [4096]u8 = undefined;
    const base_real_c = std.c.realpath(@ptrCast(&base_z_buf), &base_real_buf) orelse return false;
    const base_real = std.mem.span(base_real_c);

    var cur_buf: [4096]u8 = undefined;
    var cur_len: usize = base_dir.len;
    @memcpy(cur_buf[0..cur_len], base_dir);

    var it = std.mem.splitScalar(u8, rel_path, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, ".")) continue;
        if (cur_len + 1 + seg.len + 1 > cur_buf.len) return error.InvalidModelFilePath;
        if (cur_len == 0 or cur_buf[cur_len - 1] != '/') {
            cur_buf[cur_len] = '/';
            cur_len += 1;
        }
        @memcpy(cur_buf[cur_len .. cur_len + seg.len], seg);
        cur_len += seg.len;
        cur_buf[cur_len] = 0;

        var st: std.c.Stat = undefined;
        const rc = std.c.fstatat(std.c.AT.FDCWD, @ptrCast(&cur_buf), &st, std.c.AT.SYMLINK_NOFOLLOW);
        if (rc == 0 and (st.mode & std.c.S.IFMT) == std.c.S.IFLNK) {
            var link_real_buf: [4096]u8 = undefined;
            const link_real_c = std.c.realpath(@ptrCast(&cur_buf), &link_real_buf) orelse return error.PathEscapesModelDir;
            if (!isPathWithinRealDir(base_real, std.mem.span(link_real_c))) {
                return error.PathEscapesModelDir;
            }
        }
    }

    var final_real_buf: [4096]u8 = undefined;
    const final_real_c = std.c.realpath(@ptrCast(&cur_buf), &final_real_buf) orelse return false;
    if (!isPathWithinRealDir(base_real, std.mem.span(final_real_c))) {
        return error.PathEscapesModelDir;
    }
    return fileExistsPosix(cur_buf[0..cur_len :0]);
}

fn resolveRelativeModelFileAlloc(
    allocator: std.mem.Allocator,
    fname: []const u8,
    config_path: ?[:0]const u8,
    amf_path: [:0]const u8,
) ![:0]u8 {
    if (!isSafeRelativeModelPath(fname)) {
        return error.InvalidModelFilePath;
    }
    if (config_path) |cp| {
        const cfg_dir = std.fs.path.dirname(cp) orelse ".";
        if (try validateRelativeUnderDir(cfg_dir, fname)) {
            return std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ cfg_dir, fname }, 0);
        }
    }
    const amf_dir = std.fs.path.dirname(amf_path) orelse ".";
    _ = try validateRelativeUnderDir(amf_dir, fname);
    return std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ amf_dir, fname }, 0);
}

const ResolvedDSparkSpec = struct {
    amf_path: [:0]u8,
    aux_layer_ids: ?[3]u32 = null,
    needs_taps: bool = false,

    fn deinit(self: *ResolvedDSparkSpec, allocator: std.mem.Allocator) void {
        allocator.free(self.amf_path);
    }
};

fn resolveDSparkSpecAlloc(
    allocator: std.mem.Allocator,
    draft_amf_override: ?[:0]const u8,
    draft_config_override: ?[:0]const u8,
    config_path: ?[:0]const u8,
    amf_path: [:0]const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) !ResolvedDSparkSpec {
    const resolved_amf: [:0]u8 = if (draft_amf_override) |p|
        try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0)
    else blk: {
        const fname: []const u8 = if (gcfg.dspark_amf_file) |f| (if (f.len > 0) f else "dspark.amf") else "dspark.amf";
        break :blk try resolveRelativeModelFileAlloc(allocator, fname, config_path, amf_path);
    };
    errdefer allocator.free(resolved_amf);

    var cfg_bytes_owned: ?[]u8 = null;
    defer if (cfg_bytes_owned) |b| allocator.free(b);

    if (draft_config_override) |dc_path| {
        cfg_bytes_owned = try readFileAllocPosix(allocator, dc_path, 4 * 1024 * 1024);
    } else if (gcfg.dspark_config_file) |dcf| {
        if (dcf.len > 0) {
            const p = try resolveRelativeModelFileAlloc(allocator, dcf, config_path, amf_path);
            defer allocator.free(p);
            if (fileExistsPosix(p)) {
                cfg_bytes_owned = try readFileAllocPosix(allocator, p, 4 * 1024 * 1024);
            }
        }
    }
    if (cfg_bytes_owned == null) {
        cfg_bytes_owned = try aminfer.engine.LoadedDSparkProposer.readOptionalConfigFileAlloc(allocator, resolved_amf);
    }
    if (cfg_bytes_owned == null) {
        cfg_bytes_owned = readEmbeddedMetaConfigJsonAlloc(allocator, resolved_amf);
    }

    var aux_ids: ?[3]u32 = null;
    var needs_taps = false;
    if (cfg_bytes_owned) |cb| {
        if (aminfer.dspark.DSpark3LConfig.fromJson(allocator, cb)) |cfg_3l| {
            if (cfg_3l.targetLayerIdsSlice().len > 0) {
                aux_ids = aminfer.engine.LoadedDSparkProposer.auxLayerIdsForTarget(cfg_3l, gcfg.num_hidden_layers);
                needs_taps = true;
            }
        } else |_| {}
    }
    if (aux_ids == null and gcfg.dspark_target_layer_ids.len > 0) {
        const max_l: u32 = if (gcfg.num_hidden_layers > 0) gcfg.num_hidden_layers - 1 else 0;
        var out_ids: [3]u32 = .{ 0, max_l / 2, max_l };
        for (0..@min(gcfg.dspark_target_layer_ids.len, 3)) |idx| {
            out_ids[idx] = @min(gcfg.dspark_target_layer_ids[idx], max_l);
        }
        if (gcfg.dspark_target_layer_ids.len < 3) {
            for (gcfg.dspark_target_layer_ids.len..3) |idx| {
                out_ids[idx] = out_ids[gcfg.dspark_target_layer_ids.len - 1];
            }
        }
        aux_ids = out_ids;
        needs_taps = true;
    }
    if (!needs_taps and fileExistsPosix(resolved_amf)) {
        if (aminfer.amf.AmfFile.open(allocator, resolved_amf)) |af_val| {
            var af = af_val;
            defer af.close(allocator);
            if (aminfer.dspark.DSpark3LRuntime.isRealHf3LAmf(&af.parsed)) {
                needs_taps = true;
            }
        } else |_| {}
    }
    return .{
        .amf_path = resolved_amf,
        .aux_layer_ids = aux_ids,
        .needs_taps = needs_taps,
    };
}

fn hasSiblingDSparkAmf(config_path: ?[:0]const u8, amf_path: [:0]const u8, gcfg: *const aminfer.graph.GraphConfig) bool {
    if (gcfg.dspark_amf_file) |f| {
        if (f.len > 0) return true;
    }
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    if (config_path) |cp| {
        const cfg_dir = std.fs.path.dirname(cp) orelse ".";
        if (std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/dspark.amf", .{cfg_dir})) |s| {
            buf[s.len] = 0;
            if (fileExistsPosix(buf[0..s.len :0])) return true;
        } else |_| {}
    }
    const amf_dir = std.fs.path.dirname(amf_path) orelse ".";
    if (std.fmt.bufPrint(buf[0 .. buf.len - 1], "{s}/dspark.amf", .{amf_dir})) |s| {
        buf[s.len] = 0;
        if (fileExistsPosix(buf[0..s.len :0])) return true;
    } else |_| {}
    return false;
}

fn shouldUseGraphModel(
    cfg_bytes: []const u8,
    m6: M6GraphCliFlags,
    m7: M7ClusterCliFlags,
    draft_mode: ?aminfer.draft.DraftMode,
) bool {
    if (aminfer.graph.GraphConfig.isGraphConfigJson(cfg_bytes)) return true;
    if (m6.ple_amf_count > 0 or m6.ple_dir != null) return true;
    if (m6.loop_adapter_amf_path != null) return true;
    if (m6.loop_early_exit) return true;
    if (m6.max_loops) |ml| {
        if (ml > 1) return true;
    }
    if (m7.hasPeers()) return true;
    if (draft_mode) |dm| {
        if (dm == .self_recurrent or dm == .dspark or dm == .dflare or dm == .dfly2 or dm == .dmtp) return true;
    }
    return false;
}

const ResolvedM82Draft = struct {
    mode: aminfer.draft.DraftMode,
    amf_path: ?[:0]u8 = null,
    config_bytes: ?[]u8 = null,

    fn deinit(self: *ResolvedM82Draft, allocator: std.mem.Allocator) void {
        if (self.amf_path) |p| allocator.free(p);
        if (self.config_bytes) |b| allocator.free(b);
    }
};

fn fileExistsPosix(path_z: [:0]const u8) bool {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
    if (fd < 0) return false;
    _ = std.c.close(fd);
    return true;
}

fn readEmbeddedMetaConfigJsonAlloc(allocator: std.mem.Allocator, amf_path: [:0]const u8) ?[]u8 {
    var af_opt: ?aminfer.amf.AmfFile = aminfer.amf.AmfFile.open(allocator, amf_path) catch null;
    if (af_opt) |*af| {
        defer af.close(allocator);
        if (af.parsed.find("__meta.config_json")) |me| {
            if (me.data_bytes > 0 and me.data_bytes <= 4 * 1024 * 1024) {
                const raw = allocator.alloc(u8, @intCast(me.data_bytes)) catch return null;
                var done: usize = 0;
                while (done < raw.len) {
                    const rc = std.c.pread(af.fd, raw.ptr + done, raw.len - done, @intCast(me.blob_offset + done));
                    if (rc < 0) {
                        if (std.c.errno(rc) == .INTR) continue;
                        allocator.free(raw);
                        return null;
                    }
                    if (rc == 0) {
                        allocator.free(raw);
                        return null;
                    }
                    done += @intCast(rc);
                }
                return raw;
            }
        }
    }
    return null;
}

fn jsonFieldIsTrue(obj: std.json.ObjectMap, key: []const u8) bool {
    const val = obj.get(key) orelse return false;
    return switch (val) {
        .bool => |b| b,
        else => false,
    };
}

fn isDmtpJsonConfig(allocator: std.mem.Allocator, json_bytes: []const u8) bool {
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, json_bytes, .{}) catch return false;
    defer parsed.deinit();
    if (parsed.value != .object) return false;
    const obj = parsed.value.object;
    if (jsonFieldIsTrue(obj, "mtp") or jsonFieldIsTrue(obj, "mtp_prefix") or jsonFieldIsTrue(obj, "mtp_t1_residual")) {
        return true;
    }
    if (obj.get("dflash_config")) |df| {
        if (df == .object) {
            if (jsonFieldIsTrue(df.object, "mtp") or jsonFieldIsTrue(df.object, "mtp_prefix") or jsonFieldIsTrue(df.object, "mtp_t1_residual")) {
                return true;
            }
        }
    }
    return false;
}

fn isDmtpAmfFile(allocator: std.mem.Allocator, amf_path: [:0]const u8) ?bool {
    var af_opt: ?aminfer.amf.AmfFile = aminfer.amf.AmfFile.open(allocator, amf_path) catch null;
    if (af_opt) |*af| {
        defer af.close(allocator);
        var has_mtp_prefix_cond = false;
        var has_hc_mixer = false;
        var has_attn_hc = false;
        var has_fc = false;
        var has_mtp_markers = false;
        for (af.parsed.entries) |*entry| {
            const name = entry.nameSlice();
            if (std.mem.startsWith(u8, name, "mtp_prefix_conditioner.")) {
                has_mtp_prefix_cond = true;
            } else if (std.mem.startsWith(u8, name, "hc_mixer.")) {
                has_hc_mixer = true;
            } else if (std.mem.startsWith(u8, name, "layers.0.attn_hc.")) {
                has_attn_hc = true;
            } else if (std.mem.eql(u8, name, "fc.weight")) {
                has_fc = true;
            } else if (std.mem.eql(u8, name, "fc_embedding.weight") or
                std.mem.eql(u8, name, "fc_hidden.weight") or
                std.mem.eql(u8, name, "pre_fc_norm_embedding.weight"))
            {
                has_mtp_markers = true;
            }
        }
        if (has_mtp_prefix_cond or (has_fc and has_hc_mixer and has_attn_hc)) {
            return true;
        }
        if (has_mtp_markers) {
            return false;
        }
    }
    return null;
}

fn hasStandaloneDFlareAmfMarkers(allocator: std.mem.Allocator, amf_path: [:0]const u8) bool {
    var af_opt: ?aminfer.amf.AmfFile = aminfer.amf.AmfFile.open(allocator, amf_path) catch null;
    if (af_opt) |*af| {
        defer af.close(allocator);
        if (af.parsed.find("layers.0.attn_conv.base_kernel") != null or
            af.parsed.find("candidate_selector.hidden_projection.weight") != null or
            af.parsed.find("dflare.fc.weight") != null)
        {
            return true;
        }
        if (af.parsed.find("fc.weight") != null and af.parsed.find("hidden_norm.weight") != null) {
            return true;
        }
    }
    return false;
}

fn classifyDraftJsonIsDmtp(allocator: std.mem.Allocator, json_bytes: []const u8) ?bool {
    if (isDmtpJsonConfig(allocator, json_bytes)) return true;
    if (aminfer.dflare_dfly.detectDraftKindFromJson(json_bytes) != null) return false;
    if (aminfer.draft.DraftConfig.fromJson(allocator, json_bytes)) |_| {
        return false;
    } else |_| {}
    return null;
}

fn detectExplicitDraftIsDmtp(
    allocator: std.mem.Allocator,
    amf_path_opt: ?[:0]const u8,
    config_path_opt: ?[:0]const u8,
) bool {
    if (config_path_opt) |cp| {
        const raw = readFileAllocPosix(allocator, cp, 4 * 1024 * 1024) catch null;
        if (raw) |b| {
            defer allocator.free(b);
            if (classifyDraftJsonIsDmtp(allocator, b)) |is_dmtp| return is_dmtp;
        }
    }
    if (amf_path_opt) |ap| {
        if (std.mem.endsWith(u8, ap, ".amf")) {
            const stem = ap[0 .. ap.len - ".amf".len];
            if (std.fmt.allocPrintSentinel(allocator, "{s}_config.json", .{stem}, 0)) |sib_cfg| {
                defer allocator.free(sib_cfg);
                if (fileExistsPosix(sib_cfg)) {
                    const raw = readFileAllocPosix(allocator, sib_cfg, 4 * 1024 * 1024) catch null;
                    if (raw) |b| {
                        defer allocator.free(b);
                        if (classifyDraftJsonIsDmtp(allocator, b)) |is_dmtp| return is_dmtp;
                    }
                }
            } else |_| {}
        }
        if (readEmbeddedMetaConfigJsonAlloc(allocator, ap)) |emb| {
            defer allocator.free(emb);
            if (classifyDraftJsonIsDmtp(allocator, emb)) |is_dmtp| return is_dmtp;
        }
        if (isDmtpAmfFile(allocator, ap)) |amf_is_dmtp| {
            return amf_is_dmtp;
        }
        const base = std.fs.path.basename(ap);
        if (std.mem.indexOf(u8, base, "dmtp") != null) {
            return true;
        }
    }
    return false;
}

const ResolvedDmtpDraft = struct {
    mtp_amf_path: [:0]u8,
    mtp_config: aminfer.draft.DraftConfig,
    dmtp_amf_path: [:0]u8,
    dmtp_config_bytes: ?[]u8 = null,

    fn deinit(self: *ResolvedDmtpDraft, allocator: std.mem.Allocator) void {
        allocator.free(self.mtp_amf_path);
        allocator.free(self.dmtp_amf_path);
        if (self.dmtp_config_bytes) |b| allocator.free(b);
    }
};

fn buildDmtpProbeDirs(
    first_dir_opt: ?[]const u8,
    amf_path_target: []const u8,
    config_path: ?[]const u8,
    ple_dir_opt: ?[]const u8,
    buf: *[4][]const u8,
) []const []const u8 {
    var count: usize = 0;
    const appendUnique = struct {
        fn call(b: *[4][]const u8, c: *usize, dir: []const u8) void {
            for (b[0..c.*]) |existing| {
                if (std.mem.eql(u8, existing, dir)) return;
            }
            if (c.* < b.len) {
                b[c.*] = dir;
                c.* += 1;
            }
        }
    }.call;

    if (first_dir_opt) |fd| {
        if (fd.len > 0) appendUnique(buf, &count, fd);
    }
    if (amf_path_target.len > 0) {
        appendUnique(buf, &count, std.fs.path.dirname(amf_path_target) orelse ".");
    }
    if (config_path) |cp| {
        if (cp.len > 0) appendUnique(buf, &count, std.fs.path.dirname(cp) orelse ".");
    }
    if (ple_dir_opt) |raw_pd| {
        const pd = trimTrailingSlashes(raw_pd);
        if (pd.len > 0) appendUnique(buf, &count, pd);
    }
    if (count == 0) {
        buf[0] = ".";
        count = 1;
    }
    return buf[0..count];
}

fn findMtpCompanionAmfAlloc(
    allocator: std.mem.Allocator,
    dirs: []const []const u8,
    config_path: ?[:0]const u8,
    amf_path_target: [:0]const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) !?[:0]u8 {
    if (gcfg.mtp_amf_file) |mf| {
        if (mf.len > 0) {
            const g_cand = try resolveRelativeModelFileAlloc(allocator, mf, config_path, amf_path_target);
            if (fileExistsPosix(g_cand)) return g_cand;
            allocator.free(g_cand);
            for (dirs) |d| {
                const cand = try allocJoinDirFileZ(allocator, d, mf);
                if (fileExistsPosix(cand)) return cand;
                allocator.free(cand);
            }
        }
    }
    if (try findFirstExistingFileAlloc(allocator, dirs, &.{"mtp.amf"})) |sib| {
        return sib;
    }
    const anchor_path: []const u8 = config_path orelse amf_path_target;
    const stem_opt: ?[]const u8 = if (std.mem.endsWith(u8, anchor_path, ".amf"))
        anchor_path[0 .. anchor_path.len - ".amf".len]
    else if (std.mem.endsWith(u8, amf_path_target, ".amf"))
        amf_path_target[0 .. amf_path_target.len - ".amf".len]
    else
        null;
    if (stem_opt) |stem| {
        const sib_dash = try std.fmt.allocPrintSentinel(allocator, "{s}-mtp.amf", .{stem}, 0);
        if (fileExistsPosix(sib_dash)) return sib_dash;
        allocator.free(sib_dash);
        const sib_under = try std.fmt.allocPrintSentinel(allocator, "{s}_mtp.amf", .{stem}, 0);
        if (fileExistsPosix(sib_under)) return sib_under;
        allocator.free(sib_under);
    }
    return null;
}

fn findDmtpCompanionAmfAlloc(
    allocator: std.mem.Allocator,
    dirs: []const []const u8,
    config_path: ?[:0]const u8,
    amf_path_target: [:0]const u8,
) !?[:0]u8 {
    if (try findFirstExistingFileAlloc(allocator, dirs, &.{"dmtp.amf"})) |sib| {
        return sib;
    }
    const anchor_path: []const u8 = config_path orelse amf_path_target;
    const stem_opt: ?[]const u8 = if (std.mem.endsWith(u8, anchor_path, ".amf"))
        anchor_path[0 .. anchor_path.len - ".amf".len]
    else if (std.mem.endsWith(u8, amf_path_target, ".amf"))
        amf_path_target[0 .. amf_path_target.len - ".amf".len]
    else
        null;
    if (stem_opt) |stem| {
        const sib_dash = try std.fmt.allocPrintSentinel(allocator, "{s}-dmtp.amf", .{stem}, 0);
        if (fileExistsPosix(sib_dash)) return sib_dash;
        allocator.free(sib_dash);
        const sib_under = try std.fmt.allocPrintSentinel(allocator, "{s}_dmtp.amf", .{stem}, 0);
        if (fileExistsPosix(sib_under)) return sib_under;
        allocator.free(sib_under);
    }
    return null;
}

fn readStemConfigBytesAlloc(
    allocator: std.mem.Allocator,
    amf_path: []const u8,
    cfg_dirs: []const []const u8,
) !?[]u8 {
    if (!std.mem.endsWith(u8, amf_path, ".amf")) return null;
    const dstem = amf_path[0 .. amf_path.len - ".amf".len];
    const exact_cfg = try std.fmt.allocPrintSentinel(allocator, "{s}_config.json", .{dstem}, 0);
    defer allocator.free(exact_cfg);
    if (fileExistsPosix(exact_cfg)) {
        return try readFileAllocPosix(allocator, exact_cfg, 4 * 1024 * 1024);
    }
    const base_name = std.fs.path.basename(dstem);
    if (base_name.len > 0) {
        const stem_cfg_name = try std.fmt.allocPrint(allocator, "{s}_config.json", .{base_name});
        defer allocator.free(stem_cfg_name);
        if (try readFirstExistingConfigAlloc(allocator, cfg_dirs, &.{stem_cfg_name})) |raw| {
            return raw;
        }
    }
    return null;
}

fn readMtpConfigBytesAlloc(
    allocator: std.mem.Allocator,
    mtp_amf_path: [:0]const u8,
    explicit_cfg_override: ?[:0]const u8,
    cfg_dirs: []const []const u8,
    config_path: ?[:0]const u8,
    amf_path_target: [:0]const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) !?[]u8 {
    if (explicit_cfg_override) |p| {
        return try readFileAllocPosix(allocator, p, 4 * 1024 * 1024);
    }
    if (readEmbeddedMetaConfigJsonAlloc(allocator, mtp_amf_path)) |emb| {
        return emb;
    }
    if (try readStemConfigBytesAlloc(allocator, mtp_amf_path, cfg_dirs)) |raw| {
        return raw;
    }
    if (gcfg.mtp_config_file) |mcf| {
        if (mcf.len > 0) {
            const g_cfg = try resolveRelativeModelFileAlloc(allocator, mcf, config_path, amf_path_target);
            defer allocator.free(g_cfg);
            if (fileExistsPosix(g_cfg)) {
                return try readFileAllocPosix(allocator, g_cfg, 4 * 1024 * 1024);
            }
            if (try findFirstExistingFileAlloc(allocator, cfg_dirs, &.{mcf})) |sib_mcf| {
                defer allocator.free(sib_mcf);
                return try readFileAllocPosix(allocator, sib_mcf, 4 * 1024 * 1024);
            }
        }
    }
    if (try readFirstExistingConfigAlloc(allocator, cfg_dirs, &.{"mtp_config.json"})) |raw| {
        return raw;
    }
    const anchor_path: []const u8 = config_path orelse amf_path_target;
    const stem_opt: ?[]const u8 = if (std.mem.endsWith(u8, anchor_path, ".amf"))
        anchor_path[0 .. anchor_path.len - ".amf".len]
    else if (std.mem.endsWith(u8, amf_path_target, ".amf"))
        amf_path_target[0 .. amf_path_target.len - ".amf".len]
    else
        null;
    if (stem_opt) |stem| {
        const stem_cfg = try std.fmt.allocPrintSentinel(allocator, "{s}-mtp_config.json", .{stem}, 0);
        defer allocator.free(stem_cfg);
        if (fileExistsPosix(stem_cfg)) {
            return try readFileAllocPosix(allocator, stem_cfg, 4 * 1024 * 1024);
        }
    }
    return null;
}

fn readDmtpConfigBytesAlloc(
    allocator: std.mem.Allocator,
    dmtp_amf_path: [:0]const u8,
    explicit_cfg_override: ?[:0]const u8,
    cfg_dirs: []const []const u8,
) !?[]u8 {
    if (explicit_cfg_override) |p| {
        return try readFileAllocPosix(allocator, p, 4 * 1024 * 1024);
    }
    if (try readStemConfigBytesAlloc(allocator, dmtp_amf_path, cfg_dirs)) |raw| {
        return raw;
    }
    if (try readFirstExistingConfigAlloc(allocator, cfg_dirs, &.{"dmtp_config.json"})) |raw| {
        return raw;
    }
    return readEmbeddedMetaConfigJsonAlloc(allocator, dmtp_amf_path);
}

/// Resolves paired Stage 1 (`mtp.amf` + `mtp_config.json`) and Stage 2 (`dmtp.amf` +
/// `dmtp_config.json` / `__meta.config_json`) artifacts for `-M dmtp` (`M9.20`).
fn resolveDmtpDraftSpecAlloc(
    allocator: std.mem.Allocator,
    explicit_mode: ?aminfer.draft.DraftMode,
    draft_amf_override: ?[:0]const u8,
    draft_config_override: ?[:0]const u8,
    dmtp_amf_override: ?[:0]const u8,
    dmtp_config_override: ?[:0]const u8,
    ple_dir_override: ?[]const u8,
    config_path: ?[:0]const u8,
    amf_path_target: [:0]const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) !?ResolvedDmtpDraft {
    try validateDmtpFlagCombination(explicit_mode, dmtp_amf_override, dmtp_config_override);
    if (explicit_mode) |em| {
        if (em != .dmtp) return null;
    } else if (dmtp_amf_override == null and dmtp_config_override == null) {
        if (draft_amf_override != null or draft_config_override != null) {
            if (!detectExplicitDraftIsDmtp(allocator, draft_amf_override, draft_config_override)) {
                return null;
            }
        } else if (!gcfg.is_qwen4_exp) {
            return null;
        }
    }

    var base_dirs_buf: [4][]const u8 = undefined;
    const base_dirs = buildDmtpProbeDirs(null, amf_path_target, config_path, ple_dir_override, &base_dirs_buf);

    var mtp_amf_owned: ?[:0]u8 = null;
    errdefer if (mtp_amf_owned) |p| allocator.free(p);
    var dmtp_amf_owned: ?[:0]u8 = null;
    errdefer if (dmtp_amf_owned) |p| allocator.free(p);

    var mtp_cfg_override: ?[:0]const u8 = draft_config_override;
    var dmtp_cfg_override: ?[:0]const u8 = dmtp_config_override;

    if (dmtp_amf_override) |da| {
        dmtp_amf_owned = try std.fmt.allocPrintSentinel(allocator, "{s}", .{da}, 0);
        if (draft_amf_override) |ma| {
            mtp_amf_owned = try std.fmt.allocPrintSentinel(allocator, "{s}", .{ma}, 0);
        } else {
            var comp_buf: [4][]const u8 = undefined;
            const comp_dirs = buildDmtpProbeDirs(std.fs.path.dirname(da) orelse ".", amf_path_target, config_path, ple_dir_override, &comp_buf);
            mtp_amf_owned = (try findMtpCompanionAmfAlloc(allocator, comp_dirs, config_path, amf_path_target, gcfg)) orelse
                return error.MissingRequiredFlag;
        }
    } else if (draft_amf_override) |single_p| {
        const single_is_dmtp = if (dmtp_config_override != null and draft_config_override != null)
            false
        else
            detectExplicitDraftIsDmtp(allocator, single_p, draft_config_override);
        var comp_buf: [4][]const u8 = undefined;
        const comp_dirs = buildDmtpProbeDirs(std.fs.path.dirname(single_p) orelse ".", amf_path_target, config_path, ple_dir_override, &comp_buf);
        if (single_is_dmtp) {
            dmtp_amf_owned = try std.fmt.allocPrintSentinel(allocator, "{s}", .{single_p}, 0);
            if (dmtp_cfg_override == null) {
                dmtp_cfg_override = draft_config_override;
                mtp_cfg_override = null;
            }
            mtp_amf_owned = (try findMtpCompanionAmfAlloc(allocator, comp_dirs, config_path, amf_path_target, gcfg)) orelse
                return error.MissingRequiredFlag;
        } else {
            mtp_amf_owned = try std.fmt.allocPrintSentinel(allocator, "{s}", .{single_p}, 0);
            dmtp_amf_owned = (try findDmtpCompanionAmfAlloc(allocator, comp_dirs, config_path, amf_path_target)) orelse
                return error.MissingRequiredFlag;
        }
    } else {
        const found_dmtp = (try findDmtpCompanionAmfAlloc(allocator, base_dirs, config_path, amf_path_target)) orelse {
            if (explicit_mode == null and dmtp_config_override == null) return null;
            return error.MissingRequiredFlag;
        };
        dmtp_amf_owned = found_dmtp;
        var comp_buf: [4][]const u8 = undefined;
        const comp_dirs = buildDmtpProbeDirs(std.fs.path.dirname(found_dmtp) orelse ".", amf_path_target, config_path, ple_dir_override, &comp_buf);
        mtp_amf_owned = (try findMtpCompanionAmfAlloc(allocator, comp_dirs, config_path, amf_path_target, gcfg)) orelse {
            if (explicit_mode == null and dmtp_config_override == null) {
                allocator.free(found_dmtp);
                dmtp_amf_owned = null;
                return null;
            }
            return error.MissingRequiredFlag;
        };
    }

    const mtp_amf_path = mtp_amf_owned.?;
    const dmtp_amf_path = dmtp_amf_owned.?;

    var mtp_cfg_dirs_buf: [4][]const u8 = undefined;
    const mtp_cfg_dirs = buildDmtpProbeDirs(std.fs.path.dirname(mtp_amf_path) orelse ".", amf_path_target, config_path, ple_dir_override, &mtp_cfg_dirs_buf);
    const mtp_cfg_bytes = (try readMtpConfigBytesAlloc(
        allocator,
        mtp_amf_path,
        mtp_cfg_override,
        mtp_cfg_dirs,
        config_path,
        amf_path_target,
        gcfg,
    )) orelse return error.MissingRequiredFlag;
    defer allocator.free(mtp_cfg_bytes);

    var mtp_cfg = try aminfer.draft.DraftConfig.fromJson(allocator, mtp_cfg_bytes);
    if (mtp_cfg.format != .mtp) return error.UnsupportedFormat;
    mtp_cfg.format = .mtp;

    var dmtp_cfg_dirs_buf: [4][]const u8 = undefined;
    const dmtp_cfg_dirs = buildDmtpProbeDirs(std.fs.path.dirname(dmtp_amf_path) orelse ".", amf_path_target, config_path, ple_dir_override, &dmtp_cfg_dirs_buf);
    const dmtp_cfg_bytes = try readDmtpConfigBytesAlloc(allocator, dmtp_amf_path, dmtp_cfg_override, dmtp_cfg_dirs);
    errdefer if (dmtp_cfg_bytes) |b| allocator.free(b);

    return .{
        .mtp_amf_path = mtp_amf_path,
        .mtp_config = mtp_cfg,
        .dmtp_amf_path = dmtp_amf_path,
        .dmtp_config_bytes = dmtp_cfg_bytes,
    };
}

const ResolvedStandardDraft = struct {
    mode: aminfer.draft.DraftMode,
    amf_path: [:0]u8,
    config: aminfer.draft.DraftConfig,

    fn deinit(self: *ResolvedStandardDraft, allocator: std.mem.Allocator) void {
        allocator.free(self.amf_path);
    }
};

fn resolveStandardDraftSpecAlloc(
    allocator: std.mem.Allocator,
    explicit_mode: ?aminfer.draft.DraftMode,
    draft_amf_override: ?[:0]const u8,
    draft_config_override: ?[:0]const u8,
    config_path: ?[:0]const u8,
    amf_path_target: [:0]const u8,
    gcfg_opt: ?*const aminfer.graph.GraphConfig,
) !?ResolvedStandardDraft {
    if (explicit_mode) |em| {
        if (em != .mtp and em != .eagle3 and em != .eagle2) return null;
    } else if (draft_amf_override == null and draft_config_override == null) {
        return null;
    }

    const anchor_path: []const u8 = config_path orelse amf_path_target;
    const dir = std.fs.path.dirname(anchor_path) orelse ".";
    const target_dir = std.fs.path.dirname(amf_path_target) orelse ".";
    const stem_opt: ?[]const u8 = if (std.mem.endsWith(u8, anchor_path, ".amf"))
        anchor_path[0 .. anchor_path.len - ".amf".len]
    else if (std.mem.endsWith(u8, amf_path_target, ".amf"))
        amf_path_target[0 .. amf_path_target.len - ".amf".len]
    else
        null;

    const amf_path: [:0]u8 = if (draft_amf_override) |p|
        try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0)
    else if (explicit_mode == .mtp) blk: {
        if (gcfg_opt) |gcfg| {
            if (gcfg.mtp_amf_file) |mf| {
                if (mf.len > 0) {
                    const g_cand = try resolveRelativeModelFileAlloc(allocator, mf, config_path, amf_path_target);
                    if (fileExistsPosix(g_cand)) break :blk g_cand;
                    allocator.free(g_cand);
                }
            }
        }
        const sib = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp.amf", .{dir}, 0);
        if (fileExistsPosix(sib)) break :blk sib;
        allocator.free(sib);
        if (!std.mem.eql(u8, target_dir, dir)) {
            const sib_t = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp.amf", .{target_dir}, 0);
            if (fileExistsPosix(sib_t)) break :blk sib_t;
            allocator.free(sib_t);
        }
        if (stem_opt) |stem| {
            const sib_dash = try std.fmt.allocPrintSentinel(allocator, "{s}-mtp.amf", .{stem}, 0);
            if (fileExistsPosix(sib_dash)) break :blk sib_dash;
            allocator.free(sib_dash);
            const sib_under = try std.fmt.allocPrintSentinel(allocator, "{s}_mtp.amf", .{stem}, 0);
            if (fileExistsPosix(sib_under)) break :blk sib_under;
            allocator.free(sib_under);
        }
        return error.MissingRequiredFlag;
    } else return null;
    errdefer allocator.free(amf_path);

    var cfg_bytes_owned: ?[]u8 = null;
    defer if (cfg_bytes_owned) |b| allocator.free(b);

    if (draft_config_override) |dc_path| {
        cfg_bytes_owned = try readFileAllocPosix(allocator, dc_path, 4 * 1024 * 1024);
    } else if (readEmbeddedMetaConfigJsonAlloc(allocator, amf_path)) |emb| {
        cfg_bytes_owned = emb;
    } else {
        const draft_dir = std.fs.path.dirname(amf_path) orelse ".";
        const cand_dirs = [_][]const u8{ draft_dir, dir, target_dir };
        if (explicit_mode == .mtp or explicit_mode == null) {
            cfg_bytes_owned = try readStemConfigBytesAlloc(allocator, amf_path, &cand_dirs);
        }
        if (cfg_bytes_owned == null) {
            if (gcfg_opt) |gcfg| {
                if (gcfg.mtp_config_file) |mcf| {
                    if (mcf.len > 0) {
                        const g_cfg = try resolveRelativeModelFileAlloc(allocator, mcf, config_path, amf_path_target);
                        defer allocator.free(g_cfg);
                        if (fileExistsPosix(g_cfg)) {
                            cfg_bytes_owned = try readFileAllocPosix(allocator, g_cfg, 4 * 1024 * 1024);
                        }
                    }
                }
            }
        }
        if (cfg_bytes_owned == null and (explicit_mode == .mtp or explicit_mode == null)) {
            for (cand_dirs) |cd| {
                const sib_cfg = try std.fmt.allocPrintSentinel(allocator, "{s}/mtp_config.json", .{cd}, 0);
                defer allocator.free(sib_cfg);
                if (fileExistsPosix(sib_cfg)) {
                    cfg_bytes_owned = try readFileAllocPosix(allocator, sib_cfg, 4 * 1024 * 1024);
                    break;
                }
            }
            if (cfg_bytes_owned == null) {
                if (stem_opt) |stem| {
                    const stem_cfg = try std.fmt.allocPrintSentinel(allocator, "{s}-mtp_config.json", .{stem}, 0);
                    defer allocator.free(stem_cfg);
                    if (fileExistsPosix(stem_cfg)) {
                        cfg_bytes_owned = try readFileAllocPosix(allocator, stem_cfg, 4 * 1024 * 1024);
                    }
                }
            }
        }
    }

    const cfg_bytes = cfg_bytes_owned orelse {
        if (explicit_mode == null) return null;
        return error.MissingRequiredFlag;
    };
    var parsed_cfg = aminfer.draft.DraftConfig.fromJson(allocator, cfg_bytes) catch |err| switch (err) {
        error.UnsupportedFormat => {
            if (explicit_mode == null) return null;
            return err;
        },
        else => return err,
    };
    const eff_mode: aminfer.draft.DraftMode = explicit_mode orelse parsed_cfg.format;
    parsed_cfg.format = eff_mode;
    return .{
        .mode = eff_mode,
        .amf_path = amf_path,
        .config = parsed_cfg,
    };
}

fn parseExplicitDFlashTargetLayers(
    allocator: std.mem.Allocator,
    json_bytes: ?[]const u8,
    buf: *[aminfer.dflare_dfly.MAX_TARGET_TAPS]u16,
) ?[]const u16 {
    const jb = json_bytes orelse return null;
    var parsed = std.json.parseFromSlice(std.json.Value, allocator, jb, .{}) catch return null;
    defer parsed.deinit();
    if (parsed.value != .object) return null;
    const obj = parsed.value.object;
    const arr_val = obj.get("target_layer_ids") orelse blk: {
        const df = obj.get("dflash_config") orelse return null;
        if (df != .object) return null;
        break :blk df.object.get("target_layer_ids") orelse return null;
    };
    if (arr_val != .array) return null;
    const items = arr_val.array.items;
    if (items.len == 0 or items.len > buf.len) return null;
    for (items, 0..) |item, idx| {
        if (item != .integer or item.integer < 0 or item.integer > std.math.maxInt(u16)) return null;
        buf[idx] = @intCast(item.integer);
    }
    return buf[0..items.len];
}

fn buildDraftProbeDirs(
    amf_path_target: ?[]const u8,
    config_path: ?[]const u8,
    buf: *[2][]const u8,
) []const []const u8 {
    var count: usize = 0;
    if (amf_path_target) |ap| {
        if (ap.len > 0) {
            buf[count] = std.fs.path.dirname(ap) orelse ".";
            count += 1;
        }
    }
    if (config_path) |cp| {
        if (cp.len > 0) {
            const cfg_dir = std.fs.path.dirname(cp) orelse ".";
            if (count == 0 or !std.mem.eql(u8, buf[0], cfg_dir)) {
                buf[count] = cfg_dir;
                count += 1;
            }
        }
    }
    if (count == 0) {
        buf[0] = ".";
        count = 1;
    }
    return buf[0..count];
}

fn appendUniqueProbeDir(buf: *[3][]const u8, count: *usize, dir: []const u8) void {
    for (buf[0..count.*]) |existing| {
        if (std.mem.eql(u8, existing, dir)) return;
    }
    if (count.* < buf.len) {
        buf[count.*] = dir;
        count.* += 1;
    }
}

fn findFirstExistingFileAlloc(
    allocator: std.mem.Allocator,
    dirs: []const []const u8,
    filenames: []const []const u8,
) !?[:0]u8 {
    for (dirs) |dir| {
        for (filenames) |fname| {
            const cand = try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ dir, fname }, 0);
            if (fileExistsPosix(cand)) return cand;
            allocator.free(cand);
        }
    }
    return null;
}

fn readFirstExistingConfigAlloc(
    allocator: std.mem.Allocator,
    dirs: []const []const u8,
    filenames: []const []const u8,
) !?[]u8 {
    const cfg_path = (try findFirstExistingFileAlloc(allocator, dirs, filenames)) orelse return null;
    defer allocator.free(cfg_path);
    return try readFileAllocPosix(allocator, cfg_path, 4 * 1024 * 1024);
}

fn readDFlareExternalConfigAlloc(
    allocator: std.mem.Allocator,
    amf_path: []const u8,
    cfg_dirs: []const []const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) !?[]u8 {
    if (try readStemConfigBytesAlloc(allocator, amf_path, cfg_dirs)) |raw| {
        return raw;
    }
    const cfg_candidates: [3][]const u8 = if (gcfg.is_glm5_next or gcfg.is_qwen4_exp)
        .{ "dflash2_config.json", "dflare_config.json", "dflash_config.json" }
    else
        .{ "dflare_config.json", "dflash_config.json", "dflash2_config.json" };
    return try readFirstExistingConfigAlloc(allocator, cfg_dirs, &cfg_candidates);
}

/// Auto-resolves `DFlare` (`dflash2_config.json` / `dflare_config.json` / `dflash2.amf` / `dflare.amf` / `arch=dflash`) and
/// `DFly2` (`dfly2_config.json` / `dfly2.amf`) from explicit flags or sibling model files across AMF and config directories.
fn resolveM82DraftSpecAlloc(
    allocator: std.mem.Allocator,
    explicit_mode: ?aminfer.draft.DraftMode,
    draft_amf_override: ?[:0]const u8,
    draft_config_override: ?[:0]const u8,
    config_path: ?[]const u8,
    amf_path_target: ?[]const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) !?ResolvedM82Draft {
    if (explicit_mode) |em| {
        if (em != .dflare and em != .dfly2) return null;
    } else if (detectExplicitDraftIsDmtp(allocator, draft_amf_override, draft_config_override)) {
        return null;
    }

    var cand_dirs_buf: [2][]const u8 = undefined;
    const cand_dirs = buildDraftProbeDirs(amf_path_target, config_path, &cand_dirs_buf);

    var cfg_bytes: ?[]u8 = null;
    errdefer if (cfg_bytes) |b| allocator.free(b);
    var detected_mode: ?aminfer.draft.DraftMode = explicit_mode;

    if (draft_config_override) |dc_path| {
        const raw = try readFileAllocPosix(allocator, dc_path, 4 * 1024 * 1024);
        if (!isDmtpJsonConfig(allocator, raw)) {
            if (aminfer.dflare_dfly.detectDraftKindFromJson(raw)) |dk| {
                cfg_bytes = raw;
                if (detected_mode == null) {
                    detected_mode = if (dk == .dflare) .dflare else .dfly2;
                }
            } else {
                allocator.free(raw);
            }
        } else {
            allocator.free(raw);
        }
    }

    // Check sibling `{stem}_config.json` or embedded `__meta.config_json` inside explicit `--draft-amf`.
    if (detected_mode == null) {
        if (draft_amf_override) |da_path| {
            if (std.mem.endsWith(u8, da_path, ".amf")) {
                const da_stem = da_path[0 .. da_path.len - ".amf".len];
                const sib_cfg = try std.fmt.allocPrintSentinel(allocator, "{s}_config.json", .{da_stem}, 0);
                defer allocator.free(sib_cfg);
                if (fileExistsPosix(sib_cfg)) {
                    const raw = try readFileAllocPosix(allocator, sib_cfg, 4 * 1024 * 1024);
                    if (isDmtpJsonConfig(allocator, raw)) {
                        allocator.free(raw);
                        return null;
                    }
                    if (aminfer.dflare_dfly.detectDraftKindFromJson(raw)) |dk| {
                        detected_mode = if (dk == .dflare) .dflare else .dfly2;
                        if (cfg_bytes == null) cfg_bytes = raw else allocator.free(raw);
                    } else {
                        allocator.free(raw);
                    }
                }
            }
            if (detected_mode == null) {
                if (readEmbeddedMetaConfigJsonAlloc(allocator, da_path)) |raw| {
                    if (isDmtpJsonConfig(allocator, raw)) {
                        allocator.free(raw);
                        return null;
                    }
                    if (aminfer.dflare_dfly.detectDraftKindFromJson(raw)) |dk| {
                        detected_mode = if (dk == .dflare) .dflare else .dfly2;
                        if (cfg_bytes == null) cfg_bytes = raw else allocator.free(raw);
                    } else {
                        allocator.free(raw);
                    }
                }
            }
            if (detected_mode == null and draft_config_override == null) {
                if (hasStandaloneDFlareAmfMarkers(allocator, da_path)) {
                    detected_mode = .dflare;
                } else {
                    const base = std.fs.path.basename(da_path);
                    if (std.mem.indexOf(u8, base, "dfly2") != null) {
                        detected_mode = .dfly2;
                    } else if (std.mem.indexOf(u8, base, "dflash") != null or std.mem.indexOf(u8, base, "dflare") != null) {
                        detected_mode = .dflare;
                    }
                }
            }
        }
    }

    // Auto-discover sibling `dflare.amf` / `dflash.amf` / `dflash2.amf` / `dfly2.amf` for M8.2 & M9.1 families.
    var discovered_amf: ?[:0]u8 = null;
    errdefer if (discovered_amf) |p| allocator.free(p);
    if (detected_mode == null and draft_amf_override == null and draft_config_override == null) {
        if (gcfg.m82_family.isInkling2()) {
            if (try findFirstExistingFileAlloc(allocator, cand_dirs, &.{"dflare.amf"})) |sib_amf| {
                discovered_amf = sib_amf;
                detected_mode = .dflare;
            }
        } else if (gcfg.is_mimo_v2 or gcfg.is_glm5_next or gcfg.is_qwen4_exp) {
            if (try findFirstExistingFileAlloc(allocator, cand_dirs, &.{ "dflash2.amf", "dflash.amf", "dflare.amf" })) |sib_amf| {
                discovered_amf = sib_amf;
                detected_mode = .dflare;
            }
        } else if (gcfg.m82_family.isHy4()) {
            if (try findFirstExistingFileAlloc(allocator, cand_dirs, &.{"dfly2.amf"})) |sib_amf| {
                discovered_amf = sib_amf;
                detected_mode = .dfly2;
            }
        }
    }

    const mode = detected_mode orelse return null;
    if (mode != .dflare and mode != .dfly2) return null;

    const dflare_candidates: [3][]const u8 = if (gcfg.is_glm5_next or gcfg.is_qwen4_exp)
        .{ "dflash2.amf", "dflash.amf", "dflare.amf" }
    else
        .{ "dflare.amf", "dflash.amf", "dflash2.amf" };

    const amf_path: [:0]u8 = if (discovered_amf) |p| blk: {
        discovered_amf = null;
        break :blk p;
    } else if (draft_amf_override) |p|
        try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0)
    else if (mode == .dflare)
        (try findFirstExistingFileAlloc(allocator, cand_dirs, &dflare_candidates)) orelse
            try std.fmt.allocPrintSentinel(allocator, "{s}/{s}", .{ cand_dirs[0], dflare_candidates[0] }, 0)
    else
        (try findFirstExistingFileAlloc(allocator, cand_dirs, &.{"dfly2.amf"})) orelse
            try std.fmt.allocPrintSentinel(allocator, "{s}/dfly2.amf", .{cand_dirs[0]}, 0);
    errdefer allocator.free(amf_path);

    if (cfg_bytes == null) {
        var cfg_dirs_buf: [3][]const u8 = undefined;
        var cfg_dir_count: usize = 0;
        appendUniqueProbeDir(&cfg_dirs_buf, &cfg_dir_count, std.fs.path.dirname(amf_path) orelse ".");
        for (cand_dirs) |cd| appendUniqueProbeDir(&cfg_dirs_buf, &cfg_dir_count, cd);
        const cfg_dirs = cfg_dirs_buf[0..cfg_dir_count];

        if (mode == .dflare) {
            cfg_bytes = try readDFlareExternalConfigAlloc(allocator, amf_path, cfg_dirs, gcfg);
            if (cfg_bytes == null) {
                if (readEmbeddedMetaConfigJsonAlloc(allocator, amf_path)) |emb| {
                    cfg_bytes = emb;
                }
            }
        } else {
            cfg_bytes = try readFirstExistingConfigAlloc(allocator, cfg_dirs, &.{"dfly2_config.json"});
        }
    }
    return .{ .mode = mode, .amf_path = amf_path, .config_bytes = cfg_bytes };
}

fn probeShardedFilesAlloc(
    allocator: std.mem.Allocator,
    dirs: []const []const u8,
    prefix: []const u8,
    comptime total_width: usize,
) !?[][:0]u8 {
    for (dirs) |d| {
        for ([_]usize{ 1, 2, 4, 8, 16, 32, 64, 128 }) |total_shards| {
            const probe_p = if (total_width == 5)
                try std.fmt.allocPrintSentinel(allocator, "{s}/{s}-00000-of-{d:0>5}.amf", .{ d, prefix, total_shards }, 0)
            else if (total_shards >= 100)
                try std.fmt.allocPrintSentinel(allocator, "{s}/{s}-000-of-{d:0>3}.amf", .{ d, prefix, total_shards }, 0)
            else
                try std.fmt.allocPrintSentinel(allocator, "{s}/{s}-00-of-{d:0>2}.amf", .{ d, prefix, total_shards }, 0);
            const exists = fileExistsPosix(probe_p);
            allocator.free(probe_p);
            if (exists) {
                const out = try allocator.alloc([:0]u8, total_shards);
                var built: usize = 0;
                errdefer {
                    for (0..built) |bi| allocator.free(out[bi]);
                    allocator.free(out);
                }
                for (0..total_shards) |si| {
                    out[si] = if (total_width == 5)
                        try std.fmt.allocPrintSentinel(allocator, "{s}/{s}-{d:0>5}-of-{d:0>5}.amf", .{ d, prefix, si, total_shards }, 0)
                    else if (total_shards >= 100)
                        try std.fmt.allocPrintSentinel(allocator, "{s}/{s}-{d:0>3}-of-{d:0>3}.amf", .{ d, prefix, si, total_shards }, 0)
                    else
                        try std.fmt.allocPrintSentinel(allocator, "{s}/{s}-{d:0>2}-of-{d:0>2}.amf", .{ d, prefix, si, total_shards }, 0);
                    built += 1;
                }
                return out;
            }
        }
    }
    return null;
}

fn trimTrailingSlashes(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') end -= 1;
    return path[0..end];
}

fn allocJoinDirFileZ(allocator: std.mem.Allocator, dir: []const u8, name: []const u8) ![:0]u8 {
    const sep: []const u8 = if (std.mem.eql(u8, dir, "/")) "" else "/";
    return std.fmt.allocPrintSentinel(allocator, "{s}{s}{s}", .{ dir, sep, name }, 0);
}

fn parseAsciiDigits(s: []const u8) ?usize {
    if (s.len == 0) return null;
    var acc: usize = 0;
    for (s) |ch| {
        if (ch < '0' or ch > '9') return null;
        acc = std.math.mul(usize, acc, 10) catch return null;
        acc = std.math.add(usize, acc, @as(usize, ch - '0')) catch return null;
    }
    return acc;
}

const ParsedShardNumbering = struct {
    idx: usize,
    total: usize,
};

fn parseShardIndexAndTotal(basename: []const u8) ?ParsedShardNumbering {
    if (!std.mem.endsWith(u8, basename, ".amf")) return null;
    const stem = basename[0 .. basename.len - ".amf".len];
    const of_pos = std.mem.lastIndexOf(u8, stem, "-of-") orelse return null;
    const total = parseAsciiDigits(stem[of_pos + "-of-".len ..]) orelse return null;
    const idx_dash = std.mem.lastIndexOfScalar(u8, stem[0..of_pos], '-') orelse return null;
    const idx = parseAsciiDigits(stem[idx_dash + 1 .. of_pos]) orelse return null;
    return .{ .idx = idx, .total = total };
}

fn shardPathLessThanByIndex(_: void, a: [:0]u8, b: [:0]u8) bool {
    const pa = parseShardIndexAndTotal(std.fs.path.basename(a)).?;
    const pb = parseShardIndexAndTotal(std.fs.path.basename(b)).?;
    if (pa.idx != pb.idx) return pa.idx < pb.idx;
    return std.mem.lessThan(u8, a, b);
}

fn shardPathLessThanLex(_: void, a: [:0]u8, b: [:0]u8) bool {
    return std.mem.lessThan(u8, a, b);
}

fn freePlePathList(allocator: std.mem.Allocator, list: *std.ArrayListUnmanaged([:0]u8)) void {
    for (list.items) |p| allocator.free(p);
    list.deinit(allocator);
}

fn resolvePleDirPathsAlloc(
    allocator: std.mem.Allocator,
    raw_ple_dir: []const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) ![][:0]u8 {
    if (raw_ple_dir.len == 0 or std.mem.indexOfScalar(u8, raw_ple_dir, 0) != null) {
        return error.InvalidFlagValue;
    }
    const ple_dir = trimTrailingSlashes(raw_ple_dir);
    if (ple_dir.len >= std.fs.max_path_bytes) return error.NameTooLong;

    var dir_z_buf: [std.fs.max_path_bytes]u8 = undefined;
    @memcpy(dir_z_buf[0..ple_dir.len], ple_dir);
    dir_z_buf[ple_dir.len] = 0;
    const dir_z: [:0]const u8 = dir_z_buf[0..ple_dir.len :0];

    const dp = std.c.opendir(dir_z.ptr) orelse return error.DirectoryOpenFailed;
    defer _ = std.c.closedir(dp);

    // Honor explicit shard filenames from config when all of them live inside `ple_dir`,
    // without ever falling back to `dirname(config_path)` or `dirname(amf_path)`.
    if (gcfg.ple_shard_files.len > 0) {
        var all_present = true;
        for (gcfg.ple_shard_files) |fname| {
            if (!isSafeRelativeModelPath(fname)) return error.InvalidModelFilePath;
            if (!try validateRelativeUnderDir(ple_dir, fname)) {
                all_present = false;
                break;
            }
        }
        if (all_present) {
            const out = try allocator.alloc([:0]u8, gcfg.ple_shard_files.len);
            var built: usize = 0;
            errdefer {
                for (0..built) |bi| allocator.free(out[bi]);
                allocator.free(out);
            }
            for (gcfg.ple_shard_files, 0..) |fname, idx| {
                out[idx] = try allocJoinDirFileZ(allocator, ple_dir, fname);
                built += 1;
            }
            return out;
        }
    }

    var ple_shards: std.ArrayListUnmanaged([:0]u8) = .empty;
    defer freePlePathList(allocator, &ple_shards);
    var engram_shards: std.ArrayListUnmanaged([:0]u8) = .empty;
    defer freePlePathList(allocator, &engram_shards);
    var engram_others: std.ArrayListUnmanaged([:0]u8) = .empty;
    defer freePlePathList(allocator, &engram_others);

    while (std.c.readdir(dp)) |ent| {
        const name = ent.name[0..ent.namlen];
        if (name.len == 0 or name[0] == '.') continue;
        if (!std.mem.endsWith(u8, name, ".amf")) continue;

        const is_ple_shard = std.mem.startsWith(u8, name, "ple-shard-");
        const is_engram_shard = std.mem.startsWith(u8, name, "engram-shard-");
        const is_engram_other = !is_engram_shard and std.mem.startsWith(u8, name, "engram");
        if (!is_ple_shard and !is_engram_shard and !is_engram_other) continue;

        const full_path = try allocJoinDirFileZ(allocator, ple_dir, name);
        errdefer allocator.free(full_path);

        var is_reg = (ent.type == std.c.DT.REG);
        if (ent.type == std.c.DT.UNKNOWN or ent.type == std.c.DT.LNK) {
            var st: std.c.Stat = undefined;
            if (std.c.fstatat(std.c.AT.FDCWD, full_path.ptr, &st, 0) == 0) {
                is_reg = ((st.mode & std.c.S.IFMT) == std.c.S.IFREG);
            } else {
                is_reg = false;
            }
        }
        if (!is_reg) {
            allocator.free(full_path);
            continue;
        }

        const bucket: *std.ArrayListUnmanaged([:0]u8) = if (is_ple_shard)
            &ple_shards
        else if (is_engram_shard)
            &engram_shards
        else
            &engram_others;
        try bucket.append(allocator, full_path);
    }

    const priority: [3]*std.ArrayListUnmanaged([:0]u8) = if (gcfg.m82_family.isHy4() and gcfg.m82_cfg.engram_fp8_embedding)
        .{ &engram_others, &engram_shards, &ple_shards }
    else if (gcfg.is_deepseek_v41 or gcfg.axes.memory_lookup_kind == .engram)
        .{ &engram_shards, &engram_others, &ple_shards }
    else
        .{ &ple_shards, &engram_shards, &engram_others };

    var chosen: ?*std.ArrayListUnmanaged([:0]u8) = null;
    for (priority) |cand| {
        if (cand.items.len > 0) {
            chosen = cand;
            break;
        }
    }
    const winning = chosen orelse return error.NoPleShardsFound;

    const out = try winning.toOwnedSlice(allocator);
    errdefer freePlePaths(allocator, out);

    var all_numbered = true;
    var expected_total: usize = 0;
    for (out, 0..) |p, idx| {
        const parsed = parseShardIndexAndTotal(std.fs.path.basename(p)) orelse {
            all_numbered = false;
            break;
        };
        if (parsed.total == 0 or parsed.idx >= parsed.total) return error.IncompletePleShards;
        if (idx == 0) {
            expected_total = parsed.total;
        } else if (parsed.total != expected_total) {
            return error.IncompletePleShards;
        }
    }
    if (all_numbered) {
        if (out.len != expected_total) return error.IncompletePleShards;
        std.mem.sort([:0]u8, out, {}, shardPathLessThanByIndex);
        for (out, 0..) |p, si| {
            const parsed = parseShardIndexAndTotal(std.fs.path.basename(p)).?;
            if (parsed.idx != si) return error.IncompletePleShards;
        }
    } else {
        std.mem.sort([:0]u8, out, {}, shardPathLessThanLex);
    }
    return out;
}

fn resolvePlePathsAlloc(
    allocator: std.mem.Allocator,
    m6: *const M6GraphCliFlags,
    config_path: ?[:0]const u8,
    amf_path: [:0]const u8,
    gcfg: *const aminfer.graph.GraphConfig,
) ![][:0]u8 {
    if (m6.ple_dir != null and m6.ple_amf_count > 0) {
        return error.InvalidFlagCombination;
    }
    if (m6.ple_dir) |raw_ple_dir| {
        return resolvePleDirPathsAlloc(allocator, raw_ple_dir, gcfg);
    }
    if (m6.ple_amf_count > 0) {
        const out = try allocator.alloc([:0]u8, m6.ple_amf_count);
        var built: usize = 0;
        errdefer {
            for (0..built) |bi| allocator.free(out[bi]);
            allocator.free(out);
        }
        for (m6.pleSlice(), 0..) |p, idx| {
            out[idx] = try std.fmt.allocPrintSentinel(allocator, "{s}", .{p}, 0);
            built += 1;
        }
        return out;
    }
    const cfg_dir = if (config_path) |cp| (std.fs.path.dirname(cp) orelse ".") else (std.fs.path.dirname(amf_path) orelse ".");
    const amf_dir = std.fs.path.dirname(amf_path) orelse ".";
    const one_dir = [_][]const u8{amf_dir};
    const two_dirs = [_][]const u8{ cfg_dir, amf_dir };
    const probe_dirs: []const []const u8 = if (std.mem.eql(u8, cfg_dir, amf_dir)) &one_dir else &two_dirs;

    if (gcfg.ple_shard_files.len == 0) {
        // Auto-discover `engram-00000-of-NNNNN.amf` shards for `Hy4-flash` FP8 Engram models.
        if (gcfg.m82_family.isHy4() and gcfg.m82_cfg.engram_fp8_embedding) {
            if (try probeShardedFilesAlloc(allocator, probe_dirs, "engram", 5)) |found| return found;
        }
        // Auto-discover `ple-shard-00-of-NN.amf` / `engram-shard-00-of-NN.amf` for Qwen3.8 / DeepSeek-V4.1.
        if (gcfg.is_qwen4_exp or gcfg.axes.memory_lookup_kind == .ple_ngram) {
            if (try probeShardedFilesAlloc(allocator, probe_dirs, "ple-shard", 2)) |found| return found;
        }
        if (gcfg.is_deepseek_v41 or gcfg.axes.memory_lookup_kind == .engram) {
            if (try probeShardedFilesAlloc(allocator, probe_dirs, "engram-shard", 2)) |found| return found;
        }
        return try allocator.alloc([:0]u8, 0);
    }
    const out = try allocator.alloc([:0]u8, gcfg.ple_shard_files.len);
    var built: usize = 0;
    errdefer {
        for (0..built) |bi| allocator.free(out[bi]);
        allocator.free(out);
    }
    for (gcfg.ple_shard_files, 0..) |fname, idx| {
        out[idx] = try resolveRelativeModelFileAlloc(allocator, fname, config_path, amf_path);
        built += 1;
    }
    return out;
}

fn freePlePaths(allocator: std.mem.Allocator, paths: [][:0]u8) void {
    for (paths) |p| allocator.free(p);
    allocator.free(paths);
}

fn writeLoopIsolationStats(prefix: []const u8, iso: aminfer.graph.LoopIsolationStats, out: *Io.Writer) !void {
    try out.print(
        \\{s}.loop_total_steps             {d}
        \\{s}.loop_early_exit_tokens       {d}
        \\{s}.loop_gdn_scratch_evals       {d}
        \\{s}.loop_gdn_final_commits       {d}
        \\{s}.loop_ple_r0_fills            {d}
        \\{s}.loop_ple_r_ge1_reuses        {d}
        \\{s}.loop_ple_r_ge1_nvme_reads    {d}
        \\{s}.loop_qsa_index_computes      {d}
        \\{s}.loop_qsa_index_reuses        {d}
        \\{s}.loop_moe_r_ge1_pinned_routes {d}
        \\{s}.loop_moe_r_ge1_cold_stalls   {d}
        \\{s}.loop_steplora_zero_skips     {d}
        \\{s}.loop_steplora_active_evals   {d}
        \\
    , .{
        prefix, iso.total_loop_steps,
        prefix, iso.early_exit_tokens,
        prefix, iso.gdn_scratch_evals,
        prefix, iso.gdn_final_commits,
        prefix, iso.ple_r0_fills,
        prefix, iso.ple_r_ge1_reuses,
        prefix, iso.ple_r_ge1_nvme_reads,
        prefix, iso.qsa_index_computes,
        prefix, iso.qsa_index_reuses,
        prefix, iso.moe_r_ge1_pinned_routes,
        prefix, iso.moe_r_ge1_cold_stalls,
        prefix, iso.steplora_zero_alpha_skips,
        prefix, iso.steplora_active_evals,
    });
}

const DecodeCliArgs = struct {
    amf_path: [:0]const u8,
    config_path: ?[:0]const u8 = null,
    tokenizer_path: ?[:0]const u8 = null,
    prompt: []const u8,
    max_tokens: u32 = 16,
    temperature: f32 = 0.0,
    seed: ?u64 = null,
    sme_router_mode: aminfer.qwen3.SmeRouterMode = .auto,
    ignore_eos: bool = false,
    verify_crcs: bool = true,
    cold_experts_per_layer: u32 = 0,
    heat_profile_path: ?[:0]const u8 = null,
    cold_slots: u32 = 0,
    cold_media_path: ?[:0]const u8 = null,
    cold_expert_min_weight: f32 = 0.0,
    wired_cap_mib: ?u64 = null,
    io_backend: aminfer.aio.IoBackend = .auto,
    prefill_mode: aminfer.qwen3.PrefillMode = .auto,
    gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide,
    strict_live_ram: bool = false,
    ane_predictor_path: ?[:0]const u8 = null,
    enable_ane_predictor: bool = true,
    xlp_path: ?[:0]const u8 = null,
    ane_admit_ranks: u32 = 2,
    ane_admit_ranks_explicit: bool = false,
    ane_policy: aminfer.graph.AnePolicy = .auto,
    ane_policy_explicit: bool = false,
    kv_retire_q8_after_chunks: u32 = 0,
    image_path: ?[:0]const u8 = null,
    vt_test_video: ?aminfer.metal.VtCodec = null,
    dump_router_trace_path: ?[:0]const u8 = null,
    dump_imatrix_path: ?[:0]const u8 = null,
    use_sme2_controllers: bool = false,
    draft_mode: ?aminfer.draft.DraftMode = null,
    draft_amf_path: ?[:0]const u8 = null,
    draft_config_path: ?[:0]const u8 = null,
    dmtp_amf_path: ?[:0]const u8 = null,
    dmtp_config_path: ?[:0]const u8 = null,
    enable_spec_gate: bool = true,
    m6: M6GraphCliFlags = .{},
    m69: M69CliFlags = .{},
    m7: M7ClusterCliFlags = .{},
    m81: M81CliFlags = .{},
    loop_cd: LoopCdCliFlags = .{},
};

fn parseDecodeArgs(args: []const [:0]const u8) !DecodeCliArgs {
    var amf_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var tokenizer_path: ?[:0]const u8 = null;
    var prompt: []const u8 = "";
    var max_tokens: u32 = 16;
    var temperature: f32 = 0.0;
    var seed: ?u64 = null;
    var sme_router_mode: aminfer.qwen3.SmeRouterMode = .auto;
    var ignore_eos = false;
    var verify_crcs = true;
    var cold_experts_per_layer: u32 = 0;
    var heat_profile_path: ?[:0]const u8 = null;
    var cold_slots: u32 = 0;
    var cold_media_path: ?[:0]const u8 = null;
    var cold_expert_min_weight: f32 = 0.0;
    var wired_cap_mib: ?u64 = null;
    var io_backend: aminfer.aio.IoBackend = .auto;
    var prefill_mode: aminfer.qwen3.PrefillMode = .auto;
    var gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide;
    var strict_live_ram = false;
    var ane_predictor_path: ?[:0]const u8 = null;
    var enable_ane_predictor = true;
    var xlp_path: ?[:0]const u8 = null;
    var ane_admit_ranks: u32 = 2;
    var ane_admit_ranks_explicit = false;
    var ane_policy: aminfer.graph.AnePolicy = .auto;
    var ane_policy_explicit = false;
    var kv_retire_q8_after_chunks: u32 = 0;
    var image_path: ?[:0]const u8 = null;
    var vt_test_video: ?aminfer.metal.VtCodec = null;
    var dump_router_trace_path: ?[:0]const u8 = null;
    var dump_imatrix_path: ?[:0]const u8 = null;
    var use_sme2_controllers = false;
    var draft_mode: ?aminfer.draft.DraftMode = null;
    var draft_amf_path: ?[:0]const u8 = null;
    var enable_spec_gate = true;
    var draft_config_path: ?[:0]const u8 = null;
    var dmtp_amf_path: ?[:0]const u8 = null;
    var dmtp_config_path: ?[:0]const u8 = null;
    var m6: M6GraphCliFlags = .{};
    var m69: M69CliFlags = .{};
    var m7: M7ClusterCliFlags = .{};
    var m81: M81CliFlags = .{};
    var loop_cd: LoopCdCliFlags = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (try m6.tryParseFlag(args, &i)) continue;
        if (try m69.tryParseFlag(args, &i)) continue;
        if (try m7.tryParseFlag(args, &i)) continue;
        if (try m81.tryParseFlag(args, &i, false)) continue;
        if (try loop_cd.tryParseFlag(args, &i)) continue;
        if (try tryParseDmtpDraftFlag(args, &i, &dmtp_amf_path, &dmtp_config_path)) continue;
        if (try tryParseAneAdmitRanksFlag(args, &i, &ane_admit_ranks, &ane_admit_ranks_explicit)) continue;
        if (try tryParseAnePolicyFlag(args, &i, &ane_policy, &ane_policy_explicit)) continue;
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--amf") or std.mem.eql(u8, flag, "-m")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config") or std.mem.eql(u8, flag, "-c")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tokenizer") or std.mem.eql(u8, flag, "-k")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            tokenizer_path = args[i];
        } else if (std.mem.eql(u8, flag, "--prompt") or std.mem.eql(u8, flag, "-p")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prompt = args[i];
        } else if (std.mem.eql(u8, flag, "--max-tokens") or std.mem.eql(u8, flag, "-n")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--temperature") or std.mem.eql(u8, flag, "-t")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            temperature = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(temperature) or temperature < 0.0) return error.InvalidTemperature;
        } else if (std.mem.eql(u8, flag, "--seed")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--sme-router")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            sme_router_mode = try aminfer.qwen3.SmeRouterMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--ignore-eos")) {
            ignore_eos = true;
        } else if (std.mem.eql(u8, flag, "--no-verify-crc")) {
            verify_crcs = false;
        } else if (std.mem.eql(u8, flag, "--cold-experts-per-layer")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_experts_per_layer = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--heat-profile")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            heat_profile_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-slots")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_slots = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-expert-min-weight")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_expert_min_weight = try parseColdExpertMinWeight(args[i]);
        } else if (std.mem.startsWith(u8, flag, "--cold-expert-min-weight=")) {
            cold_expert_min_weight = try parseColdExpertMinWeight(flag["--cold-expert-min-weight=".len..]);
        } else if (std.mem.eql(u8, flag, "--wired-cap-mib") or std.mem.eql(u8, flag, "-W")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            wired_cap_mib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--io-backend")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            io_backend = try parseIoBackend(args[i]);
        } else if (std.mem.eql(u8, flag, "--prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prefill_mode = try aminfer.qwen3.PrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--gpu-prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            gpu_prefill_mode = try aminfer.qwen3.GpuPrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--strict-live-ram")) {
            strict_live_ram = true;
        } else if (std.mem.eql(u8, flag, "--ane-predictor")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ane_predictor_path = args[i];
        } else if (std.mem.eql(u8, flag, "--no-ane-predictor")) {
            enable_ane_predictor = false;
        } else if (std.mem.eql(u8, flag, "--xlp")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            xlp_path = args[i];
        } else if (std.mem.eql(u8, flag, "--kv-retire-q8-after-chunks")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            kv_retire_q8_after_chunks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--image")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            image_path = args[i];
        } else if (std.mem.eql(u8, flag, "--vt-test-video")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            vt_test_video = try parseVtCodec(args[i]);
        } else if (std.mem.eql(u8, flag, "--draft-mode") or std.mem.eql(u8, flag, "-M")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_mode = try aminfer.draft.DraftMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--draft-amf") or std.mem.eql(u8, flag, "-d")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-config")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--dump-router-trace")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidFlagValue;
            dump_router_trace_path = args[i];
        } else if (std.mem.startsWith(u8, flag, "--dump-router-trace=")) {
            const val: [:0]const u8 = flag["--dump-router-trace=".len..];
            if (val.len == 0) return error.InvalidFlagValue;
            dump_router_trace_path = val;
        } else if (std.mem.eql(u8, flag, "--dump-imatrix")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidFlagValue;
            dump_imatrix_path = args[i];
        } else if (std.mem.startsWith(u8, flag, "--dump-imatrix=")) {
            const val: [:0]const u8 = flag["--dump-imatrix=".len..];
            if (val.len == 0) return error.InvalidFlagValue;
            dump_imatrix_path = val;
        } else if (std.mem.eql(u8, flag, "--sme2-controllers")) {
            use_sme2_controllers = true;
        } else if (std.mem.eql(u8, flag, "--no-spec-gate")) {
            enable_spec_gate = false;
        } else if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-') {
            for (flag[1..]) |ch| {
                switch (ch) {
                    'A' => enable_ane_predictor = false,
                    'E' => m6.loop_early_exit = true,
                    'e' => ignore_eos = true,
                    'h' => {},
                    'l' => m7.shutdown_peers = true,
                    'N' => m69.strict_nax = true,
                    'R' => m7.strict_tb5_rdma = true,
                    'S' => strict_live_ram = true,
                    'V' => verify_crcs = false,
                    else => return error.UnknownFlag,
                }
            }
        } else {
            return error.UnknownFlag;
        }
    }

    try resolveAnePolicyFlags(&enable_ane_predictor, &ane_policy, ane_policy_explicit);
    try validateDmtpFlagCombination(draft_mode, dmtp_amf_path, dmtp_config_path);
    return .{
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .config_path = config_path,
        .tokenizer_path = tokenizer_path,
        .prompt = prompt,
        .max_tokens = max_tokens,
        .temperature = temperature,
        .seed = seed,
        .sme_router_mode = sme_router_mode,
        .ignore_eos = ignore_eos,
        .verify_crcs = verify_crcs,
        .cold_experts_per_layer = cold_experts_per_layer,
        .heat_profile_path = heat_profile_path,
        .cold_slots = cold_slots,
        .cold_media_path = cold_media_path,
        .cold_expert_min_weight = cold_expert_min_weight,
        .wired_cap_mib = wired_cap_mib,
        .io_backend = io_backend,
        .prefill_mode = prefill_mode,
        .gpu_prefill_mode = gpu_prefill_mode,
        .strict_live_ram = strict_live_ram,
        .ane_predictor_path = ane_predictor_path,
        .enable_ane_predictor = enable_ane_predictor,
        .xlp_path = xlp_path,
        .ane_admit_ranks = ane_admit_ranks,
        .ane_admit_ranks_explicit = ane_admit_ranks_explicit,
        .ane_policy = ane_policy,
        .ane_policy_explicit = ane_policy_explicit,
        .kv_retire_q8_after_chunks = kv_retire_q8_after_chunks,
        .image_path = image_path,
        .vt_test_video = vt_test_video,
        .dump_router_trace_path = dump_router_trace_path,
        .dump_imatrix_path = dump_imatrix_path,
        .use_sme2_controllers = use_sme2_controllers,
        .draft_mode = draft_mode,
        .draft_amf_path = draft_amf_path,
        .draft_config_path = draft_config_path,
        .dmtp_amf_path = dmtp_amf_path,
        .dmtp_config_path = dmtp_config_path,
        .enable_spec_gate = enable_spec_gate,
        .m6 = m6,
        .m69 = m69,
        .m7 = m7,
        .m81 = m81,
        .loop_cd = loop_cd,
    };
}

const BenchDecodeCliArgs = struct {
    amf_path: [:0]const u8,
    config_path: ?[:0]const u8 = null,
    scale_layers: ?u32 = null,
    prefill_tokens: u32 = 511,
    decode_steps: u32 = 16,
    verify_crcs: bool = true,
    cold_experts_per_layer: u32 = 0,
    heat_profile_path: ?[:0]const u8 = null,
    cold_slots: u32 = 0,
    cold_media_path: ?[:0]const u8 = null,
    cold_expert_min_weight: f32 = 0.0,
    wired_cap_mib: ?u64 = null,
    io_backend: aminfer.aio.IoBackend = .auto,
    prefill_mode: aminfer.qwen3.PrefillMode = .auto,
    gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide,
    strict_live_ram: bool = false,
    ane_predictor_path: ?[:0]const u8 = null,
    enable_ane_predictor: bool = true,
    xlp_path: ?[:0]const u8 = null,
    ane_admit_ranks: u32 = 2,
    ane_admit_ranks_explicit: bool = false,
    ane_policy: aminfer.graph.AnePolicy = .auto,
    ane_policy_explicit: bool = false,
    kv_retire_q8_after_chunks: u32 = 0,
    use_sme2_controllers: bool = false,
    m6: M6GraphCliFlags = .{},
    m69: M69CliFlags = .{},
    m7: M7ClusterCliFlags = .{},
};

fn parseBenchDecodeArgs(args: []const [:0]const u8) !BenchDecodeCliArgs {
    var amf_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var scale_layers: ?u32 = null;
    var prefill_tokens: u32 = 511;
    var decode_steps: u32 = 16;
    var verify_crcs = true;
    var cold_experts_per_layer: u32 = 0;
    var heat_profile_path: ?[:0]const u8 = null;
    var cold_slots: u32 = 0;
    var cold_media_path: ?[:0]const u8 = null;
    var cold_expert_min_weight: f32 = 0.0;
    var wired_cap_mib: ?u64 = null;
    var io_backend: aminfer.aio.IoBackend = .auto;
    var prefill_mode: aminfer.qwen3.PrefillMode = .auto;
    var gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide;
    var strict_live_ram = false;
    var ane_predictor_path: ?[:0]const u8 = null;
    var enable_ane_predictor = true;
    var xlp_path: ?[:0]const u8 = null;
    var ane_admit_ranks: u32 = 2;
    var ane_admit_ranks_explicit = false;
    var ane_policy: aminfer.graph.AnePolicy = .auto;
    var ane_policy_explicit = false;
    var kv_retire_q8_after_chunks: u32 = 0;
    var use_sme2_controllers = false;
    var m6: M6GraphCliFlags = .{};
    var m69: M69CliFlags = .{};
    var m7: M7ClusterCliFlags = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (try m6.tryParseFlag(args, &i)) continue;
        if (try m69.tryParseFlag(args, &i)) continue;
        if (try m7.tryParseFlag(args, &i)) continue;
        if (try tryParseAneAdmitRanksFlag(args, &i, &ane_admit_ranks, &ane_admit_ranks_explicit)) continue;
        if (try tryParseAnePolicyFlag(args, &i, &ane_policy, &ane_policy_explicit)) continue;
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--amf") or std.mem.eql(u8, flag, "-m")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config") or std.mem.eql(u8, flag, "-c")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--scale-layers")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            scale_layers = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--prefill-tokens")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prefill_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--decode-steps")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            decode_steps = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--no-verify-crc")) {
            verify_crcs = false;
        } else if (std.mem.eql(u8, flag, "--cold-experts-per-layer")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_experts_per_layer = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--heat-profile")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            heat_profile_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-slots")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_slots = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-expert-min-weight")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_expert_min_weight = try parseColdExpertMinWeight(args[i]);
        } else if (std.mem.startsWith(u8, flag, "--cold-expert-min-weight=")) {
            cold_expert_min_weight = try parseColdExpertMinWeight(flag["--cold-expert-min-weight=".len..]);
        } else if (std.mem.eql(u8, flag, "--wired-cap-mib") or std.mem.eql(u8, flag, "-W")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            wired_cap_mib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--io-backend")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            io_backend = try parseIoBackend(args[i]);
        } else if (std.mem.eql(u8, flag, "--prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prefill_mode = try aminfer.qwen3.PrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--gpu-prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            gpu_prefill_mode = try aminfer.qwen3.GpuPrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--strict-live-ram")) {
            strict_live_ram = true;
        } else if (std.mem.eql(u8, flag, "--ane-predictor")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ane_predictor_path = args[i];
        } else if (std.mem.eql(u8, flag, "--no-ane-predictor")) {
            enable_ane_predictor = false;
        } else if (std.mem.eql(u8, flag, "--xlp")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            xlp_path = args[i];
        } else if (std.mem.eql(u8, flag, "--kv-retire-q8-after-chunks")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            kv_retire_q8_after_chunks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--sme2-controllers")) {
            use_sme2_controllers = true;
        } else if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-') {
            for (flag[1..]) |ch| {
                switch (ch) {
                    'A' => enable_ane_predictor = false,
                    'E' => m6.loop_early_exit = true,
                    'h' => {},
                    'l' => m7.shutdown_peers = true,
                    'N' => m69.strict_nax = true,
                    'R' => m7.strict_tb5_rdma = true,
                    'S' => strict_live_ram = true,
                    'V' => verify_crcs = false,
                    else => return error.UnknownFlag,
                }
            }
        } else {
            return error.UnknownFlag;
        }
    }

    try resolveAnePolicyFlags(&enable_ane_predictor, &ane_policy, ane_policy_explicit);
    return .{
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .config_path = config_path,
        .scale_layers = scale_layers,
        .prefill_tokens = prefill_tokens,
        .decode_steps = decode_steps,
        .verify_crcs = verify_crcs,
        .cold_experts_per_layer = cold_experts_per_layer,
        .heat_profile_path = heat_profile_path,
        .cold_slots = cold_slots,
        .cold_media_path = cold_media_path,
        .cold_expert_min_weight = cold_expert_min_weight,
        .wired_cap_mib = wired_cap_mib,
        .io_backend = io_backend,
        .prefill_mode = prefill_mode,
        .gpu_prefill_mode = gpu_prefill_mode,
        .strict_live_ram = strict_live_ram,
        .ane_predictor_path = ane_predictor_path,
        .enable_ane_predictor = enable_ane_predictor,
        .xlp_path = xlp_path,
        .ane_admit_ranks = ane_admit_ranks,
        .ane_admit_ranks_explicit = ane_admit_ranks_explicit,
        .ane_policy = ane_policy,
        .ane_policy_explicit = ane_policy_explicit,
        .kv_retire_q8_after_chunks = kv_retire_q8_after_chunks,
        .use_sme2_controllers = use_sme2_controllers,
        .m6 = m6,
        .m69 = m69,
        .m7 = m7,
    };
}

const BenchA2GraphCliArgs = struct {
    amf_path: [:0]const u8,
    config_path: ?[:0]const u8 = null,
    tokenizer_path: ?[:0]const u8 = null,
    prompt: []const u8 = "Write a Rust function that implements binary search on a sorted slice of i32 values, returning Option<usize>. Explain each step briefly.",
    /// JSONL file of `{"prompt": "..."}` lines; when set, every line is
    /// captured for `capture_steps` decode steps each (training-data capture).
    prompt_file: ?[:0]const u8 = null,
    capture_steps: u32 = 16,
    lookahead: u32 = 3,
    cold_media_path: ?[:0]const u8 = null,
    capture_out: ?[:0]const u8 = null,
    capture_in: ?[:0]const u8 = null,
    xlp_path: ?[:0]const u8 = null,
    verify_crcs: bool = true,
};

fn parseBenchA2GraphArgs(args: []const [:0]const u8) !BenchA2GraphCliArgs {
    var amf_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var tokenizer_path: ?[:0]const u8 = null;
    var prompt: []const u8 = "Write a Rust function that implements binary search on a sorted slice of i32 values, returning Option<usize>. Explain each step briefly.";
    var prompt_file: ?[:0]const u8 = null;
    var capture_steps: u32 = 16;
    var lookahead: u32 = 3;
    var cold_media_path: ?[:0]const u8 = null;
    var capture_out: ?[:0]const u8 = null;
    var capture_in: ?[:0]const u8 = null;
    var xlp_path: ?[:0]const u8 = null;
    var verify_crcs = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--amf") or std.mem.eql(u8, flag, "-m")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tokenizer")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            tokenizer_path = args[i];
        } else if (std.mem.eql(u8, flag, "--prompt")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            prompt = args[i];
        } else if (std.mem.eql(u8, flag, "--prompt-file")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            prompt_file = args[i];
        } else if (std.mem.eql(u8, flag, "--capture-steps")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            capture_steps = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--lookahead")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            lookahead = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--capture-out")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            capture_out = args[i];
        } else if (std.mem.eql(u8, flag, "--capture-in")) {
            i += 1;
            if (i >= args.len) return error.MissingValue;
            capture_in = args[i];
        } else if (std.mem.eql(u8, flag, "--xlp")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            xlp_path = args[i];
        } else if (std.mem.eql(u8, flag, "--no-verify-crc") or std.mem.eql(u8, flag, "-V")) {
            verify_crcs = false;
        } else return error.UnknownFlag;
    }
    return .{
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .config_path = config_path,
        .tokenizer_path = tokenizer_path,
        .prompt = prompt,
        .prompt_file = prompt_file,
        .capture_steps = capture_steps,
        .lookahead = lookahead,
        .cold_media_path = cold_media_path,
        .capture_out = capture_out,
        .capture_in = capture_in,
        .xlp_path = xlp_path,
        .verify_crcs = verify_crcs,
    };
}

fn runBenchA2Graph(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchA2GraphArgs(raw_args);
    var meta = try resolveConfigAndTokenizerAlloc(allocator, cli.amf_path, cli.config_path, cli.tokenizer_path);
    defer meta.deinit(allocator);

    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, meta.config.bytes);
    defer gcfg.deinit(allocator);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, meta.tokenizer.bytes);
    defer tok.deinit(allocator);

    // Capture-vs-live alignment: PLE shards must load exactly like the
    // `decode` CLI — without them the forward function itself diverges.
    const m6_empty: M6GraphCliFlags = .{};
    const ple_paths = try resolvePlePathsAlloc(allocator, &m6_empty, cli.config_path, cli.amf_path, &gcfg);
    defer freePlePaths(allocator, ple_paths);

    if (cli.prompt_file) |pf| {
        // Multi-prompt training-data capture: JSONL with a string "prompt"
        // field per line (or raw text per line as fallback). Every prompt is
        // captured for `capture_steps` decode steps.
        const raw = try readFileAllocPosix(allocator, pf, 64 * 1024 * 1024);
        defer allocator.free(raw);
        var prompt_list: std.ArrayListUnmanaged([]const u32) = .empty;
        defer {
            for (prompt_list.items) |ids| allocator.free(ids);
            prompt_list.deinit(allocator);
        }
        var lines = std.mem.splitScalar(u8, raw, '\n');
        while (lines.next()) |line| {
            const trimmed = std.mem.trim(u8, line, " \t\r");
            if (trimmed.len == 0) continue;
            // Extract the "prompt" JSON string field with the real parser —
            // a substring scan misses `"prompt": "` (whitespace after the
            // colon, as emitted by standard JSON writers) and never unescapes
            // \n/\t/\", silently corrupting capture corpora into tokenizing
            // the raw JSON line instead of the intended prompt text.
            // Fallback: raw line for non-JSON input files.
            var ids_opt: ?[]u32 = null;
            var parsed_ok = false;
            if (std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{})) |parsed| {
                defer parsed.deinit();
                parsed_ok = true;
                if (parsed.value == .object) {
                    if (parsed.value.object.get("prompt")) |pv| {
                        if (pv == .string) ids_opt = try tok.encodeAlloc(allocator, pv.string);
                    }
                }
            } else |_| {}
            // Fallback: raw line when the line is not JSON at all (plain-text
            // corpus files). A successfully parsed object without a string
            // "prompt" field is skipped — tokenizing raw JSON as the prompt
            // is exactly the corruption this parsing exists to prevent.
            const ids = ids_opt orelse if (!parsed_ok)
                try tok.encodeAlloc(allocator, trimmed)
            else
                continue;
            if (ids.len == 0) {
                allocator.free(ids);
                continue;
            }
            try prompt_list.append(allocator, ids);
        }
        if (prompt_list.items.len == 0) return error.InvalidConfig;
        const report = try aminfer.bench.runGraphA2EvalMulti(allocator, cli.amf_path, gcfg, prompt_list.items, .{
            .capture_steps = cli.capture_steps,
            .max_lookahead = cli.lookahead,
            .cold_media_path = cli.cold_media_path,
            .capture_out = cli.capture_out,
            .capture_in = cli.capture_in,
            .xlp_path = cli.xlp_path,
            .verify_crcs = cli.verify_crcs,
            .ple_paths = ple_paths,
        });
        try report.write(out);
        return;
    }

    var prompt_ids = try tok.encodeAlloc(allocator, cli.prompt);
    defer allocator.free(prompt_ids);
    if (prompt_ids.len == 0) {
        allocator.free(prompt_ids);
        prompt_ids = try allocator.alloc(u32, 1);
        prompt_ids[0] = if (gcfg.bos_token_id < gcfg.vocab_size) gcfg.bos_token_id else 0;
    }

    const report = try aminfer.bench.runGraphA2Eval(allocator, cli.amf_path, gcfg, prompt_ids, .{
        .capture_steps = cli.capture_steps,
        .max_lookahead = cli.lookahead,
        .cold_media_path = cli.cold_media_path,
        .capture_out = cli.capture_out,
        .capture_in = cli.capture_in,
        .xlp_path = cli.xlp_path,
        .verify_crcs = cli.verify_crcs,
        .ple_paths = ple_paths,
    });
    try report.write(out);
}

const BenchA2CliArgs = struct {
    amf_path: [:0]const u8,
    config_path: ?[:0]const u8 = null,
    tokenizer_path: ?[:0]const u8 = null,
    prompt: []const u8 = "Explain how B-trees keep search, insertion, and deletion logarithmic in height and provide a Python implementation:",
    capture_steps: u32 = 16,
    lookahead: u32 = 3,
    ane_predictor_path: ?[:0]const u8 = null,
    verify_crcs: bool = true,
};

fn parseBenchA2Args(args: []const [:0]const u8) !BenchA2CliArgs {
    var amf_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var tokenizer_path: ?[:0]const u8 = null;
    var prompt: []const u8 = "Explain how B-trees keep search, insertion, and deletion logarithmic in height and provide a Python implementation:";
    var capture_steps: u32 = 16;
    var lookahead: u32 = 3;
    var ane_predictor_path: ?[:0]const u8 = null;
    var verify_crcs = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--amf")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tokenizer")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            tokenizer_path = args[i];
        } else if (std.mem.eql(u8, flag, "--prompt")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prompt = args[i];
        } else if (std.mem.eql(u8, flag, "--capture-steps")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            capture_steps = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--lookahead")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            lookahead = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--ane-predictor")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ane_predictor_path = args[i];
        } else if (std.mem.eql(u8, flag, "--no-verify-crc")) {
            verify_crcs = false;
        } else {
            return error.UnknownFlag;
        }
    }

    return .{
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .config_path = config_path,
        .tokenizer_path = tokenizer_path,
        .prompt = prompt,
        .capture_steps = capture_steps,
        .lookahead = lookahead,
        .ane_predictor_path = ane_predictor_path,
        .verify_crcs = verify_crcs,
    };
}

fn runBenchA2(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchA2Args(raw_args);
    var meta = try resolveConfigAndTokenizerAlloc(allocator, cli.amf_path, cli.config_path, cli.tokenizer_path);
    defer meta.deinit(allocator);
    const cfg = try aminfer.qwen3.ModelConfig.fromJson(allocator, meta.config.bytes);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, meta.tokenizer.bytes);
    defer tok.deinit(allocator);

    var prompt_ids = try tok.encodeAlloc(allocator, cli.prompt);
    defer allocator.free(prompt_ids);
    if (prompt_ids.len == 0) {
        allocator.free(prompt_ids);
        prompt_ids = try allocator.alloc(u32, 1);
        prompt_ids[0] = cfg.bos_token_id orelse 0;
    }

    const report = try aminfer.bench.runRealA2Eval(allocator, cli.amf_path, cfg, prompt_ids, .{
        .capture_steps = cli.capture_steps,
        .max_lookahead = cli.lookahead,
        .ane_predictor_path = cli.ane_predictor_path,
        .verify_crcs = cli.verify_crcs,
    });
    try report.write(out);
}

fn runDecodeGraph(
    allocator: std.mem.Allocator,
    cli: DecodeCliArgs,
    cfg_bytes: []const u8,
    tok_bytes: []const u8,
    out: *Io.Writer,
) !void {
    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_bytes);
    defer gcfg.deinit(allocator);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    var rendered_prompt_bytes: ?[]u8 = null;
    defer if (rendered_prompt_bytes) |rb| allocator.free(rb);
    var prompt_starts_in_think: ?bool = null;
    var prompt_ids = if (cli.m81.reasoning_effort) |eff| blk: {
        const chat_tpl = try resolveChatTemplateForAmf(allocator, cli.amf_path, &tok);
        const res = try renderAndTokenizePromptWithTemplateAndBytesAlloc(allocator, &chat_tpl, &tok, cli.prompt, eff);
        rendered_prompt_bytes = res.bytes;
        prompt_starts_in_think = res.starts_in_think;
        break :blk res.ids;
    } else try tok.encodeAlloc(allocator, cli.prompt);
    defer allocator.free(prompt_ids);
    if (prompt_ids.len == 0) {
        allocator.free(prompt_ids);
        prompt_ids = try allocator.alloc(u32, 1);
        prompt_ids[0] = if (gcfg.bos_token_id < gcfg.vocab_size) gcfg.bos_token_id else 0;
    }

    const ple_paths = try resolvePlePathsAlloc(allocator, &cli.m6, cli.config_path, cli.amf_path, &gcfg);
    defer freePlePaths(allocator, ple_paths);

    const has_vision = (cli.image_path != null or cli.vt_test_video != null);
    const needed_seq: u32 = @intCast(prompt_ids.len + cli.max_tokens + 16 + (if (has_vision) @as(usize, 1024) else 0));
    const max_seq_len: u32 = @min(gcfg.max_position_embeddings, @max(@as(u32, 512), needed_seq));
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);

    if (!cli.m7.hasPeers() and cli.m7.effectiveTransport() == .tb5_rdma) {
        _ = try aminfer.transport.selectTransport(.tb5_rdma);
    }
    const cluster_ctx: ?*ClusterCoordinatorCtx = if (cli.m7.hasPeers())
        try ClusterCoordinatorCtx.initAlloc(
            allocator,
            cli.amf_path,
            gcfg,
            cli.m7,
            @intCast(@min(@as(usize, 1024), @max(prompt_ids.len, @as(usize, 64)))),
            budget_override,
            cli.verify_crcs,
        )
    else
        null;
    defer if (cluster_ctx) |cc| cc.deinit(allocator);

    var model = try aminfer.graph.GraphModel.loadFromFile(allocator, cli.amf_path, gcfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = if (cli.gpu_prefill_mode == .tree64) 64 else 16,
        .wired_budget_override = budget_override,
        .ple_paths = ple_paths,
        .loop_adapter_amf_path = cli.m6.loop_adapter_amf_path,
        .vision_amf_path = cli.m6.vision_sidecar_path,
        .vision_embed_cache_mib = cli.m6.vision_cache_mib,
        .max_loops_override = cli.m6.max_loops,
        .enable_loop_early_exit = cli.m6.loop_early_exit,
        .cold_slot_count = cli.cold_slots,
        .cold_media_path = cli.cold_media_path,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = cli.gpu_prefill_mode,
        .strict_live_ram = cli.strict_live_ram,
        .prefill_backend_mode = cli.m69.prefill_backend_mode,
        .strict_nax = cli.m69.strict_nax,
        .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
        .act_quant_policy = cli.m81.act_quant_policy,
        .use_sme2_controllers = cli.use_sme2_controllers,
        .enable_router_trace = (cli.dump_router_trace_path != null),
        .enable_ane_predictor = cli.enable_ane_predictor,
        .xlp_path = cli.xlp_path,
        .ane_admit_ranks = cli.ane_admit_ranks,
        .ane_policy = cli.ane_policy,
        .cluster_coordinator = if (cluster_ctx) |cc| &cc.coordinator else null,
        .enable_g18_fusion = !cli.m6.no_g18_fusion,
        .verify_crcs = cli.verify_crcs,
    });
    defer model.deinit(allocator);
    applyM6GraphRuntimeFlags(&model, cli.m6);

    // Offline imatrix calibration only (`W35`): stays `null` (zero overhead) unless
    // `--dump-imatrix` was passed; prompt activations are captured via
    // `collectImatrixPrompt` (`exec_core`) below and decode steps via `stepDecode`.
    var dump_ic_storage: aminfer.imatrix.ImatrixCollector = undefined;
    var dump_ic_active = false;
    defer if (dump_ic_active) {
        model.imatrix_collector = null;
        dump_ic_storage.deinit(allocator);
    };
    if (cli.dump_imatrix_path != null) {
        model.enable_two_stage_moe_overlap = false;
        dump_ic_storage = try model.initImatrixCollectorWithOptions(allocator, true, 4.0);
        dump_ic_active = true;
        model.imatrix_collector = &dump_ic_storage;
    }

    const lcd_cfg = loopCdConfigFromCli(cli.loop_cd, cli.m6.max_loops);
    try model.setLoopCdConfig(lcd_cfg);
    if (prompt_starts_in_think) |sit| {
        model.seedLoopCdStartInThink(sit);
    } else {
        model.seedLoopCdAssistantPrefixBytes(cli.prompt);
    }

    var trace_fd: std.c.fd_t = -1;
    defer if (trace_fd >= 0) {
        _ = std.c.close(trace_fd);
    };
    if (cli.dump_router_trace_path) |tpath| {
        // `inkling2`/`inkling2_loop` capture via `M82Runtime`; `qwen4` hybrids
        // (`qwen4_exp`/`qwen4_moe`, non-loop) capture via per-layer scratch
        // redirection in `GraphModel.execMoeFfn` — both write the same
        // per-token-per-layer `{"layer":L,"experts":[...]}` lines.
        if (!gcfg.m82_family.isInkling2() and !gcfg.is_qwen4_exp) return error.InvalidArgument;
        trace_fd = std.c.open(
            tpath.ptr,
            .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true },
            @as(std.c.mode_t, 0o644),
        );
        if (trace_fd < 0) return error.OpenFailed;
    }
    const writeGraphTraceStep = struct {
        fn emit(fd: std.c.fd_t, m_ptr: *const aminfer.graph.GraphModel) !void {
            if (fd < 0) return;
            var line_buf: [512]u8 = undefined;
            const eff_steps = m_ptr.m82EffectiveSteps();
            for (0..eff_steps) |si| {
                const exps = m_ptr.lastStepRouterTopKForStep(@intCast(si)) orelse continue;
                const phys_l = m_ptr.m82PhysicalLayerForStep(@intCast(si));
                var pos_b: usize = 0;
                const hdr = try std.fmt.bufPrint(line_buf[pos_b..], "{{\"layer\":{d},\"experts\":[", .{phys_l});
                pos_b += hdr.len;
                for (exps, 0..) |eid, ki| {
                    const seg = if (ki == 0)
                        try std.fmt.bufPrint(line_buf[pos_b..], "{d}", .{eid})
                    else
                        try std.fmt.bufPrint(line_buf[pos_b..], ",{d}", .{eid});
                    pos_b += seg.len;
                }
                const tail = "]}\n";
                if (pos_b + tail.len > line_buf.len) return error.NoSpaceLeft;
                @memcpy(line_buf[pos_b .. pos_b + tail.len], tail);
                pos_b += tail.len;
                var off_w: usize = 0;
                while (off_w < pos_b) {
                    const rc = std.c.write(fd, line_buf[off_w..].ptr, pos_b - off_w);
                    if (rc <= 0) return error.WriteFailed;
                    off_w += @intCast(rc);
                }
            }
        }
    }.emit;

    const generated = try allocator.alloc(u32, cli.max_tokens);
    defer allocator.free(generated);
    var gen_count: usize = 0;

    var req_rng: ?aminfer.rng.RequestRng = if (cli.temperature > 0.0)
        try aminfer.rng.RequestRng.init(cli.seed)
    else
        null;
    const p_res: []f32 = if (cli.temperature > 0.0)
        try allocator.alloc(f32, gcfg.vocab_size)
    else
        &.{};
    defer if (p_res.len > 0) allocator.free(p_res);

    const vm_before = try aminfer.vmstat.Snapshot.capture();
    const prefill_t0 = try aminfer.vmstat.nowNs();
    var vision_res: ?aminfer.graph.GraphModel.MultimodalPrefillResult = null;
    var vision_source_label: []const u8 = "none";
    var next_tok: u32 = 0;
    var pos: u32 = @intCast(prompt_ids.len);
    if (cli.image_path) |img_path| {
        const img_sha = try hashFileSha256Posix(img_path, 64 * 1024 * 1024);
        const frame = try aminfer.metal.VisionFrame.loadImage(model.device, img_path);
        defer frame.close();
        defer model.compute.waitIdleBestEffort();
        const frames = [_]aminfer.metal.VisionFrame{frame};
        const mm = try model.prefillMultimodal(allocator, prompt_ids, &.{}, &frames, .{
            .budget_override = budget_override,
            .media_sha256 = img_sha,
        });
        vision_res = mm;
        vision_source_label = "image-iosurface";
        next_tok = mm.first_token;
        pos = mm.total_prompt_tokens;
    } else if (cli.vt_test_video) |codec| {
        const clip = try aminfer.metal.VtClip.encodeTestClip(codec, 128, 128, 2, 30);
        defer clip.close();
        const sess = try aminfer.metal.VtDecodeSession.init(model.device, clip, .nv12);
        defer sess.close();
        const f0 = try sess.decodeFrame(clip, 0);
        defer f0.close();
        const f1 = try sess.decodeFrame(clip, 1);
        defer f1.close();
        defer model.compute.waitIdleBestEffort();
        const frames = [_]aminfer.metal.VisionFrame{ f0, f1 };
        const mm = try model.prefillMultimodal(allocator, prompt_ids, &.{}, &frames, .{
            .budget_override = budget_override,
        });
        vision_res = mm;
        vision_source_label = if (codec == .hevc) "vt-hevc-nv12" else "vt-h264-nv12";
        next_tok = mm.first_token;
        pos = mm.total_prompt_tokens;
    } else if (trace_fd >= 0) {
        for (prompt_ids, 0..) |ptid, pidx| {
            next_tok = try model.stepDecode(ptid, @intCast(pidx));
            try writeGraphTraceStep(trace_fd, &model);
        }
    } else if (dump_ic_active) {
        // Wide prefill is not hooked for imatrix recording; route the prompt
        // through `exec_core` chunks so prompt activations are captured too
        // (decode steps below hit the same hooks via `stepDecode`).
        try model.collectImatrixPrompt(prompt_ids, if (cli.gpu_prefill_mode == .tree64) 64 else 16);
        next_tok = model.out_token_ids_host[model.last_logits_row];
    } else {
        next_tok = try model.prefillChunk(prompt_ids, 0, true);
    }
    if (cli.temperature > 0.0) {
        next_tok = try model.sampleFromLastLogits(cli.temperature, req_rng.?.random(), p_res);
    }
    observeGraphLoopCdToken(&model, &tok, next_tok);
    const prefill_t1 = try aminfer.vmstat.nowNs();

    model.resetColdTelemetry();
    model.resetPleStats();
    model.resetDecodePhaseTimings();
    model.resetLoopIsolationStats();
    model.resetM82Stats();

    var decode_ns: u64 = 0;
    var timed_decode_steps: u64 = 0;
    var decode_heap_delta: aminfer.vmstat.HeapDelta = std.mem.zeroes(aminfer.vmstat.HeapDelta);
    if (cli.max_tokens > 0) {
        generated[0] = next_tok;
        gen_count = 1;
        const hit_eos = (!cli.ignore_eos and next_tok == gcfg.eos_token_id);
        if (!hit_eos and gen_count < cli.max_tokens) {
            const heap_before = try aminfer.vmstat.Snapshot.capture();
            const dec_t0 = try aminfer.vmstat.nowNs();
            while (gen_count < cli.max_tokens) {
                next_tok = try model.stepDecode(next_tok, pos);
                try writeGraphTraceStep(trace_fd, &model);
                if (cli.temperature > 0.0) {
                    next_tok = try model.sampleFromLastLogits(cli.temperature, req_rng.?.random(), p_res);
                }
                observeGraphLoopCdToken(&model, &tok, next_tok);
                pos += 1;
                generated[gen_count] = next_tok;
                gen_count += 1;
                timed_decode_steps += 1;
                if (!cli.ignore_eos and next_tok == gcfg.eos_token_id) break;
            }
            const dec_t1 = try aminfer.vmstat.nowNs();
            const heap_after = try aminfer.vmstat.Snapshot.capture();
            decode_ns = dec_t1 - dec_t0;
            decode_heap_delta = aminfer.vmstat.heapDelta(heap_before, heap_after);
        }
    }

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    try aminfer.vmstat.checkNoSwap(vm_before, vm_after);

    var imatrix_summary: ?aminfer.imatrix.WriteSummary = null;
    if (dump_ic_active) {
        imatrix_summary = try dump_ic_storage.writeDatFile(allocator, cli.dump_imatrix_path.?);
    }

    const decoded_text = try tok.decodeAlloc(allocator, generated[0..gen_count]);
    defer allocator.free(decoded_text);

    const prefill_ms = @as(f64, @floatFromInt(prefill_t1 - prefill_t0)) / 1_000_000.0;
    const decode_ms_per_tok: f64 = if (timed_decode_steps > 0)
        (@as(f64, @floatFromInt(decode_ns)) / @as(f64, @floatFromInt(timed_decode_steps))) / 1_000_000.0
    else
        prefill_ms;
    const decode_tok_per_s: f64 = if (decode_ms_per_tok > 0.0) 1000.0 / decode_ms_per_tok else 0.0;
    const bytes_per_tok = model.bytesPerDecodeToken(pos);
    const effective_gbs: f64 = if (decode_ms_per_tok > 0.0)
        @as(f64, @floatFromInt(bytes_per_tok)) / (decode_ms_per_tok * 1_000_000.0)
    else
        0.0;
    const dec_seed_used: u64 = if (req_rng) |rr| rr.seed_used else (cli.seed orelse 0);
    const dec_seed_source: []const u8 = if (req_rng) |rr| rr.seedSourceName() else "greedy";

    try out.print(
        \\decode.arch                      graph ({s}, {s}, {s}, loop={s} R={d})
        \\decode.temperature               {d:.2}
        \\decode.seed_used                 {d}
        \\decode.seed_source               {s}
        \\decode.layers                    {d}
        \\decode.shards                    {d}
        \\decode.wired_mib                 {d}
        \\decode.prompt_tokens             {d}
        \\decode.generated_tokens          {d}
        \\decode.prefill_ms                {d:.3}
        \\decode.decode_ms_per_tok         {d:.3}
        \\decode.decode_tok_per_s          {d:.2}
        \\decode.bytes_per_tok             {d}
        \\decode.effective_gbs             {d:.2}
        \\decode.malloc_blocks_delta       {d}
        \\decode.malloc_bytes_delta        {d}
        \\decode.swapouts_delta            {d}
        \\
    , .{
        gcfg.axes.attentionSummaryLabel(),
        gcfg.axes.ffn_kind.label(),
        gcfg.axes.residual_kind.label(),
        gcfg.axes.loop_schedule.mode.label(),
        model.effective_max_loops,
        cli.temperature,
        dec_seed_used,
        dec_seed_source,
        gcfg.num_hidden_layers,
        model.shardCount(),
        model.totalWiredBytes() >> 20,
        prompt_ids.len,
        gen_count,
        prefill_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        bytes_per_tok,
        effective_gbs,
        decode_heap_delta.blocks_in_use,
        decode_heap_delta.size_in_use,
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    });
    if (imatrix_summary) |s| {
        try out.print(
            \\decode.imatrix_entries            {d}
            \\decode.imatrix_crc32              {d}
            \\
        , .{ s.entries_written, s.crc32 });
    }
    try writeLoopIsolationStats("decode", model.loopIsolationStats(), out);
    if (cli.loop_cd.enabled or (cli.m6.max_loops orelse 0) > 0) {
        try out.print(
            \\decode.loop_cd_active            {d}
            \\decode.loop_cd_skipped_thinking  {d}
            \\
        , .{
            model.loopCdActiveSteps(),
            model.loopCdSkippedThinkingSteps(),
        });
    }
    const m7_stats = model.m7Stats();
    if (gcfg.axes.backbone_kind == .causal_enc_dec or cluster_ctx != null) {
        try out.print(
            \\decode.m7.enc_prefill_dispatches {d}
            \\decode.m7.enc_decode_dispatches  {d}
            \\decode.m7.dec_decode_dispatches  {d}
            \\
        , .{
            m7_stats.encoder_layer_dispatches_prefill,
            m7_stats.encoder_layer_dispatches_decode,
            m7_stats.decoder_layer_dispatches_decode,
        });
    }
    if (cluster_ctx) |cc| {
        const avg_rpc_us: f64 = if (m7_stats.cluster_dispatches > 0)
            (@as(f64, @floatFromInt(m7_stats.cluster_remote_rpc_ns)) / @as(f64, @floatFromInt(m7_stats.cluster_dispatches))) / 1000.0
        else
            0.0;
        try out.print(
            \\decode.cluster.world_size        {d} (rank={d}, partition={s})
            \\decode.cluster.transport         {s} (rdma_reason={s})
            \\decode.cluster.dispatches        {d} (local={d}, remote={d})
            \\decode.cluster.rpc_us            {d:.2}
            \\decode.cluster.bytes_transferred {d}
            \\
        , .{
            cc.coordinator.config.plan.world_size,
            cc.coordinator.config.plan.local_rank,
            partitionLabel(cc.coordinator.config.plan.strategy),
            transportKindLabel(cc.coordinator.resolved_transport.kind),
            cc.coordinator.resolved_transport.probe.reason,
            m7_stats.cluster_dispatches,
            m7_stats.cluster_local_assignments,
            m7_stats.cluster_remote_assignments,
            avg_rpc_us,
            m7_stats.cluster_bytes_transferred,
        });
    }
    if (model.pleStats()) |ps| {
        try out.print(
            \\decode.ple_nvme_reads            {d}
            \\decode.ple_cache_hits            {d}
            \\
        , .{ ps.nvme_reads, ps.cache_hits });
    }
    if (model.m82Stats()) |ms| {
        try out.print(
            \\decode.m82.family                {s}
            \\decode.m82.sme2_ctrl_calls       {d}
            \\decode.m82.gpu_ctrl_calls        {d}
            \\decode.m82.mid_pass_flushes      {d}
            \\decode.m82.indirect_moe          {d}
            \\decode.m82.grouped_moe           {d}
            \\decode.m82.index_full_dispatches {d}
            \\decode.m82.index_shared_reuses   {d}
            \\decode.m82.cold_expert_fetches   {d}
            \\decode.m82.cold_expert_hits      {d}
            \\decode.m82.session_promotions    {d}
            \\decode.m82.promoted_hits         {d}
            \\decode.m82.probation_evictions   {d}
            \\decode.m82.cold_skipped_min_w    {d}
            \\
        , .{
            gcfg.m82_family.label(),
            ms.inkling2_sme2_ctrl_calls,
            ms.inkling2_gpu_ctrl_calls,
            ms.mid_pass_flushes,
            ms.inkling2_indirect_moe_dispatches,
            ms.inkling2_grouped_moe_dispatches,
            ms.hy4_index_full_dispatches,
            ms.hy4_index_shared_reuses,
            ms.cold_expert_fetches,
            ms.cold_expert_cache_hits,
            ms.session_promotions,
            ms.promoted_hits,
            ms.probation_evictions,
            ms.cold_skipped_min_weight,
        });
    }
    if (model.coldExpertStats()) |cs| {
        try writeColdExpertStats("decode", cs, out);
    }
    try writeDecodePhaseTimings("decode", model.decodePhaseTimings(), out);
    try writeLoadPhaseTimings("decode", model.loadTimings(), out);
    if (model.kvRetireEnabled()) {
        try writeRetiredKvStats(
            "decode",
            model.retiredKvChunks(),
            model.kvRetireEvents(),
            model.activeKvWiredBytes(),
            model.retiredKvWiredBytes(),
            out,
        );
    }
    if (vision_res) |mm| {
        try out.print(
            \\decode.vision_source             {s}
            \\decode.vision_frames             {d} ({d}x{d})
            \\decode.vision_zero_copy          {s} (page16k={s})
            \\decode.vision_tokens             {d} (grid={d}x{d}x{d}, total_prompt={d})
            \\decode.vision_next_mrope_pos     {d}
            \\decode.vision_encode_us          {d:.2}
            \\decode.vision_cache_hit          {s}
            \\decode.vision_reused_prefix      {d}
            \\
        , .{
            vision_source_label,
            mm.frame_count,
            mm.frame_width,
            mm.frame_height,
            if (mm.all_frames_zero_copy) "yes" else "no",
            if (mm.all_frames_page_aligned) "yes" else "no",
            mm.vision_tokens,
            mm.grid.grid_t,
            mm.grid.grid_h,
            mm.grid.grid_w,
            mm.total_prompt_tokens,
            mm.next_mrope_pos,
            mm.vision_encode_us,
            if (mm.vision_cache_hit) "yes" else "no",
            mm.reused_prefix_tokens,
        });
        if (model.visionEmbedCacheStats()) |vcs| {
            try out.print(
                \\decode.vision_cache_wired_mib    {d}
                \\decode.vision_cache_slots        {d}/{d} (hits={d}, misses={d}, inserts={d})
                \\
            , .{
                vcs.wired_bytes >> 20,
                vcs.used_slots,
                vcs.capacity_slots,
                vcs.hits,
                vcs.misses,
                vcs.inserts,
            });
        }
    }
    try out.writeAll("decode.token_ids                 [");
    for (generated[0..gen_count], 0..) |tid, idx| {
        if (idx > 0) try out.writeAll(", ");
        try out.print("{d}", .{tid});
    }
    try out.print("]\ndecode.text                      {s}\n", .{decoded_text});
}

fn runDecode(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseDecodeArgs(raw_args);

    var meta = try resolveConfigAndTokenizerAlloc(allocator, cli.amf_path, cli.config_path, cli.tokenizer_path);
    defer meta.deinit(allocator);
    const cfg_bytes = meta.config.bytes;
    const tok_bytes = meta.tokenizer.bytes;

    const eff_dec_draft_mode = cli.draft_mode orelse
        (if (cli.dmtp_amf_path != null or cli.dmtp_config_path != null) aminfer.draft.DraftMode.dmtp else null);
    if (cli.draft_mode != null or cli.draft_amf_path != null or cli.draft_config_path != null or cli.dmtp_amf_path != null or cli.dmtp_config_path != null) {
        // `--dump-imatrix` is wired on the plain `decode` paths only; fail
        // closed instead of silently dropping the requested calibration dump.
        if (cli.dump_imatrix_path != null) return error.InvalidFlagCombination;
        const spec_cli: SpecDecodeCliArgs = .{
            .amf_path = cli.amf_path,
            .config_path = cli.config_path,
            .tokenizer_path = cli.tokenizer_path,
            .prompt = cli.prompt,
            .max_tokens = cli.max_tokens,
            .draft_mode = cli.draft_mode,
            .draft_amf_path = cli.draft_amf_path,
            .draft_config_path = cli.draft_config_path,
            .dmtp_amf_path = cli.dmtp_amf_path,
            .dmtp_config_path = cli.dmtp_config_path,
            .enable_spec_gate = cli.enable_spec_gate,
            .temperature = cli.temperature,
            .seed = cli.seed,
            .ignore_eos = cli.ignore_eos,
            .verify_crcs = cli.verify_crcs,
            .cold_slots = cli.cold_slots,
            .cold_media_path = cli.cold_media_path,
            .cold_expert_min_weight = cli.cold_expert_min_weight,
            .wired_cap_mib = cli.wired_cap_mib,
            .io_backend = cli.io_backend,
            .prefill_mode = cli.prefill_mode,
            .gpu_prefill_mode = cli.gpu_prefill_mode,
            .strict_live_ram = cli.strict_live_ram,
            .ane_predictor_path = cli.ane_predictor_path,
            .enable_ane_predictor = cli.enable_ane_predictor,
            .xlp_path = cli.xlp_path,
            .ane_admit_ranks = cli.ane_admit_ranks,
            .ane_admit_ranks_explicit = cli.ane_admit_ranks_explicit,
            .ane_policy = cli.ane_policy,
            .ane_policy_explicit = cli.ane_policy_explicit,
            .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
            .use_sme2_controllers = cli.use_sme2_controllers,
            .m6 = cli.m6,
            .m69 = cli.m69,
            .m7 = cli.m7,
            .m81 = cli.m81,
            .loop_cd = cli.loop_cd,
        };
        if (shouldUseGraphModel(cfg_bytes, cli.m6, cli.m7, eff_dec_draft_mode)) {
            return runSpecDecodeGraph(allocator, spec_cli, cfg_bytes, tok_bytes, out);
        }
    }
    if (shouldUseGraphModel(cfg_bytes, cli.m6, cli.m7, eff_dec_draft_mode)) {
        return runDecodeGraph(allocator, cli, cfg_bytes, tok_bytes, out);
    }
    try validateNonGraphAneFlags(cli.ane_admit_ranks_explicit, cli.ane_policy_explicit);
    if (cli.image_path != null or cli.vt_test_video != null) {
        return error.UnsupportedVisionTarget;
    }
    const cfg = try aminfer.qwen3.ModelConfig.fromJson(allocator, cfg_bytes);

    const heat_bytes: ?[]u8 = if (cli.heat_profile_path) |hp|
        try readFileAllocPosix(allocator, hp, 16 * 1024 * 1024)
    else
        null;
    defer if (heat_bytes) |hb| allocator.free(hb);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    var prompt_ids = if (cli.m81.reasoning_effort) |eff| blk: {
        const chat_tpl = try resolveChatTemplateForAmf(allocator, cli.amf_path, &tok);
        break :blk try renderAndTokenizePromptWithTemplateAlloc(allocator, &chat_tpl, &tok, cli.prompt, eff);
    } else try tok.encodeAlloc(allocator, cli.prompt);
    defer allocator.free(prompt_ids);
    if (prompt_ids.len == 0) {
        allocator.free(prompt_ids);
        prompt_ids = try allocator.alloc(u32, 1);
        prompt_ids[0] = cfg.bos_token_id orelse 0;
    }

    const needed_seq: u32 = @intCast(prompt_ids.len + cli.max_tokens + 16);
    const max_seq_len: u32 = @min(cfg.max_position_embeddings, @max(@as(u32, 512), needed_seq));
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);

    var model = try aminfer.qwen3.Qwen3Model.loadFromFile(allocator, cli.amf_path, cfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = if (cli.gpu_prefill_mode == .tree64) 64 else 1,
        .verify_crcs = cli.verify_crcs,
        .budget_override = budget_override,
        .cold_experts_per_layer = cli.cold_experts_per_layer,
        .heat_profile_json = heat_bytes,
        .cold_slot_count = cli.cold_slots,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .enable_ane_predictor = cli.enable_ane_predictor,
        .ane_predictor_path = cli.ane_predictor_path,
        .prefill_mode = cli.prefill_mode,
        .enable_hybrid_prefill = (cli.prefill_mode == .hybrid),
        .sme_router_mode = cli.sme_router_mode,
        .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = cli.gpu_prefill_mode,
        .strict_live_ram = cli.strict_live_ram,
        .prefill_backend_mode = cli.m69.prefill_backend_mode,
        .strict_nax = cli.m69.strict_nax,
        .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
        .act_quant_policy = cli.m81.act_quant_policy,
        .enable_router_trace = (cli.dump_router_trace_path != null),
    });
    defer model.deinit(allocator);

    // Offline imatrix calibration only (`W35`): stays `null` (zero overhead) unless
    // `--dump-imatrix` was passed; prompt activations are captured via
    // `collectImatrixPrompt` below and decode steps via `stepDecode`.
    var dump_ic_storage: aminfer.imatrix.ImatrixCollector = undefined;
    var dump_ic_active = false;
    defer if (dump_ic_active) {
        model.imatrix_collector = null;
        dump_ic_storage.deinit(allocator);
    };
    if (cli.dump_imatrix_path != null) {
        dump_ic_storage = try model.initImatrixCollectorWithOptions(allocator, true, 4.0);
        dump_ic_active = true;
        model.imatrix_collector = &dump_ic_storage;
    }

    var trace_fd: std.c.fd_t = -1;
    defer if (trace_fd >= 0) {
        _ = std.c.close(trace_fd);
    };
    if (cli.dump_router_trace_path) |tpath| {
        if (cfg.arch != .qwen3_moe) return error.InvalidArgument;
        trace_fd = std.c.open(
            tpath.ptr,
            .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true },
            @as(std.c.mode_t, 0o644),
        );
        if (trace_fd < 0) return error.OpenFailed;
    }
    const writeTraceStep = struct {
        fn emit(fd: std.c.fd_t, m_ptr: *const aminfer.qwen3.Qwen3Model, n_layers: u32) !void {
            if (fd < 0) return;
            var line_buf: [512]u8 = undefined;
            for (0..n_layers) |l| {
                const exps = m_ptr.lastStepRouterTopK(l) orelse continue;
                var pos_b: usize = 0;
                const hdr = try std.fmt.bufPrint(line_buf[pos_b..], "{{\"layer\":{d},\"experts\":[", .{l});
                pos_b += hdr.len;
                for (exps, 0..) |eid, ki| {
                    const seg = if (ki == 0)
                        try std.fmt.bufPrint(line_buf[pos_b..], "{d}", .{eid})
                    else
                        try std.fmt.bufPrint(line_buf[pos_b..], ",{d}", .{eid});
                    pos_b += seg.len;
                }
                const tail = "]}\n";
                if (pos_b + tail.len > line_buf.len) return error.NoSpaceLeft;
                @memcpy(line_buf[pos_b .. pos_b + tail.len], tail);
                pos_b += tail.len;
                var off_w: usize = 0;
                while (off_w < pos_b) {
                    const rc = std.c.write(fd, line_buf[off_w..].ptr, pos_b - off_w);
                    if (rc <= 0) return error.WriteFailed;
                    off_w += @intCast(rc);
                }
            }
        }
    }.emit;

    const generated = try allocator.alloc(u32, cli.max_tokens);
    defer allocator.free(generated);
    var gen_count: usize = 0;

    // Two-tier per-request sampling RNG (D11): hardware Secure Enclave TRNG via
    // `getentropy(2)` when `T > 0` and `--seed` is omitted; zero hot-path mallocs.
    var req_rng: ?aminfer.rng.RequestRng = if (cli.temperature > 0.0)
        try aminfer.rng.RequestRng.init(cli.seed)
    else
        null;
    const p_res: []f32 = if (cli.temperature > 0.0)
        try allocator.alloc(f32, cfg.vocab_size)
    else
        &.{};
    defer if (p_res.len > 0) allocator.free(p_res);

    const vm_before = try aminfer.vmstat.Snapshot.capture();
    const prefill_t0 = try aminfer.vmstat.nowNs();

    var next_tok: u32 = 0;
    if (trace_fd >= 0) {
        for (prompt_ids, 0..) |ptid, pidx| {
            next_tok = try model.stepDecode(ptid, @intCast(pidx));
            try writeTraceStep(trace_fd, &model, cfg.num_hidden_layers);
        }
    } else if (dump_ic_active) {
        // Wide/hybrid prefill is not hooked for imatrix recording; route the
        // prompt token-by-token so prompt activations are captured too
        // (decode steps below hit the same hooks via `stepDecode`).
        try model.collectImatrixPrompt(prompt_ids);
        next_tok = model.out_token_id_host.*;
    } else {
        next_tok = try model.prefillPrompt(prompt_ids, true);
    }
    if (cli.temperature > 0.0) {
        next_tok = try model.sampleFromLastLogits(cli.temperature, req_rng.?.random(), p_res);
    }
    var pos: u32 = @intCast(prompt_ids.len);
    const prefill_t1 = try aminfer.vmstat.nowNs();

    var decode_ns: u64 = 0;
    var timed_decode_steps: u64 = 0;
    var decode_heap_delta: aminfer.vmstat.HeapDelta = std.mem.zeroes(aminfer.vmstat.HeapDelta);
    if (cli.max_tokens > 0) {
        generated[0] = next_tok;
        gen_count = 1;
        const hit_eos = (!cli.ignore_eos and cfg.eos_token_id != null and next_tok == cfg.eos_token_id.?);
        if (!hit_eos and gen_count < cli.max_tokens) {
            model.resetColdTelemetry();
            const heap_before = try aminfer.vmstat.Snapshot.capture();
            const dec_t0 = try aminfer.vmstat.nowNs();
            while (gen_count < cli.max_tokens) {
                next_tok = try model.stepDecode(next_tok, pos);
                try writeTraceStep(trace_fd, &model, cfg.num_hidden_layers);
                if (cli.temperature > 0.0) {
                    next_tok = try model.sampleFromLastLogits(cli.temperature, req_rng.?.random(), p_res);
                }
                pos += 1;
                generated[gen_count] = next_tok;
                gen_count += 1;
                timed_decode_steps += 1;
                if (!cli.ignore_eos and cfg.eos_token_id != null and next_tok == cfg.eos_token_id.?) break;
            }
            const dec_t1 = try aminfer.vmstat.nowNs();
            const heap_after = try aminfer.vmstat.Snapshot.capture();
            decode_ns = dec_t1 - dec_t0;
            decode_heap_delta = aminfer.vmstat.heapDelta(heap_before, heap_after);
        }
    }

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    try aminfer.vmstat.checkNoSwap(vm_before, vm_after);

    var imatrix_summary: ?aminfer.imatrix.WriteSummary = null;
    if (dump_ic_active) {
        imatrix_summary = try dump_ic_storage.writeDatFile(allocator, cli.dump_imatrix_path.?);
    }

    const decoded_text = try tok.decodeAlloc(allocator, generated[0..gen_count]);
    defer allocator.free(decoded_text);

    const prefill_ms = @as(f64, @floatFromInt(prefill_t1 - prefill_t0)) / 1_000_000.0;
    const decode_ms_per_tok: f64 = if (timed_decode_steps > 0)
        (@as(f64, @floatFromInt(decode_ns)) / @as(f64, @floatFromInt(timed_decode_steps))) / 1_000_000.0
    else
        prefill_ms;
    const decode_tok_per_s: f64 = if (decode_ms_per_tok > 0.0) 1000.0 / decode_ms_per_tok else 0.0;
    const bytes_per_tok = model.bytesPerDecodeToken(pos);
    const effective_gbs: f64 = if (decode_ms_per_tok > 0.0)
        @as(f64, @floatFromInt(bytes_per_tok)) / (decode_ms_per_tok * 1_000_000.0)
    else
        0.0;

    const dec_seed_used: u64 = if (req_rng) |rr| rr.seed_used else (cli.seed orelse 0);
    const dec_seed_source: []const u8 = if (req_rng) |rr| rr.seedSourceName() else "greedy";

    try out.print(
        \\decode.arch                      {s} ({s})
        \\decode.prefill_mode              {s} (gpu={s})
        \\decode.aliased_scratch_saved_mib {d:.2}
        \\decode.temperature               {d:.2}
        \\decode.seed_used                 {d}
        \\decode.seed_source               {s}
        \\decode.layers                    {d}
        \\decode.shards                    {d}
        \\decode.wired_mib                 {d}
        \\decode.prompt_tokens             {d}
        \\decode.generated_tokens          {d}
        \\decode.prefill_ms                {d:.3}
        \\decode.decode_ms_per_tok         {d:.3}
        \\decode.decode_tok_per_s          {d:.2}
        \\decode.bytes_per_tok             {d}
        \\decode.effective_gbs             {d:.2}
        \\decode.malloc_blocks_delta       {d}
        \\decode.malloc_bytes_delta        {d}
        \\decode.swapouts_delta            {d}
        \\
    , .{
        cfg.arch.label(),
        cfg.precisionLabel(),
        cli.prefill_mode.label(),
        cli.gpu_prefill_mode.label(),
        @as(f64, @floatFromInt(model.aliased_scratch_saved_bytes)) / (1024.0 * 1024.0),
        cli.temperature,
        dec_seed_used,
        dec_seed_source,
        cfg.num_hidden_layers,
        model.shardCount(),
        model.totalWiredBytes() >> 20,
        prompt_ids.len,
        gen_count,
        prefill_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        bytes_per_tok,
        effective_gbs,
        decode_heap_delta.blocks_in_use,
        decode_heap_delta.size_in_use,
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    });
    if (imatrix_summary) |s| {
        try out.print(
            \\decode.imatrix_entries            {d}
            \\decode.imatrix_crc32              {d}
            \\
        , .{ s.entries_written, s.crc32 });
    }
    if (model.hasSme2Weights()) {
        try out.writeAll("decode.sme2_weights              yes\n");
    }
    if (model.isHeterogeneousMoe()) {
        try out.writeAll("decode.hetero_moe                yes\n");
    }
    if (model.coldStats()) |cs| {
        try writeColdExpertStats("decode", cs, out);
    }
    if (model.kvRetireEnabled()) {
        try writeRetiredKvStats(
            "decode",
            model.retiredKvChunks(),
            model.kvRetireEvents(),
            model.activeKvWiredBytes(),
            model.retiredKvWiredBytes(),
            out,
        );
    }
    try out.writeAll("decode.token_ids                 [");
    for (generated[0..gen_count], 0..) |tid, idx| {
        if (idx > 0) try out.writeAll(", ");
        try out.print("{d}", .{tid});
    }
    try out.print("]\ndecode.text                      {s}\n", .{decoded_text});
}

// ===========================================================================
// `aminfer collect-imatrix` (`W35`, `M9.26` Stage `3A-0`): native offline
// imatrix activation-norm collector over a calibration corpus, writing a
// `llama.cpp`-compatible `.dat` file for offline `GSQ-RCO` / Dual-AWQ.
// ===========================================================================

const CollectPromptInput = struct {
    text: []u8,
    think: bool,
};

const CollectImatrixCliArgs = struct {
    amf_path: [:0]const u8,
    output_path: [:0]const u8,
    config_path: ?[:0]const u8 = null,
    tokenizer_path: ?[:0]const u8 = null,
    corpus_jsonl_path: ?[:0]const u8 = null,
    prompt: ?[]const u8 = null,
    raw_prompt: bool = false,
    m6: M6GraphCliFlags = .{},
    cold_media_path: ?[:0]const u8 = null,
    cold_slots: u32 = 128,
    io_backend: aminfer.aio.IoBackend = .auto,
    chunk_size: u32 = 16,
    max_prompts: u32 = 0,
    max_tokens_per_prompt: u32 = 512,
    max_seq_len: u32 = 1024,
    shrinkage_prior: f64 = 4.0,
    collect_per_expert_ffn_in: bool = true,
    dump_hessian_path: ?[:0]const u8 = null,
    hessian_max_dim: u32 = aminfer.imatrix.DEFAULT_HESSIAN_MAX_DIM,
    summary_json_path: ?[:0]const u8 = null,
    wired_cap_mib: ?u64 = null,
    verify_crcs: bool = true,
};

fn collectImatrixFlagValue(args: []const [:0]const u8, i: *usize, inline_val: ?[:0]const u8) ![:0]const u8 {
    if (inline_val) |v| {
        if (v.len == 0) return error.InvalidFlagValue;
        return v;
    }
    i.* += 1;
    if (i.* >= args.len) return error.MissingFlagValue;
    return args[i.*];
}

fn parseCollectU32Flag(raw: []const u8) !u32 {
    return std.fmt.parseInt(u32, raw, 10) catch return error.InvalidFlagValue;
}

fn parseCollectU64Flag(raw: []const u8) !u64 {
    return std.fmt.parseInt(u64, raw, 10) catch return error.InvalidFlagValue;
}

fn parseCollectImatrixArgs(args: []const [:0]const u8) !CollectImatrixCliArgs {
    var amf_path: ?[:0]const u8 = null;
    var output_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var tokenizer_path: ?[:0]const u8 = null;
    var corpus_jsonl_path: ?[:0]const u8 = null;
    var prompt: ?[]const u8 = null;
    var raw_prompt = false;
    var m6: M6GraphCliFlags = .{};
    var cold_media_path: ?[:0]const u8 = null;
    var cold_slots: u32 = 128;
    var io_backend: aminfer.aio.IoBackend = .auto;
    var chunk_size: u32 = 16;
    var max_prompts: u32 = 0;
    var max_tokens_per_prompt: u32 = 512;
    var max_seq_len: u32 = 1024;
    var shrinkage_prior: f64 = 4.0;
    var collect_per_expert_ffn_in = true;
    var dump_hessian_path: ?[:0]const u8 = null;
    var hessian_max_dim: u32 = aminfer.imatrix.DEFAULT_HESSIAN_MAX_DIM;
    var summary_json_path: ?[:0]const u8 = null;
    var wired_cap_mib: ?u64 = null;
    var verify_crcs = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (try m6.tryParseFlag(args, &i)) continue;
        const flag = args[i];
        var name: []const u8 = flag;
        var inline_val: ?[:0]const u8 = null;
        if (std.mem.startsWith(u8, flag, "--")) {
            if (std.mem.indexOfScalar(u8, flag, '=')) |eq| {
                name = flag[0..eq];
                inline_val = flag[eq + 1 ..];
            }
        }
        if (std.mem.eql(u8, name, "--amf") or std.mem.eql(u8, name, "--model") or std.mem.eql(u8, name, "-m")) {
            amf_path = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--output") or std.mem.eql(u8, name, "-o")) {
            output_path = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--config") or std.mem.eql(u8, name, "-c")) {
            config_path = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--tokenizer") or std.mem.eql(u8, name, "-k")) {
            tokenizer_path = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--corpus-jsonl")) {
            corpus_jsonl_path = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--prompt") or std.mem.eql(u8, name, "-p")) {
            prompt = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--cold-media")) {
            cold_media_path = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--cold-slots")) {
            cold_slots = try parseCollectU32Flag(try collectImatrixFlagValue(args, &i, inline_val));
        } else if (std.mem.eql(u8, name, "--io-backend")) {
            io_backend = try parseIoBackend(try collectImatrixFlagValue(args, &i, inline_val));
        } else if (std.mem.eql(u8, name, "--chunk-size")) {
            chunk_size = try parseCollectU32Flag(try collectImatrixFlagValue(args, &i, inline_val));
            if (chunk_size < 1 or chunk_size > 64) return error.InvalidFlagValue;
        } else if (std.mem.eql(u8, name, "--max-prompts")) {
            max_prompts = try parseCollectU32Flag(try collectImatrixFlagValue(args, &i, inline_val));
        } else if (std.mem.eql(u8, name, "--max-tokens-per-prompt")) {
            max_tokens_per_prompt = try parseCollectU32Flag(try collectImatrixFlagValue(args, &i, inline_val));
            if (max_tokens_per_prompt == 0) return error.InvalidFlagValue;
        } else if (std.mem.eql(u8, name, "--max-seq-len")) {
            max_seq_len = try parseCollectU32Flag(try collectImatrixFlagValue(args, &i, inline_val));
            if (max_seq_len == 0) return error.InvalidFlagValue;
        } else if (std.mem.eql(u8, name, "--shrinkage-prior")) {
            const raw = try collectImatrixFlagValue(args, &i, inline_val);
            shrinkage_prior = std.fmt.parseFloat(f64, raw) catch return error.InvalidFlagValue;
            if (!std.math.isFinite(shrinkage_prior) or shrinkage_prior < 0.0) return error.InvalidFlagValue;
        } else if (std.mem.eql(u8, name, "--dump-hessian")) {
            const raw = try collectImatrixFlagValue(args, &i, inline_val);
            if (raw.len == 0) return error.InvalidFlagValue;
            dump_hessian_path = raw;
        } else if (std.mem.eql(u8, name, "--hessian-max-dim")) {
            hessian_max_dim = try parseCollectU32Flag(try collectImatrixFlagValue(args, &i, inline_val));
            if (hessian_max_dim == 0) return error.InvalidFlagValue;
        } else if (std.mem.eql(u8, name, "--summary-json")) {
            summary_json_path = try collectImatrixFlagValue(args, &i, inline_val);
        } else if (std.mem.eql(u8, name, "--wired-cap-mib") or std.mem.eql(u8, name, "-W")) {
            wired_cap_mib = try parseCollectU64Flag(try collectImatrixFlagValue(args, &i, inline_val));
        } else if (std.mem.eql(u8, name, "--raw-prompt")) {
            if (inline_val != null) return error.InvalidFlagValue;
            raw_prompt = true;
        } else if (std.mem.eql(u8, name, "--no-per-expert-ffn-in")) {
            if (inline_val != null) return error.InvalidFlagValue;
            collect_per_expert_ffn_in = false;
        } else if (std.mem.eql(u8, name, "--no-verify-crc")) {
            if (inline_val != null) return error.InvalidFlagValue;
            verify_crcs = false;
        } else if (std.mem.eql(u8, name, "--help")) {
            if (inline_val != null) return error.InvalidFlagValue;
        } else if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-') {
            for (flag[1..]) |ch| {
                switch (ch) {
                    'h' => {},
                    'V' => verify_crcs = false,
                    else => return error.UnknownFlag,
                }
            }
        } else {
            return error.UnknownFlag;
        }
    }

    if (corpus_jsonl_path == null and prompt == null) return error.MissingRequiredFlag;
    return .{
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .output_path = output_path orelse return error.MissingRequiredFlag,
        .config_path = config_path,
        .tokenizer_path = tokenizer_path,
        .corpus_jsonl_path = corpus_jsonl_path,
        .prompt = prompt,
        .raw_prompt = raw_prompt,
        .m6 = m6,
        .cold_media_path = cold_media_path,
        .cold_slots = cold_slots,
        .io_backend = io_backend,
        .chunk_size = chunk_size,
        .max_prompts = max_prompts,
        .max_tokens_per_prompt = max_tokens_per_prompt,
        .max_seq_len = max_seq_len,
        .shrinkage_prior = shrinkage_prior,
        .collect_per_expert_ffn_in = collect_per_expert_ffn_in,
        .dump_hessian_path = dump_hessian_path,
        .hessian_max_dim = hessian_max_dim,
        .summary_json_path = summary_json_path,
        .wired_cap_mib = wired_cap_mib,
        .verify_crcs = verify_crcs,
    };
}

/// Parses a calibration corpus JSONL file (one JSON object per line with a
/// `"prompt"` string and optional `"mode"` string `"direct"`/`"think"`),
/// matching `aminfer-tools export-calib-corpus` output. Empty lines are skipped.
fn parseCollectCorpusJsonlAlloc(allocator: std.mem.Allocator, path: [:0]const u8, max_prompts: u32) ![]CollectPromptInput {
    const raw = try readFileAllocPosix(allocator, path, 64 * 1024 * 1024);
    defer allocator.free(raw);
    var list: std.ArrayListUnmanaged(CollectPromptInput) = .empty;
    errdefer {
        for (list.items) |p| allocator.free(p.text);
        list.deinit(allocator);
    }
    var lines = std.mem.splitScalar(u8, raw, '\n');
    while (lines.next()) |line| {
        if (max_prompts > 0 and list.items.len >= max_prompts) break;
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (trimmed.len == 0) continue;
        var parsed = std.json.parseFromSlice(std.json.Value, allocator, trimmed, .{}) catch return error.InvalidCorpusLine;
        defer parsed.deinit();
        if (parsed.value != .object) return error.InvalidCorpusLine;
        const obj = parsed.value.object;
        const pv = obj.get("prompt") orelse return error.InvalidCorpusLine;
        if (pv != .string) return error.InvalidCorpusLine;
        if (pv.string.len == 0) continue;
        var think = false;
        if (obj.get("mode")) |mv| {
            if (mv != .string) return error.InvalidCorpusLine;
            if (std.mem.eql(u8, mv.string, "think")) {
                think = true;
            } else if (std.mem.eql(u8, mv.string, "direct")) {
                think = false;
            } else {
                return error.InvalidCorpusLine;
            }
        }
        const text = try allocator.dupe(u8, pv.string);
        list.append(allocator, .{ .text = text, .think = think }) catch |err| {
            allocator.free(text);
            return err;
        };
    }
    return list.toOwnedSlice(allocator);
}

fn freeCollectPromptInputs(allocator: std.mem.Allocator, prompts: []CollectPromptInput) void {
    for (prompts) |p| allocator.free(p.text);
    allocator.free(prompts);
}

fn tokenizeCollectPromptAlloc(
    allocator: std.mem.Allocator,
    tok: *const aminfer.tokenizer.Tokenizer,
    tpl: ?aminfer.chat_template.ChatTemplate,
    input: CollectPromptInput,
    raw_prompt: bool,
) ![]u32 {
    if (raw_prompt) return tok.encodeAlloc(allocator, input.text);
    if (tpl) |t| {
        const effort: aminfer.chat_template.ReasoningEffort = if (input.think) .high else .no_think;
        return renderAndTokenizePromptWithTemplateAlloc(allocator, &t, tok, input.text, effort);
    }
    return tok.encodeAlloc(allocator, input.text);
}

const CollectImatrixRunSummary = struct {
    dat: aminfer.imatrix.WriteSummary,
    hessian: ?aminfer.imatrix.HessianWriteSummary = null,
};

fn runCollectImatrixGraph(
    allocator: std.mem.Allocator,
    cli: CollectImatrixCliArgs,
    cfg_bytes: []const u8,
    prompts: []const CollectPromptInput,
    tok: *const aminfer.tokenizer.Tokenizer,
    tpl: ?aminfer.chat_template.ChatTemplate,
) !CollectImatrixRunSummary {
    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_bytes);
    defer gcfg.deinit(allocator);
    const ple_paths = try resolvePlePathsAlloc(allocator, &cli.m6, cli.config_path, cli.amf_path, &gcfg);
    defer freePlePaths(allocator, ple_paths);
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const desired_seq: u32 = @max(cli.max_seq_len, cli.max_tokens_per_prompt +| 16);
    const max_seq_len: u32 = if (gcfg.max_position_embeddings > 0)
        @min(gcfg.max_position_embeddings, desired_seq)
    else
        desired_seq;
    var model = try aminfer.graph.GraphModel.loadFromFile(allocator, cli.amf_path, gcfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = @max(@as(u32, 16), cli.chunk_size),
        .wired_budget_override = budget_override,
        .ple_paths = ple_paths,
        .cold_slot_count = cli.cold_slots,
        .cold_media_path = cli.cold_media_path,
        .io_backend = cli.io_backend,
        .verify_crcs = cli.verify_crcs,
    });
    defer model.deinit(allocator);
    // Offline calibration never overlaps MoE stages.
    model.enable_two_stage_moe_overlap = false;
    var ic = try model.initImatrixCollectorWithOptions(allocator, cli.collect_per_expert_ffn_in, cli.shrinkage_prior);
    defer {
        model.imatrix_collector = null;
        ic.deinit(allocator);
    }
    if (cli.dump_hessian_path != null) {
        try ic.enableHessian(allocator, cli.hessian_max_dim);
    }
    model.imatrix_collector = &ic;

    const token_cap: usize = @min(@as(usize, cli.max_tokens_per_prompt), @as(usize, model.max_seq_len));
    var collected: u64 = 0;
    for (prompts) |input| {
        const ids = try tokenizeCollectPromptAlloc(allocator, tok, tpl, input, cli.raw_prompt);
        defer allocator.free(ids);
        const n = @min(ids.len, token_cap);
        if (n == 0) continue;
        try model.collectImatrixPrompt(ids[0..n], cli.chunk_size);
        collected += 1;
    }
    if (collected == 0) return error.InvalidFlagValue;
    const summary = try ic.writeDatFile(allocator, cli.output_path);
    const hessian_summary: ?aminfer.imatrix.HessianWriteSummary = if (cli.dump_hessian_path) |h_path|
        try ic.writeHessianFile(allocator, h_path)
    else
        null;
    if (cli.summary_json_path) |sp| {
        try ic.writeSummaryJson(allocator, sp, summary);
    }
    return .{ .dat = summary, .hessian = hessian_summary };
}

fn runCollectImatrixQwen3(
    allocator: std.mem.Allocator,
    cli: CollectImatrixCliArgs,
    cfg_bytes: []const u8,
    prompts: []const CollectPromptInput,
    tok: *const aminfer.tokenizer.Tokenizer,
    tpl: ?aminfer.chat_template.ChatTemplate,
) !CollectImatrixRunSummary {
    const cfg = try aminfer.qwen3.ModelConfig.fromJson(allocator, cfg_bytes);
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const desired_seq: u32 = @max(cli.max_seq_len, cli.max_tokens_per_prompt +| 16);
    const max_seq_len: u32 = if (cfg.max_position_embeddings > 0)
        @min(cfg.max_position_embeddings, desired_seq)
    else
        desired_seq;
    // `--cold-media` is a `GraphModel`-only sidecar (matching `runDecode`, whose
    // `Qwen3Model` loader has no cold-media option); it is ignored on this path.
    var model = try aminfer.qwen3.Qwen3Model.loadFromFile(allocator, cli.amf_path, cfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = 1,
        .verify_crcs = cli.verify_crcs,
        .budget_override = budget_override,
        .cold_slot_count = cli.cold_slots,
        .io_backend = cli.io_backend,
    });
    defer model.deinit(allocator);
    var ic = try model.initImatrixCollectorWithOptions(allocator, cli.collect_per_expert_ffn_in, cli.shrinkage_prior);
    defer {
        model.imatrix_collector = null;
        ic.deinit(allocator);
    }
    if (cli.dump_hessian_path != null) {
        try ic.enableHessian(allocator, cli.hessian_max_dim);
    }
    model.imatrix_collector = &ic;

    const token_cap: usize = @min(@as(usize, cli.max_tokens_per_prompt), @as(usize, model.max_seq_len));
    var collected: u64 = 0;
    for (prompts) |input| {
        const ids = try tokenizeCollectPromptAlloc(allocator, tok, tpl, input, cli.raw_prompt);
        defer allocator.free(ids);
        const n = @min(ids.len, token_cap);
        if (n == 0) continue;
        try model.collectImatrixPrompt(ids[0..n]);
        collected += 1;
    }
    if (collected == 0) return error.InvalidFlagValue;
    const summary = try ic.writeDatFile(allocator, cli.output_path);
    const hessian_summary: ?aminfer.imatrix.HessianWriteSummary = if (cli.dump_hessian_path) |h_path|
        try ic.writeHessianFile(allocator, h_path)
    else
        null;
    if (cli.summary_json_path) |sp| {
        try ic.writeSummaryJson(allocator, sp, summary);
    }
    return .{ .dat = summary, .hessian = hessian_summary };
}

fn runCollectImatrix(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseCollectImatrixArgs(raw_args);
    const vm_before = try aminfer.vmstat.Snapshot.capture();
    const t0 = try aminfer.vmstat.nowNs();

    var meta = try resolveConfigAndTokenizerAlloc(allocator, cli.amf_path, cli.config_path, cli.tokenizer_path);
    defer meta.deinit(allocator);
    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, meta.tokenizer.bytes);
    defer tok.deinit(allocator);

    var tpl_opt: ?aminfer.chat_template.ChatTemplate = null;
    if (!cli.raw_prompt) {
        tpl_opt = try resolveChatTemplateForAmf(allocator, cli.amf_path, &tok);
    }

    const prompts: []CollectPromptInput = if (cli.corpus_jsonl_path) |cp|
        try parseCollectCorpusJsonlAlloc(allocator, cp, cli.max_prompts)
    else blk: {
        const ptxt = cli.prompt orelse return error.MissingRequiredFlag;
        const text = try allocator.dupe(u8, ptxt);
        errdefer allocator.free(text);
        const arr = try allocator.alloc(CollectPromptInput, 1);
        arr[0] = .{ .text = text, .think = false };
        break :blk arr;
    };
    defer freeCollectPromptInputs(allocator, prompts);
    if (prompts.len == 0) return error.InvalidFlagValue;

    const run_summary = if (shouldUseGraphModel(meta.config.bytes, cli.m6, .{}, null))
        try runCollectImatrixGraph(allocator, cli, meta.config.bytes, prompts, &tok, tpl_opt)
    else
        try runCollectImatrixQwen3(allocator, cli, meta.config.bytes, prompts, &tok, tpl_opt);
    const summary = run_summary.dat;

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    const t1 = try aminfer.vmstat.nowNs();
    const elapsed_ms = @as(f64, @floatFromInt(t1 - t0)) / 1_000_000.0;
    try out.print(
        \\collect_imatrix.output          {s}
        \\collect_imatrix.prompts         {d}
        \\collect_imatrix.tokens          {d}
        \\collect_imatrix.entries         {d}
        \\collect_imatrix.expert_entries  {d}
        \\collect_imatrix.bytes           {d}
        \\collect_imatrix.crc32           {d}
        \\collect_imatrix.elapsed_ms      {d:.3}
        \\collect_imatrix.swapouts_delta  {d}
        \\
    , .{
        cli.output_path,
        summary.prompts_processed,
        summary.tokens_processed,
        summary.entries_written,
        summary.expert_entries_written,
        summary.bytes_written,
        summary.crc32,
        elapsed_ms,
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    });
    if (run_summary.hessian) |hsum| {
        try out.print(
            \\collect_imatrix.hessian_output  {s}
            \\collect_imatrix.hessian_entries {d}
            \\collect_imatrix.hessian_bytes   {d}
            \\collect_imatrix.hessian_crc32   {d}
            \\
        , .{
            cli.dump_hessian_path.?,
            hsum.entries_written,
            hsum.bytes_written,
            hsum.payload_crc32,
        });
    }
}

fn runBenchDecode(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchDecodeArgs(raw_args);
    var cfg_meta = try resolveConfigOnlyAlloc(allocator, cli.amf_path, cli.config_path);
    defer cfg_meta.deinit(allocator);
    const cfg_bytes = cfg_meta.bytes;
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const max_seq_len: u32 = @max(@as(u32, 576), cli.prefill_tokens + 64);
    if (shouldUseGraphModel(cfg_bytes, cli.m6, cli.m7, null)) {
        var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_bytes);
        defer gcfg.deinit(allocator);
        const ple_paths = try resolvePlePathsAlloc(allocator, &cli.m6, cli.config_path, cli.amf_path, &gcfg);
        defer freePlePaths(allocator, ple_paths);
        if (!cli.m7.hasPeers() and cli.m7.effectiveTransport() == .tb5_rdma) {
            _ = try aminfer.transport.selectTransport(.tb5_rdma);
        }
        const cluster_ctx: ?*ClusterCoordinatorCtx = if (cli.m7.hasPeers())
            try ClusterCoordinatorCtx.initAlloc(
                allocator,
                cli.amf_path,
                gcfg,
                cli.m7,
                @intCast(@min(@as(u32, 1024), @max(cli.prefill_tokens, @as(u32, 64)))),
                budget_override,
                cli.verify_crcs,
            )
        else
            null;
        defer if (cluster_ctx) |cc| cc.deinit(allocator);
        const res = try aminfer.bench.runGraphDecodeBenchFromFile(allocator, cli.amf_path, gcfg, .{
            .prefill_tokens = cli.prefill_tokens,
            .decode_steps = cli.decode_steps,
            .max_seq_len = max_seq_len,
            .budget_override = budget_override,
            .ple_paths = ple_paths,
            .loop_adapter_amf_path = cli.m6.loop_adapter_amf_path,
            .max_loops_override = cli.m6.max_loops,
            .enable_loop_early_exit = cli.m6.loop_early_exit,
            .cold_slot_count = cli.cold_slots,
            .cold_media_path = cli.cold_media_path,
            .io_backend = cli.io_backend,
            .cold_expert_min_weight = cli.cold_expert_min_weight,
            .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
            .gpu_prefill_mode = cli.gpu_prefill_mode,
            .strict_live_ram = cli.strict_live_ram,
            .prefill_backend_mode = cli.m69.prefill_backend_mode,
            .strict_nax = cli.m69.strict_nax,
            .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
            .use_sme2_controllers = cli.use_sme2_controllers,
            .enable_ane_predictor = cli.enable_ane_predictor,
            .xlp_path = cli.xlp_path,
            .ane_admit_ranks = cli.ane_admit_ranks,
            .ane_policy = cli.ane_policy,
            .cluster_coordinator = if (cluster_ctx) |cc| &cc.coordinator else null,
            .enable_two_stage_moe_overlap = !cli.m6.no_two_stage_moe,
            .enable_g18_fusion = !cli.m6.no_g18_fusion,
        });
        try res.write(out);
        if (cluster_ctx) |cc| {
            try out.print(
                \\graph_bench.cluster.world_size   {d} (rank={d}, transport={s})
                \\graph_bench.cluster.dispatches   {d} (remote_assignments={d}, bytes={d})
                \\
            , .{
                cc.coordinator.config.plan.world_size,
                cc.coordinator.config.plan.local_rank,
                transportKindLabel(cc.coordinator.resolved_transport.kind),
                cc.coordinator.total_dispatches,
                cc.coordinator.total_remote_assignments,
                cc.coordinator.total_bytes_transferred,
            });
        }
        return;
    }
    try validateNonGraphAneFlags(cli.ane_admit_ranks_explicit, cli.ane_policy_explicit);
    const cfg = try aminfer.qwen3.ModelConfig.fromJson(allocator, cfg_bytes);

    const heat_bytes: ?[]u8 = if (cli.heat_profile_path) |hp|
        try readFileAllocPosix(allocator, hp, 16 * 1024 * 1024)
    else
        null;
    defer if (heat_bytes) |hb| allocator.free(hb);

    const res = try aminfer.bench.runDecodeBenchFromFile(allocator, cli.amf_path, cfg, .{
        .label = cfg.arch.label(),
        .scale_layers = cli.scale_layers orelse cfg.num_hidden_layers,
        .prefill_tokens = cli.prefill_tokens,
        .decode_steps = cli.decode_steps,
        .max_seq_len = max_seq_len,
        .verify_crcs = cli.verify_crcs,
        .budget_override = budget_override,
        .cold_experts_per_layer = cli.cold_experts_per_layer,
        .heat_profile_json = heat_bytes,
        .cold_slot_count = cli.cold_slots,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .enable_ane_predictor = cli.enable_ane_predictor,
        .ane_predictor_path = cli.ane_predictor_path,
        .prefill_mode = cli.prefill_mode,
        .enable_hybrid_prefill = (cli.prefill_mode == .hybrid),
        .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = cli.gpu_prefill_mode,
        .strict_live_ram = cli.strict_live_ram,
        .prefill_backend_mode = cli.m69.prefill_backend_mode,
        .strict_nax = cli.m69.strict_nax,
        .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
    });
    try res.write(out);
}

fn runBenchM1(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var report = try aminfer.bench.run(allocator, .{});
    defer report.deinit(allocator);
    try report.write(out);
}

fn runBenchM2(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var report = try aminfer.bench.runM2(allocator);
    defer report.deinit(allocator);
    try report.write(out);
}

fn runBenchM25(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var report = try aminfer.bench.runM25(allocator);
    defer report.deinit(allocator);
    try report.write(out);
}

fn runBenchM3(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var report = try aminfer.bench.runM3(allocator);
    defer report.deinit(allocator);
    try report.write(out);
}

fn runBenchM4(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var report = try aminfer.bench.runM4(allocator);
    defer report.deinit(allocator);
    try report.write(out);
}

fn runBenchM45(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    const report = try aminfer.bench.runM45(allocator);
    try report.write(out);
}

fn runBenchM5(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    var report = try aminfer.bench.runM5(allocator);
    defer report.deinit(allocator);
    try report.write(out);
}

fn runBenchM6(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    const report = try aminfer.bench.runM6(allocator);
    try report.write(out);
}

extern "c" fn setenv(name: [*:0]const u8, value: [*:0]const u8, overwrite: c_int) c_int;

fn tryParseModelsDirFlag(args: []const [:0]const u8, i: *usize, out_dir: *?[:0]const u8) !bool {
    const flag = args[i.*];
    if (std.mem.eql(u8, flag, "--models-dir")) {
        i.* += 1;
        if (i.* >= args.len) return error.MissingFlagValue;
        if (args[i.*].len == 0) return error.InvalidFlagValue;
        out_dir.* = args[i.*];
        return true;
    }
    if (std.mem.startsWith(u8, flag, "--models-dir=")) {
        const val = flag["--models-dir=".len..];
        if (val.len == 0) return error.InvalidFlagValue;
        out_dir.* = val;
        return true;
    }
    return false;
}

fn parseModelsDirOnlyArgs(raw_args: []const [:0]const u8) !?[:0]const u8 {
    var models_dir: ?[:0]const u8 = null;
    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        if (try tryParseModelsDirFlag(raw_args, &i, &models_dir)) continue;
        return error.UnknownFlag;
    }
    return models_dir;
}

const BenchRealCliFlags = struct {
    skip_real_checkpoints: bool = false,
    bus_bandwidth_gbs_override: ?f64 = null,
    models_dir: ?[:0]const u8 = null,
};

fn parseBenchRealArgs(raw_args: []const [:0]const u8) !BenchRealCliFlags {
    var cli: BenchRealCliFlags = .{};
    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        if (try tryParseModelsDirFlag(raw_args, &i, &cli.models_dir)) continue;
        const flag = raw_args[i];
        if (std.mem.eql(u8, flag, "--skip-real")) {
            cli.skip_real_checkpoints = true;
        } else if (std.mem.eql(u8, flag, "--bus-bandwidth-gbs")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.bus_bandwidth_gbs_override = try std.fmt.parseFloat(f64, raw_args[i]);
        } else {
            return error.UnknownFlag;
        }
    }
    return cli;
}

const M82CliFlags = struct {
    cfg: aminfer.bench.M82Config = .{},
    models_dir: ?[:0]const u8 = null,
};

fn parseM82Args(raw_args: []const [:0]const u8) !M82CliFlags {
    var cli: M82CliFlags = .{};
    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        if (try tryParseModelsDirFlag(raw_args, &i, &cli.models_dir)) continue;
        const flag = raw_args[i];
        if (std.mem.eql(u8, flag, "--skip-synths")) {
            cli.cfg.include_python_synths = false;
        } else if (std.mem.eql(u8, flag, "--tokens")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.cfg.synth_tokens = try std.fmt.parseInt(u32, raw_args[i], 10);
            if (cli.cfg.synth_tokens < 2) return error.InvalidFlagValue;
        } else {
            return error.UnknownFlag;
        }
    }
    return cli;
}

fn runBenchM65(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const models_dir = try parseModelsDirOnlyArgs(raw_args);
    const report = try aminfer.bench.runM65WithConfig(allocator, .{
        .models_dir = if (models_dir) |d| d else null,
    });
    try report.write(out);
}

fn runBenchM68(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const models_dir = try parseModelsDirOnlyArgs(raw_args);
    const report = try aminfer.bench.runM68WithConfig(allocator, .{
        .models_dir = if (models_dir) |d| d else null,
    });
    try report.write(out);
}

fn runBenchM69(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseM69Args(raw_args);
    const report = try aminfer.bench.runM69WithConfig(allocator, .{
        .prefill_backend_mode = cli.prefill_backend_mode,
        .strict_nax = cli.strict_nax,
        .bus_bandwidth_gbs_override = cli.bus_bandwidth_gbs,
    });
    try report.write(out);
}

fn runBenchM7(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseM69Args(raw_args);
    const report = try aminfer.bench.runM7WithConfig(allocator, .{
        .bus_bandwidth_gbs_override = cli.bus_bandwidth_gbs,
    });
    try report.write(out);
}

fn runBenchM75(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const models_dir = try parseModelsDirOnlyArgs(raw_args);
    const report = try aminfer.bench.runM75WithConfig(allocator, .{
        .models_dir = if (models_dir) |d| d else null,
    });
    try report.write(out);
}

fn runBenchM78(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchRealArgs(raw_args);
    const report = try aminfer.bench.runM78WithConfig(allocator, .{
        .skip_real_checkpoints = cli.skip_real_checkpoints,
        .bus_bandwidth_gbs_override = cli.bus_bandwidth_gbs_override,
        .models_dir = if (cli.models_dir) |d| d else null,
    });
    try report.write(out);
}

fn runBenchM81(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchRealArgs(raw_args);
    const report = try aminfer.bench.runM81WithConfig(allocator, .{
        .skip_real_checkpoints = cli.skip_real_checkpoints,
        .bus_bandwidth_gbs_override = cli.bus_bandwidth_gbs_override,
        .models_dir = if (cli.models_dir) |d| d else null,
    });
    try report.write(out);
}

fn runBenchM82(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseM82Args(raw_args);
    if (cli.models_dir) |dir| {
        if (setenv("AMINFER_MODELS_DIR", dir.ptr, 1) != 0) return error.SetEnvFailed;
    }
    const report = try aminfer.bench.runM82WithConfig(allocator, cli.cfg);
    try report.write(out);
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

const M825CliFlags = struct {
    cfg: aminfer.bench.M825Config = .{},
    models_dir: ?[:0]const u8 = null,
};

fn parseM825Args(raw_args: []const [:0]const u8) !M825CliFlags {
    var cli: M825CliFlags = .{};
    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        if (try tryParseModelsDirFlag(raw_args, &i, &cli.models_dir)) continue;
        const flag = raw_args[i];
        if (std.mem.eql(u8, flag, "--skip-real")) {
            cli.cfg.include_real = false;
        } else if (std.mem.eql(u8, flag, "--skip-synth") or std.mem.eql(u8, flag, "--skip-synths")) {
            cli.cfg.include_synth_gate = false;
        } else if (std.mem.eql(u8, flag, "--skip-kl")) {
            cli.cfg.include_kl = false;
        } else if (std.mem.eql(u8, flag, "--skip-spec")) {
            cli.cfg.include_spec = false;
        } else if (std.mem.eql(u8, flag, "--option")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            const v = raw_args[i];
            if (std.mem.eql(u8, v, "a") or std.mem.eql(u8, v, "A")) {
                cli.cfg.option = .a;
            } else if (std.mem.eql(u8, v, "b") or std.mem.eql(u8, v, "B")) {
                cli.cfg.option = .b;
            } else if (std.mem.eql(u8, v, "both")) {
                cli.cfg.option = .both;
            } else {
                return error.InvalidArgument;
            }
        } else if (std.mem.eql(u8, flag, "--capture-trace")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.cfg.capture_trace_path = raw_args[i];
        } else if (std.mem.eql(u8, flag, "--trace-tokens")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.cfg.trace_tokens_per_prompt = try std.fmt.parseInt(u32, raw_args[i], 10);
        } else if (std.mem.eql(u8, flag, "--coding-out")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.cfg.coding_out_path = raw_args[i];
        } else if (std.mem.eql(u8, flag, "--coding-tokens")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.cfg.coding_max_tokens = try std.fmt.parseInt(u32, raw_args[i], 10);
        } else if (std.mem.eql(u8, flag, "--kl-steps")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.cfg.kl_steps_per_prompt = try std.fmt.parseInt(u32, raw_args[i], 10);
        } else if (std.mem.eql(u8, flag, "--cold-slots")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            cli.cfg.ref_cold_slots = try std.fmt.parseInt(u32, raw_args[i], 10);
        } else if (std.mem.eql(u8, flag, "--spec-tree-nodes")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            const n_nodes = try std.fmt.parseInt(u16, raw_args[i], 10);
            if (n_nodes < 2 or n_nodes > 16) return error.InvalidArgument;
            cli.cfg.spec_tree_nodes = n_nodes;
        } else if (std.mem.eql(u8, flag, "--skip-m4-spec")) {
            cli.cfg.include_m4_spec = false;
        } else {
            return error.UnknownFlag;
        }
    }
    cli.cfg.models_dir = if (cli.models_dir) |d| d else null;
    return cli;
}

fn runBenchM825(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseM825Args(raw_args);
    if (cli.models_dir) |dir| {
        if (setenv("AMINFER_MODELS_DIR", dir.ptr, 1) != 0) return error.SetEnvFailed;
    }
    const report = try aminfer.bench.runM825WithConfig(allocator, cli.cfg);
    try report.write(out);
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

const M83CliFlags = struct {
    json: bool = false,
    cfg: aminfer.bench_m83.M83Config = .{},
};

fn parseM83Args(raw_args: []const [:0]const u8) !M83CliFlags {
    var cli: M83CliFlags = .{};
    for (raw_args) |flag| {
        if (std.mem.eql(u8, flag, "--json")) {
            cli.json = true;
        } else {
            return error.UnknownFlag;
        }
    }
    return cli;
}

fn runBenchM83(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseM83Args(raw_args);
    const report = try aminfer.bench_m83.runM83WithConfig(allocator, cli.cfg);
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

const BenchJsonCliFlags = struct {
    json: bool = false,
};

fn parseBenchJsonArgs(raw_args: []const [:0]const u8) !BenchJsonCliFlags {
    var cli: BenchJsonCliFlags = .{};
    for (raw_args) |flag| {
        if (std.mem.eql(u8, flag, "--json")) {
            cli.json = true;
        } else {
            return error.UnknownFlag;
        }
    }
    return cli;
}

fn runBenchM95(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchJsonArgs(raw_args);
    const report = try aminfer.bench_m95_m96.runM95WithConfig(allocator, .{});
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn runBenchM96(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchJsonArgs(raw_args);
    const report = try aminfer.bench_m95_m96.runM96WithConfig(allocator, .{});
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn runBenchM97(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchJsonArgs(raw_args);
    const report = try aminfer.bench_m97.runM97WithConfig(allocator, .{});
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn runBenchM98(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchM98Args(raw_args);
    const report = try aminfer.bench_m98.runM98WithConfig(allocator, .{
        .models_dir = cli.models_dir,
    });
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn runBenchM99(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchM99Args(raw_args);
    const report = try aminfer.bench_m99.runM99WithConfig(allocator, .{
        .models_dir = cli.models_dir,
    });
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn runBenchM91(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchJsonArgs(raw_args);
    const report = try aminfer.bench_m91.runM91WithConfig(allocator, .{});
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn runBenchM92(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    var json_out = false;
    var models_dir: ?[]const u8 = null;
    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        const flag = raw_args[i];
        if (std.mem.eql(u8, flag, "--json")) {
            json_out = true;
        } else if (std.mem.eql(u8, flag, "--models-dir")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            models_dir = raw_args[i];
        } else {
            return error.UnknownFlag;
        }
    }
    const report = try aminfer.bench_m92.runM92WithConfig(allocator, .{
        .models_dir = models_dir,
    });
    if (json_out) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

const BenchDirJsonCliArgs = struct {
    json: bool = false,
    models_dir: ?[]const u8 = null,
};

fn parseBenchDirJsonArgs(raw_args: []const [:0]const u8) !BenchDirJsonCliArgs {
    var parsed: BenchDirJsonCliArgs = .{};
    var i: usize = 0;
    while (i < raw_args.len) : (i += 1) {
        const flag = raw_args[i];
        if (std.mem.eql(u8, flag, "--json")) {
            parsed.json = true;
        } else if (std.mem.eql(u8, flag, "--models-dir")) {
            i += 1;
            if (i >= raw_args.len) return error.MissingFlagValue;
            parsed.models_dir = raw_args[i];
        } else {
            return error.UnknownFlag;
        }
    }
    return parsed;
}

const parseBenchM93Args = parseBenchDirJsonArgs;
const parseBenchM94Args = parseBenchDirJsonArgs;
const parseBenchM98Args = parseBenchDirJsonArgs;
const parseBenchM99Args = parseBenchDirJsonArgs;

fn runBenchM93(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchM93Args(raw_args);
    const report = try aminfer.bench_m93.runM93WithConfig(allocator, .{
        .models_dir = cli.models_dir,
    });
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn runBenchM94(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseBenchM94Args(raw_args);
    const report = try aminfer.bench_m94.runM94WithConfig(allocator, .{
        .models_dir = cli.models_dir,
    });
    if (cli.json) {
        try report.writeJson(out);
    } else {
        try report.write(out);
    }
    try out.flush();
    if (!report.all_passed) return error.BenchmarkGateFailed;
}

fn parseQualityGateArgs(args: []const [:0]const u8) !aminfer.bench.QualityGateConfig {
    var cfg: aminfer.bench.QualityGateConfig = .{};
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--ref")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.ref_amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cand")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.cand_amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config") or std.mem.eql(u8, flag, "-c")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tokenizer") or std.mem.eql(u8, flag, "-k")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.tokenizer_path = args[i];
        } else if (std.mem.eql(u8, flag, "--ref-cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.ref_cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cand-cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.cand_cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--ple-dir")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidFlagValue;
            cfg.ple_dir = args[i];
        } else if (std.mem.startsWith(u8, flag, "--ple-dir=")) {
            const val = flag["--ple-dir=".len..];
            if (val.len == 0) return error.InvalidFlagValue;
            cfg.ple_dir = val;
        } else if (std.mem.eql(u8, flag, "--act-quant")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.act_quant_policy = aminfer.quant_formats.ActQuantPolicy.parse(args[i]) orelse
                return error.InvalidActQuantPolicy;
        } else if (std.mem.startsWith(u8, flag, "--act-quant=")) {
            cfg.act_quant_policy = aminfer.quant_formats.ActQuantPolicy.parse(flag["--act-quant=".len..]) orelse
                return error.InvalidActQuantPolicy;
        } else if (std.mem.eql(u8, flag, "--cold-expert-min-weight")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cfg.cold_expert_min_weight = try parseColdExpertMinWeight(args[i]);
        } else if (std.mem.startsWith(u8, flag, "--cold-expert-min-weight=")) {
            cfg.cold_expert_min_weight = try parseColdExpertMinWeight(flag["--cold-expert-min-weight=".len..]);
        } else if (std.mem.eql(u8, flag, "--steps")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            const n = try std.fmt.parseInt(u32, args[i], 10);
            if (n == 0) return error.InvalidFlagValue;
            cfg.steps = n;
        } else if (std.mem.eql(u8, flag, "--no-synthetic")) {
            cfg.include_synthetic_sweep = false;
        } else if (std.mem.eql(u8, flag, "--multilang-coding")) {
            cfg.multilang_coding = true;
        } else if (std.mem.eql(u8, flag, "--require-zero-q2")) {
            cfg.require_zero_q2 = true;
        } else if (std.mem.eql(u8, flag, "--thinking-eval")) {
            cfg.thinking_eval = true;
        } else {
            return error.UnknownFlag;
        }
    }
    if ((cfg.ref_amf_path == null) != (cfg.cand_amf_path == null)) {
        return error.MissingRequiredFlag;
    }
    return cfg;
}

fn runQualityGate(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    var cfg = try parseQualityGateArgs(raw_args);
    var resolved_ple_paths: [][:0]u8 = &.{};
    defer if (resolved_ple_paths.len > 0) freePlePaths(allocator, resolved_ple_paths);
    if (cfg.ref_amf_path) |ref_path| {
        if (aminfer.amf.AmfFile.open(allocator, ref_path)) |opened_ref| {
            var ref_file = opened_ref;
            defer ref_file.close(allocator);
            if (aminfer.amf.resolveConfigJsonAlloc(
                allocator,
                &ref_file,
                ref_path,
                if (cfg.config_path) |cp| @as([]const u8, cp) else null,
            )) |cfg_meta_val| {
                var cfg_meta = cfg_meta_val;
                defer cfg_meta.deinit(allocator);
                if (aminfer.graph.GraphConfig.isGraphConfigJson(cfg_meta.bytes)) {
                    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_meta.bytes);
                    defer gcfg.deinit(allocator);
                    var m6: M6GraphCliFlags = .{};
                    if (cfg.ple_dir) |pd| {
                        try m6.setPleDir(pd);
                    }
                    resolved_ple_paths = try resolvePlePathsAlloc(allocator, &m6, cfg.config_path, ref_path, &gcfg);
                    cfg.ple_paths = resolved_ple_paths;
                } else if (cfg.ple_dir != null) {
                    return error.InvalidFlagCombination;
                }
            } else |err| {
                if (cfg.ple_dir != null) return err;
            }
        } else |err| {
            if (cfg.ple_dir != null) return err;
        }
    } else if (cfg.ple_dir != null) {
        return error.MissingRequiredFlag;
    }
    const report = try aminfer.bench.runQualityGate(allocator, cfg);
    try report.write(out);
    try out.flush();
    if (!report.gate_passed) return error.QualityGateFailed;
}

const PeerWorkerCliArgs = struct {
    host: [4]u8,
    port: u16,
    amf_path: [:0]const u8,
    config_path: [:0]const u8,
    rank: u16,
    world_size: u16,
    partition: aminfer.expert_parallel.PartitionStrategy = .contiguous_by_rank,
    transport_kind: aminfer.transport.TransportKind = .auto,
    strict_tb5_rdma: bool = false,
    cluster_psk: ?[]const u8 = null,
    max_requests: u32 = 0,
    max_tokens: u16 = 64,
    wired_cap_mib: ?u64 = null,
    verify_crcs: bool = true,
};

fn parsePeerWorkerArgs(args: []const [:0]const u8) !PeerWorkerCliArgs {
    var listen: ?ParsedHostPort = null;
    var amf_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var rank: ?u16 = null;
    var world_size: ?u16 = null;
    var partition: aminfer.expert_parallel.PartitionStrategy = .contiguous_by_rank;
    var transport_kind: aminfer.transport.TransportKind = .auto;
    var strict_tb5_rdma = false;
    var cluster_psk: ?[]const u8 = null;
    var max_requests: u32 = 0;
    var max_tokens: u16 = 64;
    var wired_cap_mib: ?u64 = null;
    var verify_crcs = true;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--listen") or std.mem.eql(u8, flag, "-l")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            listen = try parseHostPort(args[i]);
        } else if (std.mem.eql(u8, flag, "--amf") or std.mem.eql(u8, flag, "-m")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config") or std.mem.eql(u8, flag, "-c")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--rank") or std.mem.eql(u8, flag, "-r")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            rank = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--world-size") or std.mem.eql(u8, flag, "-w")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            const ws = try std.fmt.parseInt(u16, args[i], 10);
            if (ws == 0 or ws > aminfer.expert_parallel.MAX_WORLD_SIZE) return error.InvalidWorldSize;
            world_size = ws;
        } else if (std.mem.eql(u8, flag, "--partition")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            partition = try parsePartitionStrategy(args[i]);
        } else if (std.mem.eql(u8, flag, "--cluster-transport")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            transport_kind = try parseClusterTransport(args[i]);
        } else if (std.mem.eql(u8, flag, "--strict-tb5-rdma")) {
            strict_tb5_rdma = true;
        } else if (std.mem.eql(u8, flag, "--cluster-psk")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidFlagValue;
            cluster_psk = args[i];
        } else if (std.mem.eql(u8, flag, "--max-requests")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_requests = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-tokens") or std.mem.eql(u8, flag, "-n")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            const mt = try std.fmt.parseInt(u16, args[i], 10);
            if (mt == 0) return error.InvalidFlagValue;
            max_tokens = mt;
        } else if (std.mem.eql(u8, flag, "--wired-cap-mib") or std.mem.eql(u8, flag, "-W")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            wired_cap_mib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--no-verify-crc")) {
            verify_crcs = false;
        } else if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-') {
            for (flag[1..]) |ch| {
                switch (ch) {
                    'h' => {},
                    'R' => strict_tb5_rdma = true,
                    'V' => verify_crcs = false,
                    else => return error.UnknownFlag,
                }
            }
        } else {
            return error.UnknownFlag;
        }
    }

    const hp = listen orelse return error.MissingRequiredFlag;
    const r = rank orelse return error.MissingRequiredFlag;
    const ws = world_size orelse return error.MissingRequiredFlag;
    if (r >= ws) return error.InvalidRank;

    return .{
        .host = hp.host,
        .port = hp.port,
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .config_path = config_path orelse return error.MissingRequiredFlag,
        .rank = r,
        .world_size = ws,
        .partition = partition,
        .transport_kind = transport_kind,
        .strict_tb5_rdma = strict_tb5_rdma,
        .cluster_psk = cluster_psk,
        .max_requests = max_requests,
        .max_tokens = max_tokens,
        .wired_cap_mib = wired_cap_mib,
        .verify_crcs = verify_crcs,
    };
}

fn runPeerWorker(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parsePeerWorkerArgs(raw_args);
    const eff_psk = try resolveClusterPskSlice(cli.cluster_psk);
    const cfg_bytes = try readFileAllocPosix(allocator, cli.config_path, 4 * 1024 * 1024);
    defer allocator.free(cfg_bytes);
    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_bytes);
    defer gcfg.deinit(allocator);

    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const plan = try aminfer.expert_parallel.ExpertPartitionPlan.init(
        cli.world_size,
        cli.rank,
        @intCast(gcfg.num_hidden_layers),
        @intCast(gcfg.num_experts),
        cli.partition,
    );
    var store = try aminfer.graph.LoadedCpuMoeStore.loadFromFileWithVerifyCrc(
        allocator,
        cli.amf_path,
        gcfg,
        plan,
        budget_override,
        cli.verify_crcs,
    );
    defer store.deinit(allocator);

    const eff_transport: aminfer.transport.TransportKind = if (cli.strict_tb5_rdma) .tb5_rdma else cli.transport_kind;
    const top_k_cap: u32 = @max(gcfg.num_experts_per_tok, @max(gcfg.encoder_moe_top_k, gcfg.decoder_moe_top_k));
    var server = try aminfer.expert_parallel.PeerWorkerServer.init(.{
        .host = cli.host,
        .port = cli.port,
        .transport_kind = eff_transport,
        .plan = plan,
        .hidden_size = gcfg.hidden_size,
        .max_tokens = cli.max_tokens,
        .max_assignments = @as(u32, cli.max_tokens) * @max(@as(u32, 1), top_k_cap),
        .max_requests = cli.max_requests,
        .backend = store.backend(),
        .psk = eff_psk,
    });
    defer server.deinit();

    const range = try plan.rankExpertRange(cli.rank);
    const vm_before = try aminfer.vmstat.Snapshot.capture();
    try out.print(
        \\peer_worker.listen               {d}.{d}.{d}.{d}:{d}
        \\peer_worker.rank                 {d}/{d} (partition={s})
        \\peer_worker.local_experts        {d}..{d} (of {d}, layers={d})
        \\peer_worker.transport            {s} (rdma_reason={s})
        \\peer_worker.max_requests         {d}
        \\peer_worker.status               ready
        \\
    , .{
        cli.host[0],
        cli.host[1],
        cli.host[2],
        cli.host[3],
        server.boundPort(),
        cli.rank,
        cli.world_size,
        partitionLabel(cli.partition),
        range.start,
        range.end,
        gcfg.num_experts,
        gcfg.num_hidden_layers,
        transportKindLabel(server.resolved_transport.kind),
        server.resolved_transport.probe.reason,
        cli.max_requests,
    });
    try out.flush();

    server.run();

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    try aminfer.vmstat.checkNoSwap(vm_before, vm_after);
    const st = server.stats();
    try out.print(
        \\peer_worker.requests_served      {d}
        \\peer_worker.assignments_eval     {d}
        \\peer_worker.bytes_rx             {d}
        \\peer_worker.bytes_tx             {d}
        \\peer_worker.swapouts_delta       {d}
        \\
    , .{
        st.requests_served,
        st.assignments_evaluated,
        st.bytes_rx,
        st.bytes_tx,
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    });
}

fn runBenchAll(allocator: std.mem.Allocator, out: *Io.Writer) !void {
    try runBenchM1(allocator, out);
    try out.flush();
    try runBenchM2(allocator, out);
    try out.flush();
    try runBenchM25(allocator, out);
    try out.flush();
    try runBenchM3(allocator, out);
    try out.flush();
    try runBenchM4(allocator, out);
    try out.flush();
    try runBenchM45(allocator, out);
    try out.flush();
    try runBenchM5(allocator, out);
    try out.flush();
    try runBenchM6(allocator, out);
    try out.flush();
    try runBenchM65(allocator, &.{}, out);
    try out.flush();
    try runBenchM68(allocator, &.{}, out);
    try out.flush();
    try runBenchM69(allocator, &.{}, out);
    try out.flush();
    try runBenchM7(allocator, &.{}, out);
    try out.flush();
    try runBenchM75(allocator, &.{}, out);
    try out.flush();
    try runBenchM78(allocator, &.{}, out);
    try out.flush();
    try runBenchM81(allocator, &.{}, out);
    try out.flush();
    try runBenchM82(allocator, &.{}, out);
}

const SpecDecodeCliArgs = struct {
    amf_path: [:0]const u8,
    config_path: ?[:0]const u8 = null,
    tokenizer_path: ?[:0]const u8 = null,
    prompt: []const u8 = "",
    draft_amf_path: ?[:0]const u8 = null,
    draft_config_path: ?[:0]const u8 = null,
    dmtp_amf_path: ?[:0]const u8 = null,
    dmtp_config_path: ?[:0]const u8 = null,
    draft_mode: ?aminfer.draft.DraftMode = null,
    placement: aminfer.draft.Placement = .auto,
    sme_router_mode: aminfer.qwen3.SmeRouterMode = .auto,
    pearl_mode: aminfer.engine.PearlMode = .auto,
    pearl_min_target_ms: f64 = 40.0,
    ngram_nvme_path: ?[:0]const u8 = null,
    ngram_cache_pages: usize = 32,
    max_tree_nodes: u16 = 16,
    max_draft_depth: u16 = 4,
    branch_width: u16 = 2,
    top_k: u32 = 3,
    enable_pruning: bool = true,
    enable_spec_gate: bool = true,
    temperature: f32 = 0.0,
    seed: ?u64 = null,
    max_tokens: u32 = 64,
    ignore_eos: bool = false,
    verify_crcs: bool = true,
    cold_experts_per_layer: u32 = 0,
    heat_profile_path: ?[:0]const u8 = null,
    cold_slots: u32 = 0,
    cold_media_path: ?[:0]const u8 = null,
    cold_expert_min_weight: f32 = 0.0,
    wired_cap_mib: ?u64 = null,
    io_backend: aminfer.aio.IoBackend = .auto,
    prefill_mode: aminfer.qwen3.PrefillMode = .auto,
    gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide,
    strict_live_ram: bool = false,
    ane_predictor_path: ?[:0]const u8 = null,
    enable_ane_predictor: bool = true,
    xlp_path: ?[:0]const u8 = null,
    ane_admit_ranks: u32 = 2,
    ane_admit_ranks_explicit: bool = false,
    ane_policy: aminfer.graph.AnePolicy = .auto,
    ane_policy_explicit: bool = false,
    kv_retire_q8_after_chunks: u32 = 0,
    use_sme2_controllers: bool = false,
    m6: M6GraphCliFlags = .{},
    m69: M69CliFlags = .{},
    m7: M7ClusterCliFlags = .{},
    m81: M81CliFlags = .{},
    loop_cd: LoopCdCliFlags = .{},
};

fn parseSpecDecodeArgs(args: []const [:0]const u8) !SpecDecodeCliArgs {
    var amf_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var tokenizer_path: ?[:0]const u8 = null;
    var prompt: []const u8 = "";
    var draft_amf_path: ?[:0]const u8 = null;
    var draft_config_path: ?[:0]const u8 = null;
    var dmtp_amf_path: ?[:0]const u8 = null;
    var dmtp_config_path: ?[:0]const u8 = null;
    var draft_mode: ?aminfer.draft.DraftMode = null;
    var placement: aminfer.draft.Placement = .auto;
    var sme_router_mode: aminfer.qwen3.SmeRouterMode = .auto;
    var pearl_mode: aminfer.engine.PearlMode = .auto;
    var pearl_min_target_ms: f64 = 40.0;
    var ngram_nvme_path: ?[:0]const u8 = null;
    var ngram_cache_pages: usize = 32;
    var max_tree_nodes: u16 = 16;
    var max_draft_depth: u16 = 4;
    var branch_width: u16 = 2;
    var top_k: u32 = 3;
    var enable_pruning = true;
    var enable_spec_gate = true;
    var temperature: f32 = 0.0;
    var seed: ?u64 = null;
    var max_tokens: u32 = 64;
    var ignore_eos = false;
    var verify_crcs = true;
    var cold_experts_per_layer: u32 = 0;
    var heat_profile_path: ?[:0]const u8 = null;
    var cold_slots: u32 = 0;
    var cold_media_path: ?[:0]const u8 = null;
    var cold_expert_min_weight: f32 = 0.0;
    var wired_cap_mib: ?u64 = null;
    var io_backend: aminfer.aio.IoBackend = .auto;
    var prefill_mode: aminfer.qwen3.PrefillMode = .auto;
    var gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide;
    var strict_live_ram = false;
    var ane_predictor_path: ?[:0]const u8 = null;
    var enable_ane_predictor = true;
    var xlp_path: ?[:0]const u8 = null;
    var ane_admit_ranks: u32 = 2;
    var ane_admit_ranks_explicit = false;
    var ane_policy: aminfer.graph.AnePolicy = .auto;
    var ane_policy_explicit = false;
    var kv_retire_q8_after_chunks: u32 = 0;
    var use_sme2_controllers = false;
    var m6: M6GraphCliFlags = .{};
    var m69: M69CliFlags = .{};
    var m7: M7ClusterCliFlags = .{};
    var m81: M81CliFlags = .{};
    var loop_cd: LoopCdCliFlags = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (try m6.tryParseFlag(args, &i)) continue;
        if (try m69.tryParseFlag(args, &i)) continue;
        if (try m7.tryParseFlag(args, &i)) continue;
        if (try m81.tryParseFlag(args, &i, false)) continue;
        if (try loop_cd.tryParseFlag(args, &i)) continue;
        if (try tryParseDmtpDraftFlag(args, &i, &dmtp_amf_path, &dmtp_config_path)) continue;
        if (try tryParseAneAdmitRanksFlag(args, &i, &ane_admit_ranks, &ane_admit_ranks_explicit)) continue;
        if (try tryParseAnePolicyFlag(args, &i, &ane_policy, &ane_policy_explicit)) continue;
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--amf") or std.mem.eql(u8, flag, "-m")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config") or std.mem.eql(u8, flag, "-c")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tokenizer") or std.mem.eql(u8, flag, "-k")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            tokenizer_path = args[i];
        } else if (std.mem.eql(u8, flag, "--prompt") or std.mem.eql(u8, flag, "-p")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prompt = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-amf") or std.mem.eql(u8, flag, "-d")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-config")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-mode") or std.mem.eql(u8, flag, "-M")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_mode = try aminfer.draft.DraftMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--placement")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            placement = try aminfer.draft.Placement.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--sme-router")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            sme_router_mode = try aminfer.qwen3.SmeRouterMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--pearl")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            pearl_mode = try aminfer.engine.PearlMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--pearl-min-target-ms")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            pearl_min_target_ms = try std.fmt.parseFloat(f64, args[i]);
            if (!std.math.isFinite(pearl_min_target_ms) or pearl_min_target_ms < 0.0) return error.InvalidFlagValue;
        } else if (std.mem.eql(u8, flag, "--ngram-nvme")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ngram_nvme_path = args[i];
        } else if (std.mem.eql(u8, flag, "--ngram-cache-pages")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ngram_cache_pages = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-tree-nodes")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_tree_nodes = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-draft-depth")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_draft_depth = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--branch-width")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            branch_width = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--top-k")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            top_k = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--no-prune")) {
            enable_pruning = false;
        } else if (std.mem.eql(u8, flag, "--no-spec-gate")) {
            enable_spec_gate = false;
        } else if (std.mem.eql(u8, flag, "--temperature") or std.mem.eql(u8, flag, "-t")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            temperature = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(temperature) or temperature < 0.0) return error.InvalidTemperature;
        } else if (std.mem.eql(u8, flag, "--seed")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            seed = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-tokens") or std.mem.eql(u8, flag, "-n")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_tokens = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--ignore-eos")) {
            ignore_eos = true;
        } else if (std.mem.eql(u8, flag, "--no-verify-crc")) {
            verify_crcs = false;
        } else if (std.mem.eql(u8, flag, "--cold-experts-per-layer")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_experts_per_layer = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--heat-profile")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            heat_profile_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-slots")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_slots = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-expert-min-weight")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_expert_min_weight = try parseColdExpertMinWeight(args[i]);
        } else if (std.mem.startsWith(u8, flag, "--cold-expert-min-weight=")) {
            cold_expert_min_weight = try parseColdExpertMinWeight(flag["--cold-expert-min-weight=".len..]);
        } else if (std.mem.eql(u8, flag, "--wired-cap-mib") or std.mem.eql(u8, flag, "-W")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            wired_cap_mib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--io-backend")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            io_backend = try parseIoBackend(args[i]);
        } else if (std.mem.eql(u8, flag, "--prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prefill_mode = try aminfer.qwen3.PrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--gpu-prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            gpu_prefill_mode = try aminfer.qwen3.GpuPrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--strict-live-ram")) {
            strict_live_ram = true;
        } else if (std.mem.eql(u8, flag, "--ane-predictor")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ane_predictor_path = args[i];
        } else if (std.mem.eql(u8, flag, "--no-ane-predictor")) {
            enable_ane_predictor = false;
        } else if (std.mem.eql(u8, flag, "--xlp")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            xlp_path = args[i];
        } else if (std.mem.eql(u8, flag, "--kv-retire-q8-after-chunks")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            kv_retire_q8_after_chunks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--sme2-controllers")) {
            use_sme2_controllers = true;
        } else if (std.mem.eql(u8, flag, "--no-spec-gate")) {
            enable_spec_gate = false;
        } else if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-') {
            for (flag[1..]) |ch| {
                switch (ch) {
                    'A' => enable_ane_predictor = false,
                    'E' => m6.loop_early_exit = true,
                    'e' => ignore_eos = true,
                    'h' => {},
                    'l' => m7.shutdown_peers = true,
                    'N' => m69.strict_nax = true,
                    'P' => enable_pruning = false,
                    'R' => m7.strict_tb5_rdma = true,
                    'S' => strict_live_ram = true,
                    'V' => verify_crcs = false,
                    else => return error.UnknownFlag,
                }
            }
        } else {
            return error.UnknownFlag;
        }
    }

    try resolveAnePolicyFlags(&enable_ane_predictor, &ane_policy, ane_policy_explicit);
    try validateDmtpFlagCombination(draft_mode, dmtp_amf_path, dmtp_config_path);
    return .{
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .config_path = config_path,
        .tokenizer_path = tokenizer_path,
        .prompt = prompt,
        .draft_amf_path = draft_amf_path,
        .draft_config_path = draft_config_path,
        .dmtp_amf_path = dmtp_amf_path,
        .dmtp_config_path = dmtp_config_path,
        .draft_mode = draft_mode,
        .placement = placement,
        .sme_router_mode = sme_router_mode,
        .pearl_mode = pearl_mode,
        .pearl_min_target_ms = pearl_min_target_ms,
        .ngram_nvme_path = ngram_nvme_path,
        .ngram_cache_pages = ngram_cache_pages,
        .max_tree_nodes = max_tree_nodes,
        .max_draft_depth = max_draft_depth,
        .branch_width = branch_width,
        .top_k = top_k,
        .enable_pruning = enable_pruning,
        .enable_spec_gate = enable_spec_gate,
        .temperature = temperature,
        .seed = seed,
        .max_tokens = max_tokens,
        .ignore_eos = ignore_eos,
        .verify_crcs = verify_crcs,
        .cold_experts_per_layer = cold_experts_per_layer,
        .heat_profile_path = heat_profile_path,
        .cold_slots = cold_slots,
        .cold_media_path = cold_media_path,
        .cold_expert_min_weight = cold_expert_min_weight,
        .wired_cap_mib = wired_cap_mib,
        .io_backend = io_backend,
        .prefill_mode = prefill_mode,
        .gpu_prefill_mode = gpu_prefill_mode,
        .strict_live_ram = strict_live_ram,
        .ane_predictor_path = ane_predictor_path,
        .enable_ane_predictor = enable_ane_predictor,
        .xlp_path = xlp_path,
        .ane_admit_ranks = ane_admit_ranks,
        .ane_admit_ranks_explicit = ane_admit_ranks_explicit,
        .ane_policy = ane_policy,
        .ane_policy_explicit = ane_policy_explicit,
        .kv_retire_q8_after_chunks = kv_retire_q8_after_chunks,
        .use_sme2_controllers = use_sme2_controllers,
        .m6 = m6,
        .m69 = m69,
        .m7 = m7,
        .m81 = m81,
        .loop_cd = loop_cd,
    };
}

fn runSpecDecodeGraph(
    allocator: std.mem.Allocator,
    cli: SpecDecodeCliArgs,
    cfg_bytes: []const u8,
    tok_bytes: []const u8,
    out: *Io.Writer,
) !void {
    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_bytes);
    defer gcfg.deinit(allocator);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    var rendered_prompt_bytes: ?[]u8 = null;
    defer if (rendered_prompt_bytes) |rb| allocator.free(rb);
    var prompt_starts_in_think: ?bool = null;
    var prompt_ids = if (cli.m81.reasoning_effort) |eff| blk: {
        const chat_tpl = try resolveChatTemplateForAmf(allocator, cli.amf_path, &tok);
        const res = try renderAndTokenizePromptWithTemplateAndBytesAlloc(allocator, &chat_tpl, &tok, cli.prompt, eff);
        rendered_prompt_bytes = res.bytes;
        prompt_starts_in_think = res.starts_in_think;
        break :blk res.ids;
    } else try tok.encodeAlloc(allocator, cli.prompt);
    defer allocator.free(prompt_ids);
    if (prompt_ids.len == 0) {
        allocator.free(prompt_ids);
        prompt_ids = try allocator.alloc(u32, 1);
        prompt_ids[0] = if (gcfg.bos_token_id < gcfg.vocab_size) gcfg.bos_token_id else 0;
    }

    var draft_cfg_opt: ?aminfer.draft.DraftConfig = null;
    var m82_draft = if (cli.dmtp_amf_path == null and cli.dmtp_config_path == null)
        try resolveM82DraftSpecAlloc(
            allocator,
            cli.draft_mode,
            cli.draft_amf_path,
            cli.draft_config_path,
            cli.config_path,
            cli.amf_path,
            &gcfg,
        )
    else
        null;
    defer if (m82_draft) |*d| d.deinit(allocator);

    var dmtp_draft = if (m82_draft == null)
        try resolveDmtpDraftSpecAlloc(
            allocator,
            cli.draft_mode,
            cli.draft_amf_path,
            cli.draft_config_path,
            cli.dmtp_amf_path,
            cli.dmtp_config_path,
            cli.m6.ple_dir,
            cli.config_path,
            cli.amf_path,
            &gcfg,
        )
    else
        null;
    defer if (dmtp_draft) |*dd| dd.deinit(allocator);

    var std_draft = if (m82_draft == null and dmtp_draft == null)
        try resolveStandardDraftSpecAlloc(
            allocator,
            cli.draft_mode,
            cli.draft_amf_path,
            cli.draft_config_path,
            cli.config_path,
            cli.amf_path,
            &gcfg,
        )
    else
        null;
    defer if (std_draft) |*sd| sd.deinit(allocator);

    const mode: aminfer.draft.DraftMode = if (m82_draft) |d|
        d.mode
    else if (dmtp_draft != null)
        .dmtp
    else if (std_draft) |sd| blk: {
        draft_cfg_opt = sd.config;
        break :blk sd.mode;
    } else cli.draft_mode orelse blk: {
        if (gcfg.axes.backbone_kind == .causal_enc_dec and (cli.draft_amf_path != null or cli.draft_config_path != null or hasSiblingDSparkAmf(cli.config_path, cli.amf_path, &gcfg))) {
            break :blk .dspark;
        }
        if (cli.draft_amf_path == null and gcfg.axes.loop_schedule.isRecurrent()) break :blk .self_recurrent;
        break :blk .l1_only;
    };

    var dspark_spec: ?ResolvedDSparkSpec = if (mode == .dspark)
        try resolveDSparkSpecAlloc(allocator, cli.draft_amf_path, cli.draft_config_path, cli.config_path, cli.amf_path, &gcfg)
    else
        null;
    defer if (dspark_spec) |*ds| ds.deinit(allocator);

    const resolved_std_draft_amf: ?[:0]const u8 = if (std_draft) |sd| sd.amf_path else cli.draft_amf_path;
    const needs_std_draft_head = (mode != .l1_only and mode != .self_recurrent and mode != .dspark and mode != .dflare and mode != .dfly2 and mode != .dmtp);
    if (needs_std_draft_head) {
        if (resolved_std_draft_amf == null or draft_cfg_opt == null) return error.MissingRequiredFlag;
        draft_cfg_opt.?.format = mode;
    }
    if (mode == .dmtp and dmtp_draft == null) return error.MissingRequiredFlag;

    var dflash_taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
    const explicit_dflash_taps: ?[]const u16 = if (m82_draft) |d|
        (if (d.mode == .dflare) parseExplicitDFlashTargetLayers(allocator, d.config_bytes, &dflash_taps_buf) else null)
    else if (dmtp_draft) |dd|
        parseExplicitDFlashTargetLayers(allocator, dd.dmtp_config_bytes, &dflash_taps_buf)
    else
        null;

    const ple_paths = try resolvePlePathsAlloc(allocator, &cli.m6, cli.config_path, cli.amf_path, &gcfg);
    defer freePlePaths(allocator, ple_paths);

    const needed_seq: u32 = @intCast(prompt_ids.len + cli.max_tokens + cli.max_tree_nodes + 32);
    const max_seq_len: u32 = @min(gcfg.max_position_embeddings, @max(@as(u32, 512), needed_seq));
    const target_tree_cap: u32 = @as(u32, cli.max_tree_nodes);
    const draft_tree_slots: u32 = @min(@as(u32, 64), @max(@as(u32, cli.max_tree_nodes), 32));
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const aux_ids: ?[3]u32 = if (dmtp_draft != null)
        null
    else if (draft_cfg_opt) |dc|
        dc.aux_layer_ids
    else if (dspark_spec) |ds|
        ds.aux_layer_ids
    else
        null;
    const enable_feature_taps = needs_std_draft_head or mode == .dmtp or (dspark_spec != null and dspark_spec.?.needs_taps);
    const enable_aux_taps = !(mode == .dmtp or (mode == .mtp and gcfg.is_qwen4_exp));
    const ext_draft_amf_path: ?[]const u8 = if (needs_std_draft_head)
        resolved_std_draft_amf
    else if (dspark_spec) |ds|
        ds.amf_path
    else if (mode == .dflare or mode == .dfly2)
        (if (m82_draft) |d| d.amf_path else cli.draft_amf_path)
    else
        null;
    const ext_wired_reserve_bytes: u64 = if (dmtp_draft) |dd|
        estimateCombinedDraftReserveBytes(dd.mtp_amf_path, dd.dmtp_amf_path)
    else
        estimateExternalDraftReserveBytes(ext_draft_amf_path);

    if (!cli.m7.hasPeers() and cli.m7.effectiveTransport() == .tb5_rdma) {
        _ = try aminfer.transport.selectTransport(.tb5_rdma);
    }
    const cluster_ctx: ?*ClusterCoordinatorCtx = if (cli.m7.hasPeers())
        try ClusterCoordinatorCtx.initAlloc(
            allocator,
            cli.amf_path,
            gcfg,
            cli.m7,
            @intCast(@min(@as(usize, 1024), @max(prompt_ids.len, @as(usize, target_tree_cap)))),
            budget_override,
            cli.verify_crcs,
        )
    else
        null;
    defer if (cluster_ctx) |cc| cc.deinit(allocator);

    var model = try aminfer.graph.GraphModel.loadFromFile(allocator, cli.amf_path, gcfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = target_tree_cap,
        .enable_feature_taps = enable_feature_taps,
        .enable_aux_taps = enable_aux_taps,
        .enable_dflare_taps = (mode == .dflare or mode == .dmtp),
        .aux_layer_ids = aux_ids,
        .dflare_target_layers = explicit_dflash_taps,
        .wired_budget_override = budget_override,
        .external_wired_reserve_bytes = ext_wired_reserve_bytes,
        .ple_paths = ple_paths,
        .loop_adapter_amf_path = cli.m6.loop_adapter_amf_path,
        .vision_amf_path = cli.m6.vision_sidecar_path,
        .vision_embed_cache_mib = cli.m6.vision_cache_mib,
        .max_loops_override = cli.m6.max_loops,
        .enable_loop_early_exit = cli.m6.loop_early_exit,
        .cold_slot_count = cli.cold_slots,
        .cold_media_path = cli.cold_media_path,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = cli.gpu_prefill_mode,
        .strict_live_ram = cli.strict_live_ram,
        .prefill_backend_mode = cli.m69.prefill_backend_mode,
        .strict_nax = cli.m69.strict_nax,
        .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
        .act_quant_policy = cli.m81.act_quant_policy,
        .use_sme2_controllers = cli.use_sme2_controllers,
        .enable_ane_predictor = cli.enable_ane_predictor,
        .xlp_path = cli.xlp_path,
        .ane_admit_ranks = cli.ane_admit_ranks,
        .ane_policy = cli.ane_policy,
        .cluster_coordinator = if (cluster_ctx) |cc| &cc.coordinator else null,
        .enable_g18_fusion = !cli.m6.no_g18_fusion,
        .verify_crcs = cli.verify_crcs,
    });
    defer model.deinit(allocator);
    applyM6GraphRuntimeFlags(&model, cli.m6);

    const lcd_cfg = loopCdConfigFromCli(cli.loop_cd, cli.m6.max_loops);
    try model.setLoopCdConfig(lcd_cfg);
    if (prompt_starts_in_think) |sit| {
        model.seedLoopCdStartInThink(sit);
    } else {
        model.seedLoopCdAssistantPrefixBytes(cli.prompt);
    }

    var draft_head_storage: aminfer.draft.DraftHead = undefined;
    var draft_head_ptr: ?*aminfer.draft.DraftHead = null;
    defer if (draft_head_ptr) |dh| dh.deinitForGraph(allocator, &model);
    if (needs_std_draft_head) {
        draft_head_storage = try aminfer.draft.DraftHead.loadFromFileForGraph(
            allocator,
            &model,
            resolved_std_draft_amf.?,
            draft_cfg_opt.?,
            .{
                .placement = cli.placement,
                .max_seq_len = max_seq_len,
                .max_tree_slots = draft_tree_slots,
                .verify_crcs = cli.verify_crcs,
            },
        );
        draft_head_ptr = &draft_head_storage;
    } else if (dmtp_draft) |dd| {
        draft_head_storage = try aminfer.draft.DraftHead.loadFromFileForGraph(
            allocator,
            &model,
            dd.mtp_amf_path,
            dd.mtp_config,
            .{
                .placement = cli.placement,
                .max_seq_len = max_seq_len,
                .max_tree_slots = draft_tree_slots,
                .verify_crcs = cli.verify_crcs,
            },
        );
        draft_head_ptr = &draft_head_storage;
    }

    var dspark_loaded: ?*aminfer.engine.LoadedDSparkProposer = null;
    defer if (dspark_loaded) |dp| dp.deinit(allocator);
    if (dspark_spec) |ds| {
        dspark_loaded = try aminfer.engine.LoadedDSparkProposer.loadFromFileWithOptions(
            allocator,
            &model,
            ds.amf_path,
            null,
            .{
                .verify_crcs = cli.verify_crcs,
                .cold_slot_pool_slots = if (cli.cold_slots > 0) cli.cold_slots else null,
                .cold_expert_min_weight = cli.cold_expert_min_weight,
            },
            budget_override,
        );
    }

    var dflare_loaded: ?*aminfer.engine.LoadedDFlareProposer = null;
    defer if (dflare_loaded) |df| df.deinit(allocator);
    if (mode == .dflare) {
        const d_path: [:0]const u8 = if (m82_draft) |d|
            (d.amf_path orelse return error.MissingRequiredFlag)
        else
            (cli.draft_amf_path orelse return error.MissingRequiredFlag);
        const d_cfg: ?[]const u8 = if (m82_draft) |d| d.config_bytes else null;
        dflare_loaded = try aminfer.engine.LoadedDFlareProposer.loadFromFile(
            allocator,
            &model,
            d_path,
            d_cfg,
            null,
            budget_override,
        );
    } else if (mode == .dmtp) {
        const dd = dmtp_draft.?;
        dflare_loaded = try aminfer.engine.LoadedDFlareProposer.loadFromFile(
            allocator,
            &model,
            dd.dmtp_amf_path,
            dd.dmtp_config_bytes,
            null,
            budget_override,
        );
    }

    var dfly2_loaded: ?*aminfer.engine.LoadedDFly2Proposer = null;
    defer if (dfly2_loaded) |df2| df2.deinit(allocator);
    if (mode == .dfly2) {
        const d_path: [:0]const u8 = if (m82_draft) |d|
            (d.amf_path orelse return error.MissingRequiredFlag)
        else
            (cli.draft_amf_path orelse return error.MissingRequiredFlag);
        const d_cfg: ?[]const u8 = if (m82_draft) |d| d.config_bytes else null;
        dfly2_loaded = try aminfer.engine.LoadedDFly2Proposer.loadFromFile(
            allocator,
            &model,
            d_path,
            d_cfg,
            null,
            null,
            budget_override,
        );
    }

    var ngram_tbl_storage: aminfer.ngram_nvme.NvmeNgramTable = undefined;
    var ngram_tbl_ptr: ?*aminfer.ngram_nvme.NvmeNgramTable = null;
    defer if (ngram_tbl_ptr) |nt| nt.deinit(allocator);
    if (cli.ngram_nvme_path) |ang_path| {
        const eff_ngram_pages = try scaleOptionalNgramCachePages(
            cli.ngram_cache_pages,
            budget_override,
            model.totalWiredBytes(),
            cli.strict_live_ram,
        );
        ngram_tbl_storage = try aminfer.ngram_nvme.NvmeNgramTable.open(allocator, ang_path, .{
            .cache_pages = eff_ngram_pages,
            .io_backend = cli.io_backend,
            .budget_override = budget_override,
        });
        ngram_tbl_ptr = &ngram_tbl_storage;
    }

    const eng_opts: aminfer.engine.SpecConfig = .{
        .mode = mode,
        .placement = cli.placement,
        .max_tree_nodes = cli.max_tree_nodes,
        .max_draft_depth = cli.max_draft_depth,
        .branch_width = cli.branch_width,
        .top_k_per_node = cli.top_k,
        .temperature = cli.temperature,
        .enable_pruning = cli.enable_pruning,
        .enable_spec_gate = cli.enable_spec_gate,
        .pearl_mode = cli.pearl_mode,
        .pearl_min_target_us = cli.pearl_min_target_ms * 1000.0,
        .ngram_table = ngram_tbl_ptr,
        .loop_cd = lcd_cfg,
    };
    var eng = if (dspark_loaded) |dp|
        try aminfer.engine.SpecEngine.initWithDSpark(allocator, &model, &dp.proposer, eng_opts)
    else if (mode == .dmtp)
        try aminfer.engine.SpecEngine.initWithDmtp(allocator, &model, draft_head_ptr.?, dflare_loaded.?.proposer(), eng_opts)
    else if (dflare_loaded) |df|
        try aminfer.engine.SpecEngine.initWithDFlare(allocator, &model, df.proposer(), eng_opts)
    else if (dfly2_loaded) |df2|
        try aminfer.engine.SpecEngine.initWithDFly2(allocator, &model, df2.proposer(), eng_opts)
    else
        try aminfer.engine.SpecEngine.initWithGraph(allocator, &model, draft_head_ptr, eng_opts);
    defer eng.deinit(allocator);

    try eng.setLoopCdConfig(lcd_cfg);
    if (lcd_cfg.enabled) {
        eng.setConstraints(.{
            .token_bytes_fn = tokenBytesForSpecLoopCd,
            .token_bytes_ctx = &tok,
            .sampling = .{ .temperature = cli.temperature },
        });
    }
    if (prompt_starts_in_think) |sit| {
        eng.seedLoopCdStartInThink(sit);
    } else {
        eng.seedLoopCdAssistantPrefixBytes(cli.prompt);
    }

    const generated = try allocator.alloc(u32, cli.max_tokens);
    defer allocator.free(generated);
    var gen_count: usize = 0;
    var round_buf: [aminfer.engine.MAX_TREE_NODES]u32 = undefined;

    var req_rng: ?aminfer.rng.RequestRng = if (cli.temperature > 0.0)
        try aminfer.rng.RequestRng.init(cli.seed)
    else
        null;
    const rng_opt: ?std.Random = if (req_rng != null) req_rng.?.random() else null;

    const prefill_t0 = try aminfer.vmstat.nowNs();
    const first_tok = try eng.prefill(prompt_ids, rng_opt);
    const prefill_t1 = try aminfer.vmstat.nowNs();

    model.resetColdTelemetry();
    model.resetPleStats();
    model.resetDecodePhaseTimings();
    model.resetLoopIsolationStats();

    var decode_ns: u64 = 0;
    var timed_decode_tokens: u64 = 0;
    var decode_heap_delta: aminfer.vmstat.HeapDelta = std.mem.zeroes(aminfer.vmstat.HeapDelta);
    var decode_vm_before = try aminfer.vmstat.Snapshot.capture();
    var decode_vm_after = decode_vm_before;

    if (cli.max_tokens > 0) {
        generated[0] = first_tok;
        gen_count = 1;
        const first_is_eos = (!cli.ignore_eos and first_tok == gcfg.eos_token_id);
        if (!first_is_eos and gen_count < cli.max_tokens) {
            decode_vm_before = try aminfer.vmstat.Snapshot.capture();
            const dec_t0 = try aminfer.vmstat.nowNs();
            while (gen_count < cli.max_tokens) {
                const rem = cli.max_tokens - gen_count;
                const cap = @min(rem, round_buf.len);
                const rs = try eng.stepRound(rng_opt, round_buf[0..cap]);
                var hit_eos = false;
                for (round_buf[0..rs.emitted_count]) |tid| {
                    generated[gen_count] = tid;
                    gen_count += 1;
                    timed_decode_tokens += 1;
                    if (!cli.ignore_eos and tid == gcfg.eos_token_id) {
                        hit_eos = true;
                        break;
                    }
                    if (gen_count >= cli.max_tokens) break;
                }
                if (hit_eos) break;
            }
            const dec_t1 = try aminfer.vmstat.nowNs();
            decode_vm_after = try aminfer.vmstat.Snapshot.capture();
            decode_ns = dec_t1 - dec_t0;
            decode_heap_delta = aminfer.vmstat.heapDelta(decode_vm_before, decode_vm_after);
        }
    }

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    try aminfer.vmstat.checkNoSwap(decode_vm_before, vm_after);

    const decoded_text = try tok.decodeAlloc(allocator, generated[0..gen_count]);
    defer allocator.free(decoded_text);

    const prefill_ms = @as(f64, @floatFromInt(prefill_t1 - prefill_t0)) / 1_000_000.0;
    const decode_ms_per_tok: f64 = if (timed_decode_tokens > 0)
        (@as(f64, @floatFromInt(decode_ns)) / @as(f64, @floatFromInt(timed_decode_tokens))) / 1_000_000.0
    else
        prefill_ms;
    const decode_tok_per_s: f64 = if (decode_ms_per_tok > 0.0) 1000.0 / decode_ms_per_tok else 0.0;
    const spec_seed_used: u64 = if (req_rng) |rr| rr.seed_used else (cli.seed orelse 0);
    const spec_seed_source: []const u8 = if (req_rng) |rr| rr.seedSourceName() else "greedy";

    try out.print(
        \\spec.arch                        graph ({s}, {s}, {s}, loop={s} R={d})
        \\spec.mode                        {s}
        \\spec.placement                   {s} (requested={s})
        \\
    , .{
        gcfg.axes.attentionSummaryLabel(),
        gcfg.axes.ffn_kind.label(),
        gcfg.axes.residual_kind.label(),
        gcfg.axes.loop_schedule.mode.label(),
        model.effective_max_loops,
        mode.label(),
        eng.effectivePlacement().label(),
        cli.placement.label(),
    });
    if (draft_head_ptr) |dh| {
        if (dh.placement_gate_sme2_us > 0.0 or dh.placement_gate_gpu_us > 0.0) {
            try out.print(
                \\spec.placement_gate_sme2_us      {d:.1}
                \\spec.placement_gate_gpu_us       {d:.1}
                \\spec.sme2_proj_bytes             {d}
                \\
            , .{ dh.placement_gate_sme2_us, dh.placement_gate_gpu_us, dh.sme2_proj_bytes });
        }
    }
    try out.print(
        \\spec.temperature                 {d:.2}
        \\spec.seed_used                   {d}
        \\spec.seed_source                 {s}
        \\spec.layers                      {d}
        \\spec.wired_mib                   {d}
        \\spec.prompt_tokens               {d}
        \\spec.generated_tokens            {d}
        \\spec.rounds                      {d}
        \\spec.mean_accept_len             {d:.3}
        \\spec.self_recurrent_draft_steps  {d}
        \\spec.spec_gate                   {s}
        \\spec.spec_gate_bypasses          {d}
        \\spec.spec_gate_bypassed_tokens   {d}
        \\spec.spec_gate_reprobes          {d}
        \\spec.spec_gate_bypass_active     {s}
        \\spec.prefill_ms                  {d:.3}
        \\spec.decode_ms_per_tok           {d:.3}
        \\spec.decode_tok_per_s            {d:.2}
        \\spec.malloc_blocks_delta         {d}
        \\spec.malloc_bytes_delta          {d}
        \\spec.swapouts_delta              {d}
        \\
    , .{
        cli.temperature,
        spec_seed_used,
        spec_seed_source,
        gcfg.num_hidden_layers,
        eng.totalWiredBytes() >> 20,
        prompt_ids.len,
        gen_count,
        eng.stats.rounds,
        eng.stats.meanAcceptanceLength(),
        eng.stats.self_recurrent_draft_steps,
        if (cli.enable_spec_gate) "on" else "off",
        eng.stats.spec_gate_bypasses,
        eng.stats.spec_gate_bypassed_tokens,
        eng.stats.spec_gate_reprobes,
        if (eng.stats.spec_gate_bypass_active) "yes" else "no",
        prefill_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        decode_heap_delta.blocks_in_use,
        decode_heap_delta.size_in_use,
        aminfer.vmstat.Snapshot.swapoutDelta(decode_vm_before, vm_after),
    });
    try writeLoopIsolationStats("spec", model.loopIsolationStats(), out);
    if (cli.loop_cd.enabled or (cli.m6.max_loops orelse 0) > 0) {
        try out.print(
            \\spec.loop_cd_active              {d}
            \\spec.loop_cd_skipped_thinking    {d}
            \\
        , .{
            eng.stats.loop_cd_active_rows,
            eng.stats.loop_cd_skipped_thinking_rows,
        });
    }
    if (gcfg.axes.backbone_kind == .causal_enc_dec or cluster_ctx != null) {
        const m7_stats = model.m7Stats();
        try out.print(
            \\spec.m7.enc_prefill_dispatches   {d}
            \\spec.m7.enc_decode_dispatches    {d}
            \\spec.m7.dec_decode_dispatches    {d}
            \\
        , .{
            m7_stats.encoder_layer_dispatches_prefill,
            m7_stats.encoder_layer_dispatches_decode,
            m7_stats.decoder_layer_dispatches_decode,
        });
    }
    if (eng.stats.dflare_rounds > 0 or eng.stats.dfly2_rounds > 0) {
        try out.print(
            \\spec.dflare_rounds               {d}
            \\spec.dflare_core3_batches        {d}
            \\spec.dfly2_rounds                {d}
            \\spec.dfly2_early_stops           {d}
            \\spec.dfly2_total_drafted_steps   {d}
            \\
        , .{
            eng.stats.dflare_rounds,
            eng.stats.dflare_core3_batches,
            eng.stats.dfly2_rounds,
            eng.stats.dfly2_early_stops,
            eng.stats.dfly2_total_drafted_steps,
        });
    }
    if (mode == .dmtp) {
        try out.print(
            \\spec.dmtp_rounds                 {d}
            \\spec.dmtp_inserted_nodes         {d}
            \\spec.dmtp_t1_accepts             {d}
            \\
        , .{
            eng.stats.dmtp_rounds,
            eng.stats.dmtp_inserted_nodes,
            eng.stats.dmtp_t1_accepts,
        });
    }
    if (model.m82Stats()) |ms| {
        try out.print(
            \\spec.m82.family                  {s}
            \\spec.m82.sme2_ctrl_calls         {d}
            \\spec.m82.gpu_ctrl_calls          {d}
            \\spec.m82.mid_pass_flushes        {d}
            \\spec.m82.indirect_moe            {d}
            \\spec.m82.grouped_moe             {d}
            \\spec.m82.index_full_dispatches   {d}
            \\spec.m82.index_shared_reuses     {d}
            \\spec.m82.cold_expert_fetches     {d}
            \\spec.m82.cold_expert_hits        {d}
            \\spec.m82.session_promotions      {d}
            \\spec.m82.promoted_hits           {d}
            \\spec.m82.probation_evictions     {d}
            \\spec.m82.cold_skipped_min_w      {d}
            \\
        , .{
            gcfg.m82_family.label(),
            ms.inkling2_sme2_ctrl_calls,
            ms.inkling2_gpu_ctrl_calls,
            ms.mid_pass_flushes,
            ms.inkling2_indirect_moe_dispatches,
            ms.inkling2_grouped_moe_dispatches,
            ms.hy4_index_full_dispatches,
            ms.hy4_index_shared_reuses,
            ms.cold_expert_fetches,
            ms.cold_expert_cache_hits,
            ms.session_promotions,
            ms.promoted_hits,
            ms.probation_evictions,
            ms.cold_skipped_min_weight,
        });
    }
    if (model.pleStats()) |ps| {
        try out.print(
            \\spec.ple_nvme_reads              {d}
            \\spec.ple_cache_hits              {d}
            \\
        , .{ ps.nvme_reads, ps.cache_hits });
    }
    if (model.coldExpertStats()) |cs| {
        try writeColdExpertStats("spec", cs, out);
    }
    try writeDecodePhaseTimings("spec", model.decodePhaseTimings(), out);
    try writeLoadPhaseTimings("spec", model.loadTimings(), out);
    if (model.kvRetireEnabled()) {
        try writeRetiredKvStats(
            "spec",
            model.retiredKvChunks(),
            model.kvRetireEvents(),
            model.activeKvWiredBytes(),
            model.retiredKvWiredBytes(),
            out,
        );
    }
    try out.writeAll("spec.token_ids                   [");
    for (generated[0..gen_count], 0..) |tid, idx| {
        if (idx > 0) try out.writeAll(", ");
        try out.print("{d}", .{tid});
    }
    try out.print("]\nspec.text                        {s}\n", .{decoded_text});
}

fn runSpecDecode(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseSpecDecodeArgs(raw_args);

    var meta = try resolveConfigAndTokenizerAlloc(allocator, cli.amf_path, cli.config_path, cli.tokenizer_path);
    defer meta.deinit(allocator);
    const cfg_bytes = meta.config.bytes;
    const tok_bytes = meta.tokenizer.bytes;

    const eff_draft_mode = cli.draft_mode orelse
        (if (cli.dmtp_amf_path != null or cli.dmtp_config_path != null) aminfer.draft.DraftMode.dmtp else null);
    if (shouldUseGraphModel(cfg_bytes, cli.m6, cli.m7, eff_draft_mode)) {
        return runSpecDecodeGraph(allocator, cli, cfg_bytes, tok_bytes, out);
    }
    try validateNonGraphAneFlags(cli.ane_admit_ranks_explicit, cli.ane_policy_explicit);
    const cfg = try aminfer.qwen3.ModelConfig.fromJson(allocator, cfg_bytes);

    const heat_bytes: ?[]u8 = if (cli.heat_profile_path) |hp|
        try readFileAllocPosix(allocator, hp, 16 * 1024 * 1024)
    else
        null;
    defer if (heat_bytes) |hb| allocator.free(hb);

    var draft_cfg_opt: ?aminfer.draft.DraftConfig = null;
    var small_draft_cfg_opt: ?aminfer.qwen3.ModelConfig = null;
    var mode: aminfer.draft.DraftMode = cli.draft_mode orelse .l1_only;

    if (cli.draft_config_path) |dc_path| {
        const dcfg_bytes = try readFileAllocPosix(allocator, dc_path, 4 * 1024 * 1024);
        defer allocator.free(dcfg_bytes);
        if (cli.draft_mode == .small_draft) {
            small_draft_cfg_opt = try aminfer.qwen3.ModelConfig.fromJson(allocator, dcfg_bytes);
            mode = .small_draft;
        } else if (cli.draft_mode == null) {
            if (aminfer.draft.DraftConfig.fromJson(allocator, dcfg_bytes)) |dc| {
                draft_cfg_opt = dc;
                mode = dc.format;
            } else |err| switch (err) {
                error.UnsupportedFormat => {
                    small_draft_cfg_opt = try aminfer.qwen3.ModelConfig.fromJson(allocator, dcfg_bytes);
                    mode = .small_draft;
                },
                else => return err,
            }
        } else {
            draft_cfg_opt = try aminfer.draft.DraftConfig.fromJson(allocator, dcfg_bytes);
            draft_cfg_opt.?.format = mode;
        }
    }

    if (mode == .small_draft) {
        if (cli.draft_amf_path == null or small_draft_cfg_opt == null) return error.MissingRequiredFlag;
    } else if (mode != .l1_only) {
        if (cli.draft_amf_path == null or draft_cfg_opt == null) return error.MissingRequiredFlag;
        draft_cfg_opt.?.format = mode;
    }

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    var prompt_ids = if (cli.m81.reasoning_effort) |eff| blk: {
        const chat_tpl = try resolveChatTemplateForAmf(allocator, cli.amf_path, &tok);
        break :blk try renderAndTokenizePromptWithTemplateAlloc(allocator, &chat_tpl, &tok, cli.prompt, eff);
    } else try tok.encodeAlloc(allocator, cli.prompt);
    defer allocator.free(prompt_ids);
    if (prompt_ids.len == 0) {
        allocator.free(prompt_ids);
        prompt_ids = try allocator.alloc(u32, 1);
        prompt_ids[0] = cfg.bos_token_id orelse 0;
    }

    const needed_seq: u32 = @intCast(prompt_ids.len + cli.max_tokens + 64);
    const max_seq_len: u32 = @min(cfg.max_position_embeddings, @max(@as(u32, 512), needed_seq));
    const target_tree_cap: u32 = @as(u32, cli.max_tree_nodes);
    const draft_tree_slots: u32 = @min(@as(u32, 64), @max(@as(u32, cli.max_tree_nodes), 32));

    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const aux_ids: ?[3]u32 = if (draft_cfg_opt) |dc| dc.aux_layer_ids else null;
    const needs_taps = (mode != .l1_only and mode != .small_draft);
    var model = try aminfer.qwen3.Qwen3Model.loadFromFile(allocator, cli.amf_path, cfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = target_tree_cap,
        .enable_feature_taps = needs_taps,
        .aux_layer_ids = aux_ids,
        .verify_crcs = cli.verify_crcs,
        .budget_override = budget_override,
        .cold_experts_per_layer = cli.cold_experts_per_layer,
        .heat_profile_json = heat_bytes,
        .cold_slot_count = cli.cold_slots,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .enable_ane_predictor = cli.enable_ane_predictor,
        .ane_predictor_path = cli.ane_predictor_path,
        .prefill_mode = cli.prefill_mode,
        .enable_hybrid_prefill = (cli.prefill_mode == .hybrid),
        .sme_router_mode = cli.sme_router_mode,
        .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = cli.gpu_prefill_mode,
        .strict_live_ram = cli.strict_live_ram,
        .prefill_backend_mode = cli.m69.prefill_backend_mode,
        .strict_nax = cli.m69.strict_nax,
        .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
        .act_quant_policy = cli.m81.act_quant_policy,
    });
    defer model.deinit(allocator);

    var draft_head_storage: aminfer.draft.DraftHead = undefined;
    var draft_head_ptr: ?*aminfer.draft.DraftHead = null;
    defer if (draft_head_ptr) |dh| dh.deinit(allocator, &model);

    var small_draft_storage: aminfer.draft.SmallDraftModel = undefined;
    var small_draft_ptr: ?*aminfer.draft.SmallDraftModel = null;
    defer if (small_draft_ptr) |sd| sd.deinit(allocator);

    var ngram_tbl_storage: aminfer.ngram_nvme.NvmeNgramTable = undefined;
    var ngram_tbl_ptr: ?*aminfer.ngram_nvme.NvmeNgramTable = null;
    defer if (ngram_tbl_ptr) |nt| nt.deinit(allocator);
    if (cli.ngram_nvme_path) |ang_path| {
        const eff_ngram_pages = try scaleOptionalNgramCachePages(
            cli.ngram_cache_pages,
            budget_override,
            model.totalWiredBytes(),
            cli.strict_live_ram,
        );
        ngram_tbl_storage = try aminfer.ngram_nvme.NvmeNgramTable.open(allocator, ang_path, .{
            .cache_pages = eff_ngram_pages,
            .io_backend = cli.io_backend,
            .budget_override = budget_override,
        });
        ngram_tbl_ptr = &ngram_tbl_storage;
    }

    if (mode == .small_draft) {
        small_draft_storage = try aminfer.draft.SmallDraftModel.loadFromFile(
            allocator,
            &model,
            cli.draft_amf_path.?,
            small_draft_cfg_opt.?,
            .{
                .placement = cli.placement,
                .max_seq_len = max_seq_len,
                .max_tree_slots = draft_tree_slots,
                .verify_crcs = cli.verify_crcs,
                .own_compute_queue = (cli.pearl_mode != .off),
            },
        );
        small_draft_ptr = &small_draft_storage;
    } else if (mode != .l1_only) {
        draft_head_storage = try aminfer.draft.DraftHead.loadFromFile(
            allocator,
            &model,
            cli.draft_amf_path.?,
            draft_cfg_opt.?,
            .{
                .placement = cli.placement,
                .max_seq_len = max_seq_len,
                .max_tree_slots = draft_tree_slots,
                .verify_crcs = cli.verify_crcs,
            },
        );
        draft_head_ptr = &draft_head_storage;
    }

    const spec_cfg: aminfer.engine.SpecConfig = .{
        .mode = mode,
        .placement = cli.placement,
        .max_tree_nodes = cli.max_tree_nodes,
        .max_draft_depth = cli.max_draft_depth,
        .branch_width = cli.branch_width,
        .top_k_per_node = cli.top_k,
        .temperature = cli.temperature,
        .enable_pruning = cli.enable_pruning,
        .enable_spec_gate = cli.enable_spec_gate,
        .pearl_mode = cli.pearl_mode,
        .pearl_min_target_us = cli.pearl_min_target_ms * 1000.0,
        .ngram_table = ngram_tbl_ptr,
    };
    var eng = if (small_draft_ptr) |sd|
        try aminfer.engine.SpecEngine.initWithSmallDraft(allocator, &model, sd, spec_cfg)
    else
        try aminfer.engine.SpecEngine.init(allocator, &model, draft_head_ptr, spec_cfg);
    defer eng.deinit(allocator);

    const generated = try allocator.alloc(u32, cli.max_tokens);
    defer allocator.free(generated);
    var gen_count: usize = 0;
    var round_buf: [aminfer.engine.MAX_TREE_NODES]u32 = undefined;

    // Two-tier per-request sampling RNG (D11): hardware Secure Enclave TRNG via
    // `getentropy(2)` when `T > 0` and `--seed` is omitted; deterministic replay when provided.
    var req_rng: ?aminfer.rng.RequestRng = if (cli.temperature > 0.0)
        try aminfer.rng.RequestRng.init(cli.seed)
    else
        null;
    const rng_opt: ?std.Random = if (req_rng != null) req_rng.?.random() else null;

    const vm_before = try aminfer.vmstat.Snapshot.capture();
    const prefill_t0 = try aminfer.vmstat.nowNs();
    const first_tok = try eng.prefill(prompt_ids, rng_opt);
    const prefill_t1 = try aminfer.vmstat.nowNs();

    var decode_ns: u64 = 0;
    var timed_decode_tokens: u64 = 0;
    var decode_heap_delta: aminfer.vmstat.HeapDelta = std.mem.zeroes(aminfer.vmstat.HeapDelta);
    var decode_vm_before = try aminfer.vmstat.Snapshot.capture();
    var decode_vm_after = decode_vm_before;

    if (cli.max_tokens > 0) {
        generated[0] = first_tok;
        gen_count = 1;
        const first_is_eos = (!cli.ignore_eos and cfg.eos_token_id != null and first_tok == cfg.eos_token_id.?);
        if (!first_is_eos and gen_count < cli.max_tokens) {
            model.resetColdTelemetry();
            decode_vm_before = try aminfer.vmstat.Snapshot.capture();
            const dec_t0 = try aminfer.vmstat.nowNs();

            while (gen_count < cli.max_tokens) {
                const rem = cli.max_tokens - gen_count;
                const cap = @min(rem, round_buf.len);
                const rs = try eng.stepRound(rng_opt, round_buf[0..cap]);
                var hit_eos = false;
                for (round_buf[0..rs.emitted_count]) |tid| {
                    generated[gen_count] = tid;
                    gen_count += 1;
                    timed_decode_tokens += 1;
                    if (!cli.ignore_eos and cfg.eos_token_id != null and tid == cfg.eos_token_id.?) {
                        hit_eos = true;
                        break;
                    }
                    if (gen_count >= cli.max_tokens) break;
                }
                if (hit_eos) break;
            }

            const dec_t1 = try aminfer.vmstat.nowNs();
            decode_vm_after = try aminfer.vmstat.Snapshot.capture();
            decode_ns = dec_t1 - dec_t0;
            decode_heap_delta = aminfer.vmstat.heapDelta(decode_vm_before, decode_vm_after);
        }
    }

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    try aminfer.vmstat.checkNoSwap(decode_vm_before, vm_after);

    const decoded_text = try tok.decodeAlloc(allocator, generated[0..gen_count]);
    defer allocator.free(decoded_text);

    const prefill_ms = @as(f64, @floatFromInt(prefill_t1 - prefill_t0)) / 1_000_000.0;
    const decode_ms_per_tok: f64 = if (timed_decode_tokens > 0)
        (@as(f64, @floatFromInt(decode_ns)) / @as(f64, @floatFromInt(timed_decode_tokens))) / 1_000_000.0
    else
        prefill_ms;
    const decode_tok_per_s: f64 = if (decode_ms_per_tok > 0.0) 1000.0 / decode_ms_per_tok else 0.0;
    const rounds_f: f64 = if (eng.stats.rounds > 0) @floatFromInt(eng.stats.rounds) else 1.0;
    const bytes_per_acc: f64 = eng.stats.bytesPerAcceptedToken();
    const effective_gbs: f64 = if (decode_ns > 0)
        @as(f64, @floatFromInt(eng.stats.total_bytes_moved)) / @as(f64, @floatFromInt(decode_ns))
    else
        0.0;

    try out.print(
        \\spec.arch                        {s} ({s})
        \\spec.mode                        {s}
        \\spec.placement                   {s} (requested={s})
        \\
    , .{
        cfg.arch.label(),
        cfg.precisionLabel(),
        mode.label(),
        eng.effectivePlacement().label(),
        cli.placement.label(),
    });
    if (small_draft_ptr) |sd| {
        if (sd.placement_gate_ane_us > 0.0 or sd.placement_gate_gpu_us > 0.0) {
            try out.print(
                \\spec.placement_gate_ane_us       {d:.1}
                \\spec.placement_gate_gpu_us       {d:.1}
                \\
            , .{ sd.placement_gate_ane_us, sd.placement_gate_gpu_us });
        }
    } else if (draft_head_ptr) |dh| {
        if (dh.placement_gate_ane_us > 0.0 or dh.placement_gate_sme2_us > 0.0 or dh.placement_gate_gpu_us > 0.0) {
            if (dh.placement_gate_ane_us > 0.0) {
                try out.print("spec.placement_gate_ane_us       {d:.1}\n", .{dh.placement_gate_ane_us});
            }
            if (dh.placement_gate_sme2_us > 0.0) {
                try out.print(
                    \\spec.placement_gate_sme2_us      {d:.1}
                    \\spec.sme2_proj_bytes             {d}
                    \\
                , .{ dh.placement_gate_sme2_us, dh.sme2_proj_bytes });
            }
            if (dh.placement_gate_gpu_us > 0.0) {
                try out.print("spec.placement_gate_gpu_us       {d:.1}\n", .{dh.placement_gate_gpu_us});
            }
        }
    }

    if (cfg.arch == .qwen3_moe) {
        const rcal = eng.routerPredCalibration();
        try out.print(
            \\spec.router_pred_backend         {s} (requested={s})
            \\spec.router_pred_cal             sme2_us={d:.1} gpu_us={d:.1} bank_kib={d:.1}
            \\
        , .{
            rcal.backend.label(),
            cli.sme_router_mode.label(),
            rcal.sme2_us,
            rcal.gpu_us,
            @as(f64, @floatFromInt(rcal.bank_bytes)) / 1024.0,
        });
    }

    const spec_seed_used: u64 = if (req_rng) |rr| rr.seed_used else (cli.seed orelse 0);
    const spec_seed_source: []const u8 = if (req_rng) |rr| rr.seedSourceName() else "greedy";

    try out.print(
        \\spec.pruning                     {s} (cap={d}, depth={d}, width={d})
        \\spec.temperature                 {d:.2}
        \\spec.seed_used                   {d}
        \\spec.seed_source                 {s}
        \\spec.layers                      {d}
        \\spec.shards                      {d}
        \\spec.wired_mib                   {d}
        \\spec.prompt_tokens               {d}
        \\spec.generated_tokens            {d}
        \\spec.rounds                      {d}
        \\spec.mean_accept_len             {d:.3}
        \\spec.accept_hist                 [
    , .{
        if (cli.enable_pruning) "enabled" else "disabled",
        cli.max_tree_nodes,
        cli.max_draft_depth,
        cli.branch_width,
        cli.temperature,
        spec_seed_used,
        spec_seed_source,
        cfg.num_hidden_layers,
        model.shardCount(),
        eng.totalWiredBytes() >> 20,
        prompt_ids.len,
        gen_count,
        eng.stats.rounds,
        eng.stats.meanAcceptanceLength(),
    });

    var first_hist = true;
    for (1..eng.stats.accept_hist.len) |k| {
        const cnt = eng.stats.accept_hist[k];
        if (cnt > 0) {
            if (!first_hist) try out.writeAll(", ");
            try out.print("{d}:{d}", .{ k, cnt });
            first_hist = false;
        }
    }
    try out.print(
        \\]
        \\spec.drafted_nodes_per_round     {d:.2}
        \\spec.verified_nodes_per_round    {d:.2}
        \\spec.l1_seed_rounds              {d}
        \\spec.spec_gate                   {s}
        \\spec.spec_gate_bypasses          {d}
        \\spec.spec_gate_bypassed_tokens   {d}
        \\spec.spec_gate_reprobes          {d}
        \\spec.spec_gate_bypass_active     {s}
        \\spec.unique_experts_per_layer    {d:.2}
        \\spec.prefill_ms                  {d:.3}
        \\spec.decode_ms_per_tok           {d:.3}
        \\spec.decode_tok_per_s            {d:.2}
        \\spec.draft_ms_per_round          {d:.3}
        \\spec.prune_ms_per_round          {d:.3}
        \\spec.verify_ms_per_round         {d:.3}
        \\spec.commit_sync_ms_per_round    {d:.3}
        \\spec.bytes_per_accepted_tok      {d:.0}
        \\spec.effective_gbs               {d:.2}
        \\spec.malloc_blocks_delta         {d}
        \\spec.malloc_bytes_delta          {d}
        \\spec.prefill_swapouts_delta      {d}
        \\spec.swapouts_delta              {d}
        \\
    , .{
        eng.stats.meanDraftedNodes(),
        eng.stats.meanVerifiedNodes(),
        eng.stats.l1_seed_rounds,
        if (cli.enable_spec_gate) "on" else "off",
        eng.stats.spec_gate_bypasses,
        eng.stats.spec_gate_bypassed_tokens,
        eng.stats.spec_gate_reprobes,
        if (eng.stats.spec_gate_bypass_active) "yes" else "no",
        eng.stats.meanUniqueExpertsPerLayer(),
        prefill_ms,
        decode_ms_per_tok,
        decode_tok_per_s,
        (@as(f64, @floatFromInt(eng.stats.draft_ns)) / rounds_f) / 1_000_000.0,
        (@as(f64, @floatFromInt(eng.stats.prune_ns)) / rounds_f) / 1_000_000.0,
        (@as(f64, @floatFromInt(eng.stats.verify_ns)) / rounds_f) / 1_000_000.0,
        (@as(f64, @floatFromInt(eng.stats.commit_sync_ns)) / rounds_f) / 1_000_000.0,
        bytes_per_acc,
        effective_gbs,
        decode_heap_delta.blocks_in_use,
        decode_heap_delta.size_in_use,
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, decode_vm_before),
        aminfer.vmstat.Snapshot.swapoutDelta(decode_vm_before, vm_after),
    });
    if (model.isHeterogeneousMoe()) {
        try out.writeAll("spec.hetero_moe                  yes\n");
    }
    if (model.kvRetireEnabled()) {
        try writeRetiredKvStats(
            "spec",
            model.retiredKvChunks(),
            model.kvRetireEvents(),
            model.activeKvWiredBytes(),
            model.retiredKvWiredBytes(),
            out,
        );
    }
    if (ngram_tbl_ptr) |nt| {
        try out.print(
            \\spec.ngram_nvme                  on (buckets={d}, entries={d}, wired_kib={d})
            \\spec.ngram_queries               {d}
            \\spec.ngram_hits                  {d}
            \\spec.ngram_seed_hits             {d}
            \\spec.ngram_cache_hits            {d}
            \\spec.ngram_nvme_reads            {d}
            \\spec.ngram_mean_query_us         {d:.2}
            \\
        , .{
            nt.header.num_buckets,
            nt.header.total_entries,
            nt.totalWiredBytes() >> 10,
            eng.stats.ngram_queries,
            eng.stats.ngram_hits,
            eng.stats.ngram_seed_hits,
            eng.stats.ngram_cache_hits,
            eng.stats.ngram_nvme_reads,
            nt.stats.meanQueryUs(),
        });
    }
    if (mode == .small_draft or eng.stats.pearl_enabled or eng.stats.pearl_rounds > 0) {
        try out.print(
            \\spec.pearl_mode                  {s} (enabled={s}, own_queue={s})
            \\spec.pearl_rounds                {d}
            \\spec.pearl_hits                  {d}
            \\spec.pearl_partial_prefix_hits   {d}
            \\spec.pearl_rollbacks             {d}
            \\spec.pearl_saved_ms              {d:.3}
            \\spec.pearl_worker_ms             {d:.3}
            \\
        , .{
            cli.pearl_mode.label(),
            if (eng.stats.pearl_enabled) "yes" else "no",
            if (small_draft_ptr) |sd| (if (sd.hasOwnComputeQueue()) "yes" else "no") else "no",
            eng.stats.pearl_rounds,
            eng.stats.pearl_hits,
            eng.stats.pearl_partial_prefix_hits,
            eng.stats.pearl_rollbacks,
            @as(f64, @floatFromInt(eng.stats.pearl_saved_ns)) / 1_000_000.0,
            @as(f64, @floatFromInt(eng.stats.pearl_worker_ns)) / 1_000_000.0,
        });
    }
    if (model.coldStats()) |cs| {
        try writeColdExpertStats("spec", cs, out);
    }
    try out.writeAll("spec.token_ids                   [");
    for (generated[0..gen_count], 0..) |tid, idx| {
        if (idx > 0) try out.writeAll(", ");
        try out.print("{d}", .{tid});
    }
    try out.print("]\nspec.text                        {s}\n", .{decoded_text});
}

// ---------------------------------------------------------------------------
// C7 + C8 Zero-Allocation kqueue HTTP/SSE Inference Server (`aminfer serve`)
// ---------------------------------------------------------------------------

var g_active_serve_ptr: std.atomic.Value(usize) = .init(0);

fn handleServeShutdownSignal(_: std.c.SIG) callconv(.c) void {
    const ptr_val = g_active_serve_ptr.load(.acquire);
    if (ptr_val != 0) {
        const srv: *aminfer.server.Server = @ptrFromInt(ptr_val);
        srv.stop_requested.store(true, .seq_cst);
    }
}

const ServeCliArgs = struct {
    amf_path: [:0]const u8,
    config_path: ?[:0]const u8 = null,
    tokenizer_path: ?[:0]const u8 = null,
    host: []const u8 = "127.0.0.1",
    port: u16 = 8080,
    api_key: ?[]const u8 = null,
    allow_public_no_auth: bool = false,
    allow_any_host: bool = false,
    log_level: aminfer.server.LogLevel = .info,
    cors_allow_origin: ?[]const u8 = null,
    max_media_bytes: usize = aminfer.server.DEFAULT_MAX_MEDIA_BYTES,
    max_request_bytes: ?usize = null,
    max_prompt_bytes: ?usize = null,
    unix_socket_path: ?[]const u8 = null,
    tls_cert_path: ?[:0]const u8 = null,
    tls_key_path: ?[:0]const u8 = null,
    tls_key_passphrase: ?[]const u8 = null,
    tls_passphrase_env: ?[]const u8 = null,
    lora_specs: [aminfer.lora.MAX_ADAPTERS]LoraSpecArg = undefined,
    lora_spec_count: usize = 0,
    disk_prefix_cache_dir: ?[]const u8 = null,
    model_id: ?[]const u8 = null,
    max_seq_len: u32 = 4096,
    max_conns: usize = aminfer.server.DEFAULT_MAX_CONNS,
    max_active_requests: usize = aminfer.server.DEFAULT_MAX_ACTIVE_REQUESTS,
    max_active_requests_explicit: bool = false,
    batch_mode: ServeBatchMode = .auto,
    prefix_cache_chunks: u32 = 16,
    decode_share: f32 = aminfer.batch_scheduler.DEFAULT_DECODE_SHARE,
    adaptive_prefill_narrow: bool = true,
    message_boundary_cache: bool = true,
    kv_retire_q8_after_chunks: u32 = 0,
    ngram_packs: [aminfer.ngram_nvme.MAX_DOMAIN_PACKS]NgramPackArg = undefined,
    ngram_pack_count: usize = 0,
    draft_amf_path: ?[:0]const u8 = null,
    draft_config_path: ?[:0]const u8 = null,
    dmtp_amf_path: ?[:0]const u8 = null,
    dmtp_config_path: ?[:0]const u8 = null,
    draft_mode: ?aminfer.draft.DraftMode = null,
    placement: aminfer.draft.Placement = .auto,
    sme_router_mode: aminfer.qwen3.SmeRouterMode = .auto,
    pearl_mode: aminfer.engine.PearlMode = .auto,
    pearl_min_target_ms: f64 = 40.0,
    ngram_nvme_path: ?[:0]const u8 = null,
    ngram_cache_pages: usize = 32,
    max_tree_nodes: u16 = 16,
    max_draft_depth: u16 = 4,
    branch_width: u16 = 2,
    top_k: u32 = 3,
    enable_pruning: bool = true,
    enable_spec_gate: bool = true,
    verify_crcs: bool = true,
    cold_experts_per_layer: u32 = 0,
    heat_profile_path: ?[:0]const u8 = null,
    cold_slots: u32 = 0,
    cold_media_path: ?[:0]const u8 = null,
    cold_expert_min_weight: f32 = 0.0,
    wired_cap_mib: ?u64 = null,
    io_backend: aminfer.aio.IoBackend = .auto,
    prefill_mode: aminfer.qwen3.PrefillMode = .auto,
    gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide,
    strict_live_ram: bool = false,
    ane_predictor_path: ?[:0]const u8 = null,
    enable_ane_predictor: bool = true,
    xlp_path: ?[:0]const u8 = null,
    ane_admit_ranks: u32 = 2,
    ane_admit_ranks_explicit: bool = false,
    ane_policy: aminfer.graph.AnePolicy = .auto,
    ane_policy_explicit: bool = false,
    m6: M6GraphCliFlags = .{},
    m69: M69CliFlags = .{},
    m81: M81CliFlags = .{},
    loop_cd: LoopCdCliFlags = .{},
};

fn parseServeArgs(args: []const [:0]const u8) !ServeCliArgs {
    var amf_path: ?[:0]const u8 = null;
    var config_path: ?[:0]const u8 = null;
    var tokenizer_path: ?[:0]const u8 = null;
    var host: []const u8 = "127.0.0.1";
    var port: u16 = 8080;
    var api_key: ?[]const u8 = null;
    var allow_public_no_auth = false;
    var allow_any_host = false;
    var log_level: aminfer.server.LogLevel = .info;
    var cors_allow_origin: ?[]const u8 = null;
    var max_media_bytes: usize = aminfer.server.DEFAULT_MAX_MEDIA_BYTES;
    var max_request_bytes: ?usize = null;
    var max_prompt_bytes: ?usize = null;
    var unix_socket_path: ?[]const u8 = null;
    var tls_cert_path: ?[:0]const u8 = null;
    var tls_key_path: ?[:0]const u8 = null;
    var tls_key_passphrase: ?[]const u8 = null;
    var tls_passphrase_env: ?[]const u8 = null;
    var lora_specs: [aminfer.lora.MAX_ADAPTERS]LoraSpecArg = undefined;
    var lora_spec_count: usize = 0;
    var disk_prefix_cache_dir: ?[]const u8 = null;
    var model_id: ?[]const u8 = null;
    var max_seq_len: u32 = 4096;
    var max_conns: usize = aminfer.server.DEFAULT_MAX_CONNS;
    var max_active_requests: usize = aminfer.server.DEFAULT_MAX_ACTIVE_REQUESTS;
    var max_active_requests_explicit = false;
    var batch_mode: ServeBatchMode = .auto;
    var prefix_cache_chunks: u32 = 16;
    var decode_share: f32 = aminfer.batch_scheduler.DEFAULT_DECODE_SHARE;
    var adaptive_prefill_narrow = true;
    var message_boundary_cache = true;
    var kv_retire_q8_after_chunks: u32 = 0;
    var ngram_packs: [aminfer.ngram_nvme.MAX_DOMAIN_PACKS]NgramPackArg = undefined;
    var ngram_pack_count: usize = 0;
    var draft_amf_path: ?[:0]const u8 = null;
    var draft_config_path: ?[:0]const u8 = null;
    var dmtp_amf_path: ?[:0]const u8 = null;
    var dmtp_config_path: ?[:0]const u8 = null;
    var draft_mode: ?aminfer.draft.DraftMode = null;
    var placement: aminfer.draft.Placement = .auto;
    var sme_router_mode: aminfer.qwen3.SmeRouterMode = .auto;
    var pearl_mode: aminfer.engine.PearlMode = .auto;
    var pearl_min_target_ms: f64 = 40.0;
    var ngram_nvme_path: ?[:0]const u8 = null;
    var ngram_cache_pages: usize = 32;
    var max_tree_nodes: u16 = 16;
    var max_draft_depth: u16 = 4;
    var branch_width: u16 = 2;
    var top_k: u32 = 3;
    var enable_pruning = true;
    var enable_spec_gate = true;
    var verify_crcs = true;
    var cold_experts_per_layer: u32 = 0;
    var heat_profile_path: ?[:0]const u8 = null;
    var cold_slots: u32 = 0;
    var cold_media_path: ?[:0]const u8 = null;
    var cold_expert_min_weight: f32 = 0.0;
    var wired_cap_mib: ?u64 = null;
    var io_backend: aminfer.aio.IoBackend = .auto;
    var prefill_mode: aminfer.qwen3.PrefillMode = .auto;
    var gpu_prefill_mode: aminfer.qwen3.GpuPrefillMode = .wide;
    var strict_live_ram = false;
    var ane_predictor_path: ?[:0]const u8 = null;
    var enable_ane_predictor = true;
    var xlp_path: ?[:0]const u8 = null;
    var ane_admit_ranks: u32 = 2;
    var ane_admit_ranks_explicit = false;
    var ane_policy: aminfer.graph.AnePolicy = .auto;
    var ane_policy_explicit = false;
    var m6: M6GraphCliFlags = .{};
    var m69: M69CliFlags = .{};
    var m81: M81CliFlags = .{};
    var loop_cd: LoopCdCliFlags = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (try m6.tryParseFlag(args, &i)) continue;
        if (try m69.tryParseFlag(args, &i)) continue;
        if (try m81.tryParseFlag(args, &i, true)) continue;
        if (try loop_cd.tryParseFlag(args, &i)) continue;
        if (try tryParseDmtpDraftFlag(args, &i, &dmtp_amf_path, &dmtp_config_path)) continue;
        if (try tryParseAneAdmitRanksFlag(args, &i, &ane_admit_ranks, &ane_admit_ranks_explicit)) continue;
        if (try tryParseAnePolicyFlag(args, &i, &ane_policy, &ane_policy_explicit)) continue;
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--amf") or std.mem.eql(u8, flag, "-m")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--config") or std.mem.eql(u8, flag, "-c")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tokenizer") or std.mem.eql(u8, flag, "-k")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            tokenizer_path = args[i];
        } else if (std.mem.eql(u8, flag, "--host") or std.mem.eql(u8, flag, "-H")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            host = args[i];
        } else if (std.mem.eql(u8, flag, "--port") or std.mem.eql(u8, flag, "-p")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            port = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--model-id")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            model_id = args[i];
        } else if (std.mem.eql(u8, flag, "--max-seq-len")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_seq_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-conns")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_conns = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-active-requests")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_active_requests = try std.fmt.parseInt(usize, args[i], 10);
            max_active_requests_explicit = true;
        } else if (std.mem.eql(u8, flag, "--batch-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            batch_mode = try ServeBatchMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--prefix-cache-chunks")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prefix_cache_chunks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--decode-share")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            decode_share = try std.fmt.parseFloat(f32, args[i]);
            if (!std.math.isFinite(decode_share) or decode_share < 0.0 or decode_share > 1.0) {
                return error.InvalidDecodeShare;
            }
        } else if (std.mem.eql(u8, flag, "--adaptive-prefill-narrow")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            adaptive_prefill_narrow = try parseOnOff(args[i]);
        } else if (std.mem.eql(u8, flag, "--message-boundary-cache")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            message_boundary_cache = try parseOnOff(args[i]);
        } else if (std.mem.eql(u8, flag, "--kv-retire-q8-after-chunks")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            kv_retire_q8_after_chunks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--ngram-pack")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (ngram_pack_count >= ngram_packs.len) return error.TooManyNgramPacks;
            ngram_packs[ngram_pack_count] = try parseNgramPackArg(args[i]);
            ngram_pack_count += 1;
        } else if (std.mem.eql(u8, flag, "--draft-amf") or std.mem.eql(u8, flag, "-d")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-config")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            draft_mode = try aminfer.draft.DraftMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--placement")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            placement = try aminfer.draft.Placement.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--sme-router")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            sme_router_mode = try aminfer.qwen3.SmeRouterMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--pearl")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            pearl_mode = try aminfer.engine.PearlMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--pearl-min-target-ms")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            pearl_min_target_ms = try std.fmt.parseFloat(f64, args[i]);
            if (!std.math.isFinite(pearl_min_target_ms) or pearl_min_target_ms < 0.0) return error.InvalidFlagValue;
        } else if (std.mem.eql(u8, flag, "--ngram-nvme")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ngram_nvme_path = args[i];
        } else if (std.mem.eql(u8, flag, "--ngram-cache-pages")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ngram_cache_pages = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-tree-nodes")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_tree_nodes = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-draft-depth")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_draft_depth = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--branch-width")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            branch_width = try std.fmt.parseInt(u16, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--top-k")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            top_k = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--no-prune")) {
            enable_pruning = false;
        } else if (std.mem.eql(u8, flag, "--no-spec-gate")) {
            enable_spec_gate = false;
        } else if (std.mem.eql(u8, flag, "--no-verify-crc")) {
            verify_crcs = false;
        } else if (std.mem.eql(u8, flag, "--cold-experts-per-layer")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_experts_per_layer = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--heat-profile")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            heat_profile_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-slots")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_slots = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-expert-min-weight")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            cold_expert_min_weight = try parseColdExpertMinWeight(args[i]);
        } else if (std.mem.startsWith(u8, flag, "--cold-expert-min-weight=")) {
            cold_expert_min_weight = try parseColdExpertMinWeight(flag["--cold-expert-min-weight=".len..]);
        } else if (std.mem.eql(u8, flag, "--wired-cap-mib") or std.mem.eql(u8, flag, "-W")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            wired_cap_mib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--io-backend")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            io_backend = try parseIoBackend(args[i]);
        } else if (std.mem.eql(u8, flag, "--prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            prefill_mode = try aminfer.qwen3.PrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--gpu-prefill-mode")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            gpu_prefill_mode = try aminfer.qwen3.GpuPrefillMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--strict-live-ram")) {
            strict_live_ram = true;
        } else if (std.mem.eql(u8, flag, "--ane-predictor")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            ane_predictor_path = args[i];
        } else if (std.mem.eql(u8, flag, "--no-ane-predictor")) {
            enable_ane_predictor = false;
        } else if (std.mem.eql(u8, flag, "--xlp")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            xlp_path = args[i];
        } else if (std.mem.eql(u8, flag, "--api-key") or std.mem.eql(u8, flag, "-a")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0 or args[i].len > aminfer.server.MAX_API_KEY_BYTES) return error.InvalidApiKey;
            api_key = args[i];
        } else if (std.mem.eql(u8, flag, "--allow-public-no-auth") or std.mem.eql(u8, flag, "--allow-unauthenticated-public-bind")) {
            allow_public_no_auth = true;
        } else if (std.mem.eql(u8, flag, "--allow-any-host")) {
            allow_any_host = true;
        } else if (std.mem.eql(u8, flag, "--log-level")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            log_level = try aminfer.server.LogLevel.parse(args[i]);
        } else if (std.mem.startsWith(u8, flag, "--log-level=")) {
            log_level = try aminfer.server.LogLevel.parse(flag["--log-level=".len..]);
        } else if (std.mem.eql(u8, flag, "--quiet")) {
            log_level = .off;
        } else if (std.mem.eql(u8, flag, "--cors-allow-origin")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len > aminfer.server.MAX_CORS_ORIGIN_BYTES or std.mem.indexOfAny(u8, args[i], "\r\n") != null) {
                return error.InvalidFlagValue;
            }
            cors_allow_origin = if (args[i].len == 0 or std.mem.eql(u8, args[i], "none")) null else args[i];
        } else if (std.mem.eql(u8, flag, "--max-media-bytes")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            max_media_bytes = try std.fmt.parseInt(usize, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--max-request-bytes")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            const v = try std.fmt.parseInt(usize, args[i], 10);
            if (v < 512) return error.InvalidFlagValue;
            max_request_bytes = v;
        } else if (std.mem.eql(u8, flag, "--max-prompt-bytes")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            const v = try std.fmt.parseInt(usize, args[i], 10);
            if (v < 256) return error.InvalidFlagValue;
            max_prompt_bytes = v;
        } else if (std.mem.eql(u8, flag, "--unix-socket") or std.mem.eql(u8, flag, "-u")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0 or args[i].len > aminfer.server.MAX_UNIX_SOCKET_PATH_BYTES) return error.InvalidUnixSocketPath;
            unix_socket_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tls-cert")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidTlsArgs;
            tls_cert_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tls-key")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidTlsArgs;
            tls_key_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tls-key-passphrase")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            tls_key_passphrase = args[i];
        } else if (std.mem.eql(u8, flag, "--tls-passphrase-env")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0 or args[i].len >= 256) return error.InvalidTlsArgs;
            tls_passphrase_env = args[i];
        } else if (std.mem.eql(u8, flag, "--lora") or std.mem.eql(u8, flag, "-L")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (lora_spec_count >= lora_specs.len) return error.TooManyLoraAdapters;
            lora_specs[lora_spec_count] = try parseLoraSpecArg(args[i]);
            lora_spec_count += 1;
        } else if (std.mem.eql(u8, flag, "--disk-prefix-cache") or std.mem.eql(u8, flag, "-D")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidFlagValue;
            disk_prefix_cache_dir = args[i];
        } else if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-') {
            for (flag[1..]) |ch| {
                switch (ch) {
                    'A' => enable_ane_predictor = false,
                    'B' => message_boundary_cache = false,
                    'E' => m6.loop_early_exit = true,
                    'h' => {},
                    'M' => adaptive_prefill_narrow = false,
                    'N' => m69.strict_nax = true,
                    'P' => enable_pruning = false,
                    'q' => log_level = .off,
                    'S' => strict_live_ram = true,
                    'V' => verify_crcs = false,
                    else => return error.UnknownFlag,
                }
            }
        } else {
            return error.UnknownFlag;
        }
    }

    if (tls_cert_path == null and (tls_key_path != null or tls_key_passphrase != null or tls_passphrase_env != null)) {
        return error.MissingTlsCert;
    }
    if (tls_key_passphrase != null and tls_passphrase_env != null) {
        return error.ConflictingTlsPassphraseFlags;
    }
    try resolveAnePolicyFlags(&enable_ane_predictor, &ane_policy, ane_policy_explicit);
    try validateDmtpFlagCombination(draft_mode, dmtp_amf_path, dmtp_config_path);

    return .{
        .amf_path = amf_path orelse return error.MissingRequiredFlag,
        .config_path = config_path,
        .tokenizer_path = tokenizer_path,
        .host = host,
        .port = port,
        .api_key = api_key,
        .allow_public_no_auth = allow_public_no_auth,
        .allow_any_host = allow_any_host,
        .log_level = log_level,
        .cors_allow_origin = cors_allow_origin,
        .max_media_bytes = max_media_bytes,
        .max_request_bytes = max_request_bytes,
        .max_prompt_bytes = max_prompt_bytes,
        .unix_socket_path = unix_socket_path,
        .tls_cert_path = tls_cert_path,
        .tls_key_path = tls_key_path,
        .tls_key_passphrase = tls_key_passphrase,
        .tls_passphrase_env = tls_passphrase_env,
        .lora_specs = lora_specs,
        .lora_spec_count = lora_spec_count,
        .disk_prefix_cache_dir = disk_prefix_cache_dir,
        .model_id = model_id,
        .max_seq_len = max_seq_len,
        .max_conns = max_conns,
        .max_active_requests = max_active_requests,
        .max_active_requests_explicit = max_active_requests_explicit,
        .batch_mode = batch_mode,
        .prefix_cache_chunks = prefix_cache_chunks,
        .decode_share = decode_share,
        .adaptive_prefill_narrow = adaptive_prefill_narrow,
        .message_boundary_cache = message_boundary_cache,
        .kv_retire_q8_after_chunks = kv_retire_q8_after_chunks,
        .ngram_packs = ngram_packs,
        .ngram_pack_count = ngram_pack_count,
        .draft_amf_path = draft_amf_path,
        .draft_config_path = draft_config_path,
        .dmtp_amf_path = dmtp_amf_path,
        .dmtp_config_path = dmtp_config_path,
        .draft_mode = draft_mode,
        .placement = placement,
        .sme_router_mode = sme_router_mode,
        .pearl_mode = pearl_mode,
        .pearl_min_target_ms = pearl_min_target_ms,
        .ngram_nvme_path = ngram_nvme_path,
        .ngram_cache_pages = ngram_cache_pages,
        .max_tree_nodes = max_tree_nodes,
        .max_draft_depth = max_draft_depth,
        .branch_width = branch_width,
        .top_k = top_k,
        .enable_pruning = enable_pruning,
        .enable_spec_gate = enable_spec_gate,
        .verify_crcs = verify_crcs,
        .cold_experts_per_layer = cold_experts_per_layer,
        .heat_profile_path = heat_profile_path,
        .cold_slots = cold_slots,
        .cold_media_path = cold_media_path,
        .cold_expert_min_weight = cold_expert_min_weight,
        .wired_cap_mib = wired_cap_mib,
        .io_backend = io_backend,
        .prefill_mode = prefill_mode,
        .gpu_prefill_mode = gpu_prefill_mode,
        .strict_live_ram = strict_live_ram,
        .ane_predictor_path = ane_predictor_path,
        .enable_ane_predictor = enable_ane_predictor,
        .xlp_path = xlp_path,
        .ane_admit_ranks = ane_admit_ranks,
        .ane_admit_ranks_explicit = ane_admit_ranks_explicit,
        .ane_policy = ane_policy,
        .ane_policy_explicit = ane_policy_explicit,
        .m6 = m6,
        .m69 = m69,
        .m81 = m81,
        .loop_cd = loop_cd,
    };
}

const ServeTarget = union(enum) {
    qwen3: *aminfer.qwen3.Qwen3Model,
    graph: *aminfer.graph.GraphModel,

    fn gpuDevice(self: ServeTarget) aminfer.metal.Device {
        return switch (self) {
            .qwen3 => |m| m.device,
            .graph => |g| g.device,
        };
    }

    fn gpuLibrary(self: ServeTarget) aminfer.metal.Library {
        return switch (self) {
            .qwen3 => |m| m.library,
            .graph => |g| g.library,
        };
    }

    fn gpuCompute(self: ServeTarget) *aminfer.metal.Compute {
        return switch (self) {
            .qwen3 => |m| &m.compute,
            .graph => |g| &g.compute,
        };
    }

    fn timeoutMs(self: ServeTarget) u64 {
        return switch (self) {
            .qwen3 => |m| m.timeout_ms,
            .graph => |g| g.timeout_ms,
        };
    }

    fn lastLogitsBinding(self: ServeTarget) aminfer.metal.BufferBinding {
        return switch (self) {
            .qwen3 => |m| m.lastLogitsBinding(),
            .graph => |g| g.lastLogitsBinding(),
        };
    }
};

fn serveTokenBytesForSpec(ctx: ?*const anyopaque, token_id: u32) ?[]const u8 {
    const tok: *const aminfer.tokenizer.Tokenizer = @ptrCast(@alignCast(ctx orelse return null));
    if (tok.isSpecialToken(token_id)) return null;
    return tok.tokenBytes(token_id) catch null;
}

/// Zero-allocation inference runner bridging `Qwen3Model` / `GraphModel` / `SpecEngine` +
/// `Tokenizer` into `server.Server`'s `EngineHandler` (`C7`, `C8`, `C18`, `C22`, `D11`, `W9`, `W19`, `G21`).
const MAX_SERVE_VISION_FRAMES: usize = 32;

fn resolvePreThinkBoundaryByte(prompt: []const u8, starts_in_think: bool) ?usize {
    if (!starts_in_think or prompt.len < 7) return null;
    const tail_start: usize = prompt.len -| 24;
    const rel = std.mem.lastIndexOf(u8, prompt[tail_start..], "<think>") orelse return null;
    const abs = tail_start + rel;
    return if (abs > 0) abs else null;
}

fn resolveVerifiedBoundaryToken(
    tok: *const aminfer.tokenizer.Tokenizer,
    encode_scratch: *aminfer.tokenizer.EncodeScratch,
    prompt: []const u8,
    prompt_spans: ?[]const aminfer.chat_template.PromptSpan,
    last_user_msg_byte_offset: ?usize,
    prompt_ids: []const u32,
    verify_buf: []u32,
) ?u32 {
    const b_off = last_user_msg_byte_offset orelse return null;
    if (b_off == 0 or b_off >= prompt.len or prompt_ids.len > verify_buf.len) return null;
    const prefix_ids = aminfer.chat_template.encodePromptSpansRangeWithScratch(
        tok,
        encode_scratch,
        prompt,
        prompt_spans,
        0,
        b_off,
        verify_buf,
    ) catch return null;
    if (prefix_ids.len == 0 or prefix_ids.len >= prompt_ids.len) return null;
    const suffix_ids = aminfer.chat_template.encodePromptSpansRangeWithScratch(
        tok,
        encode_scratch,
        prompt,
        prompt_spans,
        b_off,
        prompt.len,
        verify_buf[prefix_ids.len..],
    ) catch return null;
    if (prefix_ids.len + suffix_ids.len != prompt_ids.len) return null;
    if (!std.mem.eql(u32, verify_buf[0..prompt_ids.len], prompt_ids)) return null;
    return @intCast(prefix_ids.len);
}

const MultimodalBoundarySplit = struct {
    in_prefix: ?u32 = null,
    in_suffix: ?u32 = null,
};

fn resolveMultimodalBoundaryOffset(
    tok: *const aminfer.tokenizer.Tokenizer,
    encode_scratch: *aminfer.tokenizer.EncodeScratch,
    prompt: []const u8,
    prompt_spans: ?[]const aminfer.chat_template.PromptSpan,
    last_user_msg_byte_offset: ?usize,
    prefix_end_byte: usize,
    suffix_start_byte: usize,
    prefix_ids: []const u32,
    suffix_ids: []const u32,
    verify_buf: []u32,
) MultimodalBoundarySplit {
    const b_off = last_user_msg_byte_offset orelse return .{};
    if (b_off == 0 or b_off >= prompt.len) return .{};

    if (b_off < prefix_end_byte and prefix_ids.len > 0 and prefix_ids.len <= verify_buf.len) {
        const p0 = aminfer.chat_template.encodePromptSpansRangeWithScratch(
            tok,
            encode_scratch,
            prompt,
            prompt_spans,
            0,
            b_off,
            verify_buf,
        ) catch return .{};
        if (p0.len > 0 and p0.len < prefix_ids.len) {
            const p1 = aminfer.chat_template.encodePromptSpansRangeWithScratch(
                tok,
                encode_scratch,
                prompt,
                prompt_spans,
                b_off,
                prefix_end_byte,
                verify_buf[p0.len..],
            ) catch return .{};
            if (p0.len + p1.len == prefix_ids.len and std.mem.eql(u32, verify_buf[0..prefix_ids.len], prefix_ids)) {
                return .{ .in_prefix = @intCast(p0.len) };
            }
        }
    } else if (b_off >= suffix_start_byte and suffix_ids.len > 0 and suffix_ids.len <= verify_buf.len) {
        if (b_off == suffix_start_byte) {
            return .{ .in_suffix = 0 };
        }
        const s0 = aminfer.chat_template.encodePromptSpansRangeWithScratch(
            tok,
            encode_scratch,
            prompt,
            prompt_spans,
            suffix_start_byte,
            b_off,
            verify_buf,
        ) catch return .{};
        if (s0.len > 0 and s0.len < suffix_ids.len) {
            const s1 = aminfer.chat_template.encodePromptSpansRangeWithScratch(
                tok,
                encode_scratch,
                prompt,
                prompt_spans,
                b_off,
                prompt.len,
                verify_buf[s0.len..],
            ) catch return .{};
            if (s0.len + s1.len == suffix_ids.len and std.mem.eql(u32, verify_buf[0..suffix_ids.len], suffix_ids)) {
                return .{ .in_suffix = @intCast(s0.len) };
            }
        }
    }
    return .{};
}

fn hashServeMediaSha256(items: []const aminfer.server.MediaAttachment) [32]u8 {
    if (items.len == 1) {
        return aminfer.vision_cache.hashMediaBytes(items[0].data);
    }
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("aminfer.serve.media.multi.v1");
    for (items) |item| {
        const k_byte: [1]u8 = .{switch (item.kind) {
            .image => 1,
            .video => 2,
        }};
        hasher.update(&k_byte);
        var len_buf: [8]u8 = undefined;
        std.mem.writeInt(u64, &len_buf, item.data.len, .little);
        hasher.update(&len_buf);
        hasher.update(item.data);
    }
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

const GRAMMAR_PC_CACHE_SLOTS: usize = 64;

/// Advances serial `GraphModel` prefill from `seg_start` to `seg_end`, capping
/// every chunk on exact 512-token boundaries when a non-spec serial disk cache
/// is attached so `M9.25` disk spills land cleanly mid-segment. Returns the
/// last chunk's first-token prediction (`0` for an empty segment).
fn prefillGraphSegmentWithDiskBoundaries(
    g: *aminfer.graph.GraphModel,
    prompt_ids: []const u32,
    seg_start: usize,
    seg_end: usize,
    compute_logits: bool,
) !u32 {
    if (seg_start >= seg_end) return 0;
    const boundary_tokens: usize = aminfer.graph.disk_prefix.BOUNDARY_TOKENS;
    const chunk_cap: usize = @max(@as(usize, 1), @as(usize, g.prefillChunkCap()));
    const spill_disk = (g.serial_disk_cache != null and !g.serial_disk_cache.?.hasSpecCodec());
    var pos: usize = seg_start;
    var tok: u32 = 0;
    while (pos < seg_end) {
        var end = @min(seg_end, pos + chunk_cap);
        if (spill_disk) {
            const next_boundary = ((pos / boundary_tokens) + 1) * boundary_tokens;
            if (next_boundary < prompt_ids.len and next_boundary < end) {
                end = next_boundary;
            }
        }
        const is_last = (end == seg_end);
        tok = try g.prefillChunk(prompt_ids[pos..end], @intCast(pos), is_last and compute_logits);
        if (spill_disk and end % boundary_tokens == 0 and end < prompt_ids.len) {
            aminfer.graph.disk_prefix.maybeSpillSerialDiskBoundary(g, prompt_ids[end]);
        }
        pos = end;
    }
    return tok;
}

const ServeRunner = struct {
    allocator: std.mem.Allocator,
    target: ServeTarget,
    spec_engine: ?*aminfer.engine.SpecEngine,
    ngram_registry: ?*aminfer.ngram_nvme.DomainNgramRegistry,
    tok: *const aminfer.tokenizer.Tokenizer,
    chat_template: aminfer.chat_template.ChatTemplate,
    thinking_close_ids: [16]u32,
    thinking_close_len: u8,
    vocab_size: u32,
    bos_token_id: ?u32,
    eos_token_id: ?u32,
    max_seq_len: u32,
    stop_tokens: [6]u32,
    stop_token_count: usize,
    encode_scratch: aminfer.tokenizer.EncodeScratch,
    prompt_ids_buf: []u32,
    boundary_verify_buf: []u32,
    p_res: []f32,
    sampler_cand_ids: []u32,
    grammar_mask: []u32,
    vocab_index: ?aminfer.grammar.VocabIndex,
    pc_mask_cache: ?aminfer.grammar.PcMaskCache,
    penalty_tracker: *aminfer.sampling.DefaultPenaltyTracker,
    gpu_sampler: ?aminfer.sampler.GpuSampler = null,
    model_mutex: ?*std.c.pthread_mutex_t = null,
    server_ptr: ?*aminfer.server.Server = null,
    loop_cd_defaults: aminfer.loop_cd.LoopCdConfig = .{},
    round_buf: [aminfer.engine.MAX_TREE_NODES]u32,
    steady_steps: u64 = 0,
    steady_heap_start: ?aminfer.vmstat.Snapshot = null,
    steady_heap_end: ?aminfer.vmstat.Snapshot = null,
    vmstat_errors: u64 = 0,
    ngram_query_errors: u64 = 0,

    const EmitResult = enum { ok, stop, cancelled };

    const LoopCdMaskCtx = struct {
        runner: *ServeRunner,
        gp: ?*const aminfer.grammar.GrammarProgram,
        gstate: *aminfer.grammar.GrammarState,
        logit_bias: []const aminfer.sampling.LogitBiasEntry = &.{},

        fn fillFn(ctx: *anyopaque, _: u32) ?[]const u32 {
            const self_c: *const LoopCdMaskCtx = @ptrCast(@alignCast(ctx));
            const v_len: usize = @max(@as(usize, self_c.runner.vocab_size), 1);
            const mask_len = @min(
                self_c.runner.grammar_mask.len,
                (v_len + 31) / 32,
            );
            if (mask_len == 0) return null;
            const mask = self_c.runner.grammar_mask[0..mask_len];
            if (self_c.gp) |gp| {
                const vi = &(self_c.runner.vocab_index orelse return null);
                vi.fillAllowedTokenBitmaskCached(gp, self_c.gstate, if (self_c.runner.pc_mask_cache) |*cache| cache else null, mask);
            } else {
                aminfer.grammar.allowAllTokens(mask, v_len);
            }
            aminfer.sampling.applyLogitBiasBansSliceToMask(self_c.logit_bias, v_len, mask);
            return mask;
        }
    };

    fn init(
        allocator: std.mem.Allocator,
        target: ServeTarget,
        spec_engine: ?*aminfer.engine.SpecEngine,
        ngram_registry: ?*aminfer.ngram_nvme.DomainNgramRegistry,
        tok: *const aminfer.tokenizer.Tokenizer,
        chat_tpl: aminfer.chat_template.ChatTemplate,
        vocab_size: u32,
        bos_token_id: ?u32,
        eos_token_id: ?u32,
        max_seq_len: u32,
    ) !ServeRunner {
        if (target == .graph and target.graph.hasVisionTower()) {
            try target.graph.preallocateMultimodalScratch(allocator, .{});
        }
        var encode_scratch = try aminfer.tokenizer.EncodeScratch.init(allocator, @max(@as(usize, 8192), @min(@as(usize, max_seq_len) * 2, 262_144)));
        errdefer encode_scratch.deinit(allocator);
        const prompt_ids_buf = try allocator.alloc(u32, max_seq_len);
        errdefer allocator.free(prompt_ids_buf);
        const boundary_verify_buf = try allocator.alloc(u32, max_seq_len);
        errdefer allocator.free(boundary_verify_buf);
        const p_res = try allocator.alloc(f32, vocab_size);
        errdefer allocator.free(p_res);
        const sampler_cand_ids = try allocator.alloc(u32, vocab_size);
        errdefer allocator.free(sampler_cand_ids);
        const mask_words = (@as(usize, vocab_size) + 31) / 32;
        const grammar_mask = try allocator.alloc(u32, @max(@as(usize, 1), mask_words));
        errdefer allocator.free(grammar_mask);
        const penalty_tracker = try allocator.create(aminfer.sampling.DefaultPenaltyTracker);
        errdefer allocator.destroy(penalty_tracker);
        penalty_tracker.* = aminfer.sampling.DefaultPenaltyTracker.init();

        var stop_tokens: [6]u32 = @splat(0);
        var stop_cnt: usize = 0;
        const tpl_eos_id: ?u32 = blk: {
            const s = chat_tpl.eos_token.slice();
            break :blk if (s.len > 0) tok.addedTokenId(s) else null;
        };
        const candidates = [_]?u32{
            eos_token_id,
            tpl_eos_id,
            tok.addedTokenId("<|im_end|>"),
            tok.addedTokenId("<|endoftext|>"),
        };
        for (candidates) |maybe_id| {
            const id = maybe_id orelse continue;
            var dup = false;
            for (stop_tokens[0..stop_cnt]) |existing| {
                if (existing == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and stop_cnt < stop_tokens.len) {
                stop_tokens[stop_cnt] = id;
                stop_cnt += 1;
            }
        }

        // Pre-tokenize the dialect thinking-close delimiter once at startup (0 hot-path allocs).
        var thinking_close_ids: [16]u32 = @splat(0);
        var thinking_close_len: u8 = 0;
        const close_str = chat_tpl.thinkingCloseInjection();
        if (close_str.len > 0) {
            if (tok.encodeWithScratch(&encode_scratch, close_str, &thinking_close_ids)) |ids| {
                thinking_close_len = @intCast(ids.len);
            } else |_| {}
        }

        const vocab_index: ?aminfer.grammar.VocabIndex = if (aminfer.grammar.VocabIndex.initFromTokenizer(
            allocator,
            tok,
            stop_tokens[0..stop_cnt],
        )) |vi| vi else |_| null;
        const pc_mask_cache: ?aminfer.grammar.PcMaskCache = blk: {
            if (vocab_index == null) break :blk null;
            break :blk aminfer.grammar.PcMaskCache.init(allocator, vocab_size, GRAMMAR_PC_CACHE_SLOTS) catch |err| switch (err) {
                error.OutOfMemory => null,
                error.EmptyVocab, error.VocabTooLarge => null,
            };
        };

        var gpu_sampler: ?aminfer.sampler.GpuSampler = null;
        if (spec_engine == null and vocab_size > 0 and vocab_size <= aminfer.sampler.MAX_VOCAB_SIZE) {
            if (aminfer.sampler.GpuSampler.initStandalone(target.gpuDevice(), target.gpuLibrary(), .{
                .max_vocab_size = vocab_size,
                .max_batch_slots = 1,
            })) |gs| {
                var gs_mut = gs;
                if (gs_mut.registerResident(target.gpuCompute().*)) {
                    gpu_sampler = gs_mut;
                } else |err| {
                    gs_mut.close();
                    return err;
                }
            } else |err| switch (err) {
                error.BudgetExceeded, error.OutOfMemory, error.Overflow => {},
                else => |e| return e,
            }
        }

        return .{
            .allocator = allocator,
            .target = target,
            .spec_engine = spec_engine,
            .ngram_registry = ngram_registry,
            .tok = tok,
            .chat_template = chat_tpl,
            .thinking_close_ids = thinking_close_ids,
            .thinking_close_len = thinking_close_len,
            .vocab_size = vocab_size,
            .bos_token_id = bos_token_id,
            .eos_token_id = eos_token_id,
            .max_seq_len = max_seq_len,
            .stop_tokens = stop_tokens,
            .stop_token_count = stop_cnt,
            .encode_scratch = encode_scratch,
            .prompt_ids_buf = prompt_ids_buf,
            .boundary_verify_buf = boundary_verify_buf,
            .p_res = p_res,
            .sampler_cand_ids = sampler_cand_ids,
            .grammar_mask = grammar_mask,
            .vocab_index = vocab_index,
            .pc_mask_cache = pc_mask_cache,
            .penalty_tracker = penalty_tracker,
            .gpu_sampler = gpu_sampler,
            .round_buf = @splat(0),
        };
    }

    fn recordSteadyStep(self: *ServeRunner) void {
        self.steady_steps += 1;
        if (self.steady_steps == 2) {
            if (aminfer.vmstat.Snapshot.capture()) |snap| {
                self.steady_heap_start = snap;
            } else |_| {
                self.vmstat_errors += 1;
            }
        } else if (self.steady_steps > 2) {
            if (aminfer.vmstat.Snapshot.capture()) |snap| {
                self.steady_heap_end = snap;
            } else |_| {
                self.vmstat_errors += 1;
            }
        }
    }

    fn steadyHeapDelta(self: *const ServeRunner) aminfer.vmstat.HeapDelta {
        if (self.steady_heap_start) |s| {
            if (self.steady_heap_end) |e| {
                return aminfer.vmstat.heapDelta(s, e);
            }
        }
        return std.mem.zeroes(aminfer.vmstat.HeapDelta);
    }

    fn deinit(self: *ServeRunner, allocator: std.mem.Allocator) void {
        if (self.gpu_sampler) |*gs| {
            gs.close();
            self.gpu_sampler = null;
        }
        if (self.pc_mask_cache) |*cache| cache.deinit(allocator);
        if (self.vocab_index) |*vi| vi.deinit(allocator);
        allocator.destroy(self.penalty_tracker);
        allocator.free(self.grammar_mask);
        allocator.free(self.sampler_cand_ids);
        allocator.free(self.p_res);
        allocator.free(self.boundary_verify_buf);
        allocator.free(self.prompt_ids_buf);
        self.encode_scratch.deinit(allocator);
    }

    inline fn isStopToken(self: *const ServeRunner, tid: u32) bool {
        for (self.stop_tokens[0..self.stop_token_count]) |st| {
            if (tid == st) return true;
        }
        return false;
    }

    fn emitToken(
        self: *const ServeRunner,
        stream: *aminfer.server.TokenStream,
        tid: u32,
        ignore_eos: bool,
    ) EmitResult {
        if (!ignore_eos and self.isStopToken(tid)) return .stop;
        const piece = self.tok.tokenBytes(tid) catch return .ok;
        if (self.tok.isSpecialToken(tid) and !self.chat_template.isStructuralControlToken(piece)) return .ok;
        if (!stream.emitTokenBytes(piece)) return .cancelled;
        return .ok;
    }

    fn emitTokenWithStop(
        self: *const ServeRunner,
        stream: *aminfer.server.TokenStream,
        tid: u32,
        ignore_eos: bool,
        stop_cfg: *const aminfer.sampling.StopConfig,
        stop_hb: *aminfer.sampling.StopHoldback,
    ) EmitResult {
        if (!ignore_eos and self.isStopToken(tid)) return .stop;
        const piece = self.tok.tokenBytes(tid) catch return .ok;
        if (self.tok.isSpecialToken(tid) and !self.chat_template.isStructuralControlToken(piece)) return .ok;
        if (!stream.emitTokenBytes(piece)) return .cancelled;
        if (stop_cfg.count > 0) {
            const Noop = struct {
                fn onSafe(_: void, _: []const u8) error{}!void {}
            };
            const cont = stop_hb.feed(stop_cfg, piece, {}, Noop.onSafe) catch true;
            if (!cont) return .stop;
        }
        return .ok;
    }

    /// Commits pending `next_tok` at `pos`, injects the dialect thinking-close
    /// delimiter tokens (`</think>`, `<|end_message|><|message_model|><|content_text|>`,
    /// or `</think:opensource>`) into the model's KV state, updates `next_tok` to the
    /// final close token so the next decode step predicts post-think answer text, and
    /// signals the network `ThinkSplitter` via zero-token `emitControlBytes` (`ADR-0024` L65).
    fn injectThinkingCutoffIntoKv(
        self: *ServeRunner,
        next_tok: *u32,
        pos: *u32,
        stream: *aminfer.server.TokenStream,
        job: *const aminfer.server.InferenceJob,
        gstate_opt: ?*aminfer.grammar.GrammarState,
    ) bool {
        if (self.thinking_close_len == 0) return true;
        const close_ids = self.thinking_close_ids[0..self.thinking_close_len];
        if (pos.* + close_ids.len + 1 >= self.max_seq_len) return false;
        // Commit the last generated thinking token at `pos`.
        switch (self.target) {
            .qwen3 => |m| {
                _ = m.stepDecode(next_tok.*, pos.*) catch {
                    stream.fail("decode step failed during thinking budget cutoff");
                    return false;
                };
            },
            .graph => |g| {
                _ = g.stepDecode(next_tok.*, pos.*) catch {
                    stream.fail("graph decode step failed during thinking budget cutoff");
                    return false;
                };
            },
        }
        pos.* += 1;
        // Commit all but the last close-delimiter token into KV; the final token
        // becomes `next_tok` so the next loop step commits it and samples answer text.
        for (close_ids[0 .. close_ids.len - 1]) |cid| {
            switch (self.target) {
                .qwen3 => |m| {
                    _ = m.stepDecode(cid, pos.*) catch {
                        stream.fail("decode step failed during thinking budget cutoff");
                        return false;
                    };
                },
                .graph => |g| {
                    _ = g.stepDecode(cid, pos.*) catch {
                        stream.fail("graph decode step failed during thinking budget cutoff");
                        return false;
                    };
                    observeGraphLoopCdToken(g, self.tok, cid);
                },
            }
            pos.* += 1;
        }
        next_tok.* = close_ids[close_ids.len - 1];
        if (self.target == .graph) {
            observeGraphLoopCdToken(self.target.graph, self.tok, next_tok.*);
        }
        for (close_ids) |cid| {
            if (job.sampling.hasPenalties()) {
                self.penalty_tracker.recordToken(cid);
            }
            if (gstate_opt) |gs| {
                if (job.grammar_program) |gp| {
                    if (self.vocab_index) |*vi| {
                        _ = vi.advanceToken(gp, gs, self.tok, cid);
                    } else if (self.tok.tokenBytes(cid)) |piece| {
                        if (piece.len > 0) _ = gp.advanceBytes(gs, piece);
                    } else |_| {}
                }
            }
        }
        return stream.emitControlBytes(self.chat_template.thinkingCloseInjection());
    }

    fn sampleConstrainedStep(
        self: *ServeRunner,
        job: *const aminfer.server.InferenceJob,
        gstate: *aminfer.grammar.GrammarState,
    ) ?u32 {
        var params = job.sampling;
        if (job.grammar_program) |gp| {
            const vi = &(self.vocab_index orelse return null);
            const mask_len = @min(self.grammar_mask.len, (@as(usize, self.vocab_size) + 31) / 32);
            vi.fillAllowedTokenBitmaskCached(gp, gstate, if (self.pc_mask_cache) |*cache| cache else null, self.grammar_mask[0..mask_len]);
            params.allowed_token_mask = self.grammar_mask[0..mask_len];
        }

        const picked: u32 = if (self.gpu_sampler) |*gs| blk: {
            const g_out = gs.sampleSync(self.target.gpuCompute(), .{
                .logits = self.target.lastLogitsBinding(),
                .logits_dtype = .f16,
                .vocab_size = self.vocab_size,
                .params = params,
                .seen_frequencies = if (params.hasPenalties()) self.penalty_tracker.activeEntries() else null,
                .rng_seed = job.rng.random().int(u64),
            }, self.target.timeoutMs()) catch return null;
            break :blk g_out.token_id;
        } else blk: {
            const raw_logits = switch (self.target) {
                .qwen3 => |m| m.readLastLogitsF16(),
                .graph => |g| g.readLastLogitsF16(),
            };
            const n = @min(raw_logits.len, self.p_res.len);
            if (n == 0) return null;
            const out = aminfer.sampling.sampleToken(
                f16,
                raw_logits[0..n],
                params,
                self.penalty_tracker.activeEntries(),
                job.rng,
                .{
                    .logits_f32 = self.p_res[0..n],
                    .cand_ids = self.sampler_cand_ids[0..n],
                },
            ) catch return null;
            break :blk out.token_id;
        };

        if (job.grammar_program) |gp| {
            if (self.vocab_index) |*vi| {
                _ = vi.advanceToken(gp, gstate, self.tok, picked);
            }
        }
        if (params.hasPenalties()) {
            self.penalty_tracker.recordToken(picked);
        }
        return picked;
    }

    fn handler(self: *ServeRunner) aminfer.server.EngineHandler {
        return .{
            .ctx = self,
            .generateFn = generateCallback,
        };
    }

    fn generateCallback(
        ctx: *anyopaque,
        job: *const aminfer.server.InferenceJob,
        stream: *aminfer.server.TokenStream,
    ) void {
        const self: *ServeRunner = @ptrCast(@alignCast(ctx));
        self.generate(job, stream);
    }

    fn splitVisionPrompt(
        prompt: []const u8,
        tpl: *const aminfer.chat_template.ChatTemplate,
    ) struct { prefix: []const u8, suffix: []const u8 } {
        const needles = [_][]const u8{
            "<|unused_200054|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<\xef\xbd\x9chy_image\xe2\x96\x81pad:opensource\xef\xbd\x9c>",
            "<\xef\xbd\x9chy_video\xe2\x96\x81pad:opensource\xef\xbd\x9c>",
            tpl.multimodal.image_tag.slice(),
            tpl.multimodal.video_tag.slice(),
        };
        for (needles) |needle| {
            if (needle.len == 0) continue;
            if (std.mem.indexOf(u8, prompt, needle)) |idx| {
                var suffix = prompt[idx + needle.len ..];
                if (std.mem.eql(u8, needle, "<|unused_200054|>") and
                    std.mem.startsWith(u8, suffix, "<|end_message|><|end_message|>"))
                {
                    suffix = suffix["<|end_message|>".len..];
                }
                return .{ .prefix = prompt[0..idx], .suffix = suffix };
            }
        }
        return .{ .prefix = prompt, .suffix = &.{} };
    }

    fn selectLoraAdapter(
        self: *ServeRunner,
        lora_adapter: ?[]const u8,
        stream: *aminfer.server.TokenStream,
    ) bool {
        const reg_opt: ?*const aminfer.lora.LoraRegistry = switch (self.target) {
            .qwen3 => |m| m.lora_registry,
            .graph => |g| g.lora_registry,
        };
        const slot_id: u32 = if (lora_adapter) |adp| blk: {
            const reg = reg_opt orelse {
                stream.fail("requested LoRA adapter not loaded");
                return false;
            };
            break :blk reg.findSlotByName(adp) orelse {
                stream.fail("requested LoRA adapter not found");
                return false;
            };
        } else aminfer.lora.NO_ADAPTER;

        switch (self.target) {
            .qwen3 => |m| m.setActiveLoraSlot(slot_id),
            .graph => |g| g.setActiveLoraSlot(slot_id),
        }
        return true;
    }

    fn clearLoraAdapter(self: *ServeRunner) void {
        switch (self.target) {
            .qwen3 => |m| m.setActiveLoraSlot(aminfer.lora.NO_ADAPTER),
            .graph => |g| g.setActiveLoraSlot(aminfer.lora.NO_ADAPTER),
        }
    }

    fn runSingleStreamDecodeLoop(
        self: *ServeRunner,
        job: *const aminfer.server.InferenceJob,
        stream: *aminfer.server.TokenStream,
        prompt_len_u32: u32,
        max_gen: u32,
        first_tok: u32,
        use_constrained: bool,
        gstate: *aminfer.grammar.GrammarState,
    ) void {
        var stop_hb: aminfer.sampling.StopHoldback = .{};
        const emit_res0 = if (job.stop_config.count > 0)
            self.emitTokenWithStop(stream, first_tok, job.ignore_eos, job.stop_config, &stop_hb)
        else
            self.emitToken(stream, first_tok, job.ignore_eos);
        switch (emit_res0) {
            .stop => {
                stream.finish(.stop, prompt_len_u32);
                return;
            },
            .cancelled => return,
            .ok => {},
        }

        var next_tok: u32 = first_tok;
        var pos: u32 = prompt_len_u32;
        var emitted: u32 = 1;
        var thinking_cutoff_injected = false;
        const cutoff_gs: ?*aminfer.grammar.GrammarState = if (use_constrained and job.grammar_program != null) gstate else null;
        if (!thinking_cutoff_injected and emitted < max_gen and stream.thinkingBudgetExceeded()) {
            thinking_cutoff_injected = true;
            if (!self.injectThinkingCutoffIntoKv(&next_tok, &pos, stream, job, cutoff_gs)) return;
        }
        while (emitted < max_gen and !stream.isCancelled()) {
            const greedy_tok = switch (self.target) {
                .qwen3 => |m| m.stepDecode(next_tok, pos) catch {
                    stream.fail("decode step failed");
                    return;
                },
                .graph => |g| g.stepDecode(next_tok, pos) catch {
                    stream.fail("graph decode step failed");
                    return;
                },
            };
            next_tok = if (use_constrained) blk: {
                break :blk self.sampleConstrainedStep(job, gstate) orelse {
                    stream.fail("constrained sampling failed");
                    return;
                };
            } else if (job.temperature > 0.0) blk: {
                break :blk switch (self.target) {
                    .qwen3 => |m| m.sampleFromLastLogits(job.temperature, job.rng.random(), self.p_res) catch {
                        stream.fail("sampling failed");
                        return;
                    },
                    .graph => |g| g.sampleFromLastLogits(job.temperature, job.rng.random(), self.p_res) catch {
                        stream.fail("sampling failed");
                        return;
                    },
                };
            } else greedy_tok;
            if (self.target == .graph) {
                observeGraphLoopCdToken(self.target.graph, self.tok, next_tok);
            }
            self.recordSteadyStep();
            pos += 1;
            const emit_res = if (job.stop_config.count > 0)
                self.emitTokenWithStop(stream, next_tok, job.ignore_eos, job.stop_config, &stop_hb)
            else
                self.emitToken(stream, next_tok, job.ignore_eos);
            switch (emit_res) {
                .stop => {
                    stream.finish(.stop, prompt_len_u32);
                    return;
                },
                .cancelled => return,
                .ok => {},
            }
            emitted += 1;
            if (!thinking_cutoff_injected and emitted < max_gen and stream.thinkingBudgetExceeded()) {
                thinking_cutoff_injected = true;
                if (!self.injectThinkingCutoffIntoKv(&next_tok, &pos, stream, job, cutoff_gs)) return;
            }
        }
        if (!stream.isCancelled()) {
            stream.finish(.length, prompt_len_u32);
        }
    }

    fn generateMultimodal(
        self: *ServeRunner,
        job: *const aminfer.server.InferenceJob,
        stream: *aminfer.server.TokenStream,
        use_constrained: bool,
    ) void {
        if (self.spec_engine != null) {
            stream.fail("multimodal media attachments are not supported with speculative decoding");
            return;
        }
        const g = switch (self.target) {
            .graph => |gm| gm,
            .qwen3 => {
                stream.fail("multimodal media attachments require a GraphModel with an active vision tower");
                return;
            },
        };
        if (!g.hasVisionTower()) {
            stream.fail("model has no active vision tower (pass --vision-sidecar)");
            return;
        }
        const media_items = job.mediaSlice();
        if (media_items.len == 0) {
            stream.fail("no media attachments provided");
            return;
        }
        const media_sha256 = hashServeMediaSha256(media_items);

        const split = splitVisionPrompt(job.prompt, &self.chat_template);
        const suffix_start = job.prompt.len - split.suffix.len;
        var prefix_ids = aminfer.chat_template.encodePromptSpansRangeWithScratch(
            self.tok,
            &self.encode_scratch,
            job.prompt,
            job.prompt_spans,
            0,
            split.prefix.len,
            self.prompt_ids_buf,
        ) catch {
            stream.fail("multimodal prefix exceeds max_seq_len or tokenizer scratch");
            return;
        };
        var suffix_ids = aminfer.chat_template.encodePromptSpansRangeWithScratch(
            self.tok,
            &self.encode_scratch,
            job.prompt,
            job.prompt_spans,
            suffix_start,
            job.prompt.len,
            self.prompt_ids_buf[prefix_ids.len..],
        ) catch {
            stream.fail("multimodal suffix exceeds max_seq_len or tokenizer scratch");
            return;
        };
        if (prefix_ids.len == 0 and suffix_ids.len == 0) {
            self.prompt_ids_buf[0] = self.bos_token_id orelse 0;
            prefix_ids = self.prompt_ids_buf[0..1];
            suffix_ids = &.{};
        }
        for (prefix_ids) |tid| {
            if (tid >= self.vocab_size) {
                stream.fail("multimodal prefix token ID out of vocabulary range");
                return;
            }
        }
        for (suffix_ids) |tid| {
            if (tid >= self.vocab_size) {
                stream.fail("multimodal suffix token ID out of vocabulary range");
                return;
            }
        }
        const mm_bndry = resolveMultimodalBoundaryOffset(
            self.tok,
            &self.encode_scratch,
            job.prompt,
            job.prompt_spans,
            job.last_user_msg_byte_offset,
            split.prefix.len,
            suffix_start,
            prefix_ids,
            suffix_ids,
            self.boundary_verify_buf,
        );
        const mm_pre_think = resolveMultimodalBoundaryOffset(
            self.tok,
            &self.encode_scratch,
            job.prompt,
            job.prompt_spans,
            resolvePreThinkBoundaryByte(job.prompt, job.starts_in_think),
            split.prefix.len,
            suffix_start,
            prefix_ids,
            suffix_ids,
            self.boundary_verify_buf,
        );

        var gstate: aminfer.grammar.GrammarState = if (job.grammar_program) |gp| gp.initialState() else undefined;
        self.penalty_tracker.reset();
        if (job.sampling.hasPenalties()) {
            self.penalty_tracker.recordSlice(prefix_ids);
            self.penalty_tracker.recordSlice(suffix_ids);
        }

        const vis_norm: aminfer.vision.NormParams = if (g.config.m82_family.isInkling2() or g.config.is_qwen3_5 or g.config.is_qwen4_exp or g.visionTowerConfig().posemb_grid_size > 0 or self.chat_template.dialect == .inkling2)
            aminfer.vision.NormParams.SIGLIP_DEFAULT
        else
            aminfer.vision.NormParams.QWEN_VL_DEFAULT;

        const need_mm_lcd_mask = use_constrained and (job.grammar_program != null or job.sampling.hasLogitBiasBans()) and g.loop_cd.enabled;
        var lcd_mask_ctx: LoopCdMaskCtx = if (need_mm_lcd_mask) .{
            .runner = self,
            .gp = job.grammar_program,
            .gstate = &gstate,
            .logit_bias = job.sampling.logit_bias,
        } else undefined;
        const lcd_mask_cb: ?aminfer.loop_cd.AllowedMaskCallback = if (need_mm_lcd_mask)
            .{ .ctx = &lcd_mask_ctx, .fill_fn = LoopCdMaskCtx.fillFn }
        else
            null;
        g.setLoopCdRowMaskOverride(null, lcd_mask_cb);
        defer g.setLoopCdRowMaskOverride(null, null);

        if (job.endpoint == .completions) {
            g.seedLoopCdAssistantPrefixBytes(job.prompt);
        } else {
            g.seedLoopCdStartInThink(job.starts_in_think);
        }

        // Fast path: zero-decode, zero-ViT lookup in VisionEmbedCache BEFORE ImageIO / VideoToolbox.
        const cached_mm = g.tryPrefillMultimodalCached(
            self.allocator,
            prefix_ids,
            suffix_ids,
            media_sha256,
            .{
                .norm = vis_norm,
                .compute_logits = true,
                .boundary_in_prefix_tokens = mm_bndry.in_prefix,
                .boundary_in_suffix_tokens = mm_bndry.in_suffix,
                .pre_turn_end_in_suffix_tokens = mm_pre_think.in_suffix,
            },
        ) catch {
            stream.fail("multimodal cached vision prefill failed");
            return;
        };

        const mm: aminfer.graph.GraphModel.MultimodalPrefillResult = if (cached_mm) |hit_mm|
            hit_mm
        else blk_mm: {
            var frames_buf: [MAX_SERVE_VISION_FRAMES]aminfer.metal.VisionFrame = undefined;
            var frame_count: usize = 0;
            defer for (frames_buf[0..frame_count]) |fr| fr.close();
            defer g.compute.waitIdleBestEffort();

            for (media_items) |item| {
                switch (item.kind) {
                    .image => {
                        if (frame_count >= frames_buf.len) {
                            stream.fail("too many vision frames");
                            return;
                        }
                        frames_buf[frame_count] = aminfer.vision_bridge.decodeImageBytes(g.device, item.data) catch {
                            stream.fail("failed to decode image attachment");
                            return;
                        };
                        frame_count += 1;
                    },
                    .video => {
                        const rem = frames_buf.len - frame_count;
                        if (rem == 0) {
                            stream.fail("too many vision frames");
                            return;
                        }
                        const take = @min(rem, @as(usize, 8));
                        const decoded = aminfer.vision_bridge.decodeVideoBytesInto(
                            g.device,
                            item.data,
                            frames_buf[frame_count .. frame_count + take],
                        ) catch {
                            stream.fail("failed to decode video attachment");
                            return;
                        };
                        frame_count += decoded.len;
                    },
                }
            }
            if (frame_count == 0) {
                stream.fail("no vision frames decoded from attachment");
                return;
            }

            break :blk_mm g.prefillMultimodal(
                self.allocator,
                prefix_ids,
                suffix_ids,
                frames_buf[0..frame_count],
                .{
                    .norm = vis_norm,
                    .compute_logits = true,
                    .media_sha256 = media_sha256,
                    .skip_vision_cache_lookup = true,
                    .boundary_in_prefix_tokens = mm_bndry.in_prefix,
                    .boundary_in_suffix_tokens = mm_bndry.in_suffix,
                    .pre_turn_end_in_suffix_tokens = mm_pre_think.in_suffix,
                },
            ) catch {
                stream.fail("multimodal vision prefill failed");
                return;
            };
        };
        const prompt_len_u32: u32 = mm.total_prompt_tokens;
        if (!stream.setPromptTokensWithCached(prompt_len_u32, mm.reused_prefix_tokens)) return;
        if (prompt_len_u32 + 1 >= self.max_seq_len or job.max_tokens == 0) {
            stream.finish(.length, prompt_len_u32);
            return;
        }
        const max_gen: u32 = @min(job.max_tokens, self.max_seq_len - prompt_len_u32 - 1);

        const next_tok: u32 = if (use_constrained) blk: {
            break :blk self.sampleConstrainedStep(job, &gstate) orelse {
                stream.fail("constrained sampling failed");
                return;
            };
        } else if (job.temperature > 0.0) blk: {
            break :blk g.sampleFromLastLogits(job.temperature, job.rng.random(), self.p_res) catch {
                stream.fail("sampling failed");
                return;
            };
        } else mm.first_token;
        observeGraphLoopCdToken(g, self.tok, next_tok);

        self.runSingleStreamDecodeLoop(job, stream, prompt_len_u32, max_gen, next_tok, use_constrained, &gstate);
    }

    fn generate(
        self: *ServeRunner,
        job: *const aminfer.server.InferenceJob,
        stream: *aminfer.server.TokenStream,
    ) void {
        if (self.model_mutex) |mtx| _ = std.c.pthread_mutex_lock(mtx);
        defer if (self.model_mutex) |mtx| {
            _ = std.c.pthread_mutex_unlock(mtx);
        };
        defer if (self.server_ptr) |s| {
            if (self.target == .qwen3) {
                s.setRetiredQ8Chunks(self.target.qwen3.retiredKvChunks());
            }
        };

        // W19/W30 per-request LoRA selection (`active_adapters == 0` or `lora_adapter == null`
        // keeps `active_lora_slot = NO_ADAPTER` for the zero-overhead outside-layer-loop bypass).
        if (!self.selectLoraAdapter(job.lora_adapter, stream)) return;
        defer self.clearLoraAdapter();

        const lcd_cfg = loopCdConfigFromHttp(job.loop_cd);
        if (self.target == .graph) {
            self.target.graph.setLoopCdConfig(lcd_cfg) catch {
                stream.fail("invalid loop_cd configuration");
                return;
            };
        }
        defer if (self.target == .graph) {
            self.target.graph.setLoopCdConfig(self.loop_cd_defaults) catch |err| {
                std.debug.panic("ServeRunner failed to reset loop_cd_defaults: {}", .{err});
            };
        };
        if (self.spec_engine) |eng| {
            eng.setLoopCdConfig(lcd_cfg) catch {
                stream.fail("invalid loop_cd configuration");
                return;
            };
        }
        defer if (self.spec_engine) |eng| {
            eng.setLoopCdConfig(self.loop_cd_defaults) catch |err| {
                std.debug.panic("ServeRunner failed to reset SpecEngine loop_cd_defaults: {}", .{err});
            };
        };

        const use_constrained = (job.grammar_program != null) or
            job.sampling.hasPenalties() or
            job.sampling.logit_bias.len > 0 or
            job.sampling.top_p < 1.0 or
            job.sampling.top_k > 0 or
            job.sampling.min_p > 0.0;

        if (job.media_count > 0) {
            if (self.spec_engine) |eng| eng.reset();
            self.generateMultimodal(job, stream, use_constrained);
            return;
        }

        var prompt_ids: []const u32 = if (job.endpoint == .completions and job.prompt_token_ids != null) blk: {
            const raw_ids = job.prompt_token_ids.?;
            if (raw_ids.len > self.prompt_ids_buf.len) {
                stream.failWithKind(.context_length_exceeded, "prompt token array exceeds max_seq_len");
                return;
            }
            const tok_cap = self.tok.vocabSize();
            for (raw_ids) |tid| {
                if (tid >= self.vocab_size or tid >= tok_cap) {
                    stream.failWithKind(.invalid_request, "prompt token ID out of vocabulary range");
                    return;
                }
            }
            break :blk raw_ids;
        } else aminfer.chat_template.encodePromptSpansWithScratch(
            self.tok,
            &self.encode_scratch,
            job.prompt,
            job.prompt_spans,
            self.prompt_ids_buf,
        ) catch {
            stream.failWithKind(.context_length_exceeded, "prompt exceeds max_seq_len or tokenizer scratch");
            return;
        };
        for (prompt_ids) |tid| {
            if (tid >= self.vocab_size) {
                stream.failWithKind(.invalid_request, "prompt token ID out of model vocabulary range");
                return;
            }
        }
        if (prompt_ids.len == 0) {
            self.prompt_ids_buf[0] = self.bos_token_id orelse 0;
            prompt_ids = self.prompt_ids_buf[0..1];
        }
        if (prompt_ids.len + 1 >= self.max_seq_len) {
            stream.failWithKind(.context_length_exceeded, "prompt exceeds max_seq_len");
            return;
        }
        const prompt_len_u32: u32 = @intCast(prompt_ids.len);
        const room: u32 = self.max_seq_len - prompt_len_u32 - 1;
        const max_gen: u32 = @min(job.max_tokens, room);
        if (max_gen == 0) {
            if (!stream.setPromptTokens(prompt_len_u32)) return;
            stream.finish(.length, prompt_len_u32);
            return;
        }

        if (self.spec_engine != null and !job.sampling.logprobs and job.sampling.top_logprobs == 0) {
            const eng = self.spec_engine.?;
            if (use_constrained) {
                var samp_p = job.sampling;
                samp_p.temperature = job.temperature;
                eng.setConstraints(.{
                    .grammar_program = job.grammar_program,
                    .vocab_index = if (self.vocab_index) |*vi| vi else null,
                    .pc_mask_cache = if (self.pc_mask_cache) |*cache| cache else null,
                    .token_bytes_fn = if (job.grammar_program != null) serveTokenBytesForSpec else tokenBytesForSpecLoopCd,
                    .token_bytes_ctx = self.tok,
                    .eos_token_ids = self.stop_tokens[0..self.stop_token_count],
                    .sampling = samp_p,
                    .prompt_history = prompt_ids,
                });
            } else if (lcd_cfg.enabled) {
                eng.setConstraints(.{
                    .token_bytes_fn = tokenBytesForSpecLoopCd,
                    .token_bytes_ctx = self.tok,
                    .sampling = .{ .temperature = job.temperature },
                });
            } else {
                eng.clearConstraints();
            }
            defer eng.clearConstraints();

            const boundary_tok: ?u32 = if (self.target == .graph)
                resolveVerifiedBoundaryToken(
                    self.tok,
                    &self.encode_scratch,
                    job.prompt,
                    job.prompt_spans,
                    job.last_user_msg_byte_offset,
                    prompt_ids,
                    self.boundary_verify_buf,
                )
            else
                null;
            if (self.target != .graph) {
                eng.reset();
            }
            eng.setActiveNgramDomain(job.ngram_domain);
            eng.config.temperature = job.temperature;
            if (job.endpoint == .completions) {
                if (job.prompt_token_ids != null) {
                    seedSpecLoopCdFromTokenIds(eng, self.tok, prompt_ids);
                } else {
                    eng.seedLoopCdAssistantPrefixBytes(job.prompt);
                }
            } else {
                eng.seedLoopCdStartInThink(job.starts_in_think);
            }
            const rng_opt: ?std.Random = if (job.temperature > 0.0) job.rng.random() else null;
            const first_tok = if (self.target == .graph)
                eng.prefillIncrementalWithOptions(prompt_ids, rng_opt, .{
                    .media_digest = 0,
                    .boundary_snapshot_pos = boundary_tok,
                    .save_end_snapshot_slot = 1,
                }) catch {
                    stream.fail("speculative prefill failed");
                    return;
                }
            else
                eng.prefill(prompt_ids, rng_opt) catch {
                    stream.fail("speculative prefill failed");
                    return;
                };
            if (!stream.setPromptTokensWithCached(prompt_len_u32, eng.last_reused_prefix_tokens)) return;

            var stop_hb: aminfer.sampling.StopHoldback = .{};
            switch (self.emitTokenWithStop(stream, first_tok, job.ignore_eos, job.stop_config, &stop_hb)) {
                .stop => {
                    stream.finish(.stop, prompt_len_u32);
                    return;
                },
                .cancelled => return,
                .ok => {},
            }
            var emitted: u32 = 1;
            var spec_cutoff_injected = false;
            var fallback_pos: u32 = eng.next_pos;
            var fallback_tok: u32 = eng.last_token;
            var fallback_gstate: aminfer.grammar.GrammarState = eng.grammar_state;
            const need_spec_fb_lcd_mask = (self.target == .graph and use_constrained and (job.grammar_program != null or job.sampling.hasLogitBiasBans()) and lcd_cfg.enabled);
            var spec_fb_lcd_ctx: LoopCdMaskCtx = if (need_spec_fb_lcd_mask) .{
                .runner = self,
                .gp = job.grammar_program,
                .gstate = &fallback_gstate,
                .logit_bias = job.sampling.logit_bias,
            } else undefined;
            const spec_fb_lcd_cb: ?aminfer.loop_cd.AllowedMaskCallback = if (need_spec_fb_lcd_mask)
                .{ .ctx = &spec_fb_lcd_ctx, .fill_fn = LoopCdMaskCtx.fillFn }
            else
                null;
            defer if (self.target == .graph) {
                self.target.graph.setLoopCdRowMaskOverride(null, null);
            };
            const fb_gs_ptr: ?*aminfer.grammar.GrammarState = if (use_constrained and job.grammar_program != null) &fallback_gstate else null;
            if (!spec_cutoff_injected and stream.thinkingBudgetExceeded()) {
                spec_cutoff_injected = true;
                if (eng.pearl_rt) |prt| prt.waitIdle();
                fallback_gstate = eng.grammar_state;
                self.penalty_tracker.* = eng.penalty_tracker.*;
                if (self.target == .graph) {
                    self.target.graph.loop_cd_think = eng.loop_cd_think;
                    if (self.target.graph.m82) |rt| rt.loop_cd_think = eng.loop_cd_think;
                    self.target.graph.setLoopCdRowMaskOverride(null, spec_fb_lcd_cb);
                }
                if (!self.injectThinkingCutoffIntoKv(&fallback_tok, &fallback_pos, stream, job, fb_gs_ptr)) return;
            }
            while (emitted < max_gen and !stream.isCancelled()) {
                if (spec_cutoff_injected) {
                    const greedy_fb = switch (self.target) {
                        .qwen3 => |m| m.stepDecode(fallback_tok, fallback_pos) catch {
                            stream.fail("decode step failed");
                            return;
                        },
                        .graph => |g| g.stepDecode(fallback_tok, fallback_pos) catch {
                            stream.fail("graph decode step failed");
                            return;
                        },
                    };
                    fallback_tok = if (use_constrained) blk: {
                        break :blk self.sampleConstrainedStep(job, &fallback_gstate) orelse {
                            stream.fail("constrained sampling failed");
                            return;
                        };
                    } else if (job.temperature > 0.0) blk: {
                        break :blk switch (self.target) {
                            .qwen3 => |m| m.sampleFromLastLogits(job.temperature, job.rng.random(), self.p_res) catch {
                                stream.fail("sampling failed");
                                return;
                            },
                            .graph => |g| g.sampleFromLastLogits(job.temperature, job.rng.random(), self.p_res) catch {
                                stream.fail("sampling failed");
                                return;
                            },
                        };
                    } else greedy_fb;
                    if (self.target == .graph) {
                        observeGraphLoopCdToken(self.target.graph, self.tok, fallback_tok);
                    }
                    self.recordSteadyStep();
                    fallback_pos += 1;
                    switch (self.emitTokenWithStop(stream, fallback_tok, job.ignore_eos, job.stop_config, &stop_hb)) {
                        .stop => {
                            stream.finish(.stop, prompt_len_u32);
                            return;
                        },
                        .cancelled => return,
                        .ok => {},
                    }
                    emitted += 1;
                    continue;
                }
                const rem: usize = max_gen - emitted;
                const cap = @min(rem, self.round_buf.len);
                const rs = eng.stepRound(rng_opt, self.round_buf[0..cap]) catch {
                    stream.fail("speculative decode round failed");
                    return;
                };
                self.recordSteadyStep();
                for (self.round_buf[0..rs.emitted_count]) |tid| {
                    switch (self.emitTokenWithStop(stream, tid, job.ignore_eos, job.stop_config, &stop_hb)) {
                        .stop => {
                            stream.finish(.stop, prompt_len_u32);
                            return;
                        },
                        .cancelled => return,
                        .ok => {},
                    }
                    emitted += 1;
                    if (emitted >= max_gen) break;
                }
                if (!spec_cutoff_injected and emitted < max_gen and stream.thinkingBudgetExceeded()) {
                    spec_cutoff_injected = true;
                    if (eng.pearl_rt) |prt| prt.waitIdle();
                    fallback_pos = eng.next_pos;
                    fallback_tok = eng.last_token;
                    fallback_gstate = eng.grammar_state;
                    self.penalty_tracker.* = eng.penalty_tracker.*;
                    if (self.target == .graph) {
                        self.target.graph.loop_cd_think = eng.loop_cd_think;
                        if (self.target.graph.m82) |rt| rt.loop_cd_think = eng.loop_cd_think;
                        self.target.graph.setLoopCdRowMaskOverride(null, spec_fb_lcd_cb);
                    }
                    if (!self.injectThinkingCutoffIntoKv(&fallback_tok, &fallback_pos, stream, job, fb_gs_ptr)) return;
                }
            }
            if (!stream.isCancelled()) {
                stream.finish(.length, prompt_len_u32);
            }
            return;
        }

        if (self.ngram_registry) |reg| {
            queryNgramPromptTail(reg, self.tok, job.ngram_domain, prompt_ids, &self.ngram_query_errors);
        }

        var gstate: aminfer.grammar.GrammarState = if (use_constrained and job.grammar_program != null)
            job.grammar_program.?.initialState()
        else
            undefined;
        const need_std_lcd_mask = (self.target == .graph and use_constrained and (job.grammar_program != null or job.sampling.hasLogitBiasBans()) and lcd_cfg.enabled);
        var lcd_mask_ctx: LoopCdMaskCtx = if (need_std_lcd_mask) .{
            .runner = self,
            .gp = job.grammar_program,
            .gstate = &gstate,
            .logit_bias = job.sampling.logit_bias,
        } else undefined;
        const lcd_mask_cb: ?aminfer.loop_cd.AllowedMaskCallback = if (need_std_lcd_mask)
            .{ .ctx = &lcd_mask_ctx, .fill_fn = LoopCdMaskCtx.fillFn }
        else
            null;
        defer if (self.target == .graph) {
            self.target.graph.setLoopCdRowMaskOverride(null, null);
        };
        self.penalty_tracker.reset();
        if (use_constrained and job.sampling.hasPenalties()) {
            self.penalty_tracker.recordSlice(prompt_ids);
        }

        var reused_prefix_tokens: u32 = 0;
        const greedy_first = switch (self.target) {
            .qwen3 => |m| blk: {
                m.seq_len = 0;
                break :blk m.prefillPrompt(prompt_ids, true) catch {
                    stream.fail("prefill failed");
                    return;
                };
            },
            .graph => |g| blk: {
                if (self.spec_engine) |eng| eng.reset();
                const boundary_tok = resolveVerifiedBoundaryToken(
                    self.tok,
                    &self.encode_scratch,
                    job.prompt,
                    job.prompt_spans,
                    job.last_user_msg_byte_offset,
                    prompt_ids,
                    self.boundary_verify_buf,
                );
                const prep = g.prepareSerialPrefixEx(prompt_ids, 0, false) catch {
                    stream.fail("graph prefix prepare failed");
                    return;
                };
                reused_prefix_tokens = prep.start_pos;
                g.setLoopCdRowMaskOverride(null, lcd_mask_cb);
                if (job.endpoint == .completions) {
                    if (job.prompt_token_ids != null) {
                        seedGraphLoopCdFromTokenIds(g, self.tok, prompt_ids);
                    } else {
                        g.seedLoopCdAssistantPrefixBytes(job.prompt);
                    }
                } else {
                    g.seedLoopCdStartInThink(job.starts_in_think);
                }
                var cur_pos: usize = prep.start_pos;
                if (boundary_tok) |b_tok| {
                    const b_usize: usize = b_tok;
                    const slot0_snap = g.serial_prefix_snapshots[0];
                    if (b_usize > cur_pos and b_usize < prompt_ids.len and (!slot0_snap.valid or b_usize <= slot0_snap.seq_len)) {
                        _ = prefillGraphSegmentWithDiskBoundaries(g, prompt_ids, cur_pos, b_usize, false) catch {
                            stream.fail("graph prefill failed");
                            return;
                        };
                        _ = g.saveSerialPrefixSnapshot(0) catch {
                            stream.fail("graph snapshot save failed");
                            return;
                        };
                        cur_pos = b_usize;
                    }
                }
                const pre_think_tok = resolveVerifiedBoundaryToken(
                    self.tok,
                    &self.encode_scratch,
                    job.prompt,
                    job.prompt_spans,
                    resolvePreThinkBoundaryByte(job.prompt, job.starts_in_think),
                    prompt_ids,
                    self.boundary_verify_buf,
                );
                var saved_pre_think_slot1 = false;
                if (pre_think_tok) |t_tok| {
                    const t_usize: usize = t_tok;
                    if (t_usize > cur_pos and t_usize < prompt_ids.len) {
                        _ = prefillGraphSegmentWithDiskBoundaries(g, prompt_ids, cur_pos, t_usize, false) catch {
                            stream.fail("graph prefill failed");
                            return;
                        };
                        _ = g.saveSerialPrefixSnapshot(1) catch {
                            stream.fail("graph snapshot save failed");
                            return;
                        };
                        cur_pos = t_usize;
                        saved_pre_think_slot1 = true;
                    }
                }
                const tok0 = prefillGraphSegmentWithDiskBoundaries(g, prompt_ids, cur_pos, prompt_ids.len, true) catch {
                    stream.fail("graph prefill failed");
                    return;
                };
                if (!saved_pre_think_slot1) {
                    _ = g.saveSerialPrefixSnapshot(1) catch {
                        stream.fail("graph snapshot save failed");
                        return;
                    };
                }
                break :blk tok0;
            },
        };
        const next_tok: u32 = if (use_constrained) blk: {
            break :blk self.sampleConstrainedStep(job, &gstate) orelse {
                stream.fail("constrained sampling failed");
                return;
            };
        } else if (job.temperature > 0.0) blk: {
            break :blk switch (self.target) {
                .qwen3 => |m| m.sampleFromLastLogits(job.temperature, job.rng.random(), self.p_res) catch {
                    stream.fail("sampling failed");
                    return;
                },
                .graph => |g| g.sampleFromLastLogits(job.temperature, job.rng.random(), self.p_res) catch {
                    stream.fail("sampling failed");
                    return;
                },
            };
        } else greedy_first;
        if (self.target == .graph) {
            observeGraphLoopCdToken(self.target.graph, self.tok, next_tok);
        }
        if (!stream.setPromptTokensWithCached(prompt_len_u32, reused_prefix_tokens)) return;

        self.runSingleStreamDecodeLoop(job, stream, prompt_len_u32, max_gen, next_tok, use_constrained, &gstate);
    }
};

/// Zero-allocation `C14` continuous-batching runner bridging `Qwen3BatchRuntime` or
/// `GraphBatchRuntime` + `Tokenizer` + `DomainNgramRegistry` into `Server.runBatchedWorkerLoop`.
const BatchServeRunner = struct {
    const PendingJobMeta = struct {
        active: bool = false,
        request_id: u64 = 0,
        prompt_ptr: ?[*]const u32 = null,
        seq: u64 = 0,
        lora_slot: u32 = aminfer.lora.NO_ADAPTER,
        grammar_program: ?*const aminfer.grammar.GrammarProgram = null,
        sampling: aminfer.sampling.SamplingParams = .{},
        rng: ?*aminfer.rng.RequestRng = null,
        constrained: bool = false,
        loop_cd: aminfer.loop_cd.LoopCdConfig = .{},
        prompt_bytes: []const u8 = "",
        is_completions: bool = false,
        is_token_id_prompt: bool = false,
        starts_in_think: bool = false,
    };

    const SlotConstraint = struct {
        active: bool = false,
        prompt_recorded: bool = false,
        request_id: u64 = 0,
        grammar_program: ?*const aminfer.grammar.GrammarProgram = null,
        gstate: aminfer.grammar.GrammarState = undefined,
        sampling: aminfer.sampling.SamplingParams = .{},
        rng: ?*aminfer.rng.RequestRng = null,
    };

    const SlotThinkingCutoff = struct {
        injected: bool = false,
        next_idx: u8 = 0,
        len: u8 = 0,
    };

    inner_backend: aminfer.batch_scheduler.BatchBackend,
    qwen3_batch_rt: ?*aminfer.qwen3.Qwen3BatchRuntime = null,
    graph_batch_rt: ?*aminfer.graph.GraphBatchRuntime = null,
    gpu_sampler: ?aminfer.sampler.GpuSampler = null,
    batch_row_reqs: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]aminfer.sampler.RowRequest = @splat(.{}),
    batch_slot_indices: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]usize = @splat(0),
    model_mutex: ?*std.c.pthread_mutex_t = null,
    server_ptr: ?*aminfer.server.Server = null,
    ngram_registry: ?*aminfer.ngram_nvme.DomainNgramRegistry,
    tok: *const aminfer.tokenizer.Tokenizer,
    chat_template: aminfer.chat_template.ChatTemplate,
    thinking_close_ids: [16]u32,
    thinking_close_len: u8,
    vocab_size: u32,
    bos_token_id: ?u32,
    max_seq_len: u32,
    stop_tokens: [aminfer.batch_scheduler.MAX_STOP_TOKENS]u32,
    stop_token_count: u8,
    encode_scratch: aminfer.tokenizer.EncodeScratch,
    boundary_verify_buf: []u32,
    p_res: []f32,
    sampler_cand_ids: []u32,
    grammar_mask: []u32,
    vocab_index: ?aminfer.grammar.VocabIndex,
    pc_mask_cache: ?aminfer.grammar.PcMaskCache,
    pending_jobs: [aminfer.batch_scheduler.MAX_BATCH_SLOTS * 2]PendingJobMeta = @splat(.{}),
    pending_seq: u64 = 0,
    slot_constraints: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]SlotConstraint = @splat(.{}),
    slot_penalties: []aminfer.sampling.DefaultPenaltyTracker,
    slot_thinking_cutoff: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]SlotThinkingCutoff = @splat(.{}),
    loop_cd_defaults: aminfer.loop_cd.LoopCdConfig = .{},
    slot_loop_cd: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]aminfer.loop_cd.LoopCdConfig = @splat(.{}),
    slot_seed_from_tokens: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]bool = @splat(false),
    slot_bind_failed: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]bool = @splat(false),
    active_loop_cd_mask_slots: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u16 = @splat(0),
    active_loop_cd_mask_count: usize = 0,
    boundary_fallback_count: u64 = 0,
    steady_steps: u64 = 0,
    steady_heap_start: ?aminfer.vmstat.Snapshot = null,
    steady_heap_end: ?aminfer.vmstat.Snapshot = null,
    vmstat_errors: u64 = 0,
    ngram_query_errors: u64 = 0,

    fn init(
        allocator: std.mem.Allocator,
        inner_backend: aminfer.batch_scheduler.BatchBackend,
        ngram_registry: ?*aminfer.ngram_nvme.DomainNgramRegistry,
        tok: *const aminfer.tokenizer.Tokenizer,
        chat_tpl: aminfer.chat_template.ChatTemplate,
        vocab_size: u32,
        bos_token_id: ?u32,
        eos_token_id: ?u32,
        max_seq_len: u32,
    ) !BatchServeRunner {
        var encode_scratch = try aminfer.tokenizer.EncodeScratch.init(
            allocator,
            @max(@as(usize, 8192), @min(@as(usize, max_seq_len) * 2, 262_144)),
        );
        errdefer encode_scratch.deinit(allocator);
        const boundary_verify_buf = try allocator.alloc(u32, @max(@as(usize, 1), @as(usize, max_seq_len)));
        errdefer allocator.free(boundary_verify_buf);
        const v_cap = @max(@as(usize, 1), @max(@as(usize, vocab_size), tok.vocabSize()));
        const p_res = try allocator.alloc(f32, v_cap);
        errdefer allocator.free(p_res);
        const sampler_cand_ids = try allocator.alloc(u32, v_cap);
        errdefer allocator.free(sampler_cand_ids);
        const mask_words = @max(@as(usize, 1), (v_cap + 31) / 32);
        const grammar_mask = try allocator.alloc(u32, mask_words);
        errdefer allocator.free(grammar_mask);
        const slot_penalties = try allocator.alloc(
            aminfer.sampling.DefaultPenaltyTracker,
            aminfer.batch_scheduler.MAX_BATCH_SLOTS,
        );
        errdefer allocator.free(slot_penalties);
        for (slot_penalties) |*sp| sp.* = aminfer.sampling.DefaultPenaltyTracker.init();

        var stop_tokens: [aminfer.batch_scheduler.MAX_STOP_TOKENS]u32 = @splat(0);
        var stop_cnt: u8 = 0;
        const tpl_eos_id: ?u32 = blk: {
            const s = chat_tpl.eos_token.slice();
            break :blk if (s.len > 0) tok.addedTokenId(s) else null;
        };
        const candidates = [_]?u32{
            eos_token_id,
            tpl_eos_id,
            tok.addedTokenId("<|im_end|>"),
            tok.addedTokenId("<|endoftext|>"),
        };
        for (candidates) |maybe_id| {
            const id = maybe_id orelse continue;
            var dup = false;
            for (stop_tokens[0..stop_cnt]) |existing| {
                if (existing == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and stop_cnt < stop_tokens.len) {
                stop_tokens[stop_cnt] = id;
                stop_cnt += 1;
            }
        }

        // Pre-tokenize dialect thinking-close delimiter once at startup (0 hot-path allocs).
        var thinking_close_ids: [16]u32 = @splat(0);
        var thinking_close_len: u8 = 0;
        const close_str = chat_tpl.thinkingCloseInjection();
        if (close_str.len > 0) {
            if (tok.encodeWithScratch(&encode_scratch, close_str, &thinking_close_ids)) |ids| {
                thinking_close_len = @intCast(ids.len);
            } else |_| {}
        }

        const vocab_index: ?aminfer.grammar.VocabIndex = if (aminfer.grammar.VocabIndex.initFromTokenizer(
            allocator,
            tok,
            stop_tokens[0..stop_cnt],
        )) |vi| vi else |_| null;
        const pc_mask_cache: ?aminfer.grammar.PcMaskCache = blk: {
            if (vocab_index == null) break :blk null;
            break :blk aminfer.grammar.PcMaskCache.init(allocator, vocab_size, GRAMMAR_PC_CACHE_SLOTS) catch |err| switch (err) {
                error.OutOfMemory => null,
                error.EmptyVocab, error.VocabTooLarge => null,
            };
        };

        return .{
            .inner_backend = inner_backend,
            .ngram_registry = ngram_registry,
            .tok = tok,
            .chat_template = chat_tpl,
            .thinking_close_ids = thinking_close_ids,
            .thinking_close_len = thinking_close_len,
            .vocab_size = vocab_size,
            .bos_token_id = bos_token_id,
            .max_seq_len = max_seq_len,
            .stop_tokens = stop_tokens,
            .stop_token_count = stop_cnt,
            .encode_scratch = encode_scratch,
            .boundary_verify_buf = boundary_verify_buf,
            .p_res = p_res,
            .sampler_cand_ids = sampler_cand_ids,
            .grammar_mask = grammar_mask,
            .vocab_index = vocab_index,
            .pc_mask_cache = pc_mask_cache,
            .slot_penalties = slot_penalties,
        };
    }

    fn deinit(self: *BatchServeRunner, allocator: std.mem.Allocator) void {
        if (self.gpu_sampler) |*gs| {
            gs.close();
            self.gpu_sampler = null;
        }
        if (self.pc_mask_cache) |*cache| cache.deinit(allocator);
        if (self.vocab_index) |*vi| vi.deinit(allocator);
        allocator.free(self.slot_penalties);
        allocator.free(self.grammar_mask);
        allocator.free(self.sampler_cand_ids);
        allocator.free(self.p_res);
        allocator.free(self.boundary_verify_buf);
        self.encode_scratch.deinit(allocator);
    }

    fn initGpuSamplerForBatch(
        self: *BatchServeRunner,
        device: aminfer.metal.Device,
        library: aminfer.metal.Library,
        compute: *aminfer.metal.Compute,
        vocab_size: u32,
        max_slots: u32,
    ) !void {
        if (vocab_size == 0 or vocab_size > aminfer.sampler.MAX_VOCAB_SIZE) return;
        const slots = @min(max_slots, aminfer.batch_scheduler.MAX_BATCH_SLOTS);
        if (slots == 0) return;
        if (aminfer.sampler.GpuSampler.initStandalone(device, library, .{
            .max_vocab_size = vocab_size,
            .max_batch_slots = slots,
        })) |gs| {
            var gs_mut = gs;
            if (gs_mut.registerResident(compute.*)) {
                self.gpu_sampler = gs_mut;
            } else |err| {
                gs_mut.close();
                return err;
            }
        } else |err| switch (err) {
            error.BudgetExceeded, error.OutOfMemory, error.Overflow => {},
            else => |e| return e,
        }
    }

    fn recordPendingJob(self: *BatchServeRunner, meta: PendingJobMeta) void {
        self.pending_seq += 1;
        var entry = meta;
        entry.active = true;
        entry.seq = self.pending_seq;

        var free_idx: ?usize = null;
        var oldest_idx: usize = 0;
        for (&self.pending_jobs, 0..) |*p, idx| {
            if (p.active) {
                if ((entry.request_id != 0 and p.request_id == entry.request_id) or
                    (entry.prompt_ptr != null and p.prompt_ptr == entry.prompt_ptr))
                {
                    p.* = entry;
                    return;
                }
                if (!self.pending_jobs[oldest_idx].active or p.seq < self.pending_jobs[oldest_idx].seq) {
                    oldest_idx = idx;
                }
            } else if (free_idx == null) {
                free_idx = idx;
            }
        }
        self.pending_jobs[free_idx orelse oldest_idx] = entry;
    }

    fn takePendingJob(
        self: *BatchServeRunner,
        request_id: ?u64,
        prompt_ptr: ?[*]const u32,
    ) ?PendingJobMeta {
        var req_idx: ?usize = null;
        var ptr_idx: ?usize = null;
        var oldest_idx: ?usize = null;
        for (&self.pending_jobs, 0..) |*p, idx| {
            if (!p.active) continue;
            if (request_id) |rid| {
                if (rid != 0 and p.request_id == rid) {
                    if (req_idx == null or p.seq < self.pending_jobs[req_idx.?].seq) req_idx = idx;
                }
            }
            if (prompt_ptr) |ptr| {
                if (p.prompt_ptr != null and p.prompt_ptr.? == ptr) {
                    if (ptr_idx == null or p.seq < self.pending_jobs[ptr_idx.?].seq) ptr_idx = idx;
                }
            }
            if (oldest_idx == null or p.seq < self.pending_jobs[oldest_idx.?].seq) {
                oldest_idx = idx;
            }
        }
        const pick = req_idx orelse ptr_idx orelse oldest_idx orelse return null;
        const meta = self.pending_jobs[pick];
        self.pending_jobs[pick].active = false;
        return meta;
    }

    fn fillSlotAllowedMask(self: *BatchServeRunner, sid: u16) ?[]const u32 {
        if (sid >= self.slot_constraints.len) return null;
        var sc = &self.slot_constraints[sid];
        if (!sc.active) return null;
        const has_bans = sc.sampling.hasLogitBiasBans();
        if (sc.grammar_program == null and !has_bans) return null;
        const v_len: usize = @max(@as(usize, self.vocab_size), 1);
        const mask_len = @min(self.grammar_mask.len, (v_len + 31) / 32);
        if (mask_len == 0) return null;
        const mask = self.grammar_mask[0..mask_len];
        if (sc.grammar_program) |gp| {
            const vi = &(self.vocab_index orelse return null);
            vi.fillAllowedTokenBitmaskCached(gp, &sc.gstate, if (self.pc_mask_cache) |*cache| cache else null, mask);
        } else {
            aminfer.grammar.allowAllTokens(mask, v_len);
        }
        if (has_bans) sc.sampling.applyLogitBiasBansToMask(v_len, mask);
        return mask;
    }

    fn loopCdPrefillAllowedMaskCb(ctx: *anyopaque, _: u32) ?[]const u32 {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        if (self.active_loop_cd_mask_count == 0) return null;
        return self.fillSlotAllowedMask(self.active_loop_cd_mask_slots[0]);
    }

    fn loopCdBatchAllowedMaskCb(ctx: *anyopaque, row_idx: u32) ?[]const u32 {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        if (row_idx >= self.active_loop_cd_mask_count) return null;
        return self.fillSlotAllowedMask(self.active_loop_cd_mask_slots[row_idx]);
    }

    fn slotLoopGroupKey(self: *const BatchServeRunner, bi: usize, sid: u16) u64 {
        const grt = self.graph_batch_rt orelse return 0;
        if (grt.slot_mla_kv.len > 0) return @intCast(bi);
        const slot_cfg = if (sid < self.slot_loop_cd.len) self.slot_loop_cd[sid] else self.loop_cd_defaults;
        const loops_key: u32 = if (grt.model.configured_max_loops > 1)
            slot_cfg.effectiveMaxLoops(grt.model.configured_max_loops)
        else
            slot_cfg.max_loops_override;
        return loops_key;
    }

    fn seedSlotThinkTracker(
        self: *const BatchServeRunner,
        slot_id: u16,
        meta: PendingJobMeta,
        prompt_tokens: ?[]const u32,
    ) void {
        const grt = self.graph_batch_rt orelse return;
        const tr = grt.slotThinkTrackerMut(slot_id) orelse return;
        tr.reset();
        if (!meta.is_completions) {
            tr.seedStartInThink(meta.starts_in_think);
        } else if (!meta.is_token_id_prompt) {
            tr.seedFromAssistantPrefixBytes(meta.prompt_bytes);
        } else if (prompt_tokens) |ptoks| {
            for (ptoks) |tid| {
                tr.observeTokenBytes(tokenBytesForLoopCd(self.tok, tid));
            }
        }
    }

    fn bindMetaToSlot(
        self: *BatchServeRunner,
        slot_id: u16,
        meta: PendingJobMeta,
        prompt_tokens: ?[]const u32,
    ) aminfer.lora.LoraError!void {
        if (slot_id < self.slot_bind_failed.len) {
            self.slot_bind_failed[slot_id] = false;
        }
        if (self.qwen3_batch_rt) |brt| {
            try brt.setSlotLora(slot_id, meta.lora_slot);
        } else if (self.graph_batch_rt) |grt| {
            try grt.setSlotLora(slot_id, meta.lora_slot);
            self.seedSlotThinkTracker(slot_id, meta, prompt_tokens);
        }
        if (slot_id < self.slot_loop_cd.len) {
            self.slot_loop_cd[slot_id] = meta.loop_cd;
        }
        if (slot_id < self.slot_seed_from_tokens.len) {
            self.slot_seed_from_tokens[slot_id] = meta.is_completions and meta.is_token_id_prompt and (self.inner_backend.lookupPrefixFn == null);
        }
        if (slot_id < self.slot_constraints.len) {
            self.slot_constraints[slot_id] = .{
                .active = meta.constrained,
                .prompt_recorded = false,
                .request_id = meta.request_id,
                .grammar_program = meta.grammar_program,
                .gstate = if (meta.grammar_program) |gp| gp.initialState() else undefined,
                .sampling = meta.sampling,
                .rng = meta.rng,
            };
        }
        if (slot_id < self.slot_penalties.len) {
            self.slot_penalties[slot_id].reset();
        }
        if (self.gpu_sampler) |*gs| {
            gs.workspace.clearPenalties(0);
        }
    }

    fn sampleSlotConstrained(self: *BatchServeRunner, slot_id: u16, raw_logits: []const f16) ?u32 {
        if (slot_id >= self.slot_constraints.len) return null;
        var sc = &self.slot_constraints[slot_id];
        if (!sc.active) return null;
        const n = @min(raw_logits.len, self.p_res.len);
        if (n == 0) return null;
        var params = sc.sampling;
        if (sc.grammar_program) |gp| {
            const vi = &(self.vocab_index orelse return null);
            const mask_len = @min(self.grammar_mask.len, (@max(n, @as(usize, self.vocab_size)) + 31) / 32);
            vi.fillAllowedTokenBitmaskCached(gp, &sc.gstate, if (self.pc_mask_cache) |*cache| cache else null, self.grammar_mask[0..mask_len]);
            params.allowed_token_mask = self.grammar_mask[0..mask_len];
        }
        const rng_ptr = sc.rng orelse return null;
        const seen = if (params.hasPenalties() and slot_id < self.slot_penalties.len)
            self.slot_penalties[slot_id].activeEntries()
        else
            &.{};
        const out = aminfer.sampling.sampleToken(
            f16,
            raw_logits[0..n],
            params,
            seen,
            rng_ptr,
            .{
                .logits_f32 = self.p_res[0..n],
                .cand_ids = self.sampler_cand_ids[0..n],
            },
        ) catch return null;
        if (sc.grammar_program) |gp| {
            if (self.vocab_index) |*vi| {
                _ = vi.advanceToken(gp, &sc.gstate, self.tok, out.token_id);
            }
        }
        if (params.hasPenalties() and slot_id < self.slot_penalties.len) {
            self.slot_penalties[slot_id].recordToken(out.token_id);
        }
        return out.token_id;
    }

    fn steadyHeapDelta(self: *const BatchServeRunner) aminfer.vmstat.HeapDelta {
        if (self.steady_heap_start) |s| {
            if (self.steady_heap_end) |e| {
                return aminfer.vmstat.heapDelta(s, e);
            }
        }
        return std.mem.zeroes(aminfer.vmstat.HeapDelta);
    }

    fn handler(self: *BatchServeRunner) aminfer.server.BatchEngineHandler {
        return .{
            .ctx = self,
            .tokenizeFn = tokenizeCallback,
            .tokenizeWithBoundaryFn = tokenizeWithBoundaryCallback,
            .detokenizeFn = detokenizeCallback,
            .backend = .{
                .ctx = self,
                .lookupPrefixFn = if (self.inner_backend.lookupPrefixFn != null) lookupPrefixCallback else null,
                .prefillSlotFn = prefillSlotCallback,
                .stepDecodeBatchFn = stepDecodeBatchCallback,
                .releaseSlotFn = releaseSlotCallback,
            },
            .eos_token_ids = self.stop_tokens,
            .eos_token_count = self.stop_token_count,
        };
    }

    fn tokenizeCallback(
        ctx: *anyopaque,
        job: *const aminfer.server.InferenceJob,
        out_tokens: []u32,
    ) aminfer.batch_scheduler.BackendError!usize {
        const res = try tokenizeWithBoundaryCallback(ctx, job, out_tokens);
        return res.prompt_len;
    }

    /// Zero-allocation multi-turn ChatML boundary-aware tokenizer (`C15`, ADR-0020):
    /// tokenizes the full prompt into `out_tokens`, then verifies that splitting at
    /// `job.last_user_msg_byte_offset` produces the exact same token sequence before
    /// returning `message_boundary_token`. Any cross-boundary BPE merge falls back
    /// gracefully to `message_boundary_token = null`.
    fn tokenizeWithBoundaryCallback(
        ctx: *anyopaque,
        job: *const aminfer.server.InferenceJob,
        out_tokens: []u32,
    ) aminfer.batch_scheduler.BackendError!aminfer.server.TokenizeResult {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        if (job.media_count > 0) return error.TokenizeFailed;

        var lora_slot: u32 = aminfer.lora.NO_ADAPTER;
        if (job.lora_adapter) |adp| {
            const reg: ?*const aminfer.lora.LoraRegistry = if (self.qwen3_batch_rt) |brt|
                brt.lora_registry
            else if (self.graph_batch_rt) |grt|
                grt.model.lora_registry
            else
                null;
            const r = reg orelse return error.TokenizeFailed;
            lora_slot = r.findSlotByName(adp) orelse return error.TokenizeFailed;
        }
        var prompt_ids: []u32 = if (job.endpoint == .completions and job.prompt_token_ids != null) blk: {
            const raw_ids = job.prompt_token_ids.?;
            if (raw_ids.len > out_tokens.len) return error.TokenizeFailed;
            const tok_cap = self.tok.vocabSize();
            for (raw_ids) |tid| {
                if (tid >= self.vocab_size or tid >= tok_cap) return error.TokenizeFailed;
            }
            @memcpy(out_tokens[0..raw_ids.len], raw_ids);
            break :blk out_tokens[0..raw_ids.len];
        } else aminfer.chat_template.encodePromptSpansWithScratch(
            self.tok,
            &self.encode_scratch,
            job.prompt,
            job.prompt_spans,
            out_tokens,
        ) catch return error.TokenizeFailed;
        for (prompt_ids) |tid| {
            if (tid >= self.vocab_size) return error.TokenizeFailed;
        }
        if (prompt_ids.len == 0) {
            if (out_tokens.len == 0) return error.TokenizeFailed;
            out_tokens[0] = self.bos_token_id orelse 0;
            prompt_ids = out_tokens[0..1];
        }
        if (prompt_ids.len + 1 >= self.max_seq_len) return error.TokenizeFailed;
        if (self.ngram_registry) |reg| {
            queryNgramPromptTail(reg, self.tok, job.ngram_domain, prompt_ids, &self.ngram_query_errors);
        }

        const constrained = (job.grammar_program != null) or
            job.sampling.hasPenalties() or
            job.sampling.logit_bias.len > 0 or
            job.sampling.top_p < 1.0 or
            job.sampling.top_k > 0 or
            job.sampling.min_p > 0.0;
        self.recordPendingJob(.{
            .request_id = job.request_id,
            .prompt_ptr = out_tokens.ptr,
            .lora_slot = lora_slot,
            .grammar_program = job.grammar_program,
            .sampling = job.sampling,
            .rng = job.rng,
            .constrained = constrained,
            .loop_cd = loopCdConfigFromHttp(job.loop_cd),
            .prompt_bytes = job.prompt,
            .is_completions = (job.endpoint == .completions),
            .is_token_id_prompt = (job.endpoint == .completions and job.prompt_token_ids != null),
            .starts_in_think = job.starts_in_think,
        });

        var boundary_tok: ?u32 = null;
        if (job.last_user_msg_byte_offset) |b_off| {
            if (b_off > 0 and b_off < job.prompt.len and prompt_ids.len <= self.boundary_verify_buf.len) {
                if (aminfer.chat_template.encodePromptSpansRangeWithScratch(
                    self.tok,
                    &self.encode_scratch,
                    job.prompt,
                    job.prompt_spans,
                    0,
                    b_off,
                    self.boundary_verify_buf,
                )) |prefix_ids| {
                    if (prefix_ids.len > 0 and prefix_ids.len < prompt_ids.len) {
                        if (aminfer.chat_template.encodePromptSpansRangeWithScratch(
                            self.tok,
                            &self.encode_scratch,
                            job.prompt,
                            job.prompt_spans,
                            b_off,
                            job.prompt.len,
                            self.boundary_verify_buf[prefix_ids.len..],
                        )) |suffix_ids| {
                            if (prefix_ids.len + suffix_ids.len == prompt_ids.len and
                                std.mem.eql(u32, self.boundary_verify_buf[0..prompt_ids.len], prompt_ids))
                            {
                                boundary_tok = @intCast(prefix_ids.len);
                            } else {
                                self.boundary_fallback_count += 1;
                            }
                        } else |_| {
                            self.boundary_fallback_count += 1;
                        }
                    }
                } else |_| {
                    self.boundary_fallback_count += 1;
                }
            }
        }
        return .{
            .prompt_len = prompt_ids.len,
            .message_boundary_token = boundary_tok,
        };
    }

    fn detokenizeCallback(
        ctx: *anyopaque,
        token_id: u32,
        _: []u8,
    ) []const u8 {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        const piece = self.tok.tokenBytes(token_id) catch return &.{};
        if (self.tok.isSpecialToken(token_id) and !self.chat_template.isStructuralControlToken(piece)) return &.{};
        return piece;
    }

    fn lookupPrefixCallback(
        ctx: *anyopaque,
        slot_id: u16,
        prompt_tokens: []const u32,
    ) aminfer.batch_scheduler.PrefixLookupResult {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        if (self.model_mutex) |mtx| _ = std.c.pthread_mutex_lock(mtx);
        defer if (self.model_mutex) |mtx| {
            _ = std.c.pthread_mutex_unlock(mtx);
        };
        if (slot_id < self.slot_bind_failed.len) {
            self.slot_bind_failed[slot_id] = false;
        }
        var bound_meta: ?PendingJobMeta = null;
        if (self.takePendingJob(null, prompt_tokens.ptr)) |meta| {
            self.bindMetaToSlot(slot_id, meta, prompt_tokens) catch {
                if (slot_id < self.slot_bind_failed.len) {
                    self.slot_bind_failed[slot_id] = true;
                }
                return .{};
            };
            bound_meta = meta;
        }
        if (slot_id < self.slot_constraints.len and slot_id < self.slot_penalties.len) {
            if (self.slot_constraints[slot_id].sampling.hasPenalties()) {
                self.slot_penalties[slot_id].recordSlice(prompt_tokens);
                self.slot_constraints[slot_id].prompt_recorded = true;
            }
        }
        const pfx_res = self.inner_backend.lookupPrefix(slot_id, prompt_tokens);
        // `GraphBatchRuntime.lookupPrefix` resets KV/GDN slot state (including `loop_cd_think`),
        // so re-apply the freshly bound LoopCD think tracker once lookup completes.
        if (bound_meta) |meta| {
            self.seedSlotThinkTracker(slot_id, meta, prompt_tokens);
        }
        return pfx_res;
    }

    fn prefillSlotCallback(
        ctx: *anyopaque,
        chunk: *const aminfer.batch_scheduler.PrefillChunkView,
    ) aminfer.batch_scheduler.BackendError!aminfer.batch_scheduler.PrefillResult {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        if (self.model_mutex) |mtx| _ = std.c.pthread_mutex_lock(mtx);
        defer if (self.model_mutex) |mtx| {
            _ = std.c.pthread_mutex_unlock(mtx);
        };
        if (chunk.start_pos == 0) {
            if (chunk.slot_id < self.slot_bind_failed.len and self.slot_bind_failed[chunk.slot_id]) {
                self.slot_bind_failed[chunk.slot_id] = false;
                return error.PrefillFailed;
            }
            const need_bind = (self.inner_backend.lookupPrefixFn == null) or
                (chunk.slot_id < self.slot_constraints.len and self.slot_constraints[chunk.slot_id].request_id != chunk.request_id);
            if (need_bind) {
                if (self.takePendingJob(chunk.request_id, chunk.tokens.ptr)) |meta| {
                    self.bindMetaToSlot(chunk.slot_id, meta, chunk.tokens) catch return error.PrefillFailed;
                }
            }
        } else if (self.graph_batch_rt) |grt| {
            if (chunk.slot_id < self.slot_seed_from_tokens.len and self.slot_seed_from_tokens[chunk.slot_id]) {
                if (grt.slotThinkTrackerMut(chunk.slot_id)) |tr| {
                    for (chunk.tokens) |tid| tr.observeTokenBytes(tokenBytesForLoopCd(self.tok, tid));
                }
            }
        }
        const slot_constrained = (chunk.slot_id < self.slot_constraints.len and self.slot_constraints[chunk.slot_id].active);
        if (chunk.slot_id < self.slot_constraints.len and chunk.slot_id < self.slot_penalties.len) {
            var sc = &self.slot_constraints[chunk.slot_id];
            if (!sc.prompt_recorded and sc.sampling.hasPenalties()) {
                self.slot_penalties[chunk.slot_id].recordSlice(chunk.tokens);
                if (chunk.is_final_chunk) sc.prompt_recorded = true;
            }
        }
        if (self.graph_batch_rt) |grt| {
            const slot_cfg = if (chunk.slot_id < self.slot_loop_cd.len) self.slot_loop_cd[chunk.slot_id] else self.loop_cd_defaults;
            grt.model.setLoopCdConfig(slot_cfg) catch return error.PrefillFailed;
            if (grt.slotThinkTracker(chunk.slot_id)) |tr| {
                grt.model.loop_cd_think = tr.*;
                if (grt.model.m82) |m82| m82.loop_cd_think = tr.*;
            }
            const has_mask_constraint = chunk.slot_id < self.slot_constraints.len and
                self.slot_constraints[chunk.slot_id].active and
                (self.slot_constraints[chunk.slot_id].grammar_program != null or
                    self.slot_constraints[chunk.slot_id].sampling.hasLogitBiasBans());
            const lcd_applies = if (grt.slotThinkTracker(chunk.slot_id)) |tr|
                tr.shouldApplyLoopCd(slot_cfg)
            else
                slot_cfg.enabled;
            if (chunk.is_final_chunk and has_mask_constraint and lcd_applies) {
                self.active_loop_cd_mask_slots[0] = chunk.slot_id;
                self.active_loop_cd_mask_count = 1;
                grt.model.setLoopCdRowMaskOverride(null, .{
                    .ctx = self,
                    .fill_fn = loopCdPrefillAllowedMaskCb,
                });
            } else {
                self.active_loop_cd_mask_count = 0;
                grt.model.setLoopCdRowMaskOverride(null, null);
            }
        }
        defer if (self.graph_batch_rt) |grt| {
            grt.model.setLoopCdRowMaskOverride(null, null);
            self.active_loop_cd_mask_count = 0;
            grt.model.setLoopCdConfig(self.loop_cd_defaults) catch |err| {
                std.debug.panic("BatchServeRunner failed to reset loop_cd_defaults in prefill: {}", .{err});
            };
            grt.model.loop_cd_think.reset();
            if (grt.model.m82) |m82| m82.loop_cd_think.reset();
        };
        var pre_think_tr: ?aminfer.loop_cd.LoopCdThinkTracker = null;
        var was_in_use = true;
        if (chunk.start_pos == 0) {
            if (self.graph_batch_rt) |grt| {
                was_in_use = (chunk.slot_id < grt.max_slots and grt.slots[chunk.slot_id].in_use);
                if (!was_in_use) {
                    if (grt.slotThinkTracker(chunk.slot_id)) |tr| pre_think_tr = tr.*;
                }
            }
        }
        var chunk_eff = chunk.*;
        if (slot_constrained) chunk_eff.temperature = 0.0;
        var res = try self.inner_backend.prefillSlot(&chunk_eff);
        if (!was_in_use) {
            if (self.graph_batch_rt) |grt| {
                if (pre_think_tr) |saved_tr| {
                    if (grt.slotThinkTrackerMut(chunk.slot_id)) |tr| tr.* = saved_tr;
                }
            }
        }
        if (chunk.is_final_chunk and slot_constrained) {
            if (self.qwen3_batch_rt) |brt| {
                const ctok = self.sampleSlotConstrainedGpu(
                    chunk.slot_id,
                    &brt.model.compute,
                    brt.model.lastLogitsBinding(),
                    brt.model.config.vocab_size,
                    brt.model.timeout_ms,
                    brt.model.readLastLogitsF16(),
                ) orelse return error.PrefillFailed;
                res.first_token = ctok;
            } else if (self.graph_batch_rt) |grt| {
                const ctok = self.sampleSlotConstrainedGpu(
                    chunk.slot_id,
                    &grt.model.compute,
                    grt.model.lastLogitsBinding(),
                    grt.model.config.vocab_size,
                    grt.model.timeout_ms,
                    grt.model.readLastLogitsF16(),
                ) orelse return error.PrefillFailed;
                res.first_token = ctok;
            }
        }
        if (chunk.is_final_chunk) {
            if (self.graph_batch_rt) |grt| {
                if (grt.slotThinkTrackerMut(chunk.slot_id)) |tr| {
                    tr.observeTokenBytes(tokenBytesForLoopCd(self.tok, res.first_token));
                }
            }
        }
        return res;
    }

    fn sampleSlotConstrainedGpu(
        self: *BatchServeRunner,
        slot_id: u16,
        compute: *aminfer.metal.Compute,
        logits_bind: aminfer.metal.BufferBinding,
        vocab_size: u32,
        timeout_ms: u64,
        raw_logits: []const f16,
    ) ?u32 {
        if (self.gpu_sampler) |*gs| {
            if (slot_id >= self.slot_constraints.len) return null;
            var sc = &self.slot_constraints[slot_id];
            if (!sc.active) return null;
            var params = sc.sampling;
            if (sc.grammar_program) |gp| {
                const vi = &(self.vocab_index orelse return null);
                const mask_len = @min(self.grammar_mask.len, (@as(usize, vocab_size) + 31) / 32);
                vi.fillAllowedTokenBitmaskCached(gp, &sc.gstate, if (self.pc_mask_cache) |*cache| cache else null, self.grammar_mask[0..mask_len]);
                params.allowed_token_mask = self.grammar_mask[0..mask_len];
            }
            const rng_ptr = sc.rng orelse return null;
            const seen_opt: ?[]const aminfer.sampling.TokenFreqEntry = if (params.hasPenalties() and slot_id < self.slot_penalties.len)
                self.slot_penalties[slot_id].activeEntries()
            else
                null;
            if (gs.sampleSync(compute, .{
                .logits = logits_bind,
                .logits_dtype = .f16,
                .vocab_size = vocab_size,
                .params = params,
                .seen_frequencies = seen_opt,
                .rng_seed = rng_ptr.random().int(u64),
            }, timeout_ms)) |g_out| {
                if (sc.grammar_program) |gp| {
                    if (self.vocab_index) |*vi| {
                        _ = vi.advanceToken(gp, &sc.gstate, self.tok, g_out.token_id);
                    }
                }
                if (params.hasPenalties() and slot_id < self.slot_penalties.len) {
                    self.slot_penalties[slot_id].recordToken(g_out.token_id);
                }
                return g_out.token_id;
            } else |_| {}
        }
        return self.sampleSlotConstrained(slot_id, raw_logits);
    }

    fn stepDecodeBatchCallback(
        ctx: *anyopaque,
        view: *const aminfer.batch_scheduler.BatchStepView,
        out_next_tokens: []u32,
    ) aminfer.batch_scheduler.BackendError!void {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        if (self.model_mutex) |mtx| _ = std.c.pthread_mutex_lock(mtx);
        defer if (self.model_mutex) |mtx| {
            _ = std.c.pthread_mutex_unlock(mtx);
        };
        const b_sz = view.batchSize();
        if (b_sz == 0) return;
        if (b_sz > aminfer.batch_scheduler.MAX_BATCH_SLOTS or out_next_tokens.len < b_sz) {
            return error.DecodeFailed;
        }
        defer if (self.graph_batch_rt) |grt| {
            grt.model.setLoopCdRowConfigsOverride(null);
            grt.model.setLoopCdRowMaskOverride(null, null);
            self.active_loop_cd_mask_count = 0;
            grt.model.setLoopCdConfig(self.loop_cd_defaults) catch |err| {
                std.debug.panic("BatchServeRunner failed to reset loop_cd_defaults in decode: {}", .{err});
            };
            grt.model.loop_cd_think.reset();
            if (grt.model.m82) |m82| m82.loop_cd_think.reset();
        };

        var processed: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]bool = @splat(false);
        var first_uncaught_err: ?aminfer.batch_scheduler.BackendError = null;
        var start_bi: usize = 0;
        while (start_bi < b_sz) : (start_bi += 1) {
            if (processed[start_bi]) continue;

            const group_key = self.slotLoopGroupKey(start_bi, view.slot_ids[start_bi]);
            var orig_indices: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]usize = undefined;
            var sub_slot_ids: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u16 = undefined;
            var sub_request_ids: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u64 = undefined;
            var sub_user_tags: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u64 = undefined;
            var sub_input_tokens: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u32 = undefined;
            var sub_seq_positions: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u32 = undefined;
            var sub_temps: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]f32 = undefined;
            var sub_rngs: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]*aminfer.rng.RequestRng = undefined;
            var sub_ngram_domains: [aminfer.batch_scheduler.MAX_BATCH_SLOTS][]const u8 = undefined;
            var sub_prefix_handles: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u64 = undefined;
            var sub_out: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]u32 = @splat(0);
            var sub_slot_errors: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]?aminfer.batch_scheduler.BackendError = @splat(null);
            var sub_b: usize = 0;

            const max_sub_b: usize = blk_cap: {
                if (self.graph_batch_rt) |grt| {
                    const lcd_cap = grt.model.loop_cd_max_m;
                    if (lcd_cap > 0 and !grt.model.config.axes.hasMlaCsa2()) {
                        break :blk_cap @min(@as(usize, aminfer.batch_scheduler.MAX_BATCH_SLOTS), @as(usize, lcd_cap));
                    }
                }
                break :blk_cap aminfer.batch_scheduler.MAX_BATCH_SLOTS;
            };
            var bi: usize = start_bi;
            while (bi < b_sz and sub_b < max_sub_b) : (bi += 1) {
                if (processed[bi]) continue;
                const sid = view.slot_ids[bi];
                if (self.slotLoopGroupKey(bi, sid) != group_key) continue;
                processed[bi] = true;
                orig_indices[sub_b] = bi;
                sub_slot_ids[sub_b] = sid;
                sub_request_ids[sub_b] = view.request_ids[bi];
                sub_user_tags[sub_b] = view.user_tags[bi];
                sub_input_tokens[sub_b] = view.input_tokens[bi];
                sub_seq_positions[sub_b] = view.seq_positions[bi];
                sub_temps[sub_b] = if (sid < self.slot_constraints.len and self.slot_constraints[sid].active)
                    0.0
                else
                    view.temperatures[bi];
                sub_rngs[sub_b] = view.rngs[bi];
                sub_ngram_domains[sub_b] = view.ngram_domains[bi];
                sub_prefix_handles[sub_b] = view.prefix_handles[bi];
                sub_b += 1;
            }

            {
                var row_cfgs: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]aminfer.loop_cd.LoopCdConfig = undefined;
                if (self.graph_batch_rt) |grt| {
                    var row_mask: u64 = 0;
                    var any_grammar_and_lcd = false;
                    const sid0 = sub_slot_ids[0];
                    var base_cfg = if (sid0 < self.slot_loop_cd.len) self.slot_loop_cd[sid0] else self.loop_cd_defaults;
                    for (0..sub_b) |si| {
                        const sid = sub_slot_ids[si];
                        const slot_cfg = if (sid < self.slot_loop_cd.len) self.slot_loop_cd[sid] else self.loop_cd_defaults;
                        const apply = if (grt.slotThinkTracker(sid)) |tr|
                            tr.shouldApplyLoopCd(slot_cfg)
                        else
                            slot_cfg.enabled;
                        row_cfgs[si] = slot_cfg;
                        row_cfgs[si].enabled = apply;
                        if (apply and si < 64) {
                            row_mask |= (@as(u64, 1) << @intCast(si));
                            if (sid < self.slot_constraints.len and self.slot_constraints[sid].active and
                                (self.slot_constraints[sid].grammar_program != null or self.slot_constraints[sid].sampling.hasLogitBiasBans()))
                            {
                                any_grammar_and_lcd = true;
                            }
                        }
                        self.active_loop_cd_mask_slots[si] = sid;
                    }
                    self.active_loop_cd_mask_count = sub_b;
                    base_cfg.enabled = (row_mask != 0);
                    grt.model.setLoopCdConfig(base_cfg) catch return error.DecodeFailed;
                    if (sub_b == 1) {
                        if (grt.slotThinkTracker(sid0)) |tr| {
                            grt.model.loop_cd_think = tr.*;
                            if (grt.model.m82) |m82| m82.loop_cd_think = tr.*;
                        }
                    }
                    const mask_cb: ?aminfer.loop_cd.AllowedMaskCallback = if (any_grammar_and_lcd)
                        .{ .ctx = self, .fill_fn = loopCdBatchAllowedMaskCb }
                    else
                        null;
                    grt.model.setLoopCdRowConfigsOverride(row_cfgs[0..sub_b]);
                    grt.model.setLoopCdRowMaskOverride(@as(?u64, row_mask), mask_cb);
                }
                defer if (self.graph_batch_rt) |grt| {
                    grt.model.setLoopCdRowConfigsOverride(null);
                    grt.model.setLoopCdRowMaskOverride(null, null);
                    self.active_loop_cd_mask_count = 0;
                    grt.model.loop_cd_think.reset();
                    if (grt.model.m82) |m82| m82.loop_cd_think.reset();
                };

                const sub_view: aminfer.batch_scheduler.BatchStepView = .{
                    .slot_ids = sub_slot_ids[0..sub_b],
                    .request_ids = sub_request_ids[0..sub_b],
                    .user_tags = sub_user_tags[0..sub_b],
                    .input_tokens = sub_input_tokens[0..sub_b],
                    .seq_positions = sub_seq_positions[0..sub_b],
                    .temperatures = sub_temps[0..sub_b],
                    .rngs = sub_rngs[0..sub_b],
                    .ngram_domains = sub_ngram_domains[0..sub_b],
                    .prefix_handles = sub_prefix_handles[0..sub_b],
                    .slot_errors = if (view.slot_errors != null) sub_slot_errors[0..sub_b] else null,
                };
                var backend_failed = false;
                self.inner_backend.stepDecodeBatch(&sub_view, sub_out[0..sub_b]) catch |err| {
                    if (view.slot_errors != null and sub_b < b_sz) {
                        for (0..sub_b) |si| sub_slot_errors[si] = err;
                        backend_failed = true;
                    } else {
                        return err;
                    }
                };

                if (!backend_failed) {
                    // Active `thinking_budget_tokens` cutoff (`ADR-0024` L65): when a slot exceeds
                    // its thinking budget, force-inject the pre-tokenized dialect closing delimiter
                    // tokens into `sub_out` so `BatchScheduler` commits them into the slot's
                    // KV cache and transitions `ThinkSplitter` into answer generation.
                    var forced_mask: [aminfer.batch_scheduler.MAX_BATCH_SLOTS]bool = @splat(false);
                    if (self.thinking_close_len > 0) {
                        for (0..sub_b) |si| {
                            if (sub_slot_errors[si] != null) continue;
                            const sid = sub_slot_ids[si];
                            if (sid >= self.slot_thinking_cutoff.len) continue;
                            var sc = &self.slot_thinking_cutoff[sid];
                            if (!sc.injected) {
                                if (self.server_ptr) |srv| {
                                    if (srv.isBatchSlotThinkingBudgetExceeded(sid)) {
                                        sc.* = .{
                                            .injected = true,
                                            .next_idx = 0,
                                            .len = self.thinking_close_len,
                                        };
                                    }
                                }
                            }
                            if (sc.next_idx < sc.len) {
                                sub_out[si] = self.thinking_close_ids[sc.next_idx];
                                sc.next_idx += 1;
                                forced_mask[si] = true;
                                if (sid < self.slot_constraints.len) {
                                    if (sid < self.slot_penalties.len and self.slot_constraints[sid].sampling.hasPenalties()) {
                                        self.slot_penalties[sid].recordToken(sub_out[si]);
                                    }
                                    if (self.slot_constraints[sid].active) {
                                        if (self.slot_constraints[sid].grammar_program) |gp| {
                                            if (self.vocab_index) |*vi| {
                                                _ = vi.advanceToken(gp, &self.slot_constraints[sid].gstate, self.tok, sub_out[si]);
                                            } else if (self.tok.tokenBytes(sub_out[si])) |piece| {
                                                if (piece.len > 0) _ = gp.advanceBytes(&self.slot_constraints[sid].gstate, piece);
                                            } else |_| {}
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (self.qwen3_batch_rt) |brt| {
                        const v_size: usize = brt.model.config.vocab_size;
                        for (0..sub_b) |si| {
                            if (sub_slot_errors[si] != null or forced_mask[si]) continue;
                            const sid = sub_slot_ids[si];
                            if (sid < self.slot_constraints.len and self.slot_constraints[sid].active) {
                                const row_bind: aminfer.metal.BufferBinding = .{
                                    .buffer = brt.model.logitsBaseBinding().buffer,
                                    .offset = brt.model.logitsBaseBinding().offset + @as(u64, si) * @as(u64, v_size) * @sizeOf(f16),
                                };
                                const row = brt.model.logits_host[si * v_size .. (si + 1) * v_size];
                                if (self.sampleSlotConstrainedGpu(sid, &brt.model.compute, row_bind, brt.model.config.vocab_size, brt.model.timeout_ms, row)) |ctok| {
                                    sub_out[si] = ctok;
                                } else {
                                    sub_slot_errors[si] = error.DecodeFailed;
                                }
                            }
                        }
                    } else if (self.graph_batch_rt) |grt| {
                        const v_size: usize = grt.model.config.vocab_size;
                        for (0..sub_b) |si| {
                            if (sub_slot_errors[si] != null or forced_mask[si]) continue;
                            const sid = sub_slot_ids[si];
                            if (sid < self.slot_constraints.len and self.slot_constraints[sid].active) {
                                const row_bind: aminfer.metal.BufferBinding = .{
                                    .buffer = grt.model.logitsBaseBinding().buffer,
                                    .offset = grt.model.logitsBaseBinding().offset + @as(u64, si) * @as(u64, v_size) * @sizeOf(f16),
                                };
                                const row = grt.model.logits_host[si * v_size .. (si + 1) * v_size];
                                if (self.sampleSlotConstrainedGpu(sid, &grt.model.compute, row_bind, grt.model.config.vocab_size, grt.model.timeout_ms, row)) |ctok| {
                                    sub_out[si] = ctok;
                                } else {
                                    sub_slot_errors[si] = error.DecodeFailed;
                                }
                            }
                        }
                        for (0..sub_b) |si| {
                            if (sub_slot_errors[si] != null) continue;
                            const sid = sub_slot_ids[si];
                            if (grt.slotThinkTrackerMut(sid)) |tr| {
                                tr.observeTokenBytes(tokenBytesForLoopCd(self.tok, sub_out[si]));
                            }
                        }
                    }
                }

                for (0..sub_b) |si| {
                    const orig_bi = orig_indices[si];
                    out_next_tokens[orig_bi] = sub_out[si];
                    if (sub_slot_errors[si]) |serr| {
                        if (view.slot_errors) |out_errs| {
                            out_errs[orig_bi] = serr;
                        } else if (first_uncaught_err == null) {
                            first_uncaught_err = serr;
                        }
                    }
                }
            }
        }

        if (first_uncaught_err) |err| return err;
        if (self.qwen3_batch_rt) |brt| {
            if (self.server_ptr) |s| {
                s.setRetiredQ8Chunks(brt.stats().kv_retire_events);
            }
        }
        self.steady_steps += 1;
        if (self.steady_steps == 2) {
            if (aminfer.vmstat.Snapshot.capture()) |snap| {
                self.steady_heap_start = snap;
            } else |_| {
                self.vmstat_errors += 1;
            }
        } else if (self.steady_steps > 2) {
            if (aminfer.vmstat.Snapshot.capture()) |snap| {
                self.steady_heap_end = snap;
            } else |_| {
                self.vmstat_errors += 1;
            }
        }
    }

    fn releaseSlotCallback(
        ctx: *anyopaque,
        slot_id: u16,
        prefix_handle: u64,
    ) void {
        const self: *BatchServeRunner = @ptrCast(@alignCast(ctx));
        if (self.model_mutex) |mtx| _ = std.c.pthread_mutex_lock(mtx);
        defer if (self.model_mutex) |mtx| {
            _ = std.c.pthread_mutex_unlock(mtx);
        };
        if (self.qwen3_batch_rt) |brt| {
            brt.setSlotLora(slot_id, aminfer.lora.NO_ADAPTER) catch |err| {
                std.debug.panic("BatchServeRunner failed to clear Qwen3 slot LoRA on release: {}", .{err});
            };
        } else if (self.graph_batch_rt) |grt| {
            grt.setSlotLora(slot_id, aminfer.lora.NO_ADAPTER) catch |err| {
                std.debug.panic("BatchServeRunner failed to clear Graph slot LoRA on release: {}", .{err});
            };
            if (grt.slotThinkTrackerMut(slot_id)) |tr| tr.reset();
            grt.model.setLoopCdRowConfigsOverride(null);
            grt.model.setLoopCdRowMaskOverride(null, null);
            grt.model.setLoopCdConfig(self.loop_cd_defaults) catch |err| {
                std.debug.panic("BatchServeRunner failed to reset loop_cd_defaults on release: {}", .{err});
            };
        }
        if (slot_id < self.slot_bind_failed.len) {
            self.slot_bind_failed[slot_id] = false;
        }
        self.active_loop_cd_mask_count = 0;
        if (slot_id < self.slot_loop_cd.len) {
            self.slot_loop_cd[slot_id] = self.loop_cd_defaults;
        }
        if (slot_id < self.slot_seed_from_tokens.len) {
            self.slot_seed_from_tokens[slot_id] = false;
        }
        if (slot_id < self.slot_constraints.len) {
            self.slot_constraints[slot_id] = .{};
        }
        if (slot_id < self.slot_penalties.len) {
            self.slot_penalties[slot_id].reset();
        }
        if (self.gpu_sampler) |*gs| {
            gs.workspace.clearPenalties(0);
        }
        if (slot_id < self.slot_thinking_cutoff.len) {
            self.slot_thinking_cutoff[slot_id] = .{};
        }
        self.inner_backend.releaseSlot(slot_id, prefix_handle);
    }
};

/// Preallocated zero-allocation `C21` `POST /v1/embeddings` and `POST /v1/rerank`
/// backend bound to `Qwen3Model` + `Tokenizer` (guarded by `model_mutex`).
const ServeEmbedRerankCtx = struct {
    model: *aminfer.qwen3.Qwen3Model,
    tok: *const aminfer.tokenizer.Tokenizer,
    model_mutex: *std.c.pthread_mutex_t,
    max_tokens_cap: usize,
    bos_token_id: u32,
    yes_token_id: u32,
    no_token_id: u32,
    encode_scratch: aminfer.tokenizer.EncodeScratch,
    token_ids_buf: []u32,

    fn init(
        allocator: std.mem.Allocator,
        model: *aminfer.qwen3.Qwen3Model,
        tok: *const aminfer.tokenizer.Tokenizer,
        model_mutex: *std.c.pthread_mutex_t,
        max_tokens_cap: usize,
    ) !ServeEmbedRerankCtx {
        const cap = @max(@as(usize, 64), max_tokens_cap);
        var encode_scratch = try aminfer.tokenizer.EncodeScratch.init(allocator, @max(@as(usize, 8192), cap * 2));
        errdefer encode_scratch.deinit(allocator);
        const token_ids_buf = try allocator.alloc(u32, cap);
        errdefer allocator.free(token_ids_buf);

        var yes_buf: [8]u32 = undefined;
        var no_buf: [8]u32 = undefined;
        const yes_id: u32 = tok.addedTokenId("yes") orelse tok.addedTokenId("Yes") orelse blk: {
            if (tok.encodeWithScratch(&encode_scratch, "yes", &yes_buf)) |s| {
                if (s.len > 0) break :blk s[0];
            } else |_| {}
            break :blk 1;
        };
        var no_id: u32 = tok.addedTokenId("no") orelse tok.addedTokenId("No") orelse blk: {
            if (tok.encodeWithScratch(&encode_scratch, "no", &no_buf)) |s| {
                if (s.len > 0) break :blk s[0];
            } else |_| {}
            break :blk 0;
        };
        if (no_id == yes_id) no_id = if (yes_id > 0) yes_id - 1 else 1;

        return .{
            .model = model,
            .tok = tok,
            .model_mutex = model_mutex,
            .max_tokens_cap = cap,
            .bos_token_id = model.config.bos_token_id orelse 0,
            .yes_token_id = yes_id,
            .no_token_id = no_id,
            .encode_scratch = encode_scratch,
            .token_ids_buf = token_ids_buf,
        };
    }

    fn deinit(self: *ServeEmbedRerankCtx, allocator: std.mem.Allocator) void {
        allocator.free(self.token_ids_buf);
        self.encode_scratch.deinit(allocator);
    }

    fn encodeSegmentStrict(
        self: *ServeEmbedRerankCtx,
        text: []const u8,
        out_slice: []u32,
        allow_special: bool,
    ) ![]u32 {
        const ids = self.tok.encodeWithScratchOptions(
            &self.encode_scratch,
            text,
            out_slice,
            .{ .allow_special = allow_special },
        ) catch |err| switch (err) {
            error.BufferTooSmall, error.ScratchTooSmall => return error.BufferTooSmall,
            else => return err,
        };
        for (ids) |tid| {
            if (tid >= self.model.config.vocab_size) return error.InvalidTokenId;
        }
        return ids;
    }

    fn embeddingHandler(self: *ServeEmbedRerankCtx) aminfer.server.EmbeddingHandler {
        return .{
            .ctx = self,
            .embedFn = embedCallback,
        };
    }

    fn rerankHandler(self: *ServeEmbedRerankCtx) aminfer.server.RerankHandler {
        return .{
            .ctx = self,
            .rerankFn = rerankCallback,
        };
    }

    fn embedCallback(
        ctx: *anyopaque,
        req: *const aminfer.server.EmbedRequest,
        out_vectors: []f32,
    ) anyerror!aminfer.server.EmbedResult {
        const self: *ServeEmbedRerankCtx = @ptrCast(@alignCast(ctx));
        _ = std.c.pthread_mutex_lock(self.model_mutex);
        defer _ = std.c.pthread_mutex_unlock(self.model_mutex);

        if (req.model_tag.adapter) |adp| {
            const reg = self.model.lora_registry orelse return error.AdapterNotFound;
            const slot_id = reg.findSlotByName(adp) orelse return error.AdapterNotFound;
            self.model.setActiveLoraSlot(slot_id);
        } else {
            self.model.setActiveLoraSlot(aminfer.lora.NO_ADAPTER);
        }
        defer self.model.setActiveLoraSlot(aminfer.lora.NO_ADAPTER);

        const eff_dim: usize = try aminfer.embed_rerank.effectiveDimensions(
            self.model.config.hidden_size,
            req.dimensions,
        );
        if (req.input_count * eff_dim > out_vectors.len) return error.BufferTooSmall;

        var total_tokens: u32 = 0;
        for (req.inputs[0..req.input_count], 0..) |text, idx| {
            var ids = try self.encodeSegmentStrict(text, self.token_ids_buf, false);
            if (ids.len == 0) {
                if (self.token_ids_buf.len == 0) return error.BufferTooSmall;
                self.token_ids_buf[0] = if (self.bos_token_id < self.model.config.vocab_size) self.bos_token_id else 0;
                ids = self.token_ids_buf[0..1];
            }
            const dst = out_vectors[idx * eff_dim .. (idx + 1) * eff_dim];
            _ = try self.model.prefillEmbeddings(ids, .{
                .pooling = .last_token,
                .dimensions = req.dimensions,
                .normalize = true,
            }, dst);
            total_tokens +|= @intCast(ids.len);
        }
        return .{
            .dim = eff_dim,
            .prompt_tokens = total_tokens,
        };
    }

    fn rerankCallback(
        ctx: *anyopaque,
        req: *const aminfer.server.RerankRequest,
        out_items: []aminfer.server.RerankItem,
    ) anyerror!aminfer.server.RerankResult {
        const self: *ServeEmbedRerankCtx = @ptrCast(@alignCast(ctx));
        _ = std.c.pthread_mutex_lock(self.model_mutex);
        defer _ = std.c.pthread_mutex_unlock(self.model_mutex);

        if (req.model_tag.adapter) |adp| {
            const reg = self.model.lora_registry orelse return error.AdapterNotFound;
            const slot_id = reg.findSlotByName(adp) orelse return error.AdapterNotFound;
            self.model.setActiveLoraSlot(slot_id);
        } else {
            self.model.setActiveLoraSlot(aminfer.lora.NO_ADAPTER);
        }
        defer self.model.setActiveLoraSlot(aminfer.lora.NO_ADAPTER);

        if (req.document_count > out_items.len or req.document_count > aminfer.server.MAX_RERANK_DOCS) {
            return error.BufferTooSmall;
        }
        var scores_buf: [aminfer.server.MAX_RERANK_DOCS]aminfer.embed_rerank.RerankScore = undefined;
        var total_tokens: u32 = 0;

        for (req.documents[0..req.document_count], 0..) |doc, idx| {
            var pos: usize = 0;
            const segs = [_]struct { text: []const u8, allow_special: bool }{
                .{ .text = "<|im_start|>user\nQuery: ", .allow_special = true },
                .{ .text = req.query, .allow_special = false },
                .{ .text = "\nDocument: ", .allow_special = true },
                .{ .text = doc, .allow_special = false },
                .{ .text = "\nRelevant (yes/no):<|im_end|>\n<|im_start|>assistant\n", .allow_special = true },
            };
            for (segs) |seg| {
                const part = try self.encodeSegmentStrict(seg.text, self.token_ids_buf[pos..], seg.allow_special);
                pos += part.len;
            }
            var ids = self.token_ids_buf[0..pos];
            if (ids.len == 0) {
                if (self.token_ids_buf.len == 0) return error.BufferTooSmall;
                self.token_ids_buf[0] = if (self.bos_token_id < self.model.config.vocab_size) self.bos_token_id else 0;
                ids = self.token_ids_buf[0..1];
            }
            scores_buf[idx] = try self.model.scoreRerankSequence(ids, @intCast(idx), .{
                .mode = .yes_no_sigmoid,
                .positive_token_id = @min(self.yes_token_id, self.model.config.vocab_size - 1),
                .negative_token_id = @min(self.no_token_id, self.model.config.vocab_size - 1),
                .temperature = 1.0,
            });
            total_tokens +|= @intCast(ids.len);
        }

        const filled = scores_buf[0..req.document_count];
        aminfer.embed_rerank.sortRerankScoresDesc(filled);
        const take: usize = if (req.top_n) |k| @min(@as(usize, k), filled.len) else filled.len;
        for (filled[0..take], 0..) |sc, i| {
            out_items[i] = .{
                .index = sc.index,
                .relevance_score = sc.score,
            };
        }
        return .{
            .count = take,
            .prompt_tokens = total_tokens,
        };
    }
};

const PreparedServeTls = struct {
    loaded: ?aminfer.tls.LoadedFiles = null,
    passphrase_buf: [1024]u8 = @splat(0),
    passphrase_len: usize = 0,
    has_passphrase: bool = false,

    fn prepare(allocator: std.mem.Allocator, cli: ServeCliArgs) !PreparedServeTls {
        var out: PreparedServeTls = .{};
        errdefer out.wipeAndDeinit(allocator);

        const cert_path = cli.tls_cert_path orelse return out;
        out.loaded = try aminfer.tls.loadFiles(allocator, cert_path, cli.tls_key_path);

        if (cli.tls_passphrase_env) |env_name| {
            if (env_name.len == 0 or env_name.len >= 256) return error.InvalidTlsArgs;
            var env_z: [256]u8 = undefined;
            @memcpy(env_z[0..env_name.len], env_name);
            env_z[env_name.len] = 0;
            const val_c = std.c.getenv(@ptrCast(&env_z)) orelse return error.MissingTlsPassphraseEnv;
            const val = std.mem.span(val_c);
            if (val.len > out.passphrase_buf.len) return error.InvalidTlsArgs;
            @memcpy(out.passphrase_buf[0..val.len], val);
            out.passphrase_len = val.len;
            out.has_passphrase = true;
        } else if (cli.tls_key_passphrase) |secret| {
            if (secret.len > out.passphrase_buf.len) return error.InvalidTlsArgs;
            @memcpy(out.passphrase_buf[0..secret.len], secret);
            out.passphrase_len = secret.len;
            out.has_passphrase = true;
        }
        return out;
    }

    fn serverTlsConfig(self: *const PreparedServeTls) ?aminfer.server.ServerTlsConfig {
        const l = self.loaded orelse return null;
        return .{
            .cert_bytes = l.cert_bytes,
            .key_bytes = l.key_bytes,
            .passphrase = if (self.has_passphrase) self.passphrase_buf[0..self.passphrase_len] else null,
        };
    }

    fn wipeAndDeinit(self: *PreparedServeTls, allocator: std.mem.Allocator) void {
        std.crypto.secureZero(u8, &self.passphrase_buf);
        self.passphrase_len = 0;
        self.has_passphrase = false;
        if (self.loaded) |*l| {
            l.deinit(allocator);
            self.loaded = null;
        }
    }
};

const PreparedServeDiscovery = struct {
    insp: aminfer.amf.AmfInspection,
    fallback_arch: []const u8,
    max_seq_len: u32,
    total_wired_mib: u64,
    caps: aminfer.server.ModelCapabilities,
    lora_meta_buf: [aminfer.lora.MAX_ADAPTERS]aminfer.server.LoraAdapterMeta = undefined,
    lora_meta_len: usize = 0,

    fn init(
        allocator: std.mem.Allocator,
        amf_path: []const u8,
        fallback_arch: []const u8,
        max_seq_len: u32,
        total_wired_mib: u64,
        base_caps: aminfer.server.ModelCapabilities,
        lora_reg: ?*const aminfer.lora.LoraRegistry,
    ) !PreparedServeDiscovery {
        const insp = try aminfer.amf.inspectAmfPath(allocator, amf_path);
        var out: PreparedServeDiscovery = .{
            .insp = insp,
            .fallback_arch = fallback_arch,
            .max_seq_len = max_seq_len,
            .total_wired_mib = total_wired_mib,
            .caps = base_caps,
        };
        if (lora_reg) |lr| {
            out.lora_meta_len = aminfer.server.LoraAdapterMeta.populateFromRegistry(lr, &out.lora_meta_buf);
        }
        out.caps.lora = out.caps.lora or (out.lora_meta_len > 0);
        return out;
    }

    fn modelDetail(self: *const PreparedServeDiscovery) aminfer.server.ModelDetailMeta {
        var detail = aminfer.server.ModelDetailMeta.fromInspection(&self.insp, self.max_seq_len, self.caps);
        if (std.mem.eql(u8, detail.architecture, "unknown") and self.fallback_arch.len > 0) {
            detail.architecture = self.fallback_arch;
        }
        detail.max_model_len = self.max_seq_len;
        detail.wired_mib = self.total_wired_mib;
        return detail;
    }

    fn loraAdapters(self: *const PreparedServeDiscovery) []const aminfer.server.LoraAdapterMeta {
        return self.lora_meta_buf[0..self.lora_meta_len];
    }

    fn deinit(self: *PreparedServeDiscovery, allocator: std.mem.Allocator) void {
        self.insp.deinit(allocator);
    }
};

fn runServeGraph(
    allocator: std.mem.Allocator,
    cli: ServeCliArgs,
    host_ipv4: [4]u8,
    cfg_bytes: []const u8,
    tok_bytes: []const u8,
    out: *Io.Writer,
) !void {
    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_bytes);
    defer gcfg.deinit(allocator);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    const use_spec = cli.draft_mode != null or cli.draft_amf_path != null or cli.draft_config_path != null or cli.dmtp_amf_path != null or cli.dmtp_config_path != null or cli.ngram_nvme_path != null;
    const ls_g = gcfg.axes.loop_schedule;
    const unsupported_recurrent_batch = ls_g.isRecurrent() and (ls_g.adapter_kind != .none or
        cli.m6.loop_adapter_amf_path != null or
        ls_g.early_exit_gate != .none or
        cli.m6.loop_early_exit or
        gcfg.axes.hasGdn() or
        gcfg.axes.hasQsa() or
        gcfg.axes.hasSwa() or
        gcfg.axes.hasMlaCsa2() or
        gcfg.axes.residual_kind.usesMhcStreams());
    const has_mla_csa2_batch = gcfg.axes.hasMlaCsa2() and !gcfg.axes.hasGdn() and !gcfg.axes.hasQsa() and !gcfg.axes.hasSwa();
    const unsupported_batch_arch = gcfg.axes.hasKda() or gcfg.axes.hasMlaDsa() or gcfg.is_qwen4_exp or
        (gcfg.axes.backbone_kind == .causal_enc_dec and !has_mla_csa2_batch) or
        gcfg.ple_num_rows > 0 or
        (!has_mla_csa2_batch and (gcfg.axes.memory_lookup_kind != .none or
            gcfg.engram_num_heads > 0 or
            cli.m6.ple_amf_count > 0 or
            cli.m6.ple_dir != null or
            unsupported_recurrent_batch)) or
        (gcfg.axes.hasGdn() and gcfg.axes.hasQsa() and gcfg.axes.residual_kind == .gated_4branch);
    const use_continuous = try resolveServeGraphUseContinuous(
        cli.batch_mode,
        gcfg.m82_family,
        unsupported_batch_arch,
        cli.m6.vision_sidecar_path != null,
        use_spec,
        cli.max_active_requests,
    );
    const eff_prefix_cache_chunks: u32 = if (use_continuous and cli.disk_prefix_cache_dir != null and cli.prefix_cache_chunks == 0)
        8
    else
        cli.prefix_cache_chunks;
    const max_seq_len: u32 = @min(gcfg.max_position_embeddings, @max(@as(u32, 512), cli.max_seq_len));
    var gcfg_kv_layers: u32 = 0;
    for (gcfg.axes.layer_attention_kinds) |ak| {
        if (ak != .gated_deltanet and ak != .kda_linear) gcfg_kv_layers += 1;
    }
    const raw_batch_slots: usize = if (use_continuous)
        @min(@max(cli.max_active_requests, 1), aminfer.batch_scheduler.MAX_BATCH_SLOTS)
    else
        1;
    const batch_slots: usize = if (use_continuous)
        autoClampServeBatchSlots(
            raw_batch_slots,
            cli.max_active_requests_explicit,
            max_seq_len,
            cli.kv_retire_q8_after_chunks,
            eff_prefix_cache_chunks,
            gcfg_kv_layers,
        )
    else
        1;
    var draft_cfg_opt: ?aminfer.draft.DraftConfig = null;
    var m82_draft = if (use_spec and cli.dmtp_amf_path == null and cli.dmtp_config_path == null) try resolveM82DraftSpecAlloc(
        allocator,
        cli.draft_mode,
        cli.draft_amf_path,
        cli.draft_config_path,
        cli.config_path,
        cli.amf_path,
        &gcfg,
    ) else null;
    defer if (m82_draft) |*d| d.deinit(allocator);

    var dmtp_draft = if (use_spec and m82_draft == null)
        try resolveDmtpDraftSpecAlloc(
            allocator,
            cli.draft_mode,
            cli.draft_amf_path,
            cli.draft_config_path,
            cli.dmtp_amf_path,
            cli.dmtp_config_path,
            cli.m6.ple_dir,
            cli.config_path,
            cli.amf_path,
            &gcfg,
        )
    else
        null;
    defer if (dmtp_draft) |*dd| dd.deinit(allocator);

    var std_draft = if (use_spec and m82_draft == null and dmtp_draft == null)
        try resolveStandardDraftSpecAlloc(
            allocator,
            cli.draft_mode,
            cli.draft_amf_path,
            cli.draft_config_path,
            cli.config_path,
            cli.amf_path,
            &gcfg,
        )
    else
        null;
    defer if (std_draft) |*sd| sd.deinit(allocator);

    const mode: aminfer.draft.DraftMode = if (m82_draft) |d|
        d.mode
    else if (dmtp_draft != null)
        .dmtp
    else if (std_draft) |sd| blk: {
        draft_cfg_opt = sd.config;
        break :blk sd.mode;
    } else if (use_spec) cli.draft_mode orelse blk: {
        if (gcfg.axes.backbone_kind == .causal_enc_dec and (cli.draft_amf_path != null or cli.draft_config_path != null or hasSiblingDSparkAmf(cli.config_path, cli.amf_path, &gcfg))) {
            break :blk .dspark;
        }
        break :blk .l1_only;
    } else .l1_only;

    var dspark_spec: ?ResolvedDSparkSpec = if (use_spec and mode == .dspark)
        try resolveDSparkSpecAlloc(allocator, cli.draft_amf_path, cli.draft_config_path, cli.config_path, cli.amf_path, &gcfg)
    else
        null;
    defer if (dspark_spec) |*ds| ds.deinit(allocator);

    const resolved_std_draft_amf: ?[:0]const u8 = if (std_draft) |sd| sd.amf_path else cli.draft_amf_path;
    const needs_std_draft_head = use_spec and mode != .l1_only and mode != .self_recurrent and mode != .dspark and mode != .dflare and mode != .dfly2 and mode != .dmtp;
    if (needs_std_draft_head) {
        if (resolved_std_draft_amf == null or draft_cfg_opt == null) return error.MissingRequiredFlag;
        draft_cfg_opt.?.format = mode;
    }
    if (use_spec and mode == .dmtp and dmtp_draft == null) return error.MissingRequiredFlag;

    var dflash_taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
    const explicit_dflash_taps: ?[]const u16 = if (m82_draft) |d|
        (if (d.mode == .dflare) parseExplicitDFlashTargetLayers(allocator, d.config_bytes, &dflash_taps_buf) else null)
    else if (dmtp_draft) |dd|
        parseExplicitDFlashTargetLayers(allocator, dd.dmtp_config_bytes, &dflash_taps_buf)
    else
        null;

    const ple_paths = try resolvePlePathsAlloc(allocator, &cli.m6, cli.config_path, cli.amf_path, &gcfg);
    defer freePlePaths(allocator, ple_paths);

    const target_tree_cap: u32 = if (use_continuous)
        @min(@as(u32, aminfer.engine.MAX_TREE_NODES), @max(@as(u32, @intCast(batch_slots)), 32))
    else if (!use_spec)
        16
    else
        @as(u32, cli.max_tree_nodes);
    const draft_tree_slots: u32 = @min(@as(u32, 64), @max(@as(u32, cli.max_tree_nodes), 32));
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const aux_ids: ?[3]u32 = if (dmtp_draft != null)
        null
    else if (draft_cfg_opt) |dc|
        dc.aux_layer_ids
    else if (dspark_spec) |ds|
        ds.aux_layer_ids
    else
        null;
    const enable_feature_taps = needs_std_draft_head or (use_spec and mode == .dmtp) or (dspark_spec != null and dspark_spec.?.needs_taps);
    const enable_aux_taps = !use_spec or !(mode == .dmtp or (mode == .mtp and gcfg.is_qwen4_exp));
    const ext_draft_amf_path: ?[]const u8 = if (!use_spec)
        null
    else if (needs_std_draft_head)
        resolved_std_draft_amf
    else if (dspark_spec) |ds|
        ds.amf_path
    else if (mode == .dflare or mode == .dfly2)
        (if (m82_draft) |d| d.amf_path else cli.draft_amf_path)
    else
        null;
    const ext_wired_reserve_bytes: u64 = if (dmtp_draft) |dd|
        estimateCombinedDraftReserveBytes(dd.mtp_amf_path, dd.dmtp_amf_path)
    else
        estimateExternalDraftReserveBytes(ext_draft_amf_path);

    var model = try aminfer.graph.GraphModel.loadFromFile(allocator, cli.amf_path, gcfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = target_tree_cap,
        .enable_feature_taps = enable_feature_taps,
        .enable_aux_taps = enable_aux_taps,
        .enable_dflare_taps = (use_spec and (mode == .dflare or mode == .dmtp)),
        .aux_layer_ids = aux_ids,
        .dflare_target_layers = explicit_dflash_taps,
        .wired_budget_override = budget_override,
        .external_wired_reserve_bytes = ext_wired_reserve_bytes,
        .ple_paths = ple_paths,
        .loop_adapter_amf_path = cli.m6.loop_adapter_amf_path,
        .vision_amf_path = cli.m6.vision_sidecar_path,
        .vision_embed_cache_mib = cli.m6.vision_cache_mib,
        .max_loops_override = cli.m6.max_loops,
        .enable_loop_early_exit = cli.m6.loop_early_exit,
        .cold_slot_count = cli.cold_slots,
        .cold_media_path = cli.cold_media_path,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = cli.gpu_prefill_mode,
        .strict_live_ram = cli.strict_live_ram,
        .prefill_backend_mode = cli.m69.prefill_backend_mode,
        .strict_nax = cli.m69.strict_nax,
        .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
        .act_quant_policy = cli.m81.act_quant_policy,
        .enable_ane_predictor = cli.enable_ane_predictor,
        .xlp_path = cli.xlp_path,
        .ane_admit_ranks = cli.ane_admit_ranks,
        .ane_policy = cli.ane_policy,
        .continuous_batch_only = use_continuous,
        .enable_g18_fusion = !cli.m6.no_g18_fusion,
        .verify_crcs = cli.verify_crcs,
    });
    defer model.deinit(allocator);
    applyM6GraphRuntimeFlags(&model, cli.m6);

    const srv_loop_cd = loopCdConfigFromCli(cli.loop_cd, cli.m6.max_loops);
    try model.setLoopCdConfig(srv_loop_cd);

    var lora_reg_storage: aminfer.lora.LoraRegistry = undefined;
    var lora_reg_ptr: ?*aminfer.lora.LoraRegistry = null;
    defer if (lora_reg_ptr) |lr| {
        model.attachLoraRegistry(null) catch |err| {
            std.debug.panic("GraphModel.attachLoraRegistry(null) failed in defer: {}", .{err});
        };
        lr.deinit(allocator);
    };
    if (cli.lora_spec_count > 0) {
        const lora_pool_bytes = try computeLoraPoolBytes(cli.lora_specs[0..cli.lora_spec_count]);
        try checkAdditionalWiredPlan(budget_override, model.totalWiredBytes(), lora_pool_bytes);
        lora_reg_storage = try aminfer.lora.LoraRegistry.init(.{
            .pool_bytes = lora_pool_bytes,
            .allocator = allocator,
            .base_shape = model.baseModelShape(),
            .wired_budget = budget_override,
        });
        lora_reg_ptr = &lora_reg_storage;
        for (cli.lora_specs[0..cli.lora_spec_count]) |ls| {
            _ = try lora_reg_storage.loadAdapterFromFile(allocator, ls.name, ls.path);
        }
        try model.attachLoraRegistry(lora_reg_ptr);
        try model.calibrateLoraDora(allocator);
    }

    var draft_head_storage: aminfer.draft.DraftHead = undefined;
    var draft_head_ptr: ?*aminfer.draft.DraftHead = null;
    defer if (draft_head_ptr) |dh| dh.deinitForGraph(allocator, &model);

    var dflare_loaded: ?*aminfer.engine.LoadedDFlareProposer = null;
    defer if (dflare_loaded) |df| df.deinit(allocator);
    var dfly2_loaded: ?*aminfer.engine.LoadedDFly2Proposer = null;
    defer if (dfly2_loaded) |df2| df2.deinit(allocator);
    var dspark_loaded: ?*aminfer.engine.LoadedDSparkProposer = null;
    defer if (dspark_loaded) |dp| dp.deinit(allocator);

    var ngram_tbl_storage: aminfer.ngram_nvme.NvmeNgramTable = undefined;
    var ngram_tbl_ptr: ?*aminfer.ngram_nvme.NvmeNgramTable = null;
    defer if (ngram_tbl_ptr) |nt| nt.deinit(allocator);
    if (cli.ngram_nvme_path) |ang_path| {
        const eff_ngram_pages = try scaleOptionalNgramCachePages(
            cli.ngram_cache_pages,
            budget_override,
            model.totalWiredBytes(),
            cli.strict_live_ram,
        );
        ngram_tbl_storage = try aminfer.ngram_nvme.NvmeNgramTable.open(allocator, ang_path, .{
            .cache_pages = eff_ngram_pages,
            .io_backend = cli.io_backend,
            .budget_override = budget_override,
        });
        ngram_tbl_ptr = &ngram_tbl_storage;
    }

    var ngram_reg_storage: aminfer.ngram_nvme.DomainNgramRegistry = undefined;
    var ngram_reg_ptr: ?*aminfer.ngram_nvme.DomainNgramRegistry = null;
    defer if (ngram_reg_ptr) |nr| nr.deinit(allocator);
    if (cli.ngram_pack_count > 0) {
        const eff_reg_pages = try scaleOptionalNgramCachePages(
            cli.ngram_cache_pages,
            budget_override,
            model.totalWiredBytes(),
            cli.strict_live_ram,
        );
        ngram_reg_storage = try aminfer.ngram_nvme.DomainNgramRegistry.init(allocator, .{
            .cache_pages = eff_reg_pages,
            .io_backend = cli.io_backend,
            .budget_override = budget_override,
        });
        ngram_reg_ptr = &ngram_reg_storage;
        for (cli.ngram_packs[0..cli.ngram_pack_count]) |pack| {
            _ = try ngram_reg_storage.registerPack(pack.domain, pack.path, cli.verify_crcs);
        }
    }

    var spec_eng_storage: aminfer.engine.SpecEngine = undefined;
    var spec_eng_ptr: ?*aminfer.engine.SpecEngine = null;
    defer if (spec_eng_ptr) |se| se.deinit(allocator);

    if (use_spec) {
        if (needs_std_draft_head) {
            draft_head_storage = try aminfer.draft.DraftHead.loadFromFileForGraph(
                allocator,
                &model,
                resolved_std_draft_amf.?,
                draft_cfg_opt.?,
                .{
                    .placement = cli.placement,
                    .max_seq_len = max_seq_len,
                    .max_tree_slots = draft_tree_slots,
                    .verify_crcs = cli.verify_crcs,
                },
            );
            draft_head_ptr = &draft_head_storage;
        } else if (dmtp_draft) |dd| {
            draft_head_storage = try aminfer.draft.DraftHead.loadFromFileForGraph(
                allocator,
                &model,
                dd.mtp_amf_path,
                dd.mtp_config,
                .{
                    .placement = cli.placement,
                    .max_seq_len = max_seq_len,
                    .max_tree_slots = draft_tree_slots,
                    .verify_crcs = cli.verify_crcs,
                },
            );
            draft_head_ptr = &draft_head_storage;
            dflare_loaded = try aminfer.engine.LoadedDFlareProposer.loadFromFile(
                allocator,
                &model,
                dd.dmtp_amf_path,
                dd.dmtp_config_bytes,
                null,
                budget_override,
            );
        } else if (dspark_spec) |ds| {
            dspark_loaded = try aminfer.engine.LoadedDSparkProposer.loadFromFileWithOptions(
                allocator,
                &model,
                ds.amf_path,
                null,
                .{
                    .verify_crcs = cli.verify_crcs,
                    .cold_slot_pool_slots = if (cli.cold_slots > 0) cli.cold_slots else null,
                    .cold_expert_min_weight = cli.cold_expert_min_weight,
                },
                budget_override,
            );
        } else if (mode == .dflare) {
            const d_path: [:0]const u8 = if (m82_draft) |d| (d.amf_path orelse return error.MissingRequiredFlag) else (cli.draft_amf_path orelse return error.MissingRequiredFlag);
            const d_cfg: ?[]const u8 = if (m82_draft) |d| d.config_bytes else null;
            dflare_loaded = try aminfer.engine.LoadedDFlareProposer.loadFromFile(allocator, &model, d_path, d_cfg, null, budget_override);
        } else if (mode == .dfly2) {
            const d_path: [:0]const u8 = if (m82_draft) |d| (d.amf_path orelse return error.MissingRequiredFlag) else (cli.draft_amf_path orelse return error.MissingRequiredFlag);
            const d_cfg: ?[]const u8 = if (m82_draft) |d| d.config_bytes else null;
            dfly2_loaded = try aminfer.engine.LoadedDFly2Proposer.loadFromFile(allocator, &model, d_path, d_cfg, null, null, budget_override);
        }
        const srv_spec_opts: aminfer.engine.SpecConfig = .{
            .mode = mode,
            .placement = cli.placement,
            .max_tree_nodes = cli.max_tree_nodes,
            .max_draft_depth = cli.max_draft_depth,
            .branch_width = cli.branch_width,
            .top_k_per_node = cli.top_k,
            .temperature = 0.0,
            .enable_pruning = cli.enable_pruning,
            .enable_spec_gate = cli.enable_spec_gate,
            .pearl_mode = cli.pearl_mode,
            .pearl_min_target_us = cli.pearl_min_target_ms * 1000.0,
            .ngram_table = ngram_tbl_ptr,
            .ngram_registry = ngram_reg_ptr,
            .loop_cd = srv_loop_cd,
        };
        spec_eng_storage = if (dspark_loaded) |dp|
            try aminfer.engine.SpecEngine.initWithDSpark(allocator, &model, &dp.proposer, srv_spec_opts)
        else if (mode == .dmtp)
            try aminfer.engine.SpecEngine.initWithDmtp(allocator, &model, draft_head_ptr.?, dflare_loaded.?.proposer(), srv_spec_opts)
        else if (dflare_loaded) |df|
            try aminfer.engine.SpecEngine.initWithDFlare(allocator, &model, df.proposer(), srv_spec_opts)
        else if (dfly2_loaded) |df2|
            try aminfer.engine.SpecEngine.initWithDFly2(allocator, &model, df2.proposer(), srv_spec_opts)
        else
            try aminfer.engine.SpecEngine.initWithGraph(allocator, &model, draft_head_ptr, srv_spec_opts);
        spec_eng_ptr = &spec_eng_storage;
    }

    var serial_disk_ptr: ?*aminfer.serial_disk_cache.SerialDiskCache = null;
    defer if (serial_disk_ptr) |sdc| aminfer.serial_disk_bindings.destroyGraphCache(allocator, &model, spec_eng_ptr, sdc);
    if (!use_continuous) {
        if (cli.disk_prefix_cache_dir) |dpc_dir| {
            serial_disk_ptr = aminfer.serial_disk_bindings.createGraphCache(allocator, &model, spec_eng_ptr, .{
                .cache_dir = dpc_dir,
                .namespace_seed = 0x5345_5249_414c_3932,
            }) catch |err| return aminfer.serial_disk_bindings.mapUnsupportedToNotWired(err);
        }
    }

    var batch_rt_storage: aminfer.graph.GraphBatchRuntime = undefined;
    var batch_rt_ptr: ?*aminfer.graph.GraphBatchRuntime = null;
    defer if (batch_rt_ptr) |br| br.deinit(allocator);

    var batch_runner_storage: BatchServeRunner = undefined;
    var batch_runner_ptr: ?*BatchServeRunner = null;
    defer if (batch_runner_ptr) |br| br.deinit(allocator);

    var runner_storage: ServeRunner = undefined;
    var runner_ptr: ?*ServeRunner = null;
    defer if (runner_ptr) |r| r.deinit(allocator);

    const bos_opt: ?u32 = if (gcfg.bos_token_id < gcfg.vocab_size) gcfg.bos_token_id else null;
    const eos_opt: ?u32 = if (gcfg.eos_token_id < gcfg.vocab_size) gcfg.eos_token_id else null;
    const serve_chat_tpl = model.chat_template orelse aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);
    if (use_continuous) {
        batch_rt_storage = try aminfer.graph.GraphBatchRuntime.init(allocator, &model, .{
            .max_slots = @intCast(batch_slots),
            .prefix_cache_chunks = eff_prefix_cache_chunks,
            .budget_override = budget_override,
            .gpu_prefill_mode = cli.gpu_prefill_mode,
            .strict_live_ram = cli.strict_live_ram,
            .disk_prefix_cache_dir = cli.disk_prefix_cache_dir,
        });
        batch_rt_ptr = &batch_rt_storage;
        batch_runner_storage = try BatchServeRunner.init(
            allocator,
            batch_rt_storage.batchBackend(),
            ngram_reg_ptr,
            &tok,
            serve_chat_tpl,
            gcfg.vocab_size,
            bos_opt,
            eos_opt,
            max_seq_len,
        );
        batch_runner_storage.graph_batch_rt = &batch_rt_storage;
        batch_runner_storage.loop_cd_defaults = srv_loop_cd;
        @memset(&batch_runner_storage.slot_loop_cd, srv_loop_cd);
        try batch_runner_storage.initGpuSamplerForBatch(model.device, model.library, &model.compute, gcfg.vocab_size, @intCast(batch_slots));
        batch_runner_ptr = &batch_runner_storage;
    } else {
        runner_storage = try ServeRunner.init(
            allocator,
            .{ .graph = &model },
            spec_eng_ptr,
            ngram_reg_ptr,
            &tok,
            serve_chat_tpl,
            gcfg.vocab_size,
            bos_opt,
            eos_opt,
            max_seq_len,
        );
        runner_storage.loop_cd_defaults = srv_loop_cd;
        runner_ptr = &runner_storage;
    }

    const total_wired_bytes: u64 = (if (spec_eng_ptr) |se| se.totalWiredBytes() else model.totalWiredBytes()) +
        (if (batch_rt_ptr) |br| br.totalWiredBytes() else 0) +
        (if (lora_reg_ptr) |lr| @as(u64, lr.stats().pool_capacity_bytes) else 0) +
        (if (ngram_tbl_ptr) |nt| nt.totalWiredBytes() else 0) +
        (if (ngram_reg_ptr) |nr| (if (spec_eng_ptr == null) nr.totalWiredBytes() else 0) else 0);
    const total_wired_mib: u64 = total_wired_bytes >> 20;
    const model_id_str = cli.model_id orelse std.fs.path.stem(cli.amf_path);

    const graph_has_vision = model.hasVisionTower() or (cli.m6.vision_sidecar_path != null);
    const payload_budgets = aminfer.server.computeServePayloadBudgets(
        max_seq_len,
        cli.max_conns,
        graph_has_vision,
        cli.max_media_bytes,
        cli.max_request_bytes,
        cli.max_prompt_bytes,
    );

    var discovery = try PreparedServeDiscovery.init(
        allocator,
        cli.amf_path,
        gcfg.axes.attentionSummaryLabel(),
        max_seq_len,
        total_wired_mib,
        .{
            .reasoning = serve_chat_tpl.thinking.supported,
            .vision = graph_has_vision,
            .moe = (gcfg.axes.ffn_kind == .moe_swiglu),
            .embeddings = false,
            .rerank = false,
            .lora = (lora_reg_ptr != null),
            .speculative_decoding = (spec_eng_ptr != null),
        },
        lora_reg_ptr,
    );
    defer discovery.deinit(allocator);

    var prepared_tls = try PreparedServeTls.prepare(allocator, cli);
    defer prepared_tls.wipeAndDeinit(allocator);

    const srv = try aminfer.server.Server.init(allocator, .{
        .host = host_ipv4,
        .port = cli.port,
        .model_id = model_id_str,
        .wired_mib = total_wired_mib,
        .max_conns = cli.max_conns,
        .max_active_requests = cli.max_active_requests,
        .max_request_bytes = payload_budgets.max_request_bytes,
        .max_prompt_bytes = payload_budgets.max_prompt_bytes,
        .nonstream_content_bytes = payload_budgets.nonstream_content_bytes,
        .max_batch_size = batch_slots,
        .max_prompt_tokens = max_seq_len,
        .message_boundary_cache = cli.message_boundary_cache,
        .decode_share = cli.decode_share,
        .adaptive_prefill_narrow = cli.adaptive_prefill_narrow,
        .ngram_registry = ngram_reg_ptr,
        .api_key = cli.api_key,
        .allow_unauthenticated_public_bind = cli.allow_public_no_auth,
        .allow_any_host = cli.allow_any_host,
        .cors_allow_origin = cli.cors_allow_origin,
        .max_media_bytes = cli.max_media_bytes,
        .unix_socket_path = cli.unix_socket_path,
        .tokenizer = &tok,
        .chat_template = serve_chat_tpl,
        .max_response_bytes = cli.m81.max_response_bytes,
        .http_read_timeout_ms = cli.m81.http_read_timeout_ms,
        .model_detail = discovery.modelDetail(),
        .lora_adapters = discovery.loraAdapters(),
        .tls = prepared_tls.serverTlsConfig(),
        .loop_cd_defaults = .{
            .enabled = cli.loop_cd.enabled,
            .max_alpha = cli.loop_cd.max_alpha,
            .beta = cli.loop_cd.beta,
            .exclude_thinking = cli.loop_cd.exclude_thinking,
            .max_loops = cli.m6.max_loops orelse 0,
        },
        .log_level = cli.log_level,
    });
    prepared_tls.wipeAndDeinit(allocator);
    defer srv.deinit(allocator);
    if (batch_runner_ptr) |br| br.server_ptr = srv;
    if (runner_ptr) |r| r.server_ptr = srv;

    g_active_serve_ptr.store(@intFromPtr(srv), .release);
    defer g_active_serve_ptr.store(0, .release);

    const sa = std.c.Sigaction{
        .handler = .{ .handler = handleServeShutdownSignal },
        .mask = std.mem.zeroes(std.c.sigset_t),
        .flags = 0,
    };
    _ = std.c.sigaction(std.c.SIG.INT, &sa, null);
    _ = std.c.sigaction(std.c.SIG.TERM, &sa, null);

    const vm_before = try aminfer.vmstat.Snapshot.capture();
    try srv.startNetworkThread();
    defer srv.stop();

    try out.print(
        \\serve.status                     listening
        \\serve.url                        {s}://{d}.{d}.{d}.{d}:{d}
        \\serve.tls                        {s}
        \\serve.log_level                  {s}
        \\serve.model_id                   {s}
        \\serve.arch                       graph ({s}, {s}, loop={s} R={d})
        \\serve.batch_mode                 {s} (max_batch_size={d})
        \\serve.gpu_prefill_mode           {s}
        \\serve.decode_share               {d:.2} (adaptive_prefill_narrow={s}, message_boundary_cache={s})
        \\serve.prefix_cache_chunks        {d}
        \\serve.kv_retire_q8_after_chunks  {d}
        \\serve.ngram_packs                {d}
        \\serve.spec_mode                  {s}
        \\serve.spec_gate                  {s}
        \\serve.wired_mib                  {d}
        \\serve.max_conns                  {d}
        \\serve.max_active_requests        {d}
        \\serve.max_seq_len                {d}
        \\serve.payload_limits             max_request_bytes={d} max_prompt_bytes={d}
        \\
    , .{
        if (srv.isTlsEnabled()) "https" else "http",
        host_ipv4[0],
        host_ipv4[1],
        host_ipv4[2],
        host_ipv4[3],
        srv.boundPort(),
        if (srv.isTlsEnabled()) "enabled (TLS 1.2/1.3, Network.framework)" else "disabled",
        cli.log_level.label(),
        srv.modelId(),
        gcfg.axes.attentionSummaryLabel(),
        gcfg.axes.ffn_kind.label(),
        gcfg.axes.loop_schedule.mode.label(),
        model.effective_max_loops,
        if (use_continuous) "continuous" else "serial",
        batch_slots,
        cli.gpu_prefill_mode.label(),
        cli.decode_share,
        if (cli.adaptive_prefill_narrow) "on" else "off",
        if (cli.message_boundary_cache) "on" else "off",
        if (use_continuous) eff_prefix_cache_chunks else 0,
        cli.kv_retire_q8_after_chunks,
        cli.ngram_pack_count,
        if (use_spec) mode.label() else "none",
        if (use_spec and cli.enable_spec_gate) "on" else "off",
        total_wired_mib,
        cli.max_conns,
        cli.max_active_requests,
        max_seq_len,
        payload_budgets.max_request_bytes,
        payload_budgets.max_prompt_bytes,
    });
    try writeLoadPhaseTimings("serve", model.loadTimings(), out);
    try out.flush();
    aminfer.server.logLifecycle(
        cli.log_level,
        null,
        "server listening url={s}://{d}.{d}.{d}.{d}:{d} model={s} mode={s} max_seq_len={d} max_req_kib={d} max_prompt_kib={d} log_level={s}",
        .{
            if (srv.isTlsEnabled()) "https" else "http",
            host_ipv4[0],
            host_ipv4[1],
            host_ipv4[2],
            host_ipv4[3],
            srv.boundPort(),
            srv.modelId(),
            if (use_continuous) "continuous" else "serial",
            max_seq_len,
            payload_budgets.max_request_bytes / 1024,
            payload_budgets.max_prompt_bytes / 1024,
            cli.log_level.label(),
        },
    );

    if (batch_runner_ptr) |br| {
        srv.runBatchedWorkerLoop(br.handler());
    } else {
        srv.runWorkerLoop(runner_ptr.?.handler());
    }
    srv.stop();

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    const st = srv.stats();
    aminfer.server.logLifecycle(
        cli.log_level,
        null,
        "server stopped total_requests={d} rejected_503={d} cancelled={d}",
        .{ st.total_requests, st.rejected_503_count, st.cancelled_count },
    );
    const steady_hd = if (batch_runner_ptr) |br| br.steadyHeapDelta() else runner_ptr.?.steadyHeapDelta();
    if (batch_rt_ptr) |br| br.flushDiskPrefixCache();
    aminfer.graph.disk_prefix.flushSerialDiskCache(&model);
    const batch_stats_opt: ?aminfer.graph.GraphBatchStats = if (batch_rt_ptr) |br| br.stats() else null;
    try out.print(
        \\serve.status                     stopped
        \\serve.total_requests             {d}
        \\serve.rejected_503               {d}
        \\serve.cancelled                  {d}
        \\serve.max_observed_batch_size    {d}
        \\serve.mean_batch_size            {d:.2}
        \\serve.total_batch_steps          {d}
        \\serve.prefix_hit_tokens          {d}
        \\serve.prefix_hit_requests        {d}
        \\serve.prefix_cow_copies          {d}
        \\serve.boundary_checkpoints       {d} (boundary_hits={d}, evict_first_evictions={d})
        \\serve.qos_steps                  decode={d} prefill={d} narrowed_chunks={d}
        \\serve.steady_malloc_blocks       {d}
        \\serve.steady_malloc_bytes        {d}
        \\serve.swapouts_delta             {d}
        \\
    , .{
        st.total_requests,
        st.rejected_503_count,
        st.cancelled_count,
        st.max_observed_batch_size,
        st.mean_batch_size,
        st.total_batch_steps,
        st.prefix_hit_tokens,
        st.prefix_hit_requests,
        if (batch_stats_opt) |bs| bs.prefix_cow_copies else 0,
        st.message_boundary_checkpoints,
        if (batch_stats_opt) |bs| bs.boundary_hits else 0,
        if (batch_stats_opt) |bs| bs.evict_first_evictions else 0,
        st.qos_decode_steps,
        st.qos_prefill_steps,
        st.narrowed_prefill_chunks,
        steady_hd.blocks_in_use,
        steady_hd.size_in_use,
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    });
    if (spec_eng_ptr) |se| {
        try out.print(
            \\serve.spec_gate_bypasses         {d}
            \\serve.spec_gate_bypassed_tokens  {d}
            \\serve.spec_gate_reprobes         {d}
            \\serve.spec_gate_bypass_active    {s}
            \\
        , .{
            se.stats.spec_gate_bypasses,
            se.stats.spec_gate_bypassed_tokens,
            se.stats.spec_gate_reprobes,
            if (se.stats.spec_gate_bypass_active) "yes" else "no",
        });
    }
    if (!use_continuous) {
        const sps = model.serial_prefix_stats;
        try out.print(
            \\serve.serial_prefix_hits         {d} (misses={d}, reused_tokens={d})
            \\serve.serial_prefix_snapshots    slots={d} (saves={d}, restores={d})
            \\serve.serial_prefix_disk_restores  {d} (failures={d})
            \\
        , .{
            sps.hits,
            sps.misses,
            sps.reused_tokens,
            model.serial_prefix_snapshot_slots,
            sps.snapshot_saves,
            sps.snapshot_restores,
            sps.disk_restores,
            sps.disk_restore_failures,
        });
        if (model.visionEmbedCacheStats()) |vcs| {
            try out.print(
                \\serve.vision_cache               {d}/{d} slots ({d} MiB, hits={d}, misses={d}, inserts={d})
                \\
            , .{
                vcs.used_slots,
                vcs.capacity_slots,
                vcs.wired_bytes / (1024 * 1024),
                vcs.hits,
                vcs.misses,
                vcs.inserts,
            });
        }
    }
    if (batch_stats_opt) |bs| {
        try writeServeDiskPrefixStats(out, bs.disk_prefix_stats);
    }
    if (!use_continuous) {
        try writeServeDiskPrefixStats(out, aminfer.graph.disk_prefix.serialDiskCacheStats(&model));
    }
    try out.flush();
    try aminfer.vmstat.checkNoSwap(vm_before, vm_after);
}

fn validateServeBindPolicy(host_ipv4: [4]u8, cli: ServeCliArgs) !void {
    const is_loopback = (host_ipv4[0] == 127);
    const has_api_key = if (cli.api_key) |ak| ak.len > 0 else false;
    if (!is_loopback and !has_api_key) {
        if (!cli.allow_public_no_auth) {
            std.debug.print(
                "error: refusing unauthenticated non-loopback bind on {d}.{d}.{d}.{d}; pass --api-key <secret> or --allow-public-no-auth\n",
                .{ host_ipv4[0], host_ipv4[1], host_ipv4[2], host_ipv4[3] },
            );
            return error.InvalidConfig;
        }
        std.debug.print(
            "warning: binding unauthenticated serve listener on non-loopback {d}.{d}.{d}.{d} (--allow-public-no-auth)\n",
            .{ host_ipv4[0], host_ipv4[1], host_ipv4[2], host_ipv4[3] },
        );
    }
}

fn runServe(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseServeArgs(raw_args);
    const host_ipv4 = try aminfer.server.parseIpv4(cli.host);
    try validateServeBindPolicy(host_ipv4, cli);

    var meta = try resolveConfigAndTokenizerAlloc(allocator, cli.amf_path, cli.config_path, cli.tokenizer_path);
    defer meta.deinit(allocator);
    const cfg_bytes = meta.config.bytes;
    const tok_bytes = meta.tokenizer.bytes;

    const eff_srv_draft_mode = cli.draft_mode orelse
        (if (cli.dmtp_amf_path != null or cli.dmtp_config_path != null) aminfer.draft.DraftMode.dmtp else null);
    if (shouldUseGraphModel(cfg_bytes, cli.m6, .{}, eff_srv_draft_mode)) {
        return runServeGraph(allocator, cli, host_ipv4, cfg_bytes, tok_bytes, out);
    }
    if (cli.batch_mode == .serial) {
        try validateDiskPrefixCacheFlag(cli.disk_prefix_cache_dir);
    }
    try validateNonGraphAneFlags(cli.ane_admit_ranks_explicit, cli.ane_policy_explicit);
    const cfg = try aminfer.qwen3.ModelConfig.fromJson(allocator, cfg_bytes);

    const heat_bytes: ?[]u8 = if (cli.heat_profile_path) |hp|
        try readFileAllocPosix(allocator, hp, 16 * 1024 * 1024)
    else
        null;
    defer if (heat_bytes) |hb| allocator.free(hb);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    const use_spec = cli.draft_mode != null or cli.draft_amf_path != null or cli.ngram_nvme_path != null;
    const use_continuous: bool = switch (cli.batch_mode) {
        .serial => false,
        .continuous => blk: {
            if (use_spec) return error.InvalidFlagCombination;
            break :blk true;
        },
        .auto => (!use_spec and cli.max_active_requests > 1),
    };
    if (!use_continuous) {
        try validateDiskPrefixCacheFlag(cli.disk_prefix_cache_dir);
    }
    const eff_prefix_cache_chunks: u32 = if (use_continuous and cli.disk_prefix_cache_dir != null and cli.prefix_cache_chunks == 0)
        8
    else
        cli.prefix_cache_chunks;
    const max_seq_len: u32 = @min(cfg.max_position_embeddings, @max(@as(u32, 512), cli.max_seq_len));
    const raw_batch_slots: usize = if (use_continuous)
        @min(@max(cli.max_active_requests, 1), aminfer.batch_scheduler.MAX_BATCH_SLOTS)
    else
        1;
    const batch_slots: usize = if (use_continuous)
        autoClampServeBatchSlots(
            raw_batch_slots,
            cli.max_active_requests_explicit,
            max_seq_len,
            cli.kv_retire_q8_after_chunks,
            eff_prefix_cache_chunks,
            cfg.num_hidden_layers,
        )
    else
        1;
    var draft_cfg_opt: ?aminfer.draft.DraftConfig = null;
    var small_draft_cfg_opt: ?aminfer.qwen3.ModelConfig = null;
    var mode: aminfer.draft.DraftMode = cli.draft_mode orelse .l1_only;

    if (cli.draft_config_path) |dc_path| {
        const dcfg_bytes = try readFileAllocPosix(allocator, dc_path, 4 * 1024 * 1024);
        defer allocator.free(dcfg_bytes);
        if (cli.draft_mode == .small_draft) {
            small_draft_cfg_opt = try aminfer.qwen3.ModelConfig.fromJson(allocator, dcfg_bytes);
            mode = .small_draft;
        } else if (cli.draft_mode == null) {
            if (aminfer.draft.DraftConfig.fromJson(allocator, dcfg_bytes)) |dc| {
                draft_cfg_opt = dc;
                mode = dc.format;
            } else |err| switch (err) {
                error.UnsupportedFormat => {
                    small_draft_cfg_opt = try aminfer.qwen3.ModelConfig.fromJson(allocator, dcfg_bytes);
                    mode = .small_draft;
                },
                else => return err,
            }
        } else {
            draft_cfg_opt = try aminfer.draft.DraftConfig.fromJson(allocator, dcfg_bytes);
            draft_cfg_opt.?.format = mode;
        }
    }

    if (use_spec) {
        if (mode == .small_draft) {
            if (cli.draft_amf_path == null or small_draft_cfg_opt == null) return error.MissingRequiredFlag;
        } else if (mode != .l1_only) {
            if (cli.draft_amf_path == null or draft_cfg_opt == null) return error.MissingRequiredFlag;
            draft_cfg_opt.?.format = mode;
        }
    }

    const target_tree_cap: u32 = if (use_continuous)
        @min(@as(u32, aminfer.engine.MAX_TREE_NODES), @max(@as(u32, @intCast(batch_slots)), 32))
    else if (!use_spec)
        1
    else
        @as(u32, cli.max_tree_nodes);
    const draft_tree_slots: u32 = @min(aminfer.attention.MAX_TREE_NODES, @max(@as(u32, cli.max_tree_nodes), 32));

    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const aux_ids: ?[3]u32 = if (draft_cfg_opt) |dc| dc.aux_layer_ids else null;
    const needs_taps = use_spec and mode != .l1_only and mode != .small_draft;

    var model = try aminfer.qwen3.Qwen3Model.loadFromFile(allocator, cli.amf_path, cfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = target_tree_cap,
        .enable_feature_taps = needs_taps,
        .aux_layer_ids = aux_ids,
        .verify_crcs = cli.verify_crcs,
        .budget_override = budget_override,
        .cold_experts_per_layer = cli.cold_experts_per_layer,
        .heat_profile_json = heat_bytes,
        .cold_slot_count = cli.cold_slots,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .enable_ane_predictor = cli.enable_ane_predictor,
        .ane_predictor_path = cli.ane_predictor_path,
        .prefill_mode = cli.prefill_mode,
        .enable_hybrid_prefill = (cli.prefill_mode == .hybrid),
        .sme_router_mode = cli.sme_router_mode,
        .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
        .gpu_prefill_mode = cli.gpu_prefill_mode,
        .strict_live_ram = cli.strict_live_ram,
        .prefill_backend_mode = cli.m69.prefill_backend_mode,
        .strict_nax = cli.m69.strict_nax,
        .bus_bandwidth_gbs_override = cli.m69.bus_bandwidth_gbs,
        .act_quant_policy = cli.m81.act_quant_policy,
        .continuous_batch_only = use_continuous,
    });
    defer model.deinit(allocator);

    var draft_head_storage: aminfer.draft.DraftHead = undefined;
    var draft_head_ptr: ?*aminfer.draft.DraftHead = null;
    defer if (draft_head_ptr) |dh| dh.deinit(allocator, &model);

    var small_draft_storage: aminfer.draft.SmallDraftModel = undefined;
    var small_draft_ptr: ?*aminfer.draft.SmallDraftModel = null;
    defer if (small_draft_ptr) |sd| sd.deinit(allocator);

    var ngram_tbl_storage: aminfer.ngram_nvme.NvmeNgramTable = undefined;
    var ngram_tbl_ptr: ?*aminfer.ngram_nvme.NvmeNgramTable = null;
    defer if (ngram_tbl_ptr) |nt| nt.deinit(allocator);
    if (cli.ngram_nvme_path) |ang_path| {
        const eff_ngram_pages = try scaleOptionalNgramCachePages(
            cli.ngram_cache_pages,
            budget_override,
            model.totalWiredBytes(),
            cli.strict_live_ram,
        );
        ngram_tbl_storage = try aminfer.ngram_nvme.NvmeNgramTable.open(allocator, ang_path, .{
            .cache_pages = eff_ngram_pages,
            .io_backend = cli.io_backend,
            .budget_override = budget_override,
        });
        ngram_tbl_ptr = &ngram_tbl_storage;
    }

    var ngram_reg_storage: aminfer.ngram_nvme.DomainNgramRegistry = undefined;
    var ngram_reg_ptr: ?*aminfer.ngram_nvme.DomainNgramRegistry = null;
    defer if (ngram_reg_ptr) |nr| nr.deinit(allocator);
    if (cli.ngram_pack_count > 0) {
        const eff_reg_pages = try scaleOptionalNgramCachePages(
            cli.ngram_cache_pages,
            budget_override,
            model.totalWiredBytes(),
            cli.strict_live_ram,
        );
        ngram_reg_storage = try aminfer.ngram_nvme.DomainNgramRegistry.init(allocator, .{
            .cache_pages = eff_reg_pages,
            .io_backend = cli.io_backend,
            .budget_override = budget_override,
        });
        ngram_reg_ptr = &ngram_reg_storage;
        for (cli.ngram_packs[0..cli.ngram_pack_count]) |pack| {
            _ = try ngram_reg_storage.registerPack(pack.domain, pack.path, cli.verify_crcs);
        }
    }

    var spec_eng_storage: aminfer.engine.SpecEngine = undefined;
    var spec_eng_ptr: ?*aminfer.engine.SpecEngine = null;
    defer if (spec_eng_ptr) |se| se.deinit(allocator);

    if (use_spec) {
        if (mode == .small_draft) {
            small_draft_storage = try aminfer.draft.SmallDraftModel.loadFromFile(
                allocator,
                &model,
                cli.draft_amf_path.?,
                small_draft_cfg_opt.?,
                .{
                    .placement = cli.placement,
                    .max_seq_len = max_seq_len,
                    .max_tree_slots = draft_tree_slots,
                    .verify_crcs = cli.verify_crcs,
                    .own_compute_queue = (cli.pearl_mode != .off),
                },
            );
            small_draft_ptr = &small_draft_storage;
        } else if (mode != .l1_only) {
            draft_head_storage = try aminfer.draft.DraftHead.loadFromFile(
                allocator,
                &model,
                cli.draft_amf_path.?,
                draft_cfg_opt.?,
                .{
                    .placement = cli.placement,
                    .max_seq_len = max_seq_len,
                    .max_tree_slots = draft_tree_slots,
                    .verify_crcs = cli.verify_crcs,
                },
            );
            draft_head_ptr = &draft_head_storage;
        }

        const spec_cfg: aminfer.engine.SpecConfig = .{
            .mode = mode,
            .placement = cli.placement,
            .max_tree_nodes = cli.max_tree_nodes,
            .max_draft_depth = cli.max_draft_depth,
            .branch_width = cli.branch_width,
            .top_k_per_node = cli.top_k,
            .temperature = 0.0,
            .enable_pruning = cli.enable_pruning,
            .enable_spec_gate = cli.enable_spec_gate,
            .pearl_mode = cli.pearl_mode,
            .pearl_min_target_us = cli.pearl_min_target_ms * 1000.0,
            .ngram_table = ngram_tbl_ptr,
            .ngram_registry = ngram_reg_ptr,
            .loop_cd = loopCdConfigFromCli(cli.loop_cd, cli.m6.max_loops),
        };
        spec_eng_storage = if (small_draft_ptr) |sd|
            try aminfer.engine.SpecEngine.initWithSmallDraft(allocator, &model, sd, spec_cfg)
        else
            try aminfer.engine.SpecEngine.init(allocator, &model, draft_head_ptr, spec_cfg);
        spec_eng_ptr = &spec_eng_storage;
    }

    var lora_reg_storage: aminfer.lora.LoraRegistry = undefined;
    var lora_reg_ptr: ?*aminfer.lora.LoraRegistry = null;
    defer if (lora_reg_ptr) |lr| lr.deinit(allocator);
    if (cli.lora_spec_count > 0) {
        const lora_pool_bytes = try computeLoraPoolBytes(cli.lora_specs[0..cli.lora_spec_count]);
        try checkAdditionalWiredPlan(budget_override, model.totalWiredBytes(), lora_pool_bytes);
        lora_reg_storage = try aminfer.lora.LoraRegistry.init(.{
            .pool_bytes = lora_pool_bytes,
            .allocator = allocator,
            .base_shape = model.baseLoraShape(),
            .sme_dispatcher = if (model.sme_rt) |srt| &srt.dispatcher else null,
            .wired_budget = budget_override,
        });
        lora_reg_ptr = &lora_reg_storage;
        for (cli.lora_specs[0..cli.lora_spec_count]) |ls| {
            _ = try lora_reg_storage.loadAdapterFromFile(allocator, ls.name, ls.path);
        }
        model.attachLoraRegistry(lora_reg_ptr);
    }

    var model_mutex: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER;
    defer _ = std.c.pthread_mutex_destroy(&model_mutex);

    const embed_tok_cap: usize = if (use_continuous)
        @min(@as(usize, max_seq_len), @as(usize, aminfer.attention.DEFAULT_CHUNK_TOKENS))
    else
        max_seq_len;
    var embed_ctx = try ServeEmbedRerankCtx.init(allocator, &model, &tok, &model_mutex, embed_tok_cap);
    defer embed_ctx.deinit(allocator);

    var batch_rt_storage: aminfer.qwen3.Qwen3BatchRuntime = undefined;
    var batch_rt_ptr: ?*aminfer.qwen3.Qwen3BatchRuntime = null;
    defer if (batch_rt_ptr) |br| br.deinit(allocator);

    var batch_runner_storage: BatchServeRunner = undefined;
    var batch_runner_ptr: ?*BatchServeRunner = null;
    defer if (batch_runner_ptr) |br| br.deinit(allocator);

    var runner_storage: ServeRunner = undefined;
    var runner_ptr: ?*ServeRunner = null;
    defer if (runner_ptr) |r| r.deinit(allocator);

    const serve_chat_tpl = model.chat_template orelse aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);
    const qwen_srv_loop_cd = loopCdConfigFromCli(cli.loop_cd, cli.m6.max_loops);
    if (use_continuous) {
        batch_rt_storage = try aminfer.qwen3.Qwen3BatchRuntime.init(allocator, &model, .{
            .max_slots = @intCast(batch_slots),
            .prefix_cache_chunks = eff_prefix_cache_chunks,
            .kv_retire_q8_after_chunks = cli.kv_retire_q8_after_chunks,
            .budget_override = budget_override,
            .gpu_prefill_mode = cli.gpu_prefill_mode,
            .strict_live_ram = cli.strict_live_ram,
            .disk_prefix_cache_dir = cli.disk_prefix_cache_dir,
        });
        batch_rt_storage.attachLoraRegistry(lora_reg_ptr);
        batch_rt_ptr = &batch_rt_storage;
        batch_runner_storage = try BatchServeRunner.init(
            allocator,
            batch_rt_storage.batchBackend(),
            ngram_reg_ptr,
            &tok,
            serve_chat_tpl,
            cfg.vocab_size,
            cfg.bos_token_id,
            cfg.eos_token_id,
            max_seq_len,
        );
        batch_runner_storage.qwen3_batch_rt = &batch_rt_storage;
        batch_runner_storage.model_mutex = &model_mutex;
        batch_runner_storage.loop_cd_defaults = qwen_srv_loop_cd;
        @memset(&batch_runner_storage.slot_loop_cd, qwen_srv_loop_cd);
        try batch_runner_storage.initGpuSamplerForBatch(model.device, model.library, &model.compute, cfg.vocab_size, @intCast(batch_slots));
        batch_runner_ptr = &batch_runner_storage;
    } else {
        runner_storage = try ServeRunner.init(
            allocator,
            .{ .qwen3 = &model },
            spec_eng_ptr,
            ngram_reg_ptr,
            &tok,
            serve_chat_tpl,
            cfg.vocab_size,
            cfg.bos_token_id,
            cfg.eos_token_id,
            max_seq_len,
        );
        runner_storage.model_mutex = &model_mutex;
        runner_storage.loop_cd_defaults = qwen_srv_loop_cd;
        runner_ptr = &runner_storage;
    }

    const total_wired_bytes: u64 = (if (spec_eng_ptr) |se| se.totalWiredBytes() else model.totalWiredBytes()) +
        (if (batch_rt_ptr) |br| br.totalWiredBytes() else 0) +
        (if (lora_reg_ptr) |lr| @as(u64, lr.stats().pool_capacity_bytes) else 0) +
        (if (ngram_tbl_ptr) |nt| nt.totalWiredBytes() else 0) +
        (if (ngram_reg_ptr) |nr| (if (spec_eng_ptr == null) nr.totalWiredBytes() else 0) else 0);
    const total_wired_mib: u64 = total_wired_bytes >> 20;
    const model_id_str = cli.model_id orelse std.fs.path.stem(cli.amf_path);

    var discovery = try PreparedServeDiscovery.init(
        allocator,
        cli.amf_path,
        cfg.arch.label(),
        max_seq_len,
        total_wired_mib,
        .{
            .reasoning = serve_chat_tpl.thinking.supported,
            .vision = false,
            .moe = (cfg.num_experts > 0),
            .embeddings = true,
            .rerank = true,
            .lora = (lora_reg_ptr != null),
            .speculative_decoding = (spec_eng_ptr != null),
        },
        lora_reg_ptr,
    );
    defer discovery.deinit(allocator);

    var prepared_tls = try PreparedServeTls.prepare(allocator, cli);
    defer prepared_tls.wipeAndDeinit(allocator);

    const payload_budgets = aminfer.server.computeServePayloadBudgets(
        max_seq_len,
        cli.max_conns,
        false,
        cli.max_media_bytes,
        cli.max_request_bytes,
        cli.max_prompt_bytes,
    );

    const srv = try aminfer.server.Server.init(allocator, .{
        .host = host_ipv4,
        .port = cli.port,
        .model_id = model_id_str,
        .wired_mib = total_wired_mib,
        .max_conns = cli.max_conns,
        .max_active_requests = cli.max_active_requests,
        .max_request_bytes = payload_budgets.max_request_bytes,
        .max_prompt_bytes = payload_budgets.max_prompt_bytes,
        .nonstream_content_bytes = payload_budgets.nonstream_content_bytes,
        .max_batch_size = batch_slots,
        .max_prompt_tokens = max_seq_len,
        .message_boundary_cache = cli.message_boundary_cache,
        .decode_share = cli.decode_share,
        .adaptive_prefill_narrow = cli.adaptive_prefill_narrow,
        .ngram_registry = ngram_reg_ptr,
        .api_key = cli.api_key,
        .allow_unauthenticated_public_bind = cli.allow_public_no_auth,
        .allow_any_host = cli.allow_any_host,
        .cors_allow_origin = cli.cors_allow_origin,
        .max_media_bytes = cli.max_media_bytes,
        .unix_socket_path = cli.unix_socket_path,
        .tokenizer = &tok,
        .chat_template = serve_chat_tpl,
        .max_response_bytes = cli.m81.max_response_bytes,
        .http_read_timeout_ms = cli.m81.http_read_timeout_ms,
        .embedding_handler = embed_ctx.embeddingHandler(),
        .rerank_handler = embed_ctx.rerankHandler(),
        .model_detail = discovery.modelDetail(),
        .lora_adapters = discovery.loraAdapters(),
        .tls = prepared_tls.serverTlsConfig(),
        .loop_cd_defaults = .{
            .enabled = cli.loop_cd.enabled,
            .max_alpha = cli.loop_cd.max_alpha,
            .beta = cli.loop_cd.beta,
            .exclude_thinking = cli.loop_cd.exclude_thinking,
            .max_loops = cli.m6.max_loops orelse 0,
        },
        .log_level = cli.log_level,
    });
    prepared_tls.wipeAndDeinit(allocator);
    defer srv.deinit(allocator);
    if (batch_runner_ptr) |br| br.server_ptr = srv;
    if (runner_ptr) |r| r.server_ptr = srv;

    g_active_serve_ptr.store(@intFromPtr(srv), .release);
    defer g_active_serve_ptr.store(0, .release);

    const sa = std.c.Sigaction{
        .handler = .{ .handler = handleServeShutdownSignal },
        .mask = std.mem.zeroes(std.c.sigset_t),
        .flags = 0,
    };
    _ = std.c.sigaction(std.c.SIG.INT, &sa, null);
    _ = std.c.sigaction(std.c.SIG.TERM, &sa, null);

    const vm_before = try aminfer.vmstat.Snapshot.capture();
    try srv.startNetworkThread();
    defer srv.stop();

    try out.print(
        \\serve.status                     listening
        \\serve.url                        {s}://{d}.{d}.{d}.{d}:{d}
        \\serve.tls                        {s}
        \\serve.log_level                  {s}
        \\serve.model_id                   {s}
        \\serve.arch                       {s} ({s})
        \\serve.batch_mode                 {s} (max_batch_size={d})
        \\serve.gpu_prefill_mode           {s}
        \\serve.decode_share               {d:.2} (adaptive_prefill_narrow={s}, message_boundary_cache={s})
        \\serve.prefix_cache_chunks        {d}
        \\serve.kv_retire_q8_after_chunks  {d}
        \\serve.ngram_packs                {d}
        \\serve.spec_mode                  {s}
        \\serve.spec_gate                  {s}
        \\serve.pearl_mode                 {s} (enabled={s})
        \\serve.ngram_nvme                 {s}
        \\serve.wired_mib                  {d}
        \\serve.max_conns                  {d}
        \\serve.max_active_requests        {d}
        \\serve.max_seq_len                {d}
        \\serve.payload_limits             max_request_bytes={d} max_prompt_bytes={d}
        \\
    , .{
        if (srv.isTlsEnabled()) "https" else "http",
        host_ipv4[0],
        host_ipv4[1],
        host_ipv4[2],
        host_ipv4[3],
        srv.boundPort(),
        if (srv.isTlsEnabled()) "enabled (TLS 1.2/1.3, Network.framework)" else "disabled",
        cli.log_level.label(),
        srv.modelId(),
        cfg.arch.label(),
        cfg.precisionLabel(),
        if (use_continuous) "continuous" else "serial",
        batch_slots,
        cli.gpu_prefill_mode.label(),
        cli.decode_share,
        if (cli.adaptive_prefill_narrow) "on" else "off",
        if (cli.message_boundary_cache) "on" else "off",
        if (use_continuous) eff_prefix_cache_chunks else 0,
        cli.kv_retire_q8_after_chunks,
        cli.ngram_pack_count,
        if (use_spec) mode.label() else "none",
        if (use_spec and cli.enable_spec_gate) "on" else "off",
        cli.pearl_mode.label(),
        if (spec_eng_ptr) |se| (if (se.stats.pearl_enabled) "yes" else "no") else "no",
        if (ngram_tbl_ptr != null or ngram_reg_ptr != null) "on" else "off",
        total_wired_mib,
        cli.max_conns,
        cli.max_active_requests,
        max_seq_len,
        payload_budgets.max_request_bytes,
        payload_budgets.max_prompt_bytes,
    });
    try out.flush();
    aminfer.server.logLifecycle(
        cli.log_level,
        null,
        "server listening url={s}://{d}.{d}.{d}.{d}:{d} model={s} mode={s} max_seq_len={d} max_req_kib={d} max_prompt_kib={d} log_level={s}",
        .{
            if (srv.isTlsEnabled()) "https" else "http",
            host_ipv4[0],
            host_ipv4[1],
            host_ipv4[2],
            host_ipv4[3],
            srv.boundPort(),
            srv.modelId(),
            if (use_continuous) "continuous" else "serial",
            max_seq_len,
            payload_budgets.max_request_bytes / 1024,
            payload_budgets.max_prompt_bytes / 1024,
            cli.log_level.label(),
        },
    );

    // Run inference worker loop on the main scheduler thread so Metal 4 / ANE
    // contexts remain bound to a single deterministic thread.
    if (batch_runner_ptr) |br| {
        srv.runBatchedWorkerLoop(br.handler());
    } else {
        srv.runWorkerLoop(runner_ptr.?.handler());
    }
    srv.stop();

    const vm_after = try aminfer.vmstat.Snapshot.capture();
    const st = srv.stats();
    aminfer.server.logLifecycle(
        cli.log_level,
        null,
        "server stopped total_requests={d} rejected_503={d} cancelled={d}",
        .{ st.total_requests, st.rejected_503_count, st.cancelled_count },
    );
    const steady_hd = if (batch_runner_ptr) |br| br.steadyHeapDelta() else runner_ptr.?.steadyHeapDelta();
    if (batch_rt_ptr) |br| br.flushDiskPrefixCache();
    const batch_stats_opt: ?aminfer.qwen3.BatchRuntimeStats = if (batch_rt_ptr) |br| br.stats() else null;
    try out.print(
        \\serve.status                     stopped
        \\serve.total_requests             {d}
        \\serve.rejected_503               {d}
        \\serve.cancelled                  {d}
        \\serve.max_observed_batch_size    {d}
        \\serve.mean_batch_size            {d:.2}
        \\serve.total_batch_steps          {d}
        \\serve.prefix_hit_tokens          {d}
        \\serve.prefix_hit_requests        {d}
        \\serve.prefix_cow_copies          {d}
        \\serve.boundary_checkpoints       {d} (boundary_hits={d}, evict_first_evictions={d})
        \\serve.qos_steps                  decode={d} prefill={d} narrowed_chunks={d}
        \\serve.kv_retire_events           {d}
        \\serve.steady_malloc_blocks       {d}
        \\serve.steady_malloc_bytes        {d}
        \\serve.swapouts_delta             {d}
        \\
    , .{
        st.total_requests,
        st.rejected_503_count,
        st.cancelled_count,
        st.max_observed_batch_size,
        st.mean_batch_size,
        st.total_batch_steps,
        st.prefix_hit_tokens,
        st.prefix_hit_requests,
        if (batch_stats_opt) |bs| bs.prefix_cow_copies else 0,
        st.message_boundary_checkpoints,
        if (batch_stats_opt) |bs| bs.boundary_hits else 0,
        if (batch_stats_opt) |bs| bs.evict_first_evictions else 0,
        st.qos_decode_steps,
        st.qos_prefill_steps,
        st.narrowed_prefill_chunks,
        if (batch_stats_opt) |bs| bs.kv_retire_events else model.kvRetireEvents(),
        steady_hd.blocks_in_use,
        steady_hd.size_in_use,
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    });
    if (spec_eng_ptr) |se| {
        try out.print(
            \\serve.spec_gate_bypasses         {d}
            \\serve.spec_gate_bypassed_tokens  {d}
            \\serve.spec_gate_reprobes         {d}
            \\serve.spec_gate_bypass_active    {s}
            \\
        , .{
            se.stats.spec_gate_bypasses,
            se.stats.spec_gate_bypassed_tokens,
            se.stats.spec_gate_reprobes,
            if (se.stats.spec_gate_bypass_active) "yes" else "no",
        });
    }
    if (batch_stats_opt) |bs| {
        try writeServeDiskPrefixStats(out, bs.disk_prefix_stats);
    }
    try out.flush();
    try aminfer.vmstat.checkNoSwap(vm_before, vm_after);
}

fn verifyAmf(allocator: std.mem.Allocator, path: [:0]const u8, out: *Io.Writer) !void {
    var file = try aminfer.amf.AmfFile.open(allocator, path);
    defer file.close(allocator);
    try file.verifyAllBlobs(allocator);

    var total_wired_bytes: u64 = 0;
    var cold_bytes: u64 = 0;
    var sparse_table_bytes: u64 = 0;
    var metadata_bytes: u64 = 0;
    var lut16_tensors: u64 = 0;
    var loop_adapter_tensors: u64 = 0;
    for (file.parsed.entries) |*entry| {
        const kind = try entry.tensorKind();
        const pk = try entry.quantParamKind();
        if (pk == .lut16_codebook) lut16_tensors += 1;
        if (kind == .loop_adapter) loop_adapter_tensors += 1;
        if (kind == .cold_expert) {
            cold_bytes += entry.blob_bytes;
        } else if (kind == .sparse_table) {
            sparse_table_bytes += entry.blob_bytes;
        } else if (kind == .metadata) {
            metadata_bytes += entry.blob_bytes;
        } else {
            total_wired_bytes += entry.blob_bytes;
        }
    }

    const facts = try aminfer.sysinfo.Facts.read();
    const device = try aminfer.metal.Device.open();
    defer device.close();
    const info = try device.info();
    const wired_budget = aminfer.budget.Budget.fromHost(facts, info, .{});
    try wired_budget.checkPlan(total_wired_bytes);

    try out.print(
        \\amf.status       ok
        \\amf.model_id     {s}
        \\amf.tensors      {d}
        \\amf.file_bytes   {d}
        \\amf.wired_bytes  {d}
        \\amf.cold_bytes   {d}
        \\
    , .{
        file.parsed.modelId(),
        file.parsed.entries.len,
        file.parsed.file_size,
        total_wired_bytes,
        cold_bytes,
    });
    if (metadata_bytes > 0) {
        try out.print("amf.meta_bytes   {d}\n", .{metadata_bytes});
    }
    if (sparse_table_bytes > 0) {
        try out.print("amf.sparse_bytes {d}\n", .{sparse_table_bytes});
    }
    if (lut16_tensors > 0) {
        try out.print("amf.lut16_count  {d}\n", .{lut16_tensors});
    }
    if (loop_adapter_tensors > 0) {
        try out.print("amf.loop_tensors {d}\n", .{loop_adapter_tensors});
    }
}

fn runLs(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const dir_path: []const u8 = if (raw_args.len >= 1) raw_args[0] else ".";
    const items = try aminfer.amf.scanAmfDirectory(allocator, dir_path);
    defer aminfer.amf.freeAmfInspections(allocator, items);

    try out.print("ls.dir                           {s}\n", .{dir_path});
    try out.print("ls.models_found                  {d}\n", .{items.len});
    try out.print(
        "  {s:<32}  {s:<18}  {s:>8}  {s:>9}  {s:>10}  {s:<10}  {s:<14}\n",
        .{ "model_id / file", "arch", "bpw", "file_mib", "wired_mib", "meta", "min_tier" },
    );
    for (items) |*item| {
        const base = std.fs.path.basename(item.path);
        const file_mib = @as(f64, @floatFromInt(item.file_bytes)) / (1024.0 * 1024.0);
        const wired_mib = @as(f64, @floatFromInt(item.estimated_total_wired_bytes)) / (1024.0 * 1024.0);
        var meta_buf: [16]u8 = undefined;
        const meta_tag = std.fmt.bufPrint(
            &meta_buf,
            "{s}/{s}/{s}",
            .{
                if (item.config_meta.present) "c" else "-",
                if (item.tokenizer_meta.present) "t" else "-",
                if (item.adapter_config_meta.present) "l" else "-",
            },
        ) catch "-/-/-";
        try out.print(
            "  {s:<32}  {s:<18}  {d:>8.2}  {d:>9.1}  {d:>10.1}  {s:<10}  {s:<14}\n",
            .{
                base,
                if (item.archSlice().len > 0) item.archSlice() else item.modelIdSlice(),
                item.effective_bits_per_weight,
                file_mib,
                wired_mib,
                meta_tag,
                item.tier_fit.recommended_min_tier.label(),
            },
        );
    }
}

fn runInspect(allocator: std.mem.Allocator, path: [:0]const u8, out: *Io.Writer) !void {
    const vm_before = try aminfer.vmstat.Snapshot.capture();
    var info = try aminfer.amf.inspectAmfPath(allocator, path);
    defer info.deinit(allocator);
    const vm_after = try aminfer.vmstat.Snapshot.capture();

    const file_mib = @as(f64, @floatFromInt(info.file_bytes)) / (1024.0 * 1024.0);
    const wired_weight_mib = @as(f64, @floatFromInt(info.wired_weight_bytes)) / (1024.0 * 1024.0);
    const est_total_mib = @as(f64, @floatFromInt(info.estimated_total_wired_bytes)) / (1024.0 * 1024.0);
    const has_emb_flag = (info.header_flags & aminfer.amf.FLAG_EMBEDDED_METADATA) != 0;

    try out.print(
        \\inspect.path                     {s}
        \\inspect.model_id                 {s}
        \\inspect.file_bytes               {d} ({d:.2} MiB)
        \\inspect.header_crc32             0x{x:0>8}
        \\inspect.directory_crc32          0x{x:0>8}
        \\inspect.header_flags             0x{x:0>8} (embedded_metadata={s})
        \\inspect.entries                  total={d} weights={d} metadata={d}
        \\inspect.wired_weight_bytes       {d} ({d:.2} MiB)
        \\inspect.cold_weight_bytes        {d}
        \\inspect.sparse_table_bytes       {d}
        \\inspect.metadata_blob_bytes      {d}
        \\inspect.estimated_kv_scratch     {d}
        \\inspect.estimated_total_wired    {d} ({d:.2} MiB)
        \\inspect.effective_bpw            {d:.2}
        \\
    , .{
        info.path,
        info.modelIdSlice(),
        info.file_bytes,
        file_mib,
        info.header_crc32,
        info.directory_crc32,
        info.header_flags,
        if (has_emb_flag) "yes" else "no",
        info.total_entries,
        info.weight_tensors,
        info.metadata_entries,
        info.wired_weight_bytes,
        wired_weight_mib,
        info.cold_weight_bytes,
        info.sparse_table_bytes,
        info.metadata_blob_bytes,
        info.estimated_runtime_kv_scratch_bytes,
        info.estimated_total_wired_bytes,
        est_total_mib,
        info.effective_bits_per_weight,
    });
    try out.print(
        \\inspect.config_source            {s} (embedded={s}, crc_valid={s})
        \\inspect.tokenizer_meta           embedded={s} (bytes={d}, crc_valid={s})
        \\inspect.adapter_config_meta      embedded={s} (bytes={d}, crc_valid={s})
        \\inspect.arch                     {s} (attn={s}, ffn={s}, kv={s}, sparse={s})
        \\inspect.dims                     layers={d} hidden={d} heads={d}/{d} head_dim={d} vocab={d}
        \\inspect.tier_fit                 min_tier="{s}" (m4_16gb={s}, m4_24gb={s}, pro_48gb={s}, max_128gb={s})
        \\inspect.swapouts_delta           {d}
        \\
    , .{
        info.config_source.label(),
        if (info.config_meta.present) "yes" else "no",
        if (info.config_meta.crc_valid) "yes" else "no",
        if (info.tokenizer_meta.present) "yes" else "no",
        info.tokenizer_meta.data_bytes,
        if (info.tokenizer_meta.crc_valid) "yes" else "no",
        if (info.adapter_config_meta.present) "yes" else "no",
        info.adapter_config_meta.data_bytes,
        if (info.adapter_config_meta.crc_valid) "yes" else "no",
        if (info.archSlice().len > 0) info.archSlice() else "unknown",
        info.arch.attentionSlice(),
        info.arch.ffnSlice(),
        info.arch.kvSlice(),
        info.arch.sparseSlice(),
        info.arch.num_hidden_layers,
        info.arch.hidden_size,
        info.arch.num_attention_heads,
        info.arch.num_key_value_heads,
        info.arch.head_dim,
        info.arch.vocab_size,
        info.tier_fit.recommended_min_tier.label(),
        if (info.tier_fit.fits_m4_16gb) "yes" else "no",
        if (info.tier_fit.fits_m4_24gb) "yes" else "no",
        if (info.tier_fit.fits_pro_48gb) "yes" else "no",
        if (info.tier_fit.fits_max_128gb) "yes" else "no",
        aminfer.vmstat.Snapshot.swapoutDelta(vm_before, vm_after),
    });
}

fn runMonitor(allocator: std.mem.Allocator, raw_args: []const [:0]const u8) !void {
    const plain = try allocator.alloc([]const u8, raw_args.len);
    defer allocator.free(plain);
    for (raw_args, 0..) |a, idx| plain[idx] = a;
    try aminfer.tui.runCli(allocator, plain);
}

const PowerCliArgs = struct {
    once: bool = false,
    json_mode: bool = true,
    interval_ms: u64 = 1000,
    count: u64 = 0, // 0 = unlimited
    show_help: bool = false,
};

fn parsePowerArgs(raw_args: []const [:0]const u8) !PowerCliArgs {
    var parsed: PowerCliArgs = .{};
    var idx: usize = 0;
    while (idx < raw_args.len) : (idx += 1) {
        const a = raw_args[idx];
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            parsed.show_help = true;
        } else if (std.mem.eql(u8, a, "-1") or std.mem.eql(u8, a, "--once")) {
            parsed.once = true;
        } else if (std.mem.eql(u8, a, "-j") or std.mem.eql(u8, a, "--json")) {
            parsed.json_mode = true;
        } else if (std.mem.eql(u8, a, "--table")) {
            parsed.json_mode = false;
        } else if (std.mem.eql(u8, a, "-i") or std.mem.eql(u8, a, "--interval-ms")) {
            idx += 1;
            if (idx >= raw_args.len) return error.InvalidArgument;
            parsed.interval_ms = std.fmt.parseInt(u64, raw_args[idx], 10) catch return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "-n") or std.mem.eql(u8, a, "--count")) {
            idx += 1;
            if (idx >= raw_args.len) return error.InvalidArgument;
            parsed.count = std.fmt.parseInt(u64, raw_args[idx], 10) catch return error.InvalidArgument;
        } else if (a.len >= 2 and a[0] == '-' and a[1] != '-') {
            for (a[1..]) |ch| {
                switch (ch) {
                    '1' => parsed.once = true,
                    'h' => parsed.show_help = true,
                    'j' => parsed.json_mode = true,
                    else => return error.InvalidArgument,
                }
            }
        } else {
            return error.InvalidArgument;
        }
    }
    if (!parsed.show_help and parsed.interval_ms == 0) return error.InvalidArgument;
    return parsed;
}

/// `aminfer power [-1|--once] [-h|--help] [-j|--json] [--table] [-i|--interval-ms N] [-n|--count N]`
/// — ADR-0030 item 4 macmon-class rootless power/frequency/temperature CLI:
/// one snapshot per line (JSON) or a human table row per interval. Unavailable
/// channels print `null`/`-` explicitly; zero watts never means "unreadable".
fn runPower(allocator: std.mem.Allocator, raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    _ = allocator;
    const cli = try parsePowerArgs(raw_args);
    if (cli.show_help) {
        try out.writeAll(usage);
        return;
    }
    const once = cli.once;
    const json_mode = cli.json_mode;
    const interval_ms = cli.interval_ms;
    var count = cli.count;
    if (once and count == 0) count = 2; // prime + one measured window

    var monitor = aminfer.power.PowerMonitor.init() catch |err| switch (err) {
        error.Unsupported => {
            try out.writeAll("{\"error\":\"power telemetry unsupported on this macOS/chip (AppleCLPC counters require macOS 26 or 27)\"}\n");
            return;
        },
        else => return err,
    };
    defer monitor.deinit();

    var emitted: u64 = 0;
    var json_buf: [2048]u8 = undefined;
    while (true) {
        var snap: aminfer.power.Snapshot = .{};
        try monitor.sample(&snap);
        if (snap.window_ns > 0) {
            if (json_mode) {
                const line = snap.writeJson(&json_buf);
                try out.writeAll(line);
                try out.writeByte('\n');
            } else {
                try printPowerTableRow(out, &snap);
            }
            try out.flush();
            emitted += 1;
            if (count != 0 and emitted >= count) break;
            if (once) break;
        }
        const req: std.c.timespec = .{
            .sec = @intCast(interval_ms / 1000),
            .nsec = @intCast((interval_ms % 1000) * std.time.ns_per_ms),
        };
        _ = std.c.nanosleep(&req, null);
    }
}

fn printPowerTableRow(out: *Io.Writer, snap: *const aminfer.power.Snapshot) !void {
    var buf: [512]u8 = undefined;
    var w = std.Io.Writer.fixed(&buf);
    const rails = [_]struct { name: []const u8, rail: aminfer.power.Rail }{
        .{ .name = "pkg", .rail = .package },
        .{ .name = "cpu", .rail = .cpu },
        .{ .name = "gpu", .rail = .gpu },
        .{ .name = "ane", .rail = .ane },
        .{ .name = "dram", .rail = .dram },
        .{ .name = "cpuE", .rail = .cpu_e },
        .{ .name = "cpuP", .rail = .cpu_p },
    };
    for (rails, 0..) |r, i| {
        if (i > 0) w.writeByte(' ') catch return error.WriteFailed;
        w.print("{s}:", .{r.name}) catch return error.WriteFailed;
        const ri = @backingInt(r.rail);
        if (snap.rail_available[ri]) {
            w.print("{d:.2}W", .{snap.rail_watts[ri]}) catch return error.WriteFailed;
        } else {
            w.writeAll("-") catch return error.WriteFailed;
        }
    }
    w.writeAll(" | fE:") catch return error.WriteFailed;
    writeFreq(&w, snap.ecpu_freq_mhz, snap.ecpu_freq_available);
    w.writeAll(" fP:") catch return error.WriteFailed;
    writeFreq(&w, snap.pcpu_freq_mhz, snap.pcpu_freq_available);
    w.writeAll(" fG:") catch return error.WriteFailed;
    writeFreq(&w, snap.gpu_freq_mhz, snap.gpu_freq_available);
    w.writeAll("MHz | tCPU:") catch return error.WriteFailed;
    writeTemp(&w, snap.cpu_temp_c, snap.cpu_temp_available);
    w.writeAll(" tGPU:") catch return error.WriteFailed;
    writeTemp(&w, snap.gpu_temp_c, snap.gpu_temp_available);
    w.writeAll(" tSoC:") catch return error.WriteFailed;
    writeTemp(&w, snap.soc_temp_max_c, snap.sensor_count > 0);
    w.writeAll("C\n") catch return error.WriteFailed;
    try out.writeAll(w.buffered());
}

fn writeFreq(w: *std.Io.Writer, mhz: f64, available: bool) void {
    if (!available) {
        w.writeAll("-") catch return;
    } else {
        w.print("{d:.0}", .{mhz}) catch return;
    }
}

fn writeTemp(w: *std.Io.Writer, celsius: f64, available: bool) void {
    if (!available) {
        w.writeAll("-") catch return;
    } else {
        w.print("{d:.1}", .{celsius}) catch return;
    }
}

const ChatCliArgs = struct {
    model_path: ?[:0]const u8 = null,
    config_path: ?[:0]const u8 = null,
    tokenizer_path: ?[:0]const u8 = null,
    lora_specs: [aminfer.lora.MAX_ADAPTERS]LoraSpecArg = undefined,
    lora_spec_count: usize = 0,
    disk_prefix_cache_dir: ?[]const u8 = null,
    max_seq_len: u32 = 4096,
    prefix_cache_chunks: u32 = 8,
    wired_cap_mib: ?u64 = null,
    strict_live_ram: bool = false,
    verify_crcs: bool = true,
    act_quant_policy: aminfer.quant_formats.ActQuantPolicy = .none,
    draft_mode: ?aminfer.draft.DraftMode = null,
    draft_amf_path: ?[:0]const u8 = null,
    draft_config_path: ?[:0]const u8 = null,
    dmtp_amf_path: ?[:0]const u8 = null,
    dmtp_config_path: ?[:0]const u8 = null,
    enable_spec_gate: bool = true,
    cold_slots: u32 = 0,
    cold_media_path: ?[:0]const u8 = null,
    cold_expert_min_weight: f32 = 0.0,
    io_backend: aminfer.aio.IoBackend = .auto,
    m6: M6GraphCliFlags = .{},
    chat_cfg: aminfer.chat_repl.ChatConfig = .{},
};

fn parseChatCliArgs(args: []const [:0]const u8) !ChatCliArgs {
    var out: ChatCliArgs = .{};
    var repl_args_buf: [64][]const u8 = undefined;
    var repl_args_len: usize = 0;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (try out.m6.tryParseFlag(args, &i)) continue;
        if (try tryParseDmtpDraftFlag(args, &i, &out.dmtp_amf_path, &out.dmtp_config_path)) continue;
        const flag = args[i];
        if (std.mem.eql(u8, flag, "--model") or std.mem.eql(u8, flag, "-m") or std.mem.eql(u8, flag, "--amf")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.model_path = args[i];
            if (repl_args_len + 2 > repl_args_buf.len) return error.TooManyFlags;
            repl_args_buf[repl_args_len] = "--model";
            repl_args_buf[repl_args_len + 1] = args[i];
            repl_args_len += 2;
        } else if (std.mem.eql(u8, flag, "--config") or std.mem.eql(u8, flag, "-c")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--tokenizer") or std.mem.eql(u8, flag, "-k")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.tokenizer_path = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-mode") or std.mem.eql(u8, flag, "-M")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.draft_mode = try aminfer.draft.DraftMode.parse(args[i]);
        } else if (std.mem.eql(u8, flag, "--draft-amf") or std.mem.eql(u8, flag, "-d")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.draft_amf_path = args[i];
        } else if (std.mem.eql(u8, flag, "--draft-config")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.draft_config_path = args[i];
        } else if (std.mem.eql(u8, flag, "--cold-slots")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.cold_slots = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--cold-media")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.cold_media_path = args[i];
        } else if (std.mem.eql(u8, flag, "--io-backend")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.io_backend = try parseIoBackend(args[i]);
        } else if (std.mem.eql(u8, flag, "--cold-expert-min-weight")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.cold_expert_min_weight = try parseColdExpertMinWeight(args[i]);
        } else if (std.mem.startsWith(u8, flag, "--cold-expert-min-weight=")) {
            out.cold_expert_min_weight = try parseColdExpertMinWeight(flag["--cold-expert-min-weight=".len..]);
        } else if (std.mem.eql(u8, flag, "--lora") or std.mem.eql(u8, flag, "-L")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (out.lora_spec_count >= out.lora_specs.len) return error.TooManyLoraAdapters;
            out.lora_specs[out.lora_spec_count] = try parseLoraSpecArg(args[i]);
            out.lora_spec_count += 1;
        } else if (std.mem.eql(u8, flag, "--disk-prefix-cache") or std.mem.eql(u8, flag, "-D")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            if (args[i].len == 0) return error.InvalidFlagValue;
            out.disk_prefix_cache_dir = args[i];
        } else if (std.mem.eql(u8, flag, "--max-seq-len")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.max_seq_len = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--prefix-cache-chunks")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.prefix_cache_chunks = try std.fmt.parseInt(u32, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--wired-cap-mib") or std.mem.eql(u8, flag, "-W")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.wired_cap_mib = try std.fmt.parseInt(u64, args[i], 10);
        } else if (std.mem.eql(u8, flag, "--act-quant")) {
            i += 1;
            if (i >= args.len) return error.MissingFlagValue;
            out.act_quant_policy = aminfer.quant_formats.ActQuantPolicy.parse(args[i]) orelse
                return error.InvalidActQuantPolicy;
        } else if (std.mem.startsWith(u8, flag, "--act-quant=")) {
            out.act_quant_policy = aminfer.quant_formats.ActQuantPolicy.parse(flag["--act-quant=".len..]) orelse
                return error.InvalidActQuantPolicy;
        } else if (std.mem.eql(u8, flag, "--strict-live-ram") or std.mem.eql(u8, flag, "-S")) {
            out.strict_live_ram = true;
        } else if (std.mem.eql(u8, flag, "--no-verify-crc") or std.mem.eql(u8, flag, "-V")) {
            out.verify_crcs = false;
        } else if (std.mem.eql(u8, flag, "--no-spec-gate")) {
            out.enable_spec_gate = false;
        } else if (flag.len >= 2 and flag[0] == '-' and flag[1] != '-' and
            !std.mem.eql(u8, flag, "-s") and !std.mem.eql(u8, flag, "-n") and !std.mem.eql(u8, flag, "-t"))
        {
            for (flag[1..]) |ch| {
                const repl_flag: ?[]const u8 = switch (ch) {
                    'C' => "--no-color",
                    'H' => "--hide-think",
                    'h' => "--help",
                    'N' => "--no-think",
                    'q' => "--no-stats",
                    'S' => blk: {
                        out.strict_live_ram = true;
                        break :blk null;
                    },
                    'V' => blk: {
                        out.verify_crcs = false;
                        break :blk null;
                    },
                    else => return error.InvalidCliArgument,
                };
                if (repl_flag) |rf| {
                    if (repl_args_len >= repl_args_buf.len) return error.TooManyFlags;
                    repl_args_buf[repl_args_len] = rf;
                    repl_args_len += 1;
                }
            }
        } else {
            if (repl_args_len >= repl_args_buf.len) return error.TooManyFlags;
            repl_args_buf[repl_args_len] = flag;
            repl_args_len += 1;
        }
    }
    out.chat_cfg = try aminfer.chat_repl.ChatConfig.parseArgs(repl_args_buf[0..repl_args_len]);
    try validateDmtpFlagCombination(out.draft_mode, out.dmtp_amf_path, out.dmtp_config_path);
    if (out.m6.max_loops) |ml| {
        out.chat_cfg.max_loops = ml;
    }
    return out;
}

fn handleChatLoraCommand(
    reg_opt: ?*const aminfer.lora.LoraRegistry,
    active_slot: *u32,
    arg: []const u8,
    info_sink: aminfer.chat_repl.ByteSink,
) aminfer.chat_repl.Error!bool {
    const reg = reg_opt orelse {
        try info_sink.writeAll("[no LoRA adapters loaded]\n");
        return false;
    };
    if (reg.activeAdapterCount() == 0) {
        try info_sink.writeAll("[no LoRA adapters loaded]\n");
        return false;
    }
    if (arg.len == 0) {
        if (active_slot.* == aminfer.lora.NO_ADAPTER) {
            try info_sink.writeAll("[LoRA active: off (base model)]\n");
        } else if (reg.adapterAt(active_slot.*)) |adp| {
            try info_sink.print("[LoRA active: {s} (rank={d}, scale={d:.3}{s})]\n", .{
                adp.nameSlice(),
                adp.rank,
                adp.scale,
                if (adp.use_dora) ", DoRA" else "",
            });
        } else {
            try info_sink.writeAll("[LoRA active: off (base model)]\n");
        }
        try info_sink.writeAll("[LoRA mounted:");
        var first = true;
        for (0..aminfer.lora.MAX_ADAPTERS) |si| {
            const sid: u32 = @intCast(si);
            if (reg.adapterAt(sid)) |adp| {
                if (!first) try info_sink.writeAll(",");
                first = false;
                try info_sink.print(" {s}(r={d}{s})", .{
                    adp.nameSlice(),
                    adp.rank,
                    if (adp.use_dora) ",DoRA" else "",
                });
            }
        }
        try info_sink.writeAll("]\n");
        return false;
    }
    if (std.mem.eql(u8, arg, "off")) {
        active_slot.* = aminfer.lora.NO_ADAPTER;
        try info_sink.writeAll("[LoRA disabled (base model); KV cache cleared]\n");
        return true;
    }
    if (reg.findSlotByName(arg)) |sid| {
        active_slot.* = sid;
        const adp = reg.adapterAt(sid).?;
        try info_sink.print("[LoRA active: {s} (rank={d}, scale={d:.3}{s}); KV cache cleared]\n", .{
            arg,
            adp.rank,
            adp.scale,
            if (adp.use_dora) ", DoRA" else "",
        });
        return true;
    }
    try info_sink.print("[LoRA error: adapter '{s}' not found]\n", .{arg});
    return false;
}

const ChatEngineRunner = struct {
    model: *aminfer.qwen3.Qwen3Model,
    batch_rt: *aminfer.qwen3.Qwen3BatchRuntime,
    tok: *const aminfer.tokenizer.Tokenizer,
    chat_template: aminfer.chat_template.ChatTemplate,
    active_lora_slot: u32 = aminfer.lora.NO_ADAPTER,
    max_seq_len: u32,
    bos_token_id: u32,
    stop_tokens: [4]u32,
    stop_token_count: usize,
    encode_scratch: aminfer.tokenizer.EncodeScratch,
    prompt_ids_buf: []u32,
    boundary_verify_buf: []u32,
    p_res: []f32,
    sampler_cand_ids: []u32,
    penalty_tracker: *aminfer.sampling.DefaultPenaltyTracker,

    fn init(
        allocator: std.mem.Allocator,
        model: *aminfer.qwen3.Qwen3Model,
        batch_rt: *aminfer.qwen3.Qwen3BatchRuntime,
        tok: *const aminfer.tokenizer.Tokenizer,
        max_seq_len: u32,
    ) !ChatEngineRunner {
        var encode_scratch = try aminfer.tokenizer.EncodeScratch.init(
            allocator,
            @max(@as(usize, 8192), @min(@as(usize, max_seq_len) * 2, 262_144)),
        );
        errdefer encode_scratch.deinit(allocator);
        const prompt_ids_buf = try allocator.alloc(u32, max_seq_len);
        errdefer allocator.free(prompt_ids_buf);
        const boundary_verify_buf = try allocator.alloc(u32, max_seq_len);
        errdefer allocator.free(boundary_verify_buf);
        const v_cap = @max(@as(usize, 1), @as(usize, model.config.vocab_size));
        const p_res = try allocator.alloc(f32, v_cap);
        errdefer allocator.free(p_res);
        const sampler_cand_ids = try allocator.alloc(u32, v_cap);
        errdefer allocator.free(sampler_cand_ids);
        const penalty_tracker = try allocator.create(aminfer.sampling.DefaultPenaltyTracker);
        errdefer allocator.destroy(penalty_tracker);
        penalty_tracker.* = aminfer.sampling.DefaultPenaltyTracker.init();

        const chat_tpl = model.chat_template orelse aminfer.chat_template.ChatTemplate.fromTokenizer(tok);
        var stop_tokens: [4]u32 = @splat(0);
        var stop_cnt: usize = 0;
        const tpl_eos_id: ?u32 = blk: {
            const s = chat_tpl.eos_token.slice();
            break :blk if (s.len > 0) tok.addedTokenId(s) else null;
        };
        const candidates = [_]?u32{
            model.config.eos_token_id,
            tpl_eos_id,
            tok.addedTokenId("<|im_end|>"),
            tok.addedTokenId("<|endoftext|>"),
        };
        for (candidates) |maybe_id| {
            const id = maybe_id orelse continue;
            var dup = false;
            for (stop_tokens[0..stop_cnt]) |existing| {
                if (existing == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and stop_cnt < stop_tokens.len) {
                stop_tokens[stop_cnt] = id;
                stop_cnt += 1;
            }
        }

        return .{
            .model = model,
            .batch_rt = batch_rt,
            .tok = tok,
            .chat_template = chat_tpl,
            .max_seq_len = max_seq_len,
            .bos_token_id = model.config.bos_token_id orelse 0,
            .stop_tokens = stop_tokens,
            .stop_token_count = stop_cnt,
            .encode_scratch = encode_scratch,
            .prompt_ids_buf = prompt_ids_buf,
            .boundary_verify_buf = boundary_verify_buf,
            .p_res = p_res,
            .sampler_cand_ids = sampler_cand_ids,
            .penalty_tracker = penalty_tracker,
        };
    }

    fn deinit(self: *ChatEngineRunner, allocator: std.mem.Allocator) void {
        allocator.destroy(self.penalty_tracker);
        allocator.free(self.sampler_cand_ids);
        allocator.free(self.p_res);
        allocator.free(self.boundary_verify_buf);
        allocator.free(self.prompt_ids_buf);
        self.encode_scratch.deinit(allocator);
    }

    fn isStopToken(self: *const ChatEngineRunner, tid: u32) bool {
        for (self.stop_tokens[0..self.stop_token_count]) |st| {
            if (tid == st) return true;
        }
        return false;
    }

    fn turnRunner(self: *ChatEngineRunner) aminfer.chat_repl.TurnRunner {
        return .{
            .ctx = self,
            .runTurnFn = runTurnCallback,
            .onClearFn = onClearCallback,
            .loadAttachmentFn = loadAttachmentCallback,
            .onLoraCommandFn = onLoraCommandCallback,
        };
    }

    fn onClearCallback(ctx: *anyopaque) void {
        const self: *ChatEngineRunner = @ptrCast(@alignCast(ctx));
        self.batch_rt.flushDiskPrefixCache();
        if (self.batch_rt.prefix_cache) |*pc| {
            pc.reset();
        }
    }

    fn onLoraCommandCallback(
        ctx: *anyopaque,
        arg: []const u8,
        info_sink: aminfer.chat_repl.ByteSink,
    ) aminfer.chat_repl.Error!void {
        const self: *ChatEngineRunner = @ptrCast(@alignCast(ctx));
        if (try handleChatLoraCommand(self.model.lora_registry, &self.active_lora_slot, arg, info_sink)) {
            self.model.setActiveLoraSlot(self.active_lora_slot);
            self.batch_rt.setSlotLora(0, self.active_lora_slot) catch return error.BackendFailed;
            self.batch_rt.flushDiskPrefixCache();
            if (self.batch_rt.prefix_cache) |*pc| {
                pc.reset();
            }
        }
    }

    fn loadAttachmentCallback(
        _: *anyopaque,
        _: aminfer.chat_repl.AttachmentKind,
        _: []const u8,
    ) aminfer.chat_repl.Error!?*anyopaque {
        // M4: Text-only `Qwen3Model` `aminfer chat` has no vision tower; fail closed instead of ignoring `/image` or `/video`.
        return error.BackendFailed;
    }

    fn runTurnCallback(
        ctx: *anyopaque,
        req: *const aminfer.chat_repl.TurnRequest,
        stream: *aminfer.chat_repl.TurnStream,
    ) aminfer.chat_repl.Error!aminfer.chat_repl.TurnStats {
        const self: *ChatEngineRunner = @ptrCast(@alignCast(ctx));
        if (req.attachments.len > 0 or req.session_attachments.len > 0) return error.BackendFailed;
        self.model.setActiveLoraSlot(self.active_lora_slot);
        self.batch_rt.setSlotLora(0, self.active_lora_slot) catch return error.BackendFailed;
        const t0 = try aminfer.vmstat.nowNs();

        var prompt_ids = aminfer.chat_template.encodePromptSpansWithScratch(
            self.tok,
            &self.encode_scratch,
            req.chatml_prompt,
            req.prompt_spans,
            self.prompt_ids_buf,
        ) catch return error.PromptTooLarge;
        if (prompt_ids.len == 0) {
            self.prompt_ids_buf[0] = self.bos_token_id;
            prompt_ids = self.prompt_ids_buf[0..1];
        }
        if (prompt_ids.len + 1 >= self.max_seq_len) return error.PromptTooLarge;

        var boundary_tok: ?u32 = null;
        if (req.last_user_msg_byte_offset) |b_off| {
            if (b_off > 0 and b_off < req.chatml_prompt.len and prompt_ids.len <= self.boundary_verify_buf.len) {
                if (aminfer.chat_template.encodePromptSpansRangeWithScratch(
                    self.tok,
                    &self.encode_scratch,
                    req.chatml_prompt,
                    req.prompt_spans,
                    0,
                    b_off,
                    self.boundary_verify_buf,
                )) |prefix_ids| {
                    if (prefix_ids.len > 0 and prefix_ids.len < prompt_ids.len) {
                        if (aminfer.chat_template.encodePromptSpansRangeWithScratch(
                            self.tok,
                            &self.encode_scratch,
                            req.chatml_prompt,
                            req.prompt_spans,
                            b_off,
                            req.chatml_prompt.len,
                            self.boundary_verify_buf[prefix_ids.len..],
                        )) |suffix_ids| {
                            if (prefix_ids.len + suffix_ids.len == prompt_ids.len and
                                std.mem.eql(u32, self.boundary_verify_buf[0..prompt_ids.len], prompt_ids))
                            {
                                boundary_tok = @intCast(prefix_ids.len);
                            }
                        } else |_| {}
                    }
                } else |_| {}
            }
        }

        const sampling_params: aminfer.sampling.SamplingParams = .{
            .temperature = req.temperature,
            .top_p = req.top_p,
            .top_k = req.top_k,
            .min_p = req.min_p,
            .repetition_penalty = req.repetition_penalty,
            .presence_penalty = req.presence_penalty,
            .frequency_penalty = req.frequency_penalty,
        };
        const use_constrained_sampler = !sampling_params.isUnconstrainedGreedy();
        self.penalty_tracker.reset();
        if (sampling_params.hasPenalties()) {
            self.penalty_tracker.recordSlice(prompt_ids);
        }

        var req_rng = aminfer.rng.RequestRng.init(req.seed) catch return error.BackendFailed;
        const lookup = self.batch_rt.lookupPrefix(0, prompt_ids);
        var cur_prefix_handle: u64 = lookup.prefix_handle;
        defer self.batch_rt.batchBackend().releaseSlot(0, cur_prefix_handle);

        const v_size: usize = @min(@as(usize, self.model.config.vocab_size), self.p_res.len);
        const chunk_cap: usize = aminfer.batch_scheduler.DEFAULT_MAX_PREFILL_CHUNK_TOKENS;
        var off: usize = @min(@as(usize, lookup.matched_tokens), prompt_ids.len - 1);
        var first_tok: u32 = 0;
        while (off < prompt_ids.len) {
            var take: usize = @min(chunk_cap, prompt_ids.len - off);
            var is_bndry_ckpt = false;
            if (boundary_tok) |b_tok| {
                const b_usize: usize = b_tok;
                if (b_usize > off and b_usize < prompt_ids.len and off + take >= b_usize) {
                    take = b_usize - off;
                    is_bndry_ckpt = true;
                }
            }
            const is_last = (off + take == prompt_ids.len);
            const pres = self.batch_rt.prefillSlot(&.{
                .slot_id = 0,
                .request_id = @as(u64, req.turn_index) + 1,
                .user_tag = 0,
                .tokens = prompt_ids[off .. off + take],
                .start_pos = @intCast(off),
                .total_prompt_len = @intCast(prompt_ids.len),
                .is_final_chunk = is_last,
                .prefix_handle = cur_prefix_handle,
                .temperature = if (use_constrained_sampler) 0.0 else req.temperature,
                .rng = &req_rng,
                .ngram_domain = "",
                .message_boundary_token = boundary_tok,
                .is_message_boundary_checkpoint = is_bndry_ckpt,
            }) catch return error.BackendFailed;
            if (pres.update_prefix_handle) {
                cur_prefix_handle = pres.prefix_handle;
            }
            if (is_last) {
                if (use_constrained_sampler) {
                    const raw_lg = self.model.readLastLogitsF16();
                    const seen = if (sampling_params.hasPenalties()) self.penalty_tracker.activeEntries() else &.{};
                    const s_out = aminfer.sampling.sampleToken(
                        f16,
                        raw_lg[0..@min(raw_lg.len, v_size)],
                        sampling_params,
                        seen,
                        &req_rng,
                        .{
                            .logits_f32 = self.p_res[0..v_size],
                            .cand_ids = self.sampler_cand_ids[0..v_size],
                        },
                    ) catch return error.BackendFailed;
                    first_tok = s_out.token_id;
                    if (sampling_params.hasPenalties()) {
                        self.penalty_tracker.recordToken(first_tok);
                    }
                } else {
                    first_tok = pres.first_token;
                }
            }
            off += take;
        }

        const prompt_len_u32: u32 = @intCast(prompt_ids.len);
        const room: u32 = self.max_seq_len - prompt_len_u32 - 1;
        const max_gen: u32 = @min(req.max_tokens, room);
        var emitted: u32 = 0;
        var cur_tok: u32 = first_tok;

        if (max_gen > 0 and !self.isStopToken(cur_tok)) {
            const first_piece = self.tok.tokenBytes(cur_tok) catch "";
            if (!self.tok.isSpecialToken(cur_tok) or self.chat_template.isStructuralControlToken(first_piece)) {
                try stream.emitText(first_piece);
            }
            emitted = 1;
            var pos: u32 = prompt_len_u32;
            const slot_ids = [_]u16{0};
            const req_ids = [_]u64{@as(u64, req.turn_index) + 1};
            const user_tags = [_]u64{0};
            const temps = [_]f32{if (use_constrained_sampler) 0.0 else req.temperature};
            const rngs = [_]*aminfer.rng.RequestRng{&req_rng};
            const ngram_domains = [_][]const u8{""};
            const prefix_handles = [_]u64{cur_prefix_handle};
            var next_out = [_]u32{0};

            while (emitted < max_gen) {
                const in_toks = [_]u32{cur_tok};
                const seq_pos = [_]u32{pos};
                const view: aminfer.batch_scheduler.BatchStepView = .{
                    .slot_ids = &slot_ids,
                    .request_ids = &req_ids,
                    .user_tags = &user_tags,
                    .input_tokens = &in_toks,
                    .seq_positions = &seq_pos,
                    .temperatures = &temps,
                    .rngs = &rngs,
                    .ngram_domains = &ngram_domains,
                    .prefix_handles = &prefix_handles,
                };
                self.batch_rt.stepDecodeBatch(&view, &next_out) catch return error.BackendFailed;
                if (use_constrained_sampler) {
                    const row_lg = self.model.logits_host[0..v_size];
                    const seen = if (sampling_params.hasPenalties()) self.penalty_tracker.activeEntries() else &.{};
                    const s_out = aminfer.sampling.sampleToken(
                        f16,
                        row_lg,
                        sampling_params,
                        seen,
                        &req_rng,
                        .{
                            .logits_f32 = self.p_res[0..v_size],
                            .cand_ids = self.sampler_cand_ids[0..v_size],
                        },
                    ) catch return error.BackendFailed;
                    cur_tok = s_out.token_id;
                    if (sampling_params.hasPenalties()) {
                        self.penalty_tracker.recordToken(cur_tok);
                    }
                } else {
                    cur_tok = next_out[0];
                }
                pos += 1;
                if (self.isStopToken(cur_tok)) break;
                const piece = self.tok.tokenBytes(cur_tok) catch "";
                if (!self.tok.isSpecialToken(cur_tok) or self.chat_template.isStructuralControlToken(piece)) {
                    try stream.emitText(piece);
                }
                emitted += 1;
            }
        }

        const t1 = try aminfer.vmstat.nowNs();
        const ttft_ns: u64 = if (stream.first_token_ns) |ft| (ft -| t0) else (t1 -| t0);
        return .{
            .prompt_tokens = prompt_len_u32,
            .generated_tokens = emitted,
            .prefix_hit_tokens = lookup.matched_tokens,
            .ttft_ns = ttft_ns,
            .total_ns = t1 -| t0,
        };
    }
};

const GraphChatEngineRunner = struct {
    allocator: std.mem.Allocator,
    model: *aminfer.graph.GraphModel,
    spec_eng: ?*aminfer.engine.SpecEngine,
    tok: *const aminfer.tokenizer.Tokenizer,
    chat_template: aminfer.chat_template.ChatTemplate,
    active_lora_slot: u32 = aminfer.lora.NO_ADAPTER,
    max_seq_len: u32,
    bos_token_id: u32,
    stop_tokens: [6]u32,
    stop_token_count: usize,
    encode_scratch: aminfer.tokenizer.EncodeScratch,
    prompt_ids_buf: []u32,
    boundary_verify_buf: []u32,
    p_res: []f32,
    sampler_cand_ids: []u32,
    penalty_tracker: *aminfer.sampling.DefaultPenaltyTracker,
    media_hash_cache: [16]MediaHashCacheEntry = @splat(.{}),
    media_hash_cursor: usize = 0,

    const MediaHashCacheEntry = struct {
        valid: bool = false,
        kind: aminfer.chat_repl.AttachmentKind = .image,
        path_buf: [512]u8 = undefined,
        path_len: u16 = 0,
        file_size: u64 = 0,
        mtime_sec: i64 = 0,
        mtime_nsec: i64 = 0,
        sha256: [32]u8 = @splat(0),
    };

    fn init(
        allocator: std.mem.Allocator,
        model: *aminfer.graph.GraphModel,
        spec_eng: ?*aminfer.engine.SpecEngine,
        tok: *const aminfer.tokenizer.Tokenizer,
        chat_tpl: aminfer.chat_template.ChatTemplate,
        max_seq_len: u32,
    ) !GraphChatEngineRunner {
        if (model.hasVisionTower()) {
            try model.preallocateMultimodalScratch(allocator, .{});
        }
        var encode_scratch = try aminfer.tokenizer.EncodeScratch.init(
            allocator,
            @max(@as(usize, 8192), @min(@as(usize, max_seq_len) * 2, 262_144)),
        );
        errdefer encode_scratch.deinit(allocator);
        const prompt_ids_buf = try allocator.alloc(u32, max_seq_len);
        errdefer allocator.free(prompt_ids_buf);
        const boundary_verify_buf = try allocator.alloc(u32, max_seq_len);
        errdefer allocator.free(boundary_verify_buf);
        const v_cap = @max(@as(usize, 1), @as(usize, model.config.vocab_size));
        const p_res = try allocator.alloc(f32, v_cap);
        errdefer allocator.free(p_res);
        const sampler_cand_ids = try allocator.alloc(u32, v_cap);
        errdefer allocator.free(sampler_cand_ids);
        const penalty_tracker = try allocator.create(aminfer.sampling.DefaultPenaltyTracker);
        errdefer allocator.destroy(penalty_tracker);
        penalty_tracker.* = aminfer.sampling.DefaultPenaltyTracker.init();

        var stop_tokens: [6]u32 = @splat(0);
        var stop_cnt: usize = 0;
        const tpl_eos_id: ?u32 = blk: {
            const s = chat_tpl.eos_token.slice();
            break :blk if (s.len > 0) tok.addedTokenId(s) else null;
        };
        const candidates = [_]?u32{
            model.config.eos_token_id,
            tpl_eos_id,
            tok.addedTokenId("<|content_model_end_sampling|>"),
            tok.addedTokenId("<|im_end|>"),
            tok.addedTokenId("<|endoftext|>"),
            tok.addedTokenId("<｜end▁of▁sentence｜>"),
        };
        for (candidates) |maybe_id| {
            const id = maybe_id orelse continue;
            var dup = false;
            for (stop_tokens[0..stop_cnt]) |existing| {
                if (existing == id) {
                    dup = true;
                    break;
                }
            }
            if (!dup and stop_cnt < stop_tokens.len) {
                stop_tokens[stop_cnt] = id;
                stop_cnt += 1;
            }
        }
        return .{
            .allocator = allocator,
            .model = model,
            .spec_eng = spec_eng,
            .tok = tok,
            .chat_template = chat_tpl,
            .max_seq_len = max_seq_len,
            .bos_token_id = if (model.config.bos_token_id < model.config.vocab_size) model.config.bos_token_id else 0,
            .stop_tokens = stop_tokens,
            .stop_token_count = stop_cnt,
            .encode_scratch = encode_scratch,
            .prompt_ids_buf = prompt_ids_buf,
            .boundary_verify_buf = boundary_verify_buf,
            .p_res = p_res,
            .sampler_cand_ids = sampler_cand_ids,
            .penalty_tracker = penalty_tracker,
        };
    }

    fn deinit(self: *GraphChatEngineRunner, allocator: std.mem.Allocator) void {
        allocator.destroy(self.penalty_tracker);
        allocator.free(self.sampler_cand_ids);
        allocator.free(self.p_res);
        allocator.free(self.boundary_verify_buf);
        allocator.free(self.prompt_ids_buf);
        self.encode_scratch.deinit(allocator);
    }

    fn isStopToken(self: *const GraphChatEngineRunner, tid: u32) bool {
        for (self.stop_tokens[0..self.stop_token_count]) |st| {
            if (tid == st) return true;
        }
        return false;
    }

    fn turnRunner(self: *GraphChatEngineRunner) aminfer.chat_repl.TurnRunner {
        return .{
            .ctx = self,
            .runTurnFn = runTurnCallback,
            .onClearFn = onClearCallback,
            .loadAttachmentFn = loadAttachmentCallback,
            .onLoraCommandFn = onLoraCommandCallback,
        };
    }

    fn onClearCallback(ctx: *anyopaque) void {
        const self: *GraphChatEngineRunner = @ptrCast(@alignCast(ctx));
        aminfer.graph.disk_prefix.flushSerialDiskCache(self.model);
        if (self.spec_eng) |eng| {
            eng.reset();
        } else {
            self.model.resetKvCache();
        }
    }

    const MAX_CHAT_MEDIA_FILE_BYTES: usize = 64 * 1024 * 1024;

    fn stripLeadingContiguousVisionTags(
        suffix_in: []const u8,
        tpl: *const aminfer.chat_template.ChatTemplate,
    ) []const u8 {
        const tags = [_][]const u8{
            tpl.multimodal.image_tag.slice(),
            tpl.multimodal.video_tag.slice(),
            "<|vision_start|><|image_pad|><|vision_end|>",
            "<|vision_start|><|video_pad|><|vision_end|>",
            "<|content_image|><|unused_200054|><|end_message|>",
            "<\xef\xbd\x9chy_image\xe2\x96\x81start:opensource\xef\xbd\x9c><\xef\xbd\x9chy_image\xe2\x96\x81pad:opensource\xef\xbd\x9c><\xef\xbd\x9chy_image\xe2\x96\x81end:opensource\xef\xbd\x9c>",
            "<\xef\xbd\x9chy_video\xe2\x96\x81start:opensource\xef\xbd\x9c><\xef\xbd\x9chy_video\xe2\x96\x81pad:opensource\xef\xbd\x9c><\xef\xbd\x9chy_video\xe2\x96\x81end:opensource\xef\xbd\x9c>",
        };
        var cur = suffix_in;
        for ([_][]const u8{ "<|vision_end|>", "<|end_message|>", "<\xef\xbd\x9chy_image\xe2\x96\x81end:opensource\xef\xbd\x9c>", "<\xef\xbd\x9chy_video\xe2\x96\x81end:opensource\xef\xbd\x9c>" }) |close_rem| {
            if (std.mem.startsWith(u8, cur, close_rem)) {
                cur = cur[close_rem.len..];
                break;
            }
        }
        while (true) {
            var trimmed = cur;
            while (trimmed.len > 0 and (trimmed[0] == '\n' or trimmed[0] == '\r' or trimmed[0] == ' ')) {
                trimmed = trimmed[1..];
            }
            if (std.mem.startsWith(u8, trimmed, "<|message_user|>")) {
                const after_u = trimmed["<|message_user|>".len..];
                if (std.mem.startsWith(u8, after_u, "<|content_image|>")) {
                    trimmed = after_u;
                }
            }
            var matched = false;
            for (tags) |tg| {
                if (tg.len > 0 and std.mem.startsWith(u8, trimmed, tg)) {
                    cur = trimmed[tg.len..];
                    matched = true;
                    break;
                }
            }
            if (!matched) break;
        }
        return cur;
    }

    fn hasVisionPlaceholder(s: []const u8, tpl: *const aminfer.chat_template.ChatTemplate) bool {
        const needles = [_][]const u8{
            "<|unused_200054|>",
            "<|image_pad|>",
            "<|video_pad|>",
            "<\xef\xbd\x9chy_image\xe2\x96\x81pad:opensource\xef\xbd\x9c>",
            "<\xef\xbd\x9chy_video\xe2\x96\x81pad:opensource\xef\xbd\x9c>",
            tpl.multimodal.image_tag.slice(),
            tpl.multimodal.video_tag.slice(),
        };
        for (needles) |nd| {
            if (nd.len > 0 and std.mem.indexOf(u8, s, nd) != null) return true;
        }
        return false;
    }

    fn hashAttachmentSha256Cached(
        self: *GraphChatEngineRunner,
        kind: aminfer.chat_repl.AttachmentKind,
        path: []const u8,
    ) ![32]u8 {
        if (path.len == 0 or path.len >= std.fs.max_path_bytes) return error.InvalidPath;
        var path_z_buf: [std.fs.max_path_bytes]u8 = undefined;
        @memcpy(path_z_buf[0..path.len], path);
        path_z_buf[path.len] = 0;
        const path_z: [:0]const u8 = path_z_buf[0..path.len :0];

        const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .RDONLY }, @as(std.c.mode_t, 0));
        if (fd < 0) return error.FileOpenFailed;
        defer _ = std.c.close(fd);

        var st: std.c.Stat = undefined;
        if (std.c.fstat(fd, &st) != 0) return error.FileStatFailed;
        if (st.size <= 0) return error.InvalidFileSize;
        const size: u64 = @intCast(st.size);
        if (size > MAX_CHAT_MEDIA_FILE_BYTES) return error.FileTooLarge;
        const mtime = st.mtime();
        const m_sec: i64 = @intCast(mtime.sec);
        const m_nsec: i64 = @intCast(mtime.nsec);

        if (path.len <= 512) {
            for (self.media_hash_cache) |entry| {
                if (entry.valid and
                    entry.kind == kind and
                    entry.file_size == size and
                    entry.mtime_sec == m_sec and
                    entry.mtime_nsec == m_nsec and
                    entry.path_len == path.len and
                    std.mem.eql(u8, entry.path_buf[0..entry.path_len], path))
                {
                    return entry.sha256;
                }
            }
        }

        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        var buf: [16384]u8 = undefined;
        var done: u64 = 0;
        while (done < size) {
            const want: usize = @intCast(@min(@as(u64, buf.len), size - done));
            const rc = std.c.read(fd, &buf, want);
            if (rc < 0) {
                if (std.c.errno(rc) == .INTR) continue;
                return error.FileReadFailed;
            }
            if (rc == 0) return error.UnexpectedEof;
            const n: usize = @intCast(rc);
            hasher.update(buf[0..n]);
            done += n;
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);

        if (path.len <= 512) {
            var slot = &self.media_hash_cache[self.media_hash_cursor];
            slot.* = .{
                .valid = true,
                .kind = kind,
                .path_len = @intCast(path.len),
                .file_size = size,
                .mtime_sec = m_sec,
                .mtime_nsec = m_nsec,
                .sha256 = digest,
            };
            @memcpy(slot.path_buf[0..path.len], path);
            self.media_hash_cursor = (self.media_hash_cursor + 1) % self.media_hash_cache.len;
        }
        return digest;
    }

    fn hashChatMediaSha256(
        self: *GraphChatEngineRunner,
        atts: []const aminfer.chat_repl.AttachmentView,
    ) ![32]u8 {
        if (atts.len == 1) {
            return self.hashAttachmentSha256Cached(atts[0].kind, atts[0].path);
        }
        var hasher = std.crypto.hash.sha2.Sha256.init(.{});
        hasher.update("aminfer.chat.media.multi.v1");
        for (atts) |att| {
            const att_sha = try self.hashAttachmentSha256Cached(att.kind, att.path);
            const k_byte: [1]u8 = .{switch (att.kind) {
                .image => 1,
                .video => 2,
            }};
            hasher.update(&k_byte);
            hasher.update(&att_sha);
        }
        var digest: [32]u8 = undefined;
        hasher.final(&digest);
        return digest;
    }

    fn loadAttachmentCallback(
        ctx: *anyopaque,
        kind: aminfer.chat_repl.AttachmentKind,
        path: []const u8,
    ) aminfer.chat_repl.Error!?*anyopaque {
        const self: *GraphChatEngineRunner = @ptrCast(@alignCast(ctx));
        // M4: Fail closed when the loaded model lacks a vision tower or video placeholder support.
        if (!self.model.hasVisionTower()) return error.BackendFailed;
        if (kind == .video and self.chat_template.multimodal.video_tag.isEmpty()) return error.BackendFailed;
        if (path.len == 0 or path.len >= std.fs.max_path_bytes) return error.BackendFailed;
        var path_z_buf: [std.fs.max_path_bytes]u8 = undefined;
        @memcpy(path_z_buf[0..path.len], path);
        path_z_buf[path.len] = 0;
        const path_z: [:0]const u8 = path_z_buf[0..path.len :0];

        switch (kind) {
            .image => {
                const vf = aminfer.metal.VisionFrame.loadImage(self.model.device, path_z) catch return error.BackendFailed;
                vf.close();
            },
            .video => {
                const v_bytes = readFileAllocPosix(self.allocator, path_z, MAX_CHAT_MEDIA_FILE_BYTES) catch return error.BackendFailed;
                defer self.allocator.free(v_bytes);
                var probe_frames: [1]aminfer.metal.VisionFrame = undefined;
                const decoded = aminfer.vision_bridge.decodeVideoBytesInto(self.model.device, v_bytes, &probe_frames) catch return error.BackendFailed;
                for (decoded) |f| f.close();
            },
        }
        _ = self.hashAttachmentSha256Cached(kind, path) catch return error.BackendFailed;
        return @ptrFromInt(1);
    }

    fn onLoraCommandCallback(
        ctx: *anyopaque,
        arg: []const u8,
        info_sink: aminfer.chat_repl.ByteSink,
    ) aminfer.chat_repl.Error!void {
        const self: *GraphChatEngineRunner = @ptrCast(@alignCast(ctx));
        if (try handleChatLoraCommand(self.model.lora_registry, &self.active_lora_slot, arg, info_sink)) {
            self.model.setActiveLoraSlot(self.active_lora_slot);
            aminfer.graph.disk_prefix.flushSerialDiskCache(self.model);
            if (self.spec_eng) |eng| {
                eng.reset();
            } else {
                self.model.resetKvCache();
            }
        }
    }

    fn runTurnCallback(
        ctx: *anyopaque,
        req: *const aminfer.chat_repl.TurnRequest,
        stream: *aminfer.chat_repl.TurnStream,
    ) aminfer.chat_repl.Error!aminfer.chat_repl.TurnStats {
        const self: *GraphChatEngineRunner = @ptrCast(@alignCast(ctx));
        self.model.setActiveLoraSlot(self.active_lora_slot);
        const lcd_cfg = loopCdConfigFromTurn(req);
        self.model.setLoopCdConfig(lcd_cfg) catch return error.BackendFailed;
        const t0 = try aminfer.vmstat.nowNs();

        const sampling_params: aminfer.sampling.SamplingParams = .{
            .temperature = req.temperature,
            .top_p = req.top_p,
            .top_k = req.top_k,
            .min_p = req.min_p,
            .repetition_penalty = req.repetition_penalty,
            .presence_penalty = req.presence_penalty,
            .frequency_penalty = req.frequency_penalty,
        };
        const use_constrained = !sampling_params.isUnconstrainedGreedy();
        self.penalty_tracker.reset();

        var req_rng = aminfer.rng.RequestRng.init(req.seed) catch return error.BackendFailed;
        var emitted: u32 = 0;
        var prompt_len_u32: u32 = 0;
        var prefix_hit_tokens: u32 = 0;

        const active_atts = if (req.session_attachments.len > 0) req.session_attachments else req.attachments;
        if (active_atts.len > 0 and !self.model.hasVisionTower()) {
            return error.BackendFailed;
        }
        const has_vision_attachments = (active_atts.len > 0);
        if (has_vision_attachments) {
            if (self.spec_eng) |eng| eng.reset();
            const media_sha256 = self.hashChatMediaSha256(active_atts) catch return error.BackendFailed;

            const split = ServeRunner.splitVisionPrompt(req.chatml_prompt, &self.chat_template);
            const clean_suffix = stripLeadingContiguousVisionTags(split.suffix, &self.chat_template);
            // Reject discontiguous multi-turn media spans that cannot map onto a single `(prefix, frames, suffix)` prefill.
            if (hasVisionPlaceholder(clean_suffix, &self.chat_template)) {
                return error.BackendFailed;
            }
            const suffix_start = req.chatml_prompt.len - clean_suffix.len;
            var prefix_ids = aminfer.chat_template.encodePromptSpansRangeWithScratch(
                self.tok,
                &self.encode_scratch,
                req.chatml_prompt,
                req.prompt_spans,
                0,
                split.prefix.len,
                self.prompt_ids_buf,
            ) catch return error.PromptTooLarge;
            var suffix_ids = aminfer.chat_template.encodePromptSpansRangeWithScratch(
                self.tok,
                &self.encode_scratch,
                req.chatml_prompt,
                req.prompt_spans,
                suffix_start,
                req.chatml_prompt.len,
                self.prompt_ids_buf[prefix_ids.len..],
            ) catch return error.PromptTooLarge;
            if (prefix_ids.len == 0 and suffix_ids.len == 0) {
                self.prompt_ids_buf[0] = self.bos_token_id;
                prefix_ids = self.prompt_ids_buf[0..1];
                suffix_ids = &.{};
            }
            if (sampling_params.hasPenalties()) {
                self.penalty_tracker.recordSlice(prefix_ids);
                self.penalty_tracker.recordSlice(suffix_ids);
            }
            const mm_bndry = resolveMultimodalBoundaryOffset(
                self.tok,
                &self.encode_scratch,
                req.chatml_prompt,
                req.prompt_spans,
                req.last_user_msg_byte_offset,
                split.prefix.len,
                suffix_start,
                prefix_ids,
                suffix_ids,
                self.boundary_verify_buf,
            );

            const vis_norm: aminfer.vision.NormParams = if (self.model.config.m82_family.isInkling2() or self.model.config.is_qwen3_5 or self.model.config.is_qwen4_exp or self.model.visionTowerConfig().posemb_grid_size > 0 or self.chat_template.dialect == .inkling2)
                aminfer.vision.NormParams.SIGLIP_DEFAULT
            else
                aminfer.vision.NormParams.QWEN_VL_DEFAULT;

            self.model.seedLoopCdStartInThink(req.starts_in_think);
            // Zero-decode + zero-ViT lookup first so Turn 2+ follow-ups and `/retry` skip VisionFrame.loadImage and ViT.
            const cached_mm = self.model.tryPrefillMultimodalCached(
                self.allocator,
                prefix_ids,
                suffix_ids,
                media_sha256,
                .{
                    .norm = vis_norm,
                    .compute_logits = true,
                    .boundary_in_prefix_tokens = mm_bndry.in_prefix,
                    .boundary_in_suffix_tokens = mm_bndry.in_suffix,
                    .save_pre_last_snapshot = true,
                },
            ) catch return error.BackendFailed;

            const mm: aminfer.graph.GraphModel.MultimodalPrefillResult = if (cached_mm) |hit_mm|
                hit_mm
            else blk_mm: {
                var frames_buf: [MAX_SERVE_VISION_FRAMES]aminfer.metal.VisionFrame = undefined;
                var frame_count: usize = 0;
                defer for (frames_buf[0..frame_count]) |fr| fr.close();
                defer self.model.compute.waitIdleBestEffort();

                var path_z_buf: [std.fs.max_path_bytes]u8 = undefined;
                for (active_atts) |att| {
                    if (frame_count >= frames_buf.len) return error.BackendFailed;
                    if (att.path.len == 0 or att.path.len >= path_z_buf.len) return error.BackendFailed;
                    @memcpy(path_z_buf[0..att.path.len], att.path);
                    path_z_buf[att.path.len] = 0;
                    const path_z: [:0]const u8 = path_z_buf[0..att.path.len :0];
                    switch (att.kind) {
                        .image => {
                            frames_buf[frame_count] = aminfer.metal.VisionFrame.loadImage(self.model.device, path_z) catch return error.BackendFailed;
                            frame_count += 1;
                        },
                        .video => {
                            if (self.chat_template.multimodal.video_tag.isEmpty()) return error.BackendFailed;
                            const v_bytes = readFileAllocPosix(self.allocator, path_z, MAX_CHAT_MEDIA_FILE_BYTES) catch return error.BackendFailed;
                            defer self.allocator.free(v_bytes);
                            const rem = frames_buf.len - frame_count;
                            const take = @min(rem, @as(usize, 8));
                            const decoded = aminfer.vision_bridge.decodeVideoBytesInto(
                                self.model.device,
                                v_bytes,
                                frames_buf[frame_count .. frame_count + take],
                            ) catch return error.BackendFailed;
                            frame_count += decoded.len;
                        },
                    }
                }
                if (frame_count == 0) return error.BackendFailed;

                break :blk_mm self.model.prefillMultimodal(
                    self.allocator,
                    prefix_ids,
                    suffix_ids,
                    frames_buf[0..frame_count],
                    .{
                        .norm = vis_norm,
                        .compute_logits = true,
                        .media_sha256 = media_sha256,
                        .skip_vision_cache_lookup = true,
                        .boundary_in_prefix_tokens = mm_bndry.in_prefix,
                        .boundary_in_suffix_tokens = mm_bndry.in_suffix,
                        .save_pre_last_snapshot = true,
                    },
                ) catch return error.BackendFailed;
            };
            prefix_hit_tokens = mm.reused_prefix_tokens;

            prompt_len_u32 = mm.total_prompt_tokens;
            if (prompt_len_u32 + 1 >= self.max_seq_len) return error.PromptTooLarge;
            const room: u32 = self.max_seq_len - prompt_len_u32 - 1;
            const max_gen: u32 = @min(req.max_tokens, room);

            var cur_tok: u32 = mm.first_token;
            const v_size: usize = @min(@as(usize, self.model.config.vocab_size), self.p_res.len);
            if (use_constrained) {
                const raw_lg = self.model.readLastLogitsF16();
                const seen = if (sampling_params.hasPenalties()) self.penalty_tracker.activeEntries() else &.{};
                const s_out = aminfer.sampling.sampleToken(f16, raw_lg[0..@min(raw_lg.len, v_size)], sampling_params, seen, &req_rng, .{
                    .logits_f32 = self.p_res[0..v_size],
                    .cand_ids = self.sampler_cand_ids[0..v_size],
                }) catch return error.BackendFailed;
                cur_tok = s_out.token_id;
                if (sampling_params.hasPenalties()) self.penalty_tracker.recordToken(cur_tok);
            }
            observeGraphLoopCdToken(self.model, self.tok, cur_tok);
            if (max_gen > 0 and !self.isStopToken(cur_tok)) {
                const p0 = self.tok.tokenBytes(cur_tok) catch "";
                if (!self.tok.isSpecialToken(cur_tok) or self.chat_template.isStructuralControlToken(p0)) {
                    try stream.emitText(p0);
                }
                emitted = 1;
                var pos: u32 = prompt_len_u32;
                while (emitted < max_gen) {
                    cur_tok = self.model.stepDecode(cur_tok, pos) catch return error.BackendFailed;
                    if (use_constrained) {
                        const raw_lg = self.model.readLastLogitsF16();
                        const seen = if (sampling_params.hasPenalties()) self.penalty_tracker.activeEntries() else &.{};
                        const s_out = aminfer.sampling.sampleToken(f16, raw_lg[0..@min(raw_lg.len, v_size)], sampling_params, seen, &req_rng, .{
                            .logits_f32 = self.p_res[0..v_size],
                            .cand_ids = self.sampler_cand_ids[0..v_size],
                        }) catch return error.BackendFailed;
                        cur_tok = s_out.token_id;
                        if (sampling_params.hasPenalties()) self.penalty_tracker.recordToken(cur_tok);
                    }
                    observeGraphLoopCdToken(self.model, self.tok, cur_tok);
                    pos += 1;
                    if (self.isStopToken(cur_tok)) break;
                    const piece = self.tok.tokenBytes(cur_tok) catch "";
                    if (!self.tok.isSpecialToken(cur_tok) or self.chat_template.isStructuralControlToken(piece)) {
                        try stream.emitText(piece);
                    }
                    emitted += 1;
                }
            }
        } else {
            var prompt_ids = aminfer.chat_template.encodePromptSpansWithScratch(
                self.tok,
                &self.encode_scratch,
                req.chatml_prompt,
                req.prompt_spans,
                self.prompt_ids_buf,
            ) catch return error.PromptTooLarge;
            if (prompt_ids.len == 0) {
                self.prompt_ids_buf[0] = self.bos_token_id;
                prompt_ids = self.prompt_ids_buf[0..1];
            }
            if (prompt_ids.len + 1 >= self.max_seq_len) return error.PromptTooLarge;
            if (sampling_params.hasPenalties()) self.penalty_tracker.recordSlice(prompt_ids);

            prompt_len_u32 = @intCast(prompt_ids.len);
            const room: u32 = self.max_seq_len - prompt_len_u32 - 1;
            const max_gen: u32 = @min(req.max_tokens, room);
            const boundary_tok = resolveVerifiedBoundaryToken(
                self.tok,
                &self.encode_scratch,
                req.chatml_prompt,
                req.prompt_spans,
                req.last_user_msg_byte_offset,
                prompt_ids,
                self.boundary_verify_buf,
            );

            if (self.spec_eng) |eng| {
                eng.setLoopCdConfig(lcd_cfg) catch return error.BackendFailed;
                if (use_constrained) {
                    var samp_p = sampling_params;
                    samp_p.temperature = req.temperature;
                    eng.setConstraints(.{
                        .token_bytes_fn = tokenBytesForSpecLoopCd,
                        .token_bytes_ctx = self.tok,
                        .eos_token_ids = self.stop_tokens[0..self.stop_token_count],
                        .sampling = samp_p,
                        .prompt_history = prompt_ids,
                    });
                } else if (lcd_cfg.enabled) {
                    eng.setConstraints(.{
                        .token_bytes_fn = tokenBytesForSpecLoopCd,
                        .token_bytes_ctx = self.tok,
                        .sampling = .{ .temperature = req.temperature },
                    });
                } else {
                    eng.clearConstraints();
                }
                defer eng.clearConstraints();
                eng.seedLoopCdStartInThink(req.starts_in_think);
                eng.config.temperature = req.temperature;
                const rng_opt: ?std.Random = if (use_constrained or req.temperature > 0.0) req_rng.random() else null;
                const first_tok = eng.prefillIncrementalWithOptions(prompt_ids, rng_opt, .{
                    .media_digest = 0,
                    .boundary_snapshot_pos = boundary_tok,
                    .save_pre_last_snapshot_slot = 1,
                }) catch return error.BackendFailed;
                prefix_hit_tokens = eng.last_reused_prefix_tokens;
                if (max_gen > 0 and !self.isStopToken(first_tok)) {
                    const p0 = self.tok.tokenBytes(first_tok) catch "";
                    if (!self.tok.isSpecialToken(first_tok) or self.chat_template.isStructuralControlToken(p0)) {
                        try stream.emitText(p0);
                    }
                    emitted = 1;
                    var round_buf: [aminfer.engine.MAX_TREE_NODES]u32 = undefined;
                    while (emitted < max_gen) {
                        const rem = max_gen - emitted;
                        const rr = eng.stepRound(rng_opt, round_buf[0..@min(@as(usize, rem), round_buf.len)]) catch return error.BackendFailed;
                        var hit_stop = false;
                        for (round_buf[0..rr.emitted_count]) |tid| {
                            if (self.isStopToken(tid)) {
                                hit_stop = true;
                                break;
                            }
                            const piece = self.tok.tokenBytes(tid) catch "";
                            if (!self.tok.isSpecialToken(tid) or self.chat_template.isStructuralControlToken(piece)) {
                                try stream.emitText(piece);
                            }
                            emitted += 1;
                            if (emitted >= max_gen) break;
                        }
                        if (hit_stop or rr.emitted_count == 0) break;
                    }
                }
            } else {
                const prep = self.model.prepareSerialPrefixEx(prompt_ids, 0, false) catch return error.BackendFailed;
                prefix_hit_tokens = prep.start_pos;
                self.model.seedLoopCdStartInThink(req.starts_in_think);
                const bndry_pos_opt: ?usize = if (boundary_tok) |bt|
                    (if (bt > prep.start_pos and bt < prompt_ids.len) @as(usize, bt) else null)
                else
                    null;
                const pre_last_pos_opt: ?usize = if (prompt_ids.len >= 2) blk_pl: {
                    const pl: usize = prompt_ids.len - 1;
                    if (pl > prep.start_pos and (bndry_pos_opt == null or pl != bndry_pos_opt.?)) {
                        break :blk_pl pl;
                    }
                    break :blk_pl null;
                } else null;
                var cur_tok: u32 = self.model.prefillWithSerialDiskBoundaries(
                    prompt_ids,
                    prep.start_pos,
                    true,
                    bndry_pos_opt,
                    if (pre_last_pos_opt != null) @as(?u8, 1) else null,
                ) catch return error.BackendFailed;
                const v_size: usize = @min(@as(usize, self.model.config.vocab_size), self.p_res.len);
                if (use_constrained) {
                    const raw_lg = self.model.readLastLogitsF16();
                    const seen = if (sampling_params.hasPenalties()) self.penalty_tracker.activeEntries() else &.{};
                    const s_out = aminfer.sampling.sampleToken(f16, raw_lg[0..@min(raw_lg.len, v_size)], sampling_params, seen, &req_rng, .{
                        .logits_f32 = self.p_res[0..v_size],
                        .cand_ids = self.sampler_cand_ids[0..v_size],
                    }) catch return error.BackendFailed;
                    cur_tok = s_out.token_id;
                    if (sampling_params.hasPenalties()) self.penalty_tracker.recordToken(cur_tok);
                }
                observeGraphLoopCdToken(self.model, self.tok, cur_tok);
                if (max_gen > 0 and !self.isStopToken(cur_tok)) {
                    const p0 = self.tok.tokenBytes(cur_tok) catch "";
                    if (!self.tok.isSpecialToken(cur_tok) or self.chat_template.isStructuralControlToken(p0)) {
                        try stream.emitText(p0);
                    }
                    emitted = 1;
                    var pos: u32 = prompt_len_u32;
                    while (emitted < max_gen) {
                        cur_tok = self.model.stepDecode(cur_tok, pos) catch return error.BackendFailed;
                        if (use_constrained) {
                            const raw_lg = self.model.readLastLogitsF16();
                            const seen = if (sampling_params.hasPenalties()) self.penalty_tracker.activeEntries() else &.{};
                            const s_out = aminfer.sampling.sampleToken(f16, raw_lg[0..@min(raw_lg.len, v_size)], sampling_params, seen, &req_rng, .{
                                .logits_f32 = self.p_res[0..v_size],
                                .cand_ids = self.sampler_cand_ids[0..v_size],
                            }) catch return error.BackendFailed;
                            cur_tok = s_out.token_id;
                            if (sampling_params.hasPenalties()) self.penalty_tracker.recordToken(cur_tok);
                        }
                        observeGraphLoopCdToken(self.model, self.tok, cur_tok);
                        pos += 1;
                        if (self.isStopToken(cur_tok)) break;
                        const piece = self.tok.tokenBytes(cur_tok) catch "";
                        if (!self.tok.isSpecialToken(cur_tok) or self.chat_template.isStructuralControlToken(piece)) {
                            try stream.emitText(piece);
                        }
                        emitted += 1;
                    }
                }
            }
        }

        const t1 = try aminfer.vmstat.nowNs();
        const ttft_ns: u64 = if (stream.first_token_ns) |ft| (ft -| t0) else (t1 -| t0);
        return .{
            .prompt_tokens = prompt_len_u32,
            .generated_tokens = emitted,
            .prefix_hit_tokens = prefix_hit_tokens,
            .ttft_ns = ttft_ns,
            .total_ns = t1 -| t0,
        };
    }
};

fn runChatGraph(
    allocator: std.mem.Allocator,
    cli: ChatCliArgs,
    amf_path: [:0]const u8,
    cfg_bytes: []const u8,
    tok_bytes: []const u8,
) !void {
    var gcfg = try aminfer.graph.GraphConfig.fromJson(allocator, cfg_bytes);
    defer gcfg.deinit(allocator);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, tok_bytes);
    defer tok.deinit(allocator);

    const ple_paths = try resolvePlePathsAlloc(allocator, &cli.m6, cli.config_path, amf_path, &gcfg);
    defer freePlePaths(allocator, ple_paths);

    const has_chat_draft_flags = cli.draft_mode != null or cli.draft_amf_path != null or cli.draft_config_path != null or cli.dmtp_amf_path != null or cli.dmtp_config_path != null;
    var m82_draft = if (has_chat_draft_flags and cli.dmtp_amf_path == null and cli.dmtp_config_path == null)
        try resolveM82DraftSpecAlloc(allocator, cli.draft_mode, cli.draft_amf_path, cli.draft_config_path, cli.config_path, amf_path, &gcfg)
    else
        null;
    defer if (m82_draft) |*d| d.deinit(allocator);

    var dmtp_draft = if (has_chat_draft_flags and m82_draft == null)
        try resolveDmtpDraftSpecAlloc(
            allocator,
            cli.draft_mode,
            cli.draft_amf_path,
            cli.draft_config_path,
            cli.dmtp_amf_path,
            cli.dmtp_config_path,
            cli.m6.ple_dir,
            cli.config_path,
            amf_path,
            &gcfg,
        )
    else
        null;
    defer if (dmtp_draft) |*dd| dd.deinit(allocator);

    var std_draft = if (m82_draft == null and dmtp_draft == null and has_chat_draft_flags)
        try resolveStandardDraftSpecAlloc(allocator, cli.draft_mode, cli.draft_amf_path, cli.draft_config_path, cli.config_path, amf_path, &gcfg)
    else
        null;
    defer if (std_draft) |*sd| sd.deinit(allocator);

    const chat_spec_mode: ?aminfer.draft.DraftMode = if (m82_draft) |d|
        d.mode
    else if (dmtp_draft != null)
        .dmtp
    else if (std_draft) |sd|
        sd.mode
    else if (cli.draft_mode) |cm|
        cm
    else if ((cli.draft_amf_path != null or cli.draft_config_path != null) and gcfg.axes.backbone_kind == .causal_enc_dec)
        .dspark
    else
        null;

    if (chat_spec_mode == .dmtp and dmtp_draft == null) return error.MissingRequiredFlag;

    var dspark_spec: ?ResolvedDSparkSpec = if (chat_spec_mode == .dspark)
        try resolveDSparkSpecAlloc(allocator, cli.draft_amf_path, cli.draft_config_path, cli.config_path, amf_path, &gcfg)
    else
        null;
    defer if (dspark_spec) |*ds| ds.deinit(allocator);

    const chat_needs_std_draft_head = if (chat_spec_mode) |cm|
        (cm != .l1_only and cm != .self_recurrent and cm != .dspark and cm != .dflare and cm != .dfly2 and cm != .dmtp)
    else
        false;
    const chat_enable_feature_taps = chat_needs_std_draft_head or (chat_spec_mode == .dmtp) or (dspark_spec != null and dspark_spec.?.needs_taps);
    const chat_enable_aux_taps = !(chat_spec_mode == .dmtp or (chat_spec_mode == .mtp and gcfg.is_qwen4_exp));
    const chat_aux_ids: ?[3]u32 = if (dmtp_draft != null)
        null
    else if (std_draft) |sd|
        sd.config.aux_layer_ids
    else if (dspark_spec) |ds|
        ds.aux_layer_ids
    else
        null;
    var chat_dflash_taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
    const chat_dflash_taps: ?[]const u16 = if (m82_draft) |d|
        (if (d.mode == .dflare) parseExplicitDFlashTargetLayers(allocator, d.config_bytes, &chat_dflash_taps_buf) else null)
    else if (dmtp_draft) |dd|
        parseExplicitDFlashTargetLayers(allocator, dd.dmtp_config_bytes, &chat_dflash_taps_buf)
    else
        null;

    const max_seq_len: u32 = @min(gcfg.max_position_embeddings, @max(@as(u32, 512), cli.max_seq_len));
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);
    const ext_draft_amf_path: ?[]const u8 = if (m82_draft) |d|
        d.amf_path
    else if (dspark_spec) |ds|
        ds.amf_path
    else if (std_draft) |sd|
        sd.amf_path
    else
        null;
    const chat_ext_wired_reserve: u64 = if (dmtp_draft) |dd|
        estimateCombinedDraftReserveBytes(dd.mtp_amf_path, dd.dmtp_amf_path)
    else
        estimateExternalDraftReserveBytes(ext_draft_amf_path);

    var model = try aminfer.graph.GraphModel.loadFromFile(allocator, amf_path, gcfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = 16,
        .enable_feature_taps = chat_enable_feature_taps,
        .enable_aux_taps = chat_enable_aux_taps,
        .enable_dflare_taps = (chat_spec_mode == .dflare or chat_spec_mode == .dmtp),
        .aux_layer_ids = chat_aux_ids,
        .dflare_target_layers = chat_dflash_taps,
        .wired_budget_override = budget_override,
        .external_wired_reserve_bytes = chat_ext_wired_reserve,
        .ple_paths = ple_paths,
        .loop_adapter_amf_path = cli.m6.loop_adapter_amf_path,
        .vision_amf_path = cli.m6.vision_sidecar_path,
        .vision_embed_cache_mib = cli.m6.vision_cache_mib,
        .max_loops_override = cli.m6.max_loops,
        .enable_loop_early_exit = cli.m6.loop_early_exit,
        .cold_slot_count = cli.cold_slots,
        .cold_media_path = cli.cold_media_path,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .strict_live_ram = cli.strict_live_ram,
        .act_quant_policy = cli.act_quant_policy,
        .enable_g18_fusion = !cli.m6.no_g18_fusion,
        .verify_crcs = cli.verify_crcs,
    });
    defer model.deinit(allocator);
    applyM6GraphRuntimeFlags(&model, cli.m6);

    const chat_init_loop_cd: aminfer.loop_cd.LoopCdConfig = .{
        .enabled = cli.chat_cfg.loop_cd,
        .max_alpha = cli.chat_cfg.loop_cd_max_alpha,
        .beta = cli.chat_cfg.loop_cd_beta,
        .exclude_thinking = cli.chat_cfg.loop_cd_exclude_thinking,
        .max_loops_override = cli.chat_cfg.max_loops,
        .adaptive_alpha = true,
    };
    try model.setLoopCdConfig(chat_init_loop_cd);

    var lora_reg_storage: aminfer.lora.LoraRegistry = undefined;
    var lora_reg_ptr: ?*aminfer.lora.LoraRegistry = null;
    defer if (lora_reg_ptr) |lr| {
        model.attachLoraRegistry(null) catch |err| {
            std.debug.panic("GraphModel.attachLoraRegistry(null) failed in defer: {}", .{err});
        };
        lr.deinit(allocator);
    };
    var active_lora_slot: u32 = aminfer.lora.NO_ADAPTER;
    if (cli.lora_spec_count > 0) {
        const lora_pool_bytes = try computeLoraPoolBytes(cli.lora_specs[0..cli.lora_spec_count]);
        try checkAdditionalWiredPlan(budget_override, model.totalWiredBytes(), lora_pool_bytes);
        lora_reg_storage = try aminfer.lora.LoraRegistry.init(.{
            .pool_bytes = lora_pool_bytes,
            .allocator = allocator,
            .base_shape = model.baseModelShape(),
            .wired_budget = budget_override,
        });
        lora_reg_ptr = &lora_reg_storage;
        for (cli.lora_specs[0..cli.lora_spec_count], 0..) |ls, idx| {
            const loaded_slot = try lora_reg_storage.loadAdapterFromFile(allocator, ls.name, ls.path);
            if (idx == 0) active_lora_slot = loaded_slot;
        }
        try model.attachLoraRegistry(lora_reg_ptr);
        try model.calibrateLoraDora(allocator);
        model.setActiveLoraSlot(active_lora_slot);
    }

    var draft_head_storage: aminfer.draft.DraftHead = undefined;
    var draft_head_ptr: ?*aminfer.draft.DraftHead = null;
    defer if (draft_head_ptr) |dh| dh.deinitForGraph(allocator, &model);
    var dflare_loaded: ?*aminfer.engine.LoadedDFlareProposer = null;
    defer if (dflare_loaded) |df| df.deinit(allocator);
    var dfly2_loaded: ?*aminfer.engine.LoadedDFly2Proposer = null;
    defer if (dfly2_loaded) |df2| df2.deinit(allocator);
    var dspark_loaded: ?*aminfer.engine.LoadedDSparkProposer = null;
    defer if (dspark_loaded) |dp| dp.deinit(allocator);
    var spec_eng_storage: aminfer.engine.SpecEngine = undefined;
    var spec_eng_ptr: ?*aminfer.engine.SpecEngine = null;
    defer if (spec_eng_ptr) |se| se.deinit(allocator);

    if (m82_draft) |d| {
        const d_path = d.amf_path orelse return error.MissingRequiredFlag;
        const spec_opts: aminfer.engine.SpecConfig = .{
            .mode = d.mode,
            .max_tree_nodes = 16,
            .enable_pruning = false,
            .enable_spec_gate = cli.enable_spec_gate,
        };
        if (d.mode == .dflare) {
            dflare_loaded = try aminfer.engine.LoadedDFlareProposer.loadFromFile(allocator, &model, d_path, d.config_bytes, null, budget_override);
            spec_eng_storage = try aminfer.engine.SpecEngine.initWithDFlare(allocator, &model, dflare_loaded.?.proposer(), spec_opts);
            spec_eng_ptr = &spec_eng_storage;
        } else if (d.mode == .dfly2) {
            dfly2_loaded = try aminfer.engine.LoadedDFly2Proposer.loadFromFile(allocator, &model, d_path, d.config_bytes, null, null, budget_override);
            spec_eng_storage = try aminfer.engine.SpecEngine.initWithDFly2(allocator, &model, dfly2_loaded.?.proposer(), spec_opts);
            spec_eng_ptr = &spec_eng_storage;
        }
    } else if (dmtp_draft) |dd| {
        draft_head_storage = try aminfer.draft.DraftHead.loadFromFileForGraph(
            allocator,
            &model,
            dd.mtp_amf_path,
            dd.mtp_config,
            .{
                .max_seq_len = max_seq_len,
                .max_tree_slots = 16,
                .verify_crcs = cli.verify_crcs,
            },
        );
        draft_head_ptr = &draft_head_storage;
        dflare_loaded = try aminfer.engine.LoadedDFlareProposer.loadFromFile(
            allocator,
            &model,
            dd.dmtp_amf_path,
            dd.dmtp_config_bytes,
            null,
            budget_override,
        );
        spec_eng_storage = try aminfer.engine.SpecEngine.initWithDmtp(
            allocator,
            &model,
            draft_head_ptr.?,
            dflare_loaded.?.proposer(),
            .{
                .mode = .dmtp,
                .max_tree_nodes = 16,
                .enable_pruning = false,
                .enable_spec_gate = cli.enable_spec_gate,
            },
        );
        spec_eng_ptr = &spec_eng_storage;
    } else if (dspark_spec) |ds| {
        dspark_loaded = try aminfer.engine.LoadedDSparkProposer.loadFromFileWithOptions(
            allocator,
            &model,
            ds.amf_path,
            null,
            .{
                .verify_crcs = cli.verify_crcs,
                .cold_slot_pool_slots = if (cli.cold_slots > 0) cli.cold_slots else null,
                .cold_expert_min_weight = cli.cold_expert_min_weight,
            },
            budget_override,
        );
        spec_eng_storage = try aminfer.engine.SpecEngine.initWithDSpark(allocator, &model, &dspark_loaded.?.proposer, .{
            .mode = .dspark,
            .max_tree_nodes = 16,
            .enable_pruning = true,
            .enable_spec_gate = cli.enable_spec_gate,
        });
        spec_eng_ptr = &spec_eng_storage;
    } else if (std_draft) |sd| {
        draft_head_storage = try aminfer.draft.DraftHead.loadFromFileForGraph(
            allocator,
            &model,
            sd.amf_path,
            sd.config,
            .{
                .max_seq_len = max_seq_len,
                .max_tree_slots = 16,
                .verify_crcs = cli.verify_crcs,
            },
        );
        draft_head_ptr = &draft_head_storage;
        spec_eng_storage = try aminfer.engine.SpecEngine.initWithGraph(allocator, &model, draft_head_ptr, .{
            .mode = sd.mode,
            .max_tree_nodes = 16,
            .enable_pruning = false,
            .enable_spec_gate = cli.enable_spec_gate,
        });
        spec_eng_ptr = &spec_eng_storage;
    } else if (chat_spec_mode) |cm| {
        if (cm == .l1_only or cm == .self_recurrent) {
            spec_eng_storage = try aminfer.engine.SpecEngine.initWithGraph(allocator, &model, null, .{
                .mode = cm,
                .max_tree_nodes = 16,
                .enable_pruning = false,
                .enable_spec_gate = cli.enable_spec_gate,
            });
            spec_eng_ptr = &spec_eng_storage;
        }
    }

    var serial_disk_ptr: ?*aminfer.serial_disk_cache.SerialDiskCache = null;
    defer if (serial_disk_ptr) |sdc| aminfer.serial_disk_bindings.destroyGraphCache(allocator, &model, spec_eng_ptr, sdc);
    if (cli.disk_prefix_cache_dir) |dpc_dir| {
        serial_disk_ptr = aminfer.serial_disk_bindings.createGraphCache(allocator, &model, spec_eng_ptr, .{
            .cache_dir = dpc_dir,
            .namespace_seed = 0x5345_5249_414c_3932,
        }) catch |err| return aminfer.serial_disk_bindings.mapUnsupportedToNotWired(err);
    }

    const chat_tpl = try resolveChatTemplateForAmf(allocator, amf_path, &tok);
    if (spec_eng_ptr) |se| {
        try se.setLoopCdConfig(chat_init_loop_cd);
    }
    var chat_runner = try GraphChatEngineRunner.init(allocator, &model, spec_eng_ptr, &tok, chat_tpl, max_seq_len);
    defer chat_runner.deinit(allocator);
    chat_runner.active_lora_slot = active_lora_slot;

    var effective_chat_cfg = cli.chat_cfg;
    effective_chat_cfg.chat_template = chat_tpl;
    try aminfer.chat_repl.runReplOrPipe(allocator, effective_chat_cfg, chat_runner.turnRunner(), 0, 1, 2, null);
}

fn runChat(allocator: std.mem.Allocator, raw_args: []const [:0]const u8) !void {
    const cli = try parseChatCliArgs(raw_args);
    if (cli.chat_cfg.show_help) {
        try aminfer.tui.writeAllFd(1, aminfer.chat_repl.HELP_TEXT);
        return;
    }
    const amf_path = cli.model_path orelse return error.MissingRequiredFlag;

    var meta = try resolveConfigAndTokenizerAlloc(allocator, amf_path, cli.config_path, cli.tokenizer_path);
    defer meta.deinit(allocator);
    const eff_chat_draft_mode = cli.draft_mode orelse
        (if (cli.dmtp_amf_path != null or cli.dmtp_config_path != null) aminfer.draft.DraftMode.dmtp else null);
    if (shouldUseGraphModel(meta.config.bytes, cli.m6, .{}, eff_chat_draft_mode)) {
        return runChatGraph(allocator, cli, amf_path, meta.config.bytes, meta.tokenizer.bytes);
    }
    if (cli.disk_prefix_cache_dir != null and cli.lora_spec_count > 0) {
        return error.DiskPrefixCacheNotWired;
    }
    const cfg = try aminfer.qwen3.ModelConfig.fromJson(allocator, meta.config.bytes);

    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(allocator, meta.tokenizer.bytes);
    defer tok.deinit(allocator);

    const max_seq_len: u32 = @min(cfg.max_position_embeddings, @max(@as(u32, 512), cli.max_seq_len));
    const budget_override = try buildBudgetOverride(cli.wired_cap_mib);

    var model = try aminfer.qwen3.Qwen3Model.loadFromFile(allocator, amf_path, cfg, .{
        .max_seq_len = max_seq_len,
        .max_tree_nodes = 32,
        .verify_crcs = cli.verify_crcs,
        .budget_override = budget_override,
        .strict_live_ram = cli.strict_live_ram,
        .cold_slot_count = cli.cold_slots,
        .cold_expert_min_weight = cli.cold_expert_min_weight,
        .io_backend = cli.io_backend,
        .act_quant_policy = cli.act_quant_policy,
        .continuous_batch_only = true,
    });
    defer model.deinit(allocator);

    var lora_reg_storage: aminfer.lora.LoraRegistry = undefined;
    var lora_reg_ptr: ?*aminfer.lora.LoraRegistry = null;
    defer if (lora_reg_ptr) |lr| lr.deinit(allocator);
    var active_lora_slot: u32 = aminfer.lora.NO_ADAPTER;
    if (cli.lora_spec_count > 0) {
        const lora_pool_bytes = try computeLoraPoolBytes(cli.lora_specs[0..cli.lora_spec_count]);
        try checkAdditionalWiredPlan(budget_override, model.totalWiredBytes(), lora_pool_bytes);
        lora_reg_storage = try aminfer.lora.LoraRegistry.init(.{
            .pool_bytes = lora_pool_bytes,
            .allocator = allocator,
            .base_shape = model.baseLoraShape(),
            .sme_dispatcher = if (model.sme_rt) |srt| &srt.dispatcher else null,
            .wired_budget = budget_override,
        });
        lora_reg_ptr = &lora_reg_storage;
        for (cli.lora_specs[0..cli.lora_spec_count], 0..) |ls, idx| {
            const loaded_slot = try lora_reg_storage.loadAdapterFromFile(allocator, ls.name, ls.path);
            if (idx == 0) active_lora_slot = loaded_slot;
        }
        model.attachLoraRegistry(lora_reg_ptr);
        model.setActiveLoraSlot(active_lora_slot);
    }

    var batch_rt = try aminfer.qwen3.Qwen3BatchRuntime.init(allocator, &model, .{
        .max_slots = 1,
        .prefix_cache_chunks = @max(@as(u32, 4), cli.prefix_cache_chunks),
        .budget_override = budget_override,
        .disk_prefix_cache_dir = cli.disk_prefix_cache_dir,
    });
    defer batch_rt.deinit(allocator);
    if (cli.disk_prefix_cache_dir != null and batch_rt.disk_prefix_cache == null) {
        return error.DiskPrefixCacheNotWired;
    }
    batch_rt.attachLoraRegistry(lora_reg_ptr);
    try batch_rt.setSlotLora(0, active_lora_slot);

    var chat_runner = try ChatEngineRunner.init(allocator, &model, &batch_rt, &tok, max_seq_len);
    defer chat_runner.deinit(allocator);
    chat_runner.active_lora_slot = active_lora_slot;

    var effective_chat_cfg = cli.chat_cfg;
    effective_chat_cfg.chat_template = model.chat_template orelse aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);
    try aminfer.chat_repl.runReplOrPipe(allocator, effective_chat_cfg, chat_runner.turnRunner(), 0, 1, 2, null);
}

/// Auto-clamps default `batch_slots` (when `--max-active-requests` was not
/// explicitly forced on the CLI) so `(batch_slots * active_chunks_per_slot +
/// prefix_cache_chunks + 1) * num_kv_layers * 2` stays safely below macOS's
/// per-process `IOSurface` ceiling (`4,096`).
fn autoClampServeBatchSlots(
    requested_slots: usize,
    explicit: bool,
    max_seq_len: u32,
    kv_retire_q8_after_chunks: u32,
    prefix_cache_chunks: u32,
    num_kv_layers: u32,
) usize {
    if (explicit or requested_slots <= 1 or num_kv_layers == 0) return requested_slots;
    const chunk_tokens: u32 = aminfer.attention.DEFAULT_CHUNK_TOKENS;
    const total_chunks: u32 = @max(@as(u32, 1), (max_seq_len + chunk_tokens - 1) / chunk_tokens);
    const active_per_slot: u32 = if (kv_retire_q8_after_chunks > 0 and total_chunks > kv_retire_q8_after_chunks)
        @max(kv_retire_q8_after_chunks, 2)
    else
        total_chunks;
    const max_iosurfaces: u64 = 4096;
    const surf_per_group: u64 = @as(u64, num_kv_layers) * 2;
    const max_groups: u64 = max_iosurfaces / surf_per_group;
    const reserved: u64 = 1 + @as(u64, prefix_cache_chunks);
    if (max_groups <= reserved) return 1;
    const slots_fit: usize = @intCast(@max(@as(u64, 1), (max_groups - reserved) / @as(u64, active_per_slot)));
    return @min(requested_slots, slots_fit);
}

fn probe(raw_args: []const [:0]const u8, out: *Io.Writer) !void {
    const cli = try parseM69Args(raw_args);
    const facts = try aminfer.sysinfo.Facts.read();
    try out.print(
        \\sys.page_size                    {d}
        \\sys.memory_mib                   {d}
        \\cpu.performance_cores            {d}
        \\cpu.efficiency_cores             {d}
        \\cpu.pcore_clusters               {d}
        \\cpu.pcore_l2_kib                 {d}
        \\cpu.sme2                         {}
        \\cpu.sme_bf16f32                  {}
        \\cpu.sme_f16f32                   {}
        \\cpu.sme_svl_bytes                {d}
        \\wire.user_limit_bytes            {d}
        \\wire.global_limit_bytes          {d}
        \\wire.gpu_limit_mib               {d}
        \\
    , .{
        facts.page_size,
        facts.memory_bytes >> 20,
        facts.performance_cores,
        facts.efficiency_cores,
        facts.pcore_clusters,
        facts.pcoreL2Kib(),
        facts.has_sme2,
        facts.has_sme_b16f32,
        facts.has_sme_f16f32,
        facts.sme_max_svl_bytes,
        facts.user_wire_limit,
        facts.global_user_wire_limit,
        facts.gpu_wired_limit_mib,
    });

    var device = try aminfer.metal.Device.open();
    defer device.close();
    const info = try device.info();
    const chip = aminfer.chip_profile.ChipProfile.resolve(
        facts,
        info.name(),
        info.appleGpuFamily(),
        cli.bus_bandwidth_gbs,
    );
    const wired_budget = aminfer.budget.Budget.fromHost(facts, info, .{});
    const vm_snap = try aminfer.vmstat.Snapshot.capture();
    const ps: u64 = if (vm_snap.page_size > 0) vm_snap.page_size else aminfer.page.APPLE_PAGE_SIZE;
    const lib = try aminfer.metal.Library.openEmbedded(device);
    defer lib.close();
    const has_dense_nax = try lib.hasFunction("ami_dense_gemm_nax");
    const has_dequant_nax = try lib.hasFunction("ami_dequant_gemm_nax");
    const has_fp4_nax = try lib.hasFunction("ami_fp4_e2m1_gemm_nax");
    var dq_pipes = try aminfer.dequant.DequantPipelines.initWithOptions(device, lib, .{
        .backend_mode = cli.prefill_backend_mode,
        .strict_nax = cli.strict_nax,
    });
    defer dq_pipes.close();
    const canary_prof = try dq_pipes.runStartupNumericalCanaryProfileMut(&device);
    const canary = canary_prof.cold;
    try out.print(
        \\chip.generation                  {s}
        \\chip.tier                        {s}
        \\chip.cpu_brand                   {s}
        \\chip.hw_model                    {s}
        \\chip.spec_bus_gbs                {d:.2}
        \\chip.empirical_stream_gbs        {d:.2}
        \\chip.bus_denominators            spec={d:.1} GB/s, empirical_stream={d:.1} GB/s
        \\chip.bandwidth_source            {s}
        \\gpu.name                         {s}
        \\gpu.apple_family                 {d}
        \\gpu.supports_apple10             {s}
        \\gpu.supports_apple11             {s}
        \\gpu.supports_nax                 {s}
        \\gpu.prefill_matmul_backend       {s}
        \\gpu.nax_fallback_reason          {s}
        \\gpu.metal4                       {}
        \\gpu.unified_memory               {}
        \\gpu.recommended_working_set_mib  {d}
        \\gpu.max_buffer_mib               {d}
        \\metallib.has_dense_gemm_nax      {s}
        \\metallib.has_dequant_gemm_nax    {s}
        \\metallib.has_fp4_e2m1_gemm_nax   {s}
        \\
    , .{
        chip.generation.label(),
        chip.tier.label(),
        facts.cpuBrand(),
        facts.hwModel(),
        chip.spec_bus_gbs,
        chip.empirical_stream_gbs,
        chip.spec_bus_gbs,
        chip.empirical_stream_gbs,
        chip.bandwidth_source.label(),
        info.name(),
        info.appleGpuFamily(),
        if (info.supportsApple10()) "yes" else "no",
        if (info.supportsApple11()) "yes" else "no",
        if (info.supportsNaxTensorOps()) "yes" else "no",
        dq_pipes.activeBackend().label(),
        dq_pipes.naxFallbackReason().label(),
        info.supportsMetal4(),
        info.hasUnifiedMemory(),
        info.recommendedMaxWorkingSetSize() >> 20,
        info.maxBufferLength() >> 20,
        if (has_dense_nax) "yes" else "no",
        if (has_dequant_nax) "yes" else "no",
        if (has_fp4_nax) "yes" else "no",
    });
    try out.print(
        \\ane.cores                        {d}
        \\budget.wired_limit_mib           {d}
        \\budget.binding_limit             {s}
        \\vm.live_zero_swap_reclaimable_mib {d} (free={d}, speculative={d}, purgeable={d}, external={d}; excluded: inactive={d}, internal={d}, compressor={d}, wired={d})
        \\canary.status                    pass
        \\canary.cold_elapsed_us           {d:.1}
        \\canary.warm_inbuf_elapsed_us     {d:.1}
        \\canary.max_abs_err_f16           {d:.6}
        \\canary.max_abs_err_bf16          {d:.6}
        \\canary.max_abs_err_q4            {d:.6}
        \\
    , .{
        info.aneCoreCount(),
        wired_budget.limit_bytes >> 20,
        wired_budget.binding_limit.label(),
        vm_snap.liveZeroSwapReclaimableBytes() >> 20,
        (vm_snap.free_pages *| ps) >> 20,
        (vm_snap.speculative_pages *| ps) >> 20,
        (vm_snap.purgeable_pages *| ps) >> 20,
        (vm_snap.external_pages *| ps) >> 20,
        (vm_snap.inactive_pages *| ps) >> 20,
        (vm_snap.internal_pages *| ps) >> 20,
        (vm_snap.compressor_pages *| ps) >> 20,
        (vm_snap.wire_pages *| ps) >> 20,
        canary.elapsed_us,
        canary_prof.warm_elapsed_us,
        canary.max_abs_err_f16,
        canary.max_abs_err_bf16,
        canary.max_abs_err_q4,
    });
}

test "parseDecodeArgs validates required flags and options" {
    const ok = try parseDecodeArgs(&.{
        "--amf",        "m.amf",
        "--config",     "c.json",
        "--tokenizer",  "t.json",
        "--prompt",     "hello world",
        "--max-tokens", "8",
        "--ignore-eos",
    });
    try std.testing.expectEqualStrings("m.amf", ok.amf_path);
    try std.testing.expectEqualStrings("c.json", ok.config_path.?);
    try std.testing.expectEqualStrings("t.json", ok.tokenizer_path.?);
    try std.testing.expectEqualStrings("hello world", ok.prompt);
    try std.testing.expectEqual(@as(u32, 8), ok.max_tokens);
    try std.testing.expect(ok.ignore_eos);
    try std.testing.expect(ok.verify_crcs);

    const sf = try parseDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(?[:0]const u8, null), sf.config_path);
    try std.testing.expectEqual(@as(?[:0]const u8, null), sf.tokenizer_path);

    try std.testing.expectError(error.MissingRequiredFlag, parseDecodeArgs(&.{}));
    try std.testing.expectError(error.UnknownFlag, parseDecodeArgs(&.{"--bogus"}));
}

test "parseSpecDecodeArgs parses all speculative decoding flags and validates errors" {
    const ok = try parseSpecDecodeArgs(&.{
        "--amf",             "target.amf",
        "--config",          "config.json",
        "--tokenizer",       "tok.json",
        "--prompt",          "def fib(n):",
        "--draft-amf",       "eagle3.amf",
        "--draft-config",    "eagle3.json",
        "--draft-mode",      "eagle3",
        "--placement",       "ane",
        "--max-tree-nodes",  "24",
        "--max-draft-depth", "6",
        "--branch-width",    "4",
        "--top-k",           "5",
        "--no-prune",        "--temperature",
        "0.7",               "--seed",
        "123",               "--max-tokens",
        "64",                "--ignore-eos",
        "--no-verify-crc",
    });
    try std.testing.expectEqualStrings("target.amf", ok.amf_path);
    try std.testing.expectEqualStrings("eagle3.amf", ok.draft_amf_path.?);
    try std.testing.expectEqual(aminfer.draft.DraftMode.eagle3, ok.draft_mode.?);
    try std.testing.expectEqual(aminfer.draft.Placement.ane, ok.placement);
    try std.testing.expectEqual(@as(u16, 24), ok.max_tree_nodes);
    try std.testing.expectEqual(@as(u16, 6), ok.max_draft_depth);
    try std.testing.expectEqual(@as(u16, 4), ok.branch_width);
    try std.testing.expectEqual(@as(u32, 5), ok.top_k);
    try std.testing.expect(!ok.enable_pruning);
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), ok.temperature, 1e-6);
    try std.testing.expectEqual(@as(?u64, 123), ok.seed);
    try std.testing.expectEqual(@as(u32, 64), ok.max_tokens);
    try std.testing.expect(ok.ignore_eos);
    try std.testing.expect(!ok.verify_crcs);

    // Default `--seed` is null (Secure Enclave TRNG D11) and `--sme-router` defaults to `auto`.
    const defaults = try parseSpecDecodeArgs(&.{
        "--amf",       "t.amf",
        "--config",    "c.json",
        "--tokenizer", "k.json",
    });
    try std.testing.expectEqual(@as(?u64, null), defaults.seed);
    try std.testing.expectEqual(aminfer.qwen3.SmeRouterMode.auto, defaults.sme_router_mode);

    const sme_cli = try parseSpecDecodeArgs(&.{
        "--amf",        "t.amf",
        "--config",     "c.json",
        "--tokenizer",  "k.json",
        "--sme-router", "sme2",
    });
    try std.testing.expectEqual(aminfer.qwen3.SmeRouterMode.sme2, sme_cli.sme_router_mode);

    const dec_trng = try parseDecodeArgs(&.{
        "--amf",         "m.amf",
        "--config",      "c.json",
        "--tokenizer",   "t.json",
        "--temperature", "0.7",
        "--sme-router",  "gpu",
    });
    try std.testing.expectApproxEqAbs(@as(f32, 0.7), dec_trng.temperature, 1e-6);
    try std.testing.expectEqual(@as(?u64, null), dec_trng.seed);
    try std.testing.expectEqual(aminfer.qwen3.SmeRouterMode.gpu, dec_trng.sme_router_mode);

    const dec_seeded = try parseDecodeArgs(&.{
        "--amf",         "m.amf",
        "--config",      "c.json",
        "--tokenizer",   "t.json",
        "--temperature", "0.7",
        "--seed",        "9876543210",
    });
    try std.testing.expectEqual(@as(?u64, 9876543210), dec_seeded.seed);

    try std.testing.expectError(error.InvalidSmeRouterMode, parseSpecDecodeArgs(&.{
        "--amf",        "t.amf",
        "--config",     "c.json",
        "--tokenizer",  "k.json",
        "--sme-router", "npu",
    }));

    try std.testing.expectError(error.InvalidDraftMode, parseSpecDecodeArgs(&.{
        "--amf",        "t.amf",
        "--config",     "c.json",
        "--tokenizer",  "k.json",
        "--draft-mode", "unknown",
    }));
    try std.testing.expectError(error.InvalidPlacement, parseSpecDecodeArgs(&.{
        "--amf",       "t.amf",
        "--config",    "c.json",
        "--tokenizer", "k.json",
        "--placement", "tpu",
    }));
}

test "M4 CLI parsers handle cold-expert, prefill-mode, io-backend, bench-a2 and D4 small draft flags" {
    const dec = try parseDecodeArgs(&.{
        "--amf",                    "30b.amf",
        "--config",                 "config.json",
        "--tokenizer",              "tok.json",
        "--prompt",                 "test",
        "--cold-experts-per-layer", "64",
        "--heat-profile",           "heat.json",
        "--cold-slots",             "96",
        "--wired-cap-mib",          "8192",
        "--io-backend",             "aio",
        "--prefill-mode",           "hybrid",
        "--ane-predictor",          "pred.mlpackage",
        "--no-ane-predictor",
    });
    try std.testing.expectEqual(@as(u32, 64), dec.cold_experts_per_layer);
    try std.testing.expectEqualStrings("heat.json", dec.heat_profile_path.?);
    try std.testing.expectEqual(@as(u32, 96), dec.cold_slots);
    try std.testing.expectEqual(@as(?u64, 8192), dec.wired_cap_mib);
    try std.testing.expectEqual(aminfer.aio.IoBackend.kqueue_aio, dec.io_backend);
    try std.testing.expectEqual(aminfer.qwen3.PrefillMode.hybrid, dec.prefill_mode);
    try std.testing.expectEqualStrings("pred.mlpackage", dec.ane_predictor_path.?);
    try std.testing.expect(!dec.enable_ane_predictor);

    const bdec = try parseBenchDecodeArgs(&.{
        "--amf",                    "30b.amf",
        "--config",                 "config.json",
        "--cold-experts-per-layer", "32",
        "--io-backend",             "pread",
        "--prefill-mode",           "gpu",
        "--wired-cap-mib",          "8192",
    });
    try std.testing.expectEqual(@as(u32, 32), bdec.cold_experts_per_layer);
    try std.testing.expectEqual(aminfer.aio.IoBackend.ecore_pread, bdec.io_backend);
    try std.testing.expectEqual(aminfer.qwen3.PrefillMode.gpu, bdec.prefill_mode);
    try std.testing.expectEqual(@as(?u64, 8192), bdec.wired_cap_mib);

    const spec = try parseSpecDecodeArgs(&.{
        "--amf",                    "14b.amf",
        "--config",                 "14b.json",
        "--tokenizer",              "tok.json",
        "--draft-amf",              "0.6b.amf",
        "--draft-config",           "0.6b.json",
        "--draft-mode",             "small",
        "--cold-experts-per-layer", "16",
        "--io-backend",             "auto",
        "--prefill-mode",           "auto",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.small_draft, spec.draft_mode.?);
    try std.testing.expectEqual(@as(u32, 16), spec.cold_experts_per_layer);

    const a2 = try parseBenchA2Args(&.{
        "--amf",           "30b.amf",
        "--config",        "config.json",
        "--tokenizer",     "tok.json",
        "--capture-steps", "12",
        "--lookahead",     "3",
        "--ane-predictor", "all48.mlpackage",
        "--no-verify-crc",
    });
    try std.testing.expectEqual(@as(u32, 12), a2.capture_steps);
    try std.testing.expectEqual(@as(u32, 3), a2.lookahead);
    try std.testing.expectEqualStrings("all48.mlpackage", a2.ane_predictor_path.?);
    try std.testing.expect(!a2.verify_crcs);

    try std.testing.expectError(error.InvalidIoBackend, parseIoBackend("uring"));
    try std.testing.expectError(error.InvalidPrefillMode, aminfer.qwen3.PrefillMode.parse("cpu"));
}

test "M5 CLI parsers handle --pearl, --ngram-nvme on spec-decode and aminfer serve flags" {
    const spec = try parseSpecDecodeArgs(&.{
        "--amf",                 "14b.amf",
        "--config",              "14b.json",
        "--tokenizer",           "tok.json",
        "--draft-amf",           "0.6b.amf",
        "--draft-config",        "0.6b.json",
        "--draft-mode",          "small",
        "--pearl",               "on",
        "--pearl-min-target-ms", "35.5",
        "--ngram-nvme",          "repo.ang",
        "--ngram-cache-pages",   "64",
    });
    try std.testing.expectEqual(aminfer.engine.PearlMode.on, spec.pearl_mode);
    try std.testing.expectApproxEqAbs(@as(f64, 35.5), spec.pearl_min_target_ms, 1e-6);
    try std.testing.expectEqualStrings("repo.ang", spec.ngram_nvme_path.?);
    try std.testing.expectEqual(@as(usize, 64), spec.ngram_cache_pages);

    const srv = try parseServeArgs(&.{
        "--amf",                 "0.6b.amf",
        "--config",              "0.6b.json",
        "--tokenizer",           "tok.json",
        "--host",                "127.0.0.1",
        "--port",                "0",
        "--model-id",            "qwen3-0.6b",
        "--max-seq-len",         "2048",
        "--max-conns",           "16",
        "--max-active-requests", "8",
        "--draft-mode",          "l1",
        "--pearl",               "auto",
        "--ngram-nvme",          "repo.ang",
    });
    try std.testing.expectEqualStrings("0.6b.amf", srv.amf_path);
    try std.testing.expectEqualStrings("127.0.0.1", srv.host);
    try std.testing.expectEqual(@as(u16, 0), srv.port);
    try std.testing.expectEqualStrings("qwen3-0.6b", srv.model_id.?);
    try std.testing.expectEqual(@as(u32, 2048), srv.max_seq_len);
    try std.testing.expectEqual(@as(usize, 16), srv.max_conns);
    try std.testing.expectEqual(@as(usize, 8), srv.max_active_requests);
    try std.testing.expectEqual(aminfer.draft.DraftMode.l1_only, srv.draft_mode.?);
    try std.testing.expectEqual(aminfer.engine.PearlMode.auto, srv.pearl_mode);
    try std.testing.expectEqualStrings("repo.ang", srv.ngram_nvme_path.?);

    try std.testing.expectError(error.InvalidPearlMode, parseServeArgs(&.{
        "--amf",       "0.6b.amf",
        "--config",    "0.6b.json",
        "--tokenizer", "tok.json",
        "--pearl",     "always",
    }));
}

test "M6 CLI parsers handle --ple-amf, --max-loops, --loop-adapter-amf, --loop-early-exit, self-recurrent & sme2" {
    const dec = try parseDecodeArgs(&.{
        "--amf",              "qwen4.amf",
        "--config",           "qwen4.json",
        "--tokenizer",        "tok.json",
        "--prompt",           "hello",
        "--ple-amf",          "ple_0.amf",
        "--ple-amf",          "ple_1.amf",
        "--max-loops",        "3",
        "--loop-adapter-amf", "steplora.amf",
        "--loop-early-exit",
    });
    try std.testing.expectEqual(@as(usize, 2), dec.m6.ple_amf_count);
    try std.testing.expectEqualStrings("ple_0.amf", dec.m6.pleSlice()[0]);
    try std.testing.expectEqualStrings("ple_1.amf", dec.m6.pleSlice()[1]);
    try std.testing.expectEqual(@as(?u32, 3), dec.m6.max_loops);
    try std.testing.expectEqualStrings("steplora.amf", dec.m6.loop_adapter_amf_path.?);
    try std.testing.expect(dec.m6.loop_early_exit);

    const spec = try parseSpecDecodeArgs(&.{
        "--amf",        "looplm.amf",
        "--config",     "looplm.json",
        "--tokenizer",  "tok.json",
        "--draft-mode", "self-recurrent",
        "--placement",  "sme2",
        "--max-loops",  "4",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.self_recurrent, spec.draft_mode.?);
    try std.testing.expectEqual(aminfer.draft.Placement.cpu_sme2, spec.placement);
    try std.testing.expectEqual(@as(?u32, 4), spec.m6.max_loops);

    const srv = try parseServeArgs(&.{
        "--amf",        "qwen4.amf",
        "--config",     "qwen4.json",
        "--tokenizer",  "tok.json",
        "--draft-mode", "self-recurrent",
        "--placement",  "sme2",
        "--ple-amf",    "ple_0.amf",
        "--max-loops",  "2",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.self_recurrent, srv.draft_mode.?);
    try std.testing.expectEqual(aminfer.draft.Placement.cpu_sme2, srv.placement);
    try std.testing.expectEqual(@as(usize, 1), srv.m6.ple_amf_count);
    try std.testing.expectEqual(@as(?u32, 2), srv.m6.max_loops);
}

test "M6.5 CLI parsers handle --batch-mode, --prefix-cache-chunks, --kv-retire-q8-after-chunks, --ngram-pack, --image and --vt-test-video" {
    const dec = try parseDecodeArgs(&.{
        "--amf",                       "qwen4.amf",
        "--config",                    "qwen4.json",
        "--tokenizer",                 "tok.json",
        "--prompt",                    "describe frame",
        "--kv-retire-q8-after-chunks", "2",
        "--image",                     "sample.png",
        "--vt-test-video",             "hevc",
    });
    try std.testing.expectEqual(@as(u32, 2), dec.kv_retire_q8_after_chunks);
    try std.testing.expectEqualStrings("sample.png", dec.image_path.?);
    try std.testing.expectEqual(aminfer.metal.VtCodec.hevc, dec.vt_test_video.?);

    const bdec = try parseBenchDecodeArgs(&.{
        "--amf",                       "30b.amf",
        "--config",                    "config.json",
        "--kv-retire-q8-after-chunks", "4",
    });
    try std.testing.expectEqual(@as(u32, 4), bdec.kv_retire_q8_after_chunks);

    const spec = try parseSpecDecodeArgs(&.{
        "--amf",                       "0.6b.amf",
        "--config",                    "0.6b.json",
        "--tokenizer",                 "tok.json",
        "--kv-retire-q8-after-chunks", "1",
    });
    try std.testing.expectEqual(@as(u32, 1), spec.kv_retire_q8_after_chunks);

    const srv = try parseServeArgs(&.{
        "--amf",                       "0.6b.amf",
        "--config",                    "0.6b.json",
        "--tokenizer",                 "tok.json",
        "--batch-mode",                "continuous",
        "--prefix-cache-chunks",       "24",
        "--kv-retire-q8-after-chunks", "2",
        "--ngram-pack",                "repo=/models/repo.ang",
        "--ngram-pack",                "docs=/models/docs.ang",
    });
    try std.testing.expectEqual(ServeBatchMode.continuous, srv.batch_mode);
    try std.testing.expectEqual(@as(u32, 24), srv.prefix_cache_chunks);
    try std.testing.expectEqual(@as(u32, 2), srv.kv_retire_q8_after_chunks);
    try std.testing.expectEqual(@as(usize, 2), srv.ngram_pack_count);
    try std.testing.expectEqualStrings("repo", srv.ngram_packs[0].domain);
    try std.testing.expectEqualStrings("/models/repo.ang", srv.ngram_packs[0].path);
    try std.testing.expectEqualStrings("docs", srv.ngram_packs[1].domain);
    try std.testing.expectEqualStrings("/models/docs.ang", srv.ngram_packs[1].path);

    try std.testing.expectError(error.InvalidBatchMode, parseServeArgs(&.{
        "--amf",        "0.6b.amf",
        "--config",     "0.6b.json",
        "--tokenizer",  "tok.json",
        "--batch-mode", "parallel",
    }));
    try std.testing.expectError(error.InvalidNgramPackSpec, parseServeArgs(&.{
        "--amf",        "0.6b.amf",
        "--config",     "0.6b.json",
        "--tokenizer",  "tok.json",
        "--ngram-pack", "missing_equals.ang",
    }));
    try std.testing.expectError(error.InvalidVtCodec, parseDecodeArgs(&.{
        "--amf",           "qwen4.amf",
        "--config",        "qwen4.json",
        "--tokenizer",     "tok.json",
        "--vt-test-video", "vp9",
    }));
}

test "M6.8 CLI parsers handle --gpu-prefill-mode, --strict-live-ram, --decode-share, --adaptive-prefill-narrow and --message-boundary-cache" {
    const dec = try parseDecodeArgs(&.{
        "--amf",              "m.amf",
        "--config",           "c.json",
        "--tokenizer",        "t.json",
        "--gpu-prefill-mode", "tree64",
        "--strict-live-ram",
    });
    try std.testing.expectEqual(aminfer.qwen3.GpuPrefillMode.tree64, dec.gpu_prefill_mode);
    try std.testing.expect(dec.strict_live_ram);

    const dec_def = try parseDecodeArgs(&.{ "--amf", "m.amf", "--config", "c.json", "--tokenizer", "t.json" });
    try std.testing.expectEqual(aminfer.qwen3.GpuPrefillMode.wide, dec_def.gpu_prefill_mode);
    try std.testing.expect(!dec_def.strict_live_ram);

    const bdec = try parseBenchDecodeArgs(&.{
        "--amf",              "m.amf",
        "--config",           "c.json",
        "--gpu-prefill-mode", "wide",
        "--strict-live-ram",
    });
    try std.testing.expectEqual(aminfer.qwen3.GpuPrefillMode.wide, bdec.gpu_prefill_mode);
    try std.testing.expect(bdec.strict_live_ram);

    const spec = try parseSpecDecodeArgs(&.{
        "--amf",              "m.amf",
        "--config",           "c.json",
        "--tokenizer",        "t.json",
        "--gpu-prefill-mode", "tree64",
        "--strict-live-ram",
    });
    try std.testing.expectEqual(aminfer.qwen3.GpuPrefillMode.tree64, spec.gpu_prefill_mode);
    try std.testing.expect(spec.strict_live_ram);

    const srv = try parseServeArgs(&.{
        "--amf",              "m.amf",
        "--config",           "c.json",
        "--tokenizer",        "t.json",
        "--gpu-prefill-mode", "wide",
        "--strict-live-ram",  "--decode-share",
        "0.65",               "--adaptive-prefill-narrow",
        "off",                "--message-boundary-cache",
        "off",
    });
    try std.testing.expectEqual(aminfer.qwen3.GpuPrefillMode.wide, srv.gpu_prefill_mode);
    try std.testing.expect(srv.strict_live_ram);
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), srv.decode_share, 1e-6);
    try std.testing.expect(!srv.adaptive_prefill_narrow);
    try std.testing.expect(!srv.message_boundary_cache);

    const srv_def = try parseServeArgs(&.{ "--amf", "m.amf", "--config", "c.json", "--tokenizer", "t.json" });
    try std.testing.expectEqual(aminfer.qwen3.GpuPrefillMode.wide, srv_def.gpu_prefill_mode);
    try std.testing.expectApproxEqAbs(@as(f32, 0.50), srv_def.decode_share, 1e-6);
    try std.testing.expect(srv_def.adaptive_prefill_narrow);
    try std.testing.expect(srv_def.message_boundary_cache);
    try std.testing.expect(!srv_def.max_active_requests_explicit);

    const srv_exp = try parseServeArgs(&.{
        "--amf",                 "m.amf",
        "--config",              "c.json",
        "--tokenizer",           "t.json",
        "--max-active-requests", "3",
    });
    try std.testing.expect(srv_exp.max_active_requests_explicit);
    try std.testing.expectEqual(@as(usize, 3), srv_exp.max_active_requests);
    try std.testing.expectEqual(@as(usize, 2), autoClampServeBatchSlots(8, false, 10240, 0, 16, 28));
    try std.testing.expectEqual(@as(usize, 8), autoClampServeBatchSlots(8, false, 2048, 0, 16, 28));
    try std.testing.expectEqual(@as(usize, 3), autoClampServeBatchSlots(3, true, 10240, 0, 16, 28));

    try std.testing.expectError(error.InvalidGpuPrefillMode, parseDecodeArgs(&.{
        "--amf",              "m.amf",
        "--config",           "c.json",
        "--tokenizer",        "t.json",
        "--gpu-prefill-mode", "chunk128",
    }));
    try std.testing.expectError(error.InvalidDecodeShare, parseServeArgs(&.{
        "--amf",          "m.amf",
        "--config",       "c.json",
        "--tokenizer",    "t.json",
        "--decode-share", "1.25",
    }));
    try std.testing.expectError(error.InvalidOnOff, parseServeArgs(&.{
        "--amf",                     "m.amf",
        "--config",                  "c.json",
        "--tokenizer",               "t.json",
        "--adaptive-prefill-narrow", "maybe",
    }));
}

test "M6.9 CLI parsers handle --prefill-matmul-backend, --strict-nax, and --bus-bandwidth-gbs across all subcommands" {
    // Default M6.9 flags (`probe` / `bench-m69`).
    const m69_def = try parseM69Args(&.{});
    try std.testing.expectEqual(aminfer.dequant.PrefillBackendMode.auto, m69_def.prefill_backend_mode);
    try std.testing.expect(!m69_def.strict_nax);
    try std.testing.expectEqual(@as(?f64, null), m69_def.bus_bandwidth_gbs);

    const m69_exp = try parseM69Args(&.{
        "--prefill-matmul-backend", "nax",
        "--strict-nax",             "--bus-bandwidth-gbs",
        "546.5",
    });
    try std.testing.expectEqual(aminfer.dequant.PrefillBackendMode.nax, m69_exp.prefill_backend_mode);
    try std.testing.expect(m69_exp.strict_nax);
    try std.testing.expectApproxEqAbs(@as(f64, 546.5), m69_exp.bus_bandwidth_gbs.?, 1e-6);

    const dec = try parseDecodeArgs(&.{
        "--amf",                    "m.amf",
        "--config",                 "c.json",
        "--tokenizer",              "t.json",
        "--prefill-matmul-backend", "simdgroup",
        "--bus-bandwidth-gbs",      "273.0",
    });
    try std.testing.expectEqual(aminfer.dequant.PrefillBackendMode.simdgroup, dec.m69.prefill_backend_mode);
    try std.testing.expect(!dec.m69.strict_nax);
    try std.testing.expectApproxEqAbs(@as(f64, 273.0), dec.m69.bus_bandwidth_gbs.?, 1e-6);

    const bdec = try parseBenchDecodeArgs(&.{
        "--amf",                    "m.amf",
        "--config",                 "c.json",
        "--prefill-matmul-backend", "nax",
        "--strict-nax",             "--bus-bandwidth-gbs",
        "800",
    });
    try std.testing.expectEqual(aminfer.dequant.PrefillBackendMode.nax, bdec.m69.prefill_backend_mode);
    try std.testing.expect(bdec.m69.strict_nax);
    try std.testing.expectApproxEqAbs(@as(f64, 800.0), bdec.m69.bus_bandwidth_gbs.?, 1e-6);

    const spec = try parseSpecDecodeArgs(&.{
        "--amf",                    "m.amf",
        "--config",                 "c.json",
        "--tokenizer",              "t.json",
        "--prefill-matmul-backend", "auto",
        "--strict-nax",             "--bus-bandwidth-gbs",
        "153.6",
    });
    try std.testing.expectEqual(aminfer.dequant.PrefillBackendMode.auto, spec.m69.prefill_backend_mode);
    try std.testing.expect(spec.m69.strict_nax);
    try std.testing.expectApproxEqAbs(@as(f64, 153.6), spec.m69.bus_bandwidth_gbs.?, 1e-6);

    const srv = try parseServeArgs(&.{
        "--amf",                    "m.amf",
        "--config",                 "c.json",
        "--tokenizer",              "t.json",
        "--prefill-matmul-backend", "simdgroup",
        "--strict-nax",             "--bus-bandwidth-gbs",
        "400.0",
    });
    try std.testing.expectEqual(aminfer.dequant.PrefillBackendMode.simdgroup, srv.m69.prefill_backend_mode);
    try std.testing.expect(srv.m69.strict_nax);
    try std.testing.expectApproxEqAbs(@as(f64, 400.0), srv.m69.bus_bandwidth_gbs.?, 1e-6);

    try std.testing.expectError(error.InvalidPrefillMatmulBackend, parseM69Args(&.{
        "--prefill-matmul-backend", "amx",
    }));
    try std.testing.expectError(error.InvalidBusBandwidthGbs, parseM69Args(&.{
        "--bus-bandwidth-gbs", "0",
    }));
    try std.testing.expectError(error.InvalidBusBandwidthGbs, parseM69Args(&.{
        "--bus-bandwidth-gbs", "-120.0",
    }));
    try std.testing.expectError(error.UnknownFlag, parseM69Args(&.{"--unknown"}));
}

test "M7 CLI parsers handle peer-worker, --peer/--rank/--world-size/--partition/--cluster-transport/--strict-tb5-rdma, and --draft-mode dspark" {
    const pw = try parsePeerWorkerArgs(&.{
        "--listen",            "127.0.0.1:19410",
        "--amf",               "model.amf",
        "--config",            "config.json",
        "--rank",              "1",
        "--world-size",        "2",
        "--partition",         "round-robin",
        "--cluster-transport", "tcp",
        "--max-requests",      "12",
    });
    try std.testing.expectEqual([4]u8{ 127, 0, 0, 1 }, pw.host);
    try std.testing.expectEqual(@as(u16, 19410), pw.port);
    try std.testing.expectEqual(@as(u16, 1), pw.rank);
    try std.testing.expectEqual(@as(u16, 2), pw.world_size);
    try std.testing.expectEqual(aminfer.expert_parallel.PartitionStrategy.round_robin, pw.partition);
    try std.testing.expectEqual(aminfer.transport.TransportKind.tb4_tcp, pw.transport_kind);
    try std.testing.expectEqual(@as(u32, 12), pw.max_requests);

    const dec = try parseDecodeArgs(&.{
        "--amf",               "model.amf",
        "--config",            "config.json",
        "--tokenizer",         "tok.json",
        "--peer",              "127.0.0.1:19410",
        "--peer",              "127.0.0.1:19411",
        "--rank",              "0",
        "--world-size",        "3",
        "--partition",         "contiguous",
        "--cluster-transport", "auto",
        "--shutdown-peers",
    });
    try std.testing.expect(dec.m7.hasPeers());
    try std.testing.expectEqual(@as(u16, 3), dec.m7.effectiveWorldSize());
    try std.testing.expect(dec.m7.shutdown_peers);
    var ep_buf: [aminfer.expert_parallel.MAX_WORLD_SIZE - 1]aminfer.expert_parallel.PeerEndpoint = undefined;
    const eps = try dec.m7.resolveEndpoints(&ep_buf);
    try std.testing.expectEqual(@as(usize, 2), eps.len);
    try std.testing.expectEqual(@as(u16, 1), eps[0].rank);
    try std.testing.expectEqual(@as(u16, 19410), eps[0].port);
    try std.testing.expectEqual(@as(u16, 2), eps[1].rank);
    try std.testing.expectEqual(@as(u16, 19411), eps[1].port);

    const spec = try parseSpecDecodeArgs(&.{
        "--amf",             "model.amf",
        "--config",          "config.json",
        "--tokenizer",       "tok.json",
        "--draft-mode",      "dspark",
        "--strict-tb5-rdma",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dspark, spec.draft_mode.?);
    try std.testing.expectEqual(aminfer.transport.TransportKind.tb5_rdma, spec.m7.effectiveTransport());

    const bdec = try parseBenchDecodeArgs(&.{
        "--amf",        "model.amf",
        "--config",     "config.json",
        "--peer",       "1=127.0.0.1:19412",
        "--world-size", "2",
    });
    try std.testing.expect(bdec.m7.hasPeers());
    const eps_b = try bdec.m7.resolveEndpoints(&ep_buf);
    try std.testing.expectEqual(@as(u16, 1), eps_b[0].rank);
    try std.testing.expectEqual(@as(u16, 19412), eps_b[0].port);

    try std.testing.expectError(error.InvalidPeerAddress, parsePeerWorkerArgs(&.{
        "--listen",     "not-an-ip",
        "--amf",        "m.amf",
        "--config",     "c.json",
        "--rank",       "1",
        "--world-size", "2",
    }));
    try std.testing.expectError(error.InvalidRank, parsePeerWorkerArgs(&.{
        "--listen",     "127.0.0.1:9000",
        "--amf",        "m.amf",
        "--config",     "c.json",
        "--rank",       "2",
        "--world-size", "2",
    }));
}

test "M7.5 CLI parsers handle W18 optional metadata flags, C18 --api-key/--unix-socket, W19 --lora, R10 --disk-prefix-cache, and C20 aminfer chat" {
    const srv = try parseServeArgs(&.{
        "--amf",               "single_file.amf",
        "--api-key",           "secret-token-123",
        "--unix-socket",       "/tmp/aminfer_m75.sock",
        "--lora",              "coder=coder_r8.amlora",
        "--lora",              "math=math_r8.amlora",
        "--disk-prefix-cache", "/tmp/aminfer_kv_cache",
    });
    try std.testing.expectEqualStrings("single_file.amf", srv.amf_path);
    try std.testing.expectEqual(@as(?[:0]const u8, null), srv.config_path);
    try std.testing.expectEqual(@as(?[:0]const u8, null), srv.tokenizer_path);
    try std.testing.expectEqualStrings("secret-token-123", srv.api_key.?);
    try std.testing.expectEqualStrings("/tmp/aminfer_m75.sock", srv.unix_socket_path.?);
    try std.testing.expectEqual(@as(usize, 2), srv.lora_spec_count);
    try std.testing.expectEqualStrings("coder", srv.lora_specs[0].name);
    try std.testing.expectEqualStrings("coder_r8.amlora", srv.lora_specs[0].path);
    try std.testing.expectEqualStrings("math", srv.lora_specs[1].name);
    try std.testing.expectEqualStrings("math_r8.amlora", srv.lora_specs[1].path);
    try std.testing.expectEqualStrings("/tmp/aminfer_kv_cache", srv.disk_prefix_cache_dir.?);

    const chat = try parseChatCliArgs(&.{
        "--model",             "single_file.amf",
        "--system",            "You are concise.",
        "--lora",              "coder=coder_r8.amlora",
        "--disk-prefix-cache", "/tmp/aminfer_chat_kv",
        "--no-think",          "--max-tokens",
        "128",                 "--temperature",
        "0.2",                 "--seed",
        "42",
    });
    try std.testing.expectEqualStrings("single_file.amf", chat.model_path.?);
    try std.testing.expectEqual(@as(?[:0]const u8, null), chat.config_path);
    try std.testing.expectEqual(@as(?[:0]const u8, null), chat.tokenizer_path);
    try std.testing.expectEqual(@as(usize, 1), chat.lora_spec_count);
    try std.testing.expectEqualStrings("coder", chat.lora_specs[0].name);
    try std.testing.expectEqualStrings("You are concise.", chat.chat_cfg.system_prompt);
    try std.testing.expectEqualStrings("/tmp/aminfer_chat_kv", chat.disk_prefix_cache_dir.?);
    try std.testing.expect(!chat.chat_cfg.enable_thinking);
    try std.testing.expectEqual(@as(u32, 128), chat.chat_cfg.max_tokens);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), chat.chat_cfg.temperature, 1e-6);
    try std.testing.expectEqual(@as(?u64, 42), chat.chat_cfg.seed);

    try std.testing.expectError(error.InvalidLoraSpec, parseLoraSpecArg("no_equals"));
    try std.testing.expectError(error.InvalidLoraSpec, parseLoraSpecArg("=missing_name.amlora"));

    // Verify ssh-style POSIX clustered boolean short flags across monitor, chat, decode, spec-decode, serve, and peer-worker.
    const mon_cfg = try aminfer.tui.MonitorConfig.parseArgs(&.{ "-1j", "-s", "127.0.0.1:9090", "-i", "750" });
    try std.testing.expect(mon_cfg.once);
    try std.testing.expect(mon_cfg.json);
    try std.testing.expectEqual(@as(u32, 750), mon_cfg.interval_ms);
    try std.testing.expectEqualStrings("127.0.0.1:9090", mon_cfg.server_addr.?);

    const chat_posix = try parseChatCliArgs(&.{ "-CHqNSV", "-m", "single_file.amf", "-L", "sql=sql.amlora", "-D", "/tmp/kv" });
    try std.testing.expect(!chat_posix.chat_cfg.use_color);
    try std.testing.expectEqual(aminfer.chat_repl.ThinkDisplayMode.hidden, chat_posix.chat_cfg.think_display);
    try std.testing.expect(!chat_posix.chat_cfg.show_stats);
    try std.testing.expect(!chat_posix.chat_cfg.enable_thinking);
    try std.testing.expect(chat_posix.strict_live_ram);
    try std.testing.expect(!chat_posix.verify_crcs);
    try std.testing.expectEqualStrings("/tmp/kv", chat_posix.disk_prefix_cache_dir.?);

    const dec_posix = try parseDecodeArgs(&.{ "-AEelNRSV", "-m", "m.amf", "-p", "hi", "-n", "32" });
    try std.testing.expect(!dec_posix.enable_ane_predictor);
    try std.testing.expect(dec_posix.m6.loop_early_exit);
    try std.testing.expect(dec_posix.ignore_eos);
    try std.testing.expect(dec_posix.m7.shutdown_peers);
    try std.testing.expect(dec_posix.m69.strict_nax);
    try std.testing.expect(dec_posix.m7.strict_tb5_rdma);
    try std.testing.expect(dec_posix.strict_live_ram);
    try std.testing.expect(!dec_posix.verify_crcs);
    try std.testing.expectEqual(@as(u32, 32), dec_posix.max_tokens);

    const spec_posix = try parseSpecDecodeArgs(&.{ "-AEelNPRSV", "-m", "m.amf", "-p", "hi", "-M", "dspark" });
    try std.testing.expect(!spec_posix.enable_pruning);
    try std.testing.expect(!spec_posix.enable_ane_predictor);
    try std.testing.expect(spec_posix.m6.loop_early_exit);
    try std.testing.expect(spec_posix.ignore_eos);
    try std.testing.expect(spec_posix.m7.shutdown_peers);
    try std.testing.expect(spec_posix.m69.strict_nax);
    try std.testing.expect(spec_posix.m7.strict_tb5_rdma);
    try std.testing.expect(spec_posix.strict_live_ram);
    try std.testing.expect(!spec_posix.verify_crcs);

    const srv_posix = try parseServeArgs(&.{ "-ABEMNPSV", "-m", "m.amf", "-p", "8081", "-u", "/tmp/s.sock", "-a", "k1" });
    try std.testing.expect(!srv_posix.enable_ane_predictor);
    try std.testing.expect(!srv_posix.message_boundary_cache);
    try std.testing.expect(srv_posix.m6.loop_early_exit);
    try std.testing.expect(!srv_posix.adaptive_prefill_narrow);
    try std.testing.expect(srv_posix.m69.strict_nax);
    try std.testing.expect(!srv_posix.enable_pruning);
    try std.testing.expect(srv_posix.strict_live_ram);
    try std.testing.expect(!srv_posix.verify_crcs);
    try std.testing.expectEqual(@as(u16, 8081), srv_posix.port);
}

test "M8.1 CLI flags parse act-quant, reasoning-effort, HTTP limits, and quality-gate" {
    const dec = try parseDecodeArgs(&.{
        "-m",                 "m.amf",
        "-p",                 "2+2=?",
        "--act-quant",        "fouroversix_mae",
        "--reasoning-effort", "high",
    });
    try std.testing.expectEqual(aminfer.quant_formats.ActQuantPolicy.fouroversix_mae, dec.m81.act_quant_policy);
    try std.testing.expectEqual(@as(?aminfer.chat_template.ReasoningEffort, .high), dec.m81.reasoning_effort);

    const spec = try parseSpecDecodeArgs(&.{
        "-m",                  "m.amf",
        "-p",                  "hi",
        "--act-quant=emulate", "--reasoning-effort=0.45",
    });
    try std.testing.expectEqual(aminfer.quant_formats.ActQuantPolicy.emulate, spec.m81.act_quant_policy);
    try std.testing.expectApproxEqAbs(@as(f64, 0.45), spec.m81.reasoning_effort.?.numeric, 1e-6);

    const srv = try parseServeArgs(&.{
        "-m",                     "m.amf",
        "--act-quant",            "mxfp8_g32",
        "--max-response-bytes",   "524288",
        "--http-read-timeout-ms", "15000",
    });
    try std.testing.expectEqual(aminfer.quant_formats.ActQuantPolicy.mxfp8_g32, srv.m81.act_quant_policy);
    try std.testing.expectEqual(@as(?usize, 524288), srv.m81.max_response_bytes);
    try std.testing.expectEqual(@as(u32, 15000), srv.m81.http_read_timeout_ms);

    const chat_cli = try parseChatCliArgs(&.{
        "-m",                 "m.amf",
        "--act-quant",        "fp8_g128",
        "--reasoning-effort", "xhigh",
    });
    try std.testing.expectEqual(aminfer.quant_formats.ActQuantPolicy.fp8_g128, chat_cli.act_quant_policy);
    try std.testing.expectEqual(@as(?aminfer.chat_template.ReasoningEffort, .xhigh), chat_cli.chat_cfg.reasoning_effort);

    const qg = try parseQualityGateArgs(&.{
        "--ref",          "ref.amf",
        "--cand",         "cand.amf",
        "--config",       "config.json",
        "--tokenizer",    "tokenizer.json",
        "--act-quant",    "nvfp4_g16",
        "--steps",        "12",
        "--no-synthetic",
    });
    try std.testing.expectEqualStrings("ref.amf", qg.ref_amf_path.?);
    try std.testing.expectEqualStrings("cand.amf", qg.cand_amf_path.?);
    try std.testing.expectEqual(aminfer.quant_formats.ActQuantPolicy.nvfp4_g16, qg.act_quant_policy);
    try std.testing.expectEqual(@as(u32, 12), qg.steps);
    try std.testing.expect(!qg.include_synthetic_sweep);
    try std.testing.expectError(error.MissingRequiredFlag, parseQualityGateArgs(&.{ "--ref", "only_ref.amf" }));
    try std.testing.expectError(error.InvalidActQuantPolicy, parseQualityGateArgs(&.{ "--act-quant", "bogus" }));

    const gpa = std.testing.allocator;
    const ink_tpl = aminfer.chat_template.ChatTemplate.preset(.inkling2);
    const rendered_ink = try renderPromptWithChatTemplateAlloc(gpa, &ink_tpl, "Solve 6*7", .{ .numeric = 0.5 });
    defer gpa.free(rendered_ink);
    try std.testing.expect(std.mem.indexOf(u8, rendered_ink, "Solve 6*7") != null);

    const hy_tpl = aminfer.chat_template.ChatTemplate.preset(.hy4);
    const rendered_hy = try renderPromptWithChatTemplateAlloc(gpa, &hy_tpl, "Explain M4", .high);
    defer gpa.free(rendered_hy);
    try std.testing.expect(std.mem.indexOf(u8, rendered_hy, "reasoning_effort:high") != null);
}

test "M8.25 CLI flags parse --sme2-controllers and bench-m825 options" {
    const dec = try parseDecodeArgs(&.{
        "-m",
        "m.amf",
        "-p",
        "hi",
        "--sme2-controllers",
        "--dump-router-trace",
        "/tmp/trace.jsonl",
    });
    try std.testing.expect(dec.use_sme2_controllers);
    try std.testing.expectEqualStrings("/tmp/trace.jsonl", dec.dump_router_trace_path.?);

    const spec = try parseSpecDecodeArgs(&.{
        "-m",
        "m.amf",
        "-p",
        "hi",
        "-M",
        "dflare",
        "--sme2-controllers",
    });
    try std.testing.expect(spec.use_sme2_controllers);

    const b = try parseM825Args(&.{
        "--models-dir",
        "/tmp/models",
        "--option",
        "b",
        "--skip-synth",
        "--kl-steps",
        "12",
        "--capture-trace",
        "/tmp/rt.jsonl",
        "--coding-out",
        "/tmp/code.jsonl",
        "--spec-tree-nodes",
        "4",
        "--skip-m4-spec",
    });
    try std.testing.expectEqualStrings("/tmp/models", b.cfg.models_dir.?);
    try std.testing.expectEqual(aminfer.bench.m825.OptionSelect.b, b.cfg.option);
    try std.testing.expect(!b.cfg.include_synth_gate);
    try std.testing.expectEqual(@as(u32, 12), b.cfg.kl_steps_per_prompt);
    try std.testing.expectEqualStrings("/tmp/rt.jsonl", b.cfg.capture_trace_path.?);
    try std.testing.expectEqualStrings("/tmp/code.jsonl", b.cfg.coding_out_path.?);
    try std.testing.expectEqual(@as(u16, 4), b.cfg.spec_tree_nodes);
    try std.testing.expect(!b.cfg.include_m4_spec);
}

test "M8.1 BatchServeRunner preserves Inkling 2 special structural tags, registers template EOS, and injects thinking cutoff" {
    const gpa = std.testing.allocator;
    const ink_tok_json =
        \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"<|pad|>":2,"<|message_model|>":3,"<|content_text|>":4,"<|content_model_end_sampling|>":5,"<|content_thinking|>":6,"<|end_message|>":7,"<|content_invoke_tool_json|>":8},"merges":[]},"added_tokens":[
        \\{"id":2,"content":"<|pad|>","special":true},
        \\{"id":3,"content":"<|message_model|>","special":true},
        \\{"id":4,"content":"<|content_text|>","special":true},
        \\{"id":5,"content":"<|content_model_end_sampling|>","special":true},
        \\{"id":6,"content":"<|content_thinking|>","special":true},
        \\{"id":7,"content":"<|end_message|>","special":true},
        \\{"id":8,"content":"<|content_invoke_tool_json|>","special":true}]}
    ;
    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(gpa, ink_tok_json);
    defer tok.deinit(gpa);
    const ink_tpl = aminfer.chat_template.ChatTemplate.preset(.inkling2);

    const DummyBackend = struct {
        fn prefill(_: *anyopaque, _: *const aminfer.batch_scheduler.PrefillChunkView) aminfer.batch_scheduler.BackendError!aminfer.batch_scheduler.PrefillResult {
            return .{ .first_token = 0 };
        }
        fn decode(_: *anyopaque, view: *const aminfer.batch_scheduler.BatchStepView, out: []u32) aminfer.batch_scheduler.BackendError!void {
            for (0..view.batchSize()) |i| out[i] = 0;
        }
        fn release(_: *anyopaque, _: u16, _: u64) void {}
    };
    var dummy_ctx: u8 = 0;
    const backend: aminfer.batch_scheduler.BatchBackend = .{
        .ctx = &dummy_ctx,
        .prefillSlotFn = DummyBackend.prefill,
        .stepDecodeBatchFn = DummyBackend.decode,
        .releaseSlotFn = DummyBackend.release,
    };

    var br = try BatchServeRunner.init(gpa, backend, null, &tok, ink_tpl, @intCast(tok.vocabSize()), null, null, 64);
    defer br.deinit(gpa);

    // 1. Template EOS (`<|content_model_end_sampling|>` = 5) registered in `stop_tokens`!
    var has_ink_eos = false;
    for (br.stop_tokens[0..br.stop_token_count]) |sid| {
        if (sid == 5) has_ink_eos = true;
    }
    try std.testing.expect(has_ink_eos);

    // 2. Structural `"special": true` tags pass through `detokenizeCallback`, while `<|pad|>` is stripped!
    var dummy_buf: [64]u8 = undefined;
    try std.testing.expectEqualStrings("", BatchServeRunner.detokenizeCallback(&br, 2, &dummy_buf));
    try std.testing.expectEqualStrings("<|message_model|>", BatchServeRunner.detokenizeCallback(&br, 3, &dummy_buf));
    try std.testing.expectEqualStrings("<|content_text|>", BatchServeRunner.detokenizeCallback(&br, 4, &dummy_buf));
    try std.testing.expectEqualStrings("<|content_thinking|>", BatchServeRunner.detokenizeCallback(&br, 6, &dummy_buf));
    try std.testing.expectEqualStrings("<|end_message|>", BatchServeRunner.detokenizeCallback(&br, 7, &dummy_buf));
    try std.testing.expectEqualStrings("<|content_invoke_tool_json|>", BatchServeRunner.detokenizeCallback(&br, 8, &dummy_buf));

    // 3. Pre-tokenized Inkling 2 thinking-close injection sequence: `[7, 3, 4]`
    //    (`<|end_message|><|message_model|><|content_text|>`)!
    try std.testing.expectEqualSlices(u32, &.{ 7, 3, 4 }, br.thinking_close_ids[0..br.thinking_close_len]);

    // 4. Active `thinking_budget_tokens` cutoff injects `[7, 3, 4]` into `stepDecodeBatchCallback`!
    const srv = try aminfer.server.Server.init(gpa, .{
        .port = 0,
        .model_id = "inkling-2-test",
        .chat_template = ink_tpl,
        .apply_qos = false,
    });
    defer srv.deinit(gpa);
    br.server_ptr = srv;
    srv.batch_slot_streams[0].thinking_budget_reached.store(true, .release);

    const sids = [_]u16{0};
    const rids = [_]u64{1};
    const utags = [_]u64{0};
    const in_t = [_]u32{0};
    const spos = [_]u32{4};
    const temps = [_]f32{0.0};
    var rng0 = try aminfer.rng.RequestRng.init(1);
    const rngs = [_]*aminfer.rng.RequestRng{&rng0};
    const ndoms = [_][]const u8{""};
    const phs = [_]u64{0};
    const view: aminfer.batch_scheduler.BatchStepView = .{
        .slot_ids = &sids,
        .request_ids = &rids,
        .user_tags = &utags,
        .input_tokens = &in_t,
        .seq_positions = &spos,
        .temperatures = &temps,
        .rngs = &rngs,
        .ngram_domains = &ndoms,
        .prefix_handles = &phs,
    };
    var out_t = [_]u32{99};
    try BatchServeRunner.stepDecodeBatchCallback(&br, &view, &out_t);
    try std.testing.expectEqual(@as(u32, 7), out_t[0]); // <|end_message|>
    try BatchServeRunner.stepDecodeBatchCallback(&br, &view, &out_t);
    try std.testing.expectEqual(@as(u32, 3), out_t[0]); // <|message_model|>
    try BatchServeRunner.stepDecodeBatchCallback(&br, &view, &out_t);
    try std.testing.expectEqual(@as(u32, 4), out_t[0]); // <|content_text|>
    try BatchServeRunner.stepDecodeBatchCallback(&br, &view, &out_t);
    try std.testing.expectEqual(@as(u32, 0), out_t[0]); // resumes normal model output
}

test "M8.15 C18 BatchServeRunner wires DefaultPenaltyTracker constrained gating, prompt recording, and penalty logit adjustment" {
    const gpa = std.testing.allocator;
    const tok_json =
        \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]},"added_tokens":[]}
    ;
    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(gpa, tok_json);
    defer tok.deinit(gpa);
    const tpl = aminfer.chat_template.ChatTemplate.preset(.chatml);

    const RecordingBackend = struct {
        last_prefill_temp: f32 = -1.0,
        last_decode_temp: f32 = -1.0,
        fn lookup(_: *anyopaque, _: u16, _: []const u32) aminfer.batch_scheduler.PrefixLookupResult {
            return .{};
        }
        fn prefill(ctx: *anyopaque, chunk: *const aminfer.batch_scheduler.PrefillChunkView) aminfer.batch_scheduler.BackendError!aminfer.batch_scheduler.PrefillResult {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.last_prefill_temp = chunk.temperature;
            return .{ .first_token = 0 };
        }
        fn decode(ctx: *anyopaque, view: *const aminfer.batch_scheduler.BatchStepView, out: []u32) aminfer.batch_scheduler.BackendError!void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (view.batchSize() > 0) self.last_decode_temp = view.temperatures[0];
            for (0..view.batchSize()) |i| out[i] = 0;
        }
        fn release(_: *anyopaque, _: u16, _: u64) void {}
    };

    var rec = RecordingBackend{};
    const backend_with_lookup: aminfer.batch_scheduler.BatchBackend = .{
        .ctx = &rec,
        .lookupPrefixFn = RecordingBackend.lookup,
        .prefillSlotFn = RecordingBackend.prefill,
        .stepDecodeBatchFn = RecordingBackend.decode,
        .releaseSlotFn = RecordingBackend.release,
    };

    var br = try BatchServeRunner.init(gpa, backend_with_lookup, null, &tok, tpl, @intCast(tok.vocabSize()), null, null, 64);
    defer br.deinit(gpa);

    var rng = try aminfer.rng.RequestRng.init(42);
    var out_tokens: [16]u32 = undefined;

    // 1. Unconstrained greedy job (no penalties) keeps `constrained == false`.
    const greedy_job: aminfer.server.InferenceJob = .{
        .slot_index = 0,
        .generation = 1,
        .request_id = 1,
        .endpoint = .chat_completions,
        .prompt = "ab",
        .rng = &rng,
        .seed_used = 42,
        .seed_source = .explicit,
        .max_tokens = 8,
        .temperature = 0.0,
        .stream = false,
        .ignore_eos = true,
        .enable_thinking = false,
        .sampling = .{},
    };
    try std.testing.expect(!greedy_job.sampling.hasPenalties());
    _ = try BatchServeRunner.tokenizeWithBoundaryCallback(&br, &greedy_job, &out_tokens);
    _ = BatchServeRunner.lookupPrefixCallback(&br, 0, &.{ 0, 1 });
    try std.testing.expect(!br.slot_constraints[0].active);
    try std.testing.expectEqual(@as(usize, 0), br.slot_penalties[0].activeEntries().len);
    BatchServeRunner.releaseSlotCallback(&br, 0, 0);

    // 2. Penalty-only job (`T = 0.0` + `repetition_penalty = 2.0`, `presence_penalty = 1.5`)
    //    must activate constrained sampling via `SamplingParams.hasPenalties()`.
    const pen_sampling: aminfer.sampling.SamplingParams = .{
        .temperature = 0.0,
        .repetition_penalty = 2.0,
        .presence_penalty = 1.5,
        .frequency_penalty = 0.0,
    };
    try std.testing.expect(pen_sampling.hasPenalties());
    try std.testing.expect(!pen_sampling.isUnconstrainedGreedy());
    const pen_job: aminfer.server.InferenceJob = .{
        .slot_index = 0,
        .generation = 2,
        .request_id = 2,
        .endpoint = .chat_completions,
        .prompt = "aa",
        .rng = &rng,
        .seed_used = 42,
        .seed_source = .explicit,
        .max_tokens = 8,
        .temperature = 0.7,
        .stream = false,
        .ignore_eos = true,
        .enable_thinking = false,
        .sampling = pen_sampling,
    };
    const tok_res = try BatchServeRunner.tokenizeWithBoundaryCallback(&br, &pen_job, &out_tokens);
    try std.testing.expectEqual(@as(usize, 2), tok_res.prompt_len);

    // `lookupPrefixCallback` binds slot 0, records prompt tokens `[0, 0]`, and sets `prompt_recorded = true`.
    _ = BatchServeRunner.lookupPrefixCallback(&br, 0, out_tokens[0..tok_res.prompt_len]);
    try std.testing.expect(br.slot_constraints[0].active);
    try std.testing.expect(br.slot_constraints[0].prompt_recorded);
    try std.testing.expectEqual(@as(usize, 1), br.slot_penalties[0].activeEntries().len);
    try std.testing.expectEqual(@as(u32, 0), br.slot_penalties[0].activeEntries()[0].token_id);
    try std.testing.expectEqual(@as(u32, 2), br.slot_penalties[0].activeEntries()[0].count);

    // `prefillSlotCallback` must NOT double-record prompt tokens and must zero `chunk_eff.temperature = 0.0`.
    const pchunk: aminfer.batch_scheduler.PrefillChunkView = .{
        .slot_id = 0,
        .request_id = 2,
        .user_tag = 0,
        .tokens = out_tokens[0..tok_res.prompt_len],
        .start_pos = 0,
        .total_prompt_len = 2,
        .is_final_chunk = true,
        .prefix_handle = 0,
        .temperature = 0.7,
        .rng = &rng,
        .ngram_domain = "",
    };
    _ = try BatchServeRunner.prefillSlotCallback(&br, &pchunk);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), rec.last_prefill_temp, 1e-6);
    try std.testing.expectEqual(@as(u32, 2), br.slot_penalties[0].activeEntries()[0].count);

    // Penalty logit adjustment: seen token 0 has raw logit 4.0 -> penalized 4.0/2.0 - 1.5 = 0.5,
    // so unseen runner-up token 1 (logit 3.0) MUST win over token 0 and be recorded into `slot_penalties[0]`!
    const logits = [_]f16{ @floatCast(@as(f32, 4.0)), @floatCast(@as(f32, 3.0)), @floatCast(@as(f32, -2.0)), @floatCast(@as(f32, -2.0)) };
    const chosen = br.sampleSlotConstrained(0, &logits) orelse return error.TestUnexpectedResult;
    try std.testing.expectEqual(@as(u32, 1), chosen);
    try std.testing.expectEqual(@as(usize, 2), br.slot_penalties[0].activeEntries().len);

    // `stepDecodeBatchCallback` must zero `view.temperatures` for constrained slots before invoking inner backend.
    const sids = [_]u16{0};
    const rids = [_]u64{2};
    const utags = [_]u64{0};
    const in_t = [_]u32{chosen};
    const spos = [_]u32{2};
    const temps = [_]f32{0.8};
    const rngs = [_]*aminfer.rng.RequestRng{&rng};
    const ndoms = [_][]const u8{""};
    const phs = [_]u64{0};
    const view: aminfer.batch_scheduler.BatchStepView = .{
        .slot_ids = &sids,
        .request_ids = &rids,
        .user_tags = &utags,
        .input_tokens = &in_t,
        .seq_positions = &spos,
        .temperatures = &temps,
        .rngs = &rngs,
        .ngram_domains = &ndoms,
        .prefix_handles = &phs,
    };
    var next_out = [_]u32{99};
    try BatchServeRunner.stepDecodeBatchCallback(&br, &view, &next_out);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), rec.last_decode_temp, 1e-6);

    // `releaseSlotCallback` clears per-slot penalty state completely.
    BatchServeRunner.releaseSlotCallback(&br, 0, 0);
    try std.testing.expect(!br.slot_constraints[0].active);
    try std.testing.expectEqual(@as(usize, 0), br.slot_penalties[0].activeEntries().len);

    // 3. `lookupPrefixFn == null` fallback records prompt chunks inside `prefillSlotCallback`.
    var rec2 = RecordingBackend{};
    const backend_no_lookup: aminfer.batch_scheduler.BatchBackend = .{
        .ctx = &rec2,
        .lookupPrefixFn = null,
        .prefillSlotFn = RecordingBackend.prefill,
        .stepDecodeBatchFn = RecordingBackend.decode,
        .releaseSlotFn = RecordingBackend.release,
    };
    var br2 = try BatchServeRunner.init(gpa, backend_no_lookup, null, &tok, tpl, @intCast(tok.vocabSize()), null, null, 64);
    defer br2.deinit(gpa);
    _ = try BatchServeRunner.tokenizeWithBoundaryCallback(&br2, &pen_job, &out_tokens);
    _ = try BatchServeRunner.prefillSlotCallback(&br2, &pchunk);
    try std.testing.expect(br2.slot_constraints[0].prompt_recorded);
    try std.testing.expectEqual(@as(usize, 1), br2.slot_penalties[0].activeEntries().len);
    try std.testing.expectEqual(@as(u32, 2), br2.slot_penalties[0].activeEntries()[0].count);
}

test "M8.15 W8 decode --dump-router-trace CLI parsing, router-trace alignment, and C20 chat CLI forwarding" {
    const dec_space = try parseDecodeArgs(&.{
        "-m",                  "moe.amf",
        "-p",                  "hello",
        "--dump-router-trace", "/tmp/router_trace.jsonl",
    });
    try std.testing.expectEqualStrings("/tmp/router_trace.jsonl", dec_space.dump_router_trace_path.?);

    const dec_eq = try parseDecodeArgs(&.{
        "-m",                                       "moe.amf",
        "-p",                                       "hello",
        "--dump-router-trace=/tmp/router_eq.jsonl",
    });
    try std.testing.expectEqualStrings("/tmp/router_eq.jsonl", dec_eq.dump_router_trace_path.?);

    try std.testing.expectError(error.MissingFlagValue, parseDecodeArgs(&.{ "-m", "moe.amf", "--dump-router-trace" }));
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "-m", "moe.amf", "--dump-router-trace", "" }));
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "-m", "moe.amf", "--dump-router-trace=" }));

    // Verify W8 per-layer router trace stride (64 B = MAX_TOP_K * u32) and 16 KiB Apple page alignment.
    try std.testing.expectEqual(@as(usize, 64), @as(usize, aminfer.moe.MAX_TOP_K) * @sizeOf(u32));
    try std.testing.expectEqual(@as(usize, 16384), aminfer.page.APPLE_PAGE_SIZE);
    try std.testing.expectEqual(@as(usize, 0), aminfer.page.APPLE_PAGE_SIZE % 64);

    // Verify C20 sampling/penalty flags forward cleanly through `parseChatCliArgs`.
    const chat_def = try parseChatCliArgs(&.{ "-m", "m.amf" });
    try std.testing.expectEqual(@as(u32, 40), chat_def.chat_cfg.top_k);
    try std.testing.expectApproxEqAbs(@as(f32, 0.95), chat_def.chat_cfg.top_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), chat_def.chat_cfg.min_p, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 1.05), chat_def.chat_cfg.repetition_penalty, 1e-6);

    const chat_greedy = try parseChatCliArgs(&.{ "-m", "m.amf", "-t", "0" });
    const greedy_sp: aminfer.sampling.SamplingParams = .{
        .temperature = chat_greedy.chat_cfg.temperature,
        .top_k = chat_greedy.chat_cfg.top_k,
        .top_p = chat_greedy.chat_cfg.top_p,
        .min_p = chat_greedy.chat_cfg.min_p,
        .repetition_penalty = chat_greedy.chat_cfg.repetition_penalty,
        .presence_penalty = chat_greedy.chat_cfg.presence_penalty,
        .frequency_penalty = chat_greedy.chat_cfg.frequency_penalty,
    };
    try std.testing.expect(greedy_sp.isUnconstrainedGreedy());

    const chat_pen = try parseChatCliArgs(&.{
        "-m",                   "m.amf",
        "-t",                   "0",
        "--repetition-penalty", "1.12",
        "--presence-penalty",   "0.3",
        "--frequency-penalty",  "0.2",
        "--top-k",              "32",
        "--top-p",              "0.9",
        "--min-p",              "0.04",
    });
    const pen_sp: aminfer.sampling.SamplingParams = .{
        .temperature = chat_pen.chat_cfg.temperature,
        .top_k = chat_pen.chat_cfg.top_k,
        .top_p = chat_pen.chat_cfg.top_p,
        .min_p = chat_pen.chat_cfg.min_p,
        .repetition_penalty = chat_pen.chat_cfg.repetition_penalty,
        .presence_penalty = chat_pen.chat_cfg.presence_penalty,
        .frequency_penalty = chat_pen.chat_cfg.frequency_penalty,
    };
    try std.testing.expect(pen_sp.hasPenalties());
    try std.testing.expect(!pen_sp.isUnconstrainedGreedy());
}

test "M8.15 C18 BatchServeRunner isolates concurrent out-of-order slot binding and orphaned tokenizations" {
    const gpa = std.testing.allocator;
    const tok_json =
        \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3},"merges":[]},"added_tokens":[]}
    ;
    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(gpa, tok_json);
    defer tok.deinit(gpa);
    const tpl = aminfer.chat_template.ChatTemplate.preset(.chatml);

    const NoopBackend = struct {
        fn lookup(_: *anyopaque, _: u16, _: []const u32) aminfer.batch_scheduler.PrefixLookupResult {
            return .{};
        }
        fn prefill(_: *anyopaque, _: *const aminfer.batch_scheduler.PrefillChunkView) aminfer.batch_scheduler.BackendError!aminfer.batch_scheduler.PrefillResult {
            return .{ .first_token = 0 };
        }
        fn decode(_: *anyopaque, view: *const aminfer.batch_scheduler.BatchStepView, out: []u32) aminfer.batch_scheduler.BackendError!void {
            for (0..view.batchSize()) |i| out[i] = 0;
        }
        fn release(_: *anyopaque, _: u16, _: u64) void {}
    };
    var noop_ctx: u8 = 0;
    const backend: aminfer.batch_scheduler.BatchBackend = .{
        .ctx = &noop_ctx,
        .lookupPrefixFn = NoopBackend.lookup,
        .prefillSlotFn = NoopBackend.prefill,
        .stepDecodeBatchFn = NoopBackend.decode,
        .releaseSlotFn = NoopBackend.release,
    };

    var br = try BatchServeRunner.init(gpa, backend, null, &tok, tpl, @intCast(tok.vocabSize()), null, null, 64);
    defer br.deinit(gpa);

    var rng = try aminfer.rng.RequestRng.init(99);
    var slot0_buf: [16]u32 = undefined;
    var slot1_buf: [16]u32 = undefined;

    // 1. Orphaned tokenization on slot 0 (e.g. failed enqueueInPlace or cancelled queued slot)
    //    must NOT hijack slot 1 or shift subsequent requests.
    const orphan_job: aminfer.server.InferenceJob = .{
        .slot_index = 0,
        .generation = 1,
        .request_id = 100,
        .endpoint = .chat_completions,
        .prompt = "abcd",
        .rng = &rng,
        .seed_used = 99,
        .seed_source = .explicit,
        .max_tokens = 8,
        .temperature = 0.0,
        .stream = false,
        .ignore_eos = true,
        .enable_thinking = false,
        .sampling = .{ .repetition_penalty = 1.9 },
    };
    _ = try BatchServeRunner.tokenizeWithBoundaryCallback(&br, &orphan_job, &slot0_buf);

    // 2. Slot 1 is tokenized FIRST (unconstrained greedy), then slot 0 is reused for a
    //    penalized job, and slot 0 runs `lookupPrefixCallback` BEFORE slot 1.
    const job_slot1: aminfer.server.InferenceJob = .{
        .slot_index = 1,
        .generation = 2,
        .request_id = 101,
        .endpoint = .chat_completions,
        .prompt = "ab",
        .rng = &rng,
        .seed_used = 99,
        .seed_source = .explicit,
        .max_tokens = 8,
        .temperature = 0.0,
        .stream = false,
        .ignore_eos = true,
        .enable_thinking = false,
        .sampling = .{},
    };
    const res1 = try BatchServeRunner.tokenizeWithBoundaryCallback(&br, &job_slot1, &slot1_buf);

    const job_slot0: aminfer.server.InferenceJob = .{
        .slot_index = 0,
        .generation = 3,
        .request_id = 102,
        .endpoint = .chat_completions,
        .prompt = "cc",
        .rng = &rng,
        .seed_used = 99,
        .seed_source = .explicit,
        .max_tokens = 8,
        .temperature = 0.0,
        .stream = false,
        .ignore_eos = true,
        .enable_thinking = false,
        .sampling = .{ .presence_penalty = 1.25 },
    };
    const res0 = try BatchServeRunner.tokenizeWithBoundaryCallback(&br, &job_slot0, &slot0_buf);

    _ = BatchServeRunner.lookupPrefixCallback(&br, 0, slot0_buf[0..res0.prompt_len]);
    _ = BatchServeRunner.lookupPrefixCallback(&br, 1, slot1_buf[0..res1.prompt_len]);

    try std.testing.expectEqual(@as(u64, 102), br.slot_constraints[0].request_id);
    try std.testing.expect(br.slot_constraints[0].active);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), br.slot_constraints[0].sampling.presence_penalty, 1e-6);
    try std.testing.expectEqual(@as(usize, 1), br.slot_penalties[0].activeEntries().len);
    try std.testing.expectEqual(@as(u32, 2), br.slot_penalties[0].activeEntries()[0].token_id);

    try std.testing.expectEqual(@as(u64, 101), br.slot_constraints[1].request_id);
    try std.testing.expect(!br.slot_constraints[1].active);
    try std.testing.expectEqual(@as(usize, 0), br.slot_penalties[1].activeEntries().len);
}

test "m82: CLI parses --draft-mode dflare|dfly2, --vision-sidecar, and chat --reasoning-effort" {
    const spec_dflare = try parseSpecDecodeArgs(&.{
        "-m",             "inkling2.amf",
        "--draft-mode",   "dflare",
        "--draft-amf",    "dflare.amf",
        "--draft-config", "dflare_config.json",
        "-p",             "hello",
        "-n",             "16",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, spec_dflare.draft_mode.?);
    try std.testing.expectEqualStrings("dflare.amf", spec_dflare.draft_amf_path.?);
    try std.testing.expectEqualStrings("dflare_config.json", spec_dflare.draft_config_path.?);

    const spec_dfly2 = try parseSpecDecodeArgs(&.{
        "-m",           "hy4.amf",
        "--draft-mode", "dfly2",
        "-p",           "hello",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dfly2, spec_dfly2.draft_mode.?);

    const dec_vis = try parseDecodeArgs(&.{
        "-m",               "inkling2.amf",
        "--vision-sidecar", "inkling2-vision.amf",
        "-p",               "hi",
    });
    try std.testing.expectEqualStrings("inkling2-vision.amf", dec_vis.m6.vision_sidecar_path.?);

    const chat_hi = try parseChatCliArgs(&.{
        "-m",                 "inkling2.amf",
        "--reasoning-effort", "high",
        "--draft-mode",       "dflare",
        "-n",                 "32",
    });
    try std.testing.expectEqual(@as(?aminfer.chat_template.ReasoningEffort, .high), chat_hi.chat_cfg.reasoning_effort);
    try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, chat_hi.draft_mode.?);
}

test "benchmark CLI subcommands parse --models-dir and reject empty or missing values" {
    try std.testing.expectEqual(@as(?[:0]const u8, null), try parseModelsDirOnlyArgs(&.{}));
    try std.testing.expectEqualStrings(
        "/tmp/custom-models",
        (try parseModelsDirOnlyArgs(&.{ "--models-dir", "/tmp/custom-models" })).?,
    );
    try std.testing.expectEqualStrings(
        "/tmp/eq-models",
        (try parseModelsDirOnlyArgs(&.{"--models-dir=/tmp/eq-models"})).?,
    );
    try std.testing.expectError(error.MissingFlagValue, parseModelsDirOnlyArgs(&.{"--models-dir"}));
    try std.testing.expectError(error.InvalidFlagValue, parseModelsDirOnlyArgs(&.{ "--models-dir", "" }));
    try std.testing.expectError(error.InvalidFlagValue, parseModelsDirOnlyArgs(&.{"--models-dir="}));
    try std.testing.expectError(error.UnknownFlag, parseModelsDirOnlyArgs(&.{"--bogus"}));

    const real_cli = try parseBenchRealArgs(&.{
        "--skip-real",
        "--bus-bandwidth-gbs",
        "120.5",
        "--models-dir",
        "/opt/models",
    });
    try std.testing.expect(real_cli.skip_real_checkpoints);
    try std.testing.expectEqual(@as(?f64, 120.5), real_cli.bus_bandwidth_gbs_override);
    try std.testing.expectEqualStrings("/opt/models", real_cli.models_dir.?);

    const m82_cli = try parseM82Args(&.{
        "--skip-synths",
        "--tokens",
        "8",
        "--models-dir=/opt/m82-models",
    });
    try std.testing.expect(!m82_cli.cfg.include_python_synths);
    try std.testing.expectEqual(@as(u32, 8), m82_cli.cfg.synth_tokens);
    try std.testing.expectEqualStrings("/opt/m82-models", m82_cli.models_dir.?);
}

test "M8.3 CLI parsers validate --tls-* flag combinations, PreparedServeTls env resolution, and bench-m83 flags" {
    // Valid: --tls-cert alone (e.g. .p12 bundle)
    const p12 = try parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert", "bundle.p12" });
    try std.testing.expectEqualStrings("bundle.p12", p12.tls_cert_path.?);
    try std.testing.expectEqual(@as(?[:0]const u8, null), p12.tls_key_path);
    try std.testing.expectEqual(@as(?[]const u8, null), p12.tls_key_passphrase);
    try std.testing.expectEqual(@as(?[]const u8, null), p12.tls_passphrase_env);

    // Valid: --tls-cert + --tls-key + --tls-key-passphrase
    const pem_direct = try parseServeArgs(&.{
        "--amf",                "m.amf",
        "--tls-cert",           "fullchain.pem",
        "--tls-key",            "privkey.pem",
        "--tls-key-passphrase", "direct-pass",
    });
    try std.testing.expectEqualStrings("fullchain.pem", pem_direct.tls_cert_path.?);
    try std.testing.expectEqualStrings("privkey.pem", pem_direct.tls_key_path.?);
    try std.testing.expectEqualStrings("direct-pass", pem_direct.tls_key_passphrase.?);
    try std.testing.expectEqual(@as(?[]const u8, null), pem_direct.tls_passphrase_env);

    // Valid: --tls-cert + --tls-key + --tls-passphrase-env
    const pem_env = try parseServeArgs(&.{
        "--amf",                "m.amf",
        "--tls-cert",           "fullchain.pem",
        "--tls-key",            "privkey.pem",
        "--tls-passphrase-env", "AMINFER_TLS_PASS",
    });
    try std.testing.expectEqualStrings("AMINFER_TLS_PASS", pem_env.tls_passphrase_env.?);
    try std.testing.expectEqual(@as(?[]const u8, null), pem_env.tls_key_passphrase);

    // Valid: --tls-cert + --tls-passphrase-env (.p12 + env)
    const p12_env = try parseServeArgs(&.{
        "--amf",                "m.amf",
        "--tls-cert",           "bundle.p12",
        "--tls-passphrase-env", "AMINFER_P12_PASS",
    });
    try std.testing.expectEqualStrings("bundle.p12", p12_env.tls_cert_path.?);
    try std.testing.expectEqualStrings("AMINFER_P12_PASS", p12_env.tls_passphrase_env.?);

    // Invalid: --tls-key / --tls-key-passphrase / --tls-passphrase-env without --tls-cert
    try std.testing.expectError(error.MissingTlsCert, parseServeArgs(&.{ "--amf", "m.amf", "--tls-key", "k.pem" }));
    try std.testing.expectError(error.MissingTlsCert, parseServeArgs(&.{ "--amf", "m.amf", "--tls-key-passphrase", "pw" }));
    try std.testing.expectError(error.MissingTlsCert, parseServeArgs(&.{ "--amf", "m.amf", "--tls-passphrase-env", "ENV_PW" }));

    // Invalid: conflicting passphrase flags
    try std.testing.expectError(error.ConflictingTlsPassphraseFlags, parseServeArgs(&.{
        "--amf",                "m.amf",
        "--tls-cert",           "c.pem",
        "--tls-key-passphrase", "pw",
        "--tls-passphrase-env", "ENV_PW",
    }));

    // Invalid: empty --tls-cert / --tls-key / --tls-passphrase-env
    try std.testing.expectError(error.InvalidTlsArgs, parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert", "" }));
    try std.testing.expectError(error.InvalidTlsArgs, parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert", "c.pem", "--tls-key", "" }));
    try std.testing.expectError(error.InvalidTlsArgs, parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert", "c.pem", "--tls-passphrase-env", "" }));

    // Invalid: missing flag values
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert", "c.pem", "--tls-key" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert", "c.pem", "--tls-key-passphrase" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--tls-cert", "c.pem", "--tls-passphrase-env" }));

    // PreparedServeTls returns error.MissingTlsPassphraseEnv when env var is unset (using real temp file).
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const cert_path = try std.fmt.allocPrintSentinel(std.testing.allocator, ".zig-cache/tmp/{s}/dummy.pem", .{tmp.sub_path}, 0);
        defer std.testing.allocator.free(cert_path);
        const fd = std.c.open(cert_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try std.testing.expect(fd >= 0);
        _ = std.c.write(fd, "dummy", 5);
        _ = std.c.close(fd);

        var cli_unset = try parseServeArgs(&.{
            "--amf",                "m.amf",
            "--tls-cert",           cert_path,
            "--tls-passphrase-env", "AMINFER_DEFINITELY_UNSET_TLS_PASS_9991",
        });
        _ = &cli_unset;
        try std.testing.expectError(
            error.MissingTlsPassphraseEnv,
            PreparedServeTls.prepare(std.testing.allocator, cli_unset),
        );
    }

    // bench-m83 CLI parser
    const m83_def = try parseM83Args(&.{});
    try std.testing.expect(!m83_def.json);
    const m83_json = try parseM83Args(&.{"--json"});
    try std.testing.expect(m83_json.json);
    try std.testing.expectError(error.UnknownFlag, parseM83Args(&.{"--bogus"}));
}

test "M9.5 & M9.6 CLI parsers, M82Runtime auto-serial routing, and vision prompt splitting" {
    // 1. --cors-allow-origin (default disabled `null`), --allow-public-no-auth, --allow-any-host, --max-media-bytes, --vision-sidecar
    const s_def = try parseServeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expect(s_def.cors_allow_origin == null);
    try std.testing.expect(!s_def.allow_public_no_auth);
    try std.testing.expect(!s_def.allow_any_host);
    try std.testing.expectEqual(aminfer.server.LogLevel.info, s_def.log_level);
    try std.testing.expectEqual(aminfer.server.DEFAULT_MAX_MEDIA_BYTES, s_def.max_media_bytes);

    try std.testing.expectEqual(aminfer.server.LogLevel.debug, (try parseServeArgs(&.{ "-m", "m.amf", "--log-level", "debug" })).log_level);
    try std.testing.expectEqual(aminfer.server.LogLevel.err, (try parseServeArgs(&.{ "-m", "m.amf", "--log-level=error" })).log_level);
    try std.testing.expectEqual(aminfer.server.LogLevel.off, (try parseServeArgs(&.{ "-m", "m.amf", "--quiet" })).log_level);
    try std.testing.expectEqual(aminfer.server.LogLevel.off, (try parseServeArgs(&.{ "-m", "m.amf", "-q" })).log_level);
    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--log-level", "verbose" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--log-level" }));
    try std.testing.expect(s_def.max_request_bytes == null);
    try std.testing.expect(s_def.max_prompt_bytes == null);
    const s_pay = try parseServeArgs(&.{ "-m", "m.amf", "--max-request-bytes", "2097152", "--max-prompt-bytes", "524288" });
    try std.testing.expectEqual(@as(?usize, 2097152), s_pay.max_request_bytes);
    try std.testing.expectEqual(@as(?usize, 524288), s_pay.max_prompt_bytes);
    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--max-request-bytes", "256" }));
    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--max-prompt-bytes", "128" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--max-request-bytes" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--max-prompt-bytes" }));

    const s_custom = try parseServeArgs(&.{
        "--amf",               "m.amf",
        "--cors-allow-origin", "https://app.local",
        "--max-media-bytes",   "8388608",
        "--vision-sidecar",    "vis.amf",
        "-L",                  "unbound=u.amlora",
    });
    try std.testing.expectEqualStrings("https://app.local", s_custom.cors_allow_origin.?);
    try std.testing.expectEqual(@as(usize, 8388608), s_custom.max_media_bytes);
    try std.testing.expectEqualStrings("vis.amf", s_custom.m6.vision_sidecar_path.?);
    try std.testing.expectEqual(@as(usize, 1), s_custom.lora_spec_count);

    const s_off = try parseServeArgs(&.{ "--amf", "m.amf", "--cors-allow-origin", "none" });
    try std.testing.expect(s_off.cors_allow_origin == null);
    const s_empty = try parseServeArgs(&.{ "--amf", "m.amf", "--cors-allow-origin", "" });
    try std.testing.expect(s_empty.cors_allow_origin == null);

    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--cors-allow-origin", "bad\norigin" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--cors-allow-origin" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--max-media-bytes" }));

    // 2. bench-m95 / bench-m96 --json CLI parser
    const bj_def = try parseBenchJsonArgs(&.{});
    try std.testing.expect(!bj_def.json);
    const bj_json = try parseBenchJsonArgs(&.{"--json"});
    try std.testing.expect(bj_json.json);
    try std.testing.expectError(error.UnknownFlag, parseBenchJsonArgs(&.{"--nope"}));

    // 3. M82Family, KDA/MLA-DSA, & vision sidecar continuous-batching resolution
    try std.testing.expectEqual(false, try resolveServeGraphUseContinuous(.auto, .inkling2_loop, false, false, false, 8));
    try std.testing.expectEqual(false, try resolveServeGraphUseContinuous(.auto, .hy4, false, false, false, 8));
    try std.testing.expectEqual(false, try resolveServeGraphUseContinuous(.auto, .none, true, false, false, 8));
    try std.testing.expectError(error.InvalidFlagCombination, resolveServeGraphUseContinuous(.continuous, .inkling2_loop, false, false, false, 8));
    try std.testing.expectError(error.InvalidFlagCombination, resolveServeGraphUseContinuous(.continuous, .hy4, false, false, false, 8));
    try std.testing.expectError(error.InvalidFlagCombination, resolveServeGraphUseContinuous(.continuous, .none, true, false, false, 8));
    try std.testing.expectEqual(false, try resolveServeGraphUseContinuous(.auto, .none, false, true, false, 8));
    try std.testing.expectEqual(true, try resolveServeGraphUseContinuous(.auto, .none, false, false, false, 8));

    // 4. Multimodal prompt splitting across Inkling2 and ChatML
    const ink_tpl = aminfer.chat_template.ChatTemplate.preset(.inkling2);
    const ink_split = ServeRunner.splitVisionPrompt(
        "<|message_user|><|content_image|><|unused_200054|><|end_message|><|end_message|><|message_user|><|content_text|>hi<|end_message|><|message_model|>",
        &ink_tpl,
    );
    try std.testing.expectEqualStrings("<|message_user|><|content_image|>", ink_split.prefix);
    try std.testing.expectEqualStrings("<|end_message|><|message_user|><|content_text|>hi<|end_message|><|message_model|>", ink_split.suffix);

    const qwen_tpl = aminfer.chat_template.ChatTemplate.preset(.chatml);
    const qwen_split = ServeRunner.splitVisionPrompt(
        "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>what is this?<|im_end|>\n<|im_start|>assistant\n",
        &qwen_tpl,
    );
    try std.testing.expectEqualStrings("<|im_start|>user\n<|vision_start|>", qwen_split.prefix);
    try std.testing.expectEqualStrings("<|vision_end|>what is this?<|im_end|>\n<|im_start|>assistant\n", qwen_split.suffix);
}

test "M9.3 C27 --cold-expert-min-weight and bench-m93 CLI parsers" {
    try std.testing.expectEqual(@as(f32, 0.0), try parseColdExpertMinWeight("0"));
    try std.testing.expectEqual(@as(f32, 0.0), try parseColdExpertMinWeight("0.0"));
    try std.testing.expectApproxEqAbs(@as(f32, 0.03), try parseColdExpertMinWeight("0.03"), 1e-6);
    try std.testing.expectError(error.InvalidFlagValue, parseColdExpertMinWeight("-0.01"));
    try std.testing.expectError(error.InvalidFlagValue, parseColdExpertMinWeight("1.0"));
    try std.testing.expectError(error.InvalidFlagValue, parseColdExpertMinWeight("1.5"));
    try std.testing.expectError(error.InvalidFlagValue, parseColdExpertMinWeight("nan"));
    try std.testing.expectError(error.InvalidFlagValue, parseColdExpertMinWeight("inf"));
    try std.testing.expectError(error.InvalidFlagValue, parseColdExpertMinWeight(""));
    try std.testing.expectError(error.InvalidFlagValue, parseColdExpertMinWeight("abc"));

    const d_def = try parseDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(f32, 0.0), d_def.cold_expert_min_weight);
    const d_set = try parseDecodeArgs(&.{ "--amf", "m.amf", "--cold-expert-min-weight", "0.05" });
    try std.testing.expectApproxEqAbs(@as(f32, 0.05), d_set.cold_expert_min_weight, 1e-6);
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--cold-expert-min-weight=1.0" }));

    const bd_set = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--cold-expert-min-weight=0.02" });
    try std.testing.expectApproxEqAbs(@as(f32, 0.02), bd_set.cold_expert_min_weight, 1e-6);

    const sd_set = try parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--cold-expert-min-weight", "0.04" });
    try std.testing.expectApproxEqAbs(@as(f32, 0.04), sd_set.cold_expert_min_weight, 1e-6);

    const sv_set = try parseServeArgs(&.{ "--amf", "m.amf", "--cold-expert-min-weight=0.03" });
    try std.testing.expectApproxEqAbs(@as(f32, 0.03), sv_set.cold_expert_min_weight, 1e-6);

    const ch_set = try parseChatCliArgs(&.{ "--amf", "m.amf", "--cold-expert-min-weight", "0.06" });
    try std.testing.expectApproxEqAbs(@as(f32, 0.06), ch_set.cold_expert_min_weight, 1e-6);

    const qg_set = try parseQualityGateArgs(&.{ "--ref", "r.amf", "--cand", "c.amf", "--cold-expert-min-weight=0.03" });
    try std.testing.expectApproxEqAbs(@as(f32, 0.03), qg_set.cold_expert_min_weight, 1e-6);
    try std.testing.expectError(error.InvalidFlagValue, parseQualityGateArgs(&.{ "--cold-expert-min-weight", "-0.1" }));

    const m93_def = try parseBenchM93Args(&.{});
    try std.testing.expect(!m93_def.json);
    try std.testing.expect(m93_def.models_dir == null);
    const m93_cli = try parseBenchM93Args(&.{ "--json", "--models-dir", "/tmp/models" });
    try std.testing.expect(m93_cli.json);
    try std.testing.expectEqualStrings("/tmp/models", m93_cli.models_dir.?);
    try std.testing.expectError(error.MissingFlagValue, parseBenchM93Args(&.{"--models-dir"}));
    try std.testing.expectError(error.UnknownFlag, parseBenchM93Args(&.{"--bad"}));
}

test "M9.4 bench-m94 CLI parser and Qwen3.8/DeepSeek-V4.1 auto-discovery" {
    const alloc = std.testing.allocator;
    const m94_def = try parseBenchM94Args(&.{});
    try std.testing.expect(!m94_def.json);
    try std.testing.expect(m94_def.models_dir == null);
    const m94_cli = try parseBenchM94Args(&.{ "--json", "--models-dir", "/tmp/m94" });
    try std.testing.expect(m94_cli.json);
    try std.testing.expectEqualStrings("/tmp/m94", m94_cli.models_dir.?);
    try std.testing.expectError(error.MissingFlagValue, parseBenchM94Args(&.{"--models-dir"}));
    try std.testing.expectError(error.UnknownFlag, parseBenchM94Args(&.{"--unknown"}));

    const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m94_cli_resolve");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_dir);
        alloc.free(tmp_dir);
    }
    const model_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "model.amf" });
    defer alloc.free(model_p);
    const mtp_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "mtp.amf" });
    defer alloc.free(mtp_p);
    const mtp_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "mtp_config.json" });
    defer alloc.free(mtp_cfg_p);
    const dspark_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dspark.amf" });
    defer alloc.free(dspark_p);
    const dspark_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dspark_config.json" });
    defer alloc.free(dspark_cfg_p);
    const ple0_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "ple-shard-00-of-02.amf" });
    defer alloc.free(ple0_p);
    const ple1_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "ple-shard-01-of-02.amf" });
    defer alloc.free(ple1_p);

    const writeSmall = struct {
        fn call(path_z: [:0]const u8, body: []const u8) !void {
            const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.FileCreateFailed;
            defer _ = std.c.close(fd);
            _ = std.c.write(fd, body.ptr, body.len);
        }
    }.call;

    try writeSmall(model_p, "stub");
    try writeSmall(mtp_p, "stub");
    try writeSmall(mtp_cfg_p,
        \\{"draft_format":"qwen4_exp_mtp","num_hidden_layers":1,"hidden_size":128,"vocab_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"hc_count":4,"hc_lowrank":16,"output_gate_type":"sigmoid","indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64}
    );
    try writeSmall(dspark_p, "stub");
    try writeSmall(dspark_cfg_p,
        \\{"draft_format":"dspark_3l_mtp","hidden_size":256,"vocab_size":2048,"dspark_target_layer_ids":[0,2,3]}
    );
    try writeSmall(ple0_p, "stub");
    try writeSmall(ple1_p, "stub");

    const q4_cfg_json =
        \\{"model_type":"qwen4_exp","vocab_size":512,"hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":16,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"mtp":{"amf_file":"mtp.amf","config_file":"mtp_config.json"}}
    ;
    var q4_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, q4_cfg_json);
    defer q4_gcfg.deinit(alloc);

    var resolved_mtp = (try resolveStandardDraftSpecAlloc(alloc, .mtp, null, null, null, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
    defer resolved_mtp.deinit(alloc);
    try std.testing.expectEqual(aminfer.draft.DraftMode.mtp, resolved_mtp.mode);
    try std.testing.expectEqual(aminfer.draft.MtpArch.qwen4_exp, resolved_mtp.config.mtp_arch);
    try std.testing.expectEqualStrings(mtp_p, resolved_mtp.amf_path);

    const m6_empty: M6GraphCliFlags = .{};
    const ple_resolved = try resolvePlePathsAlloc(alloc, &m6_empty, null, model_p, &q4_gcfg);
    defer freePlePaths(alloc, ple_resolved);
    try std.testing.expectEqual(@as(usize, 2), ple_resolved.len);
    try std.testing.expectEqualStrings(ple0_p, ple_resolved[0]);

    const ds_cfg_json =
        \\{"model_type":"deepseek_v41","vocab_size":2048,"hidden_size":256,"num_hidden_layers":4,"num_encoder_layers":2,"num_decoder_layers":2,"num_attention_heads":4,"head_dim":64,"kv_lora_rank":64,"q_lora_rank":64,"qk_nope_head_dim":32,"qk_rope_head_dim":32,"v_head_dim":32,"o_lora_rank":64,"o_groups":2,"n_routed_experts":8,"n_shared_experts":1,"num_experts_per_tok":2,"moe_intermediate_size":128,"hc_mult":4,"engram_layer_ids":[1],"engram_n_heads":4,"dspark":{"amf_file":"dspark.amf","config_file":"dspark_config.json"}}
    ;
    var ds_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, ds_cfg_json);
    defer ds_gcfg.deinit(alloc);

    var ds_spec = try resolveDSparkSpecAlloc(alloc, null, null, null, model_p, &ds_gcfg);
    defer ds_spec.deinit(alloc);
    try std.testing.expect(ds_spec.needs_taps);
    try std.testing.expectEqual([3]u32{ 0, 2, 3 }, ds_spec.aux_layer_ids.?);
    try std.testing.expectEqualStrings(dspark_p, ds_spec.amf_path);
}

test "2026-11-28 review main.zig guards: F2/L3 CORS & public bind, F5 ledger check, F12.3 OOB IDs & bitmask, F13 spans, F18 path traversal, L5 cluster PSK" {
    const alloc = std.testing.allocator;

    // 1. F2 & L3: ServeCliArgs defaults + public bind policy + Server omits CORS header when default `null`.
    {
        const s_def = try parseServeArgs(&.{ "--amf", "m.amf" });
        try std.testing.expect(s_def.cors_allow_origin == null);
        try std.testing.expect(!s_def.allow_public_no_auth);
        try std.testing.expect(!s_def.allow_any_host);

        try validateServeBindPolicy(.{ 127, 0, 0, 1 }, s_def);
        try std.testing.expectError(error.InvalidConfig, validateServeBindPolicy(.{ 0, 0, 0, 0 }, s_def));

        const s_pub = try parseServeArgs(&.{
            "--amf",                  "m.amf",
            "-H",                     "0.0.0.0",
            "--allow-public-no-auth", "--allow-any-host",
        });
        try std.testing.expect(s_pub.allow_public_no_auth);
        try std.testing.expect(s_pub.allow_any_host);
        try validateServeBindPolicy(.{ 0, 0, 0, 0 }, s_pub);

        const s_key = try parseServeArgs(&.{
            "--amf",     "m.amf",
            "-H",        "0.0.0.0",
            "--api-key", "secret-123",
        });
        try validateServeBindPolicy(.{ 0, 0, 0, 0 }, s_key);

        const NoopGen = struct {
            fn gen(_: *anyopaque, _: *const aminfer.server.InferenceJob, stream: *aminfer.server.TokenStream) void {
                stream.finish(.stop, 1);
            }
        };
        var dummy_ctx: u8 = 0;
        const srv = try aminfer.server.Server.init(alloc, .{
            .port = 0,
            .model_id = "f2-default-nocors",
            .cors_allow_origin = s_def.cors_allow_origin,
            .allow_unauthenticated_public_bind = s_def.allow_public_no_auth,
            .allow_any_host = s_def.allow_any_host,
            .max_conns = 2,
            .max_active_requests = 1,
            .apply_qos = false,
        });
        defer srv.deinit(alloc);
        try srv.start(.{ .ctx = &dummy_ctx, .generateFn = NoopGen.gen });
        defer srv.stop();

        const sock = std.c.socket(std.c.AF.INET, std.c.SOCK.STREAM, 0);
        try std.testing.expect(sock >= 0);
        defer _ = std.c.close(sock);
        var addr: std.posix.sockaddr.in = .{
            .port = std.mem.nativeToBig(u16, srv.boundPort()),
            .addr = std.mem.nativeToBig(u32, 0x7F000001),
        };
        try std.testing.expectEqual(@as(c_int, 0), std.c.connect(sock, @ptrCast(&addr), @sizeOf(std.posix.sockaddr.in)));
        const req = "OPTIONS /v1/models HTTP/1.1\r\nHost: localhost\r\nOrigin: https://evil.example\r\n\r\n";
        _ = std.c.send(sock, req.ptr, req.len, 0);
        var resp_buf: [2048]u8 = undefined;
        var resp_len: usize = 0;
        while (resp_len < resp_buf.len) {
            const n = std.c.recv(sock, resp_buf[resp_len..].ptr, resp_buf.len - resp_len, 0);
            if (n <= 0) break;
            resp_len += @intCast(n);
            if (std.mem.indexOf(u8, resp_buf[0..resp_len], "\r\n\r\n") != null) break;
        }
        const resp = resp_buf[0..resp_len];
        try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 204 No Content\r\n"));
        try std.testing.expect(std.mem.indexOf(u8, resp, "Access-Control-Allow-Origin:") == null);
    }

    // 2. F5: `checkAdditionalWiredPlan` & `scaleOptionalNgramCachePages` never double-count live WiredRegions.
    {
        var region = try aminfer.page.WiredRegion.init(4 * 1024 * 1024);
        defer region.deinit();
        const region_bytes: u64 = @intCast(region.bytes.len);
        const live = aminfer.budget.currentProcessWiredBytes();
        try std.testing.expect(live >= region_bytes);

        const cap_with_ledger = aminfer.budget.Budget.compute(.{
            .memory_bytes = 64 * 1024 * 1024 * 1024,
            .user_wire_limit = 64 * 1024 * 1024 * 1024,
            .global_user_wire_limit = 64 * 1024 * 1024 * 1024,
            .gpu_working_set_bytes = 64 * 1024 * 1024 * 1024,
            .configured_cap = live + 2 * 1024 * 1024,
        }).withProcessLedger();

        // Only 2 MiB headroom remains above `live`; passing `already = region_bytes (4 MiB)` and
        // `additional = 1 MiB` succeeds when process ledger avoids double-counting `region_bytes`,
        // while `additional = 3 MiB` fails with `BudgetExceeded`.
        try checkAdditionalWiredPlan(cap_with_ledger, region_bytes, 1 * 1024 * 1024);
        try std.testing.expectError(error.BudgetExceeded, checkAdditionalWiredPlan(cap_with_ledger, region_bytes, 3 * 1024 * 1024));

        // Synthetic budget without process ledger (`enforce_process_ledger == false`) accounts both sums.
        const cap_no_ledger = aminfer.budget.Budget.compute(.{
            .memory_bytes = 64 * 1024 * 1024 * 1024,
            .user_wire_limit = 64 * 1024 * 1024 * 1024,
            .global_user_wire_limit = 64 * 1024 * 1024 * 1024,
            .gpu_working_set_bytes = 64 * 1024 * 1024 * 1024,
            .configured_cap = 3 * 1024 * 1024,
        });
        try checkAdditionalWiredPlan(cap_no_ledger, 2 * 1024 * 1024, 1 * 1024 * 1024);
        try std.testing.expectError(error.BudgetExceeded, checkAdditionalWiredPlan(cap_no_ledger, 2 * 1024 * 1024, 2 * 1024 * 1024));
    }

    // 3. F12.3 & F13: BatchServeRunner OOB raw prompt_token_ids, padded vocab bitmask, and span-isolated encoding.
    {
        const tok_json =
            \\{"model":{"type":"BPE","vocab":{"a":0,"b":1,"<":2,"|":3,"i":4,"m":5,"_":6,"e":7,"n":8,"d":9,">":10,"<|im_start|>":11,"<|im_end|>":12},"merges":[]},"added_tokens":[{"id":11,"content":"<|im_start|>","special":true},{"id":12,"content":"<|im_end|>","special":true}]}
        ;
        var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(alloc, tok_json);
        defer tok.deinit(alloc);
        const tpl = aminfer.chat_template.ChatTemplate.preset(.chatml);

        const NoopBatch = struct {
            fn prefill(_: *anyopaque, _: *const aminfer.batch_scheduler.PrefillChunkView) aminfer.batch_scheduler.BackendError!aminfer.batch_scheduler.PrefillResult {
                return .{};
            }
            fn decode(_: *anyopaque, _: *const aminfer.batch_scheduler.BatchStepView, out_t: []u32) aminfer.batch_scheduler.BackendError!void {
                for (out_t) |*t| t.* = 0;
            }
            fn release(_: *anyopaque, _: u16, _: u64) void {}
        };
        var dummy_bctx: u8 = 0;
        const backend: aminfer.batch_scheduler.BatchBackend = .{
            .ctx = &dummy_bctx,
            .lookupPrefixFn = null,
            .prefillSlotFn = NoopBatch.prefill,
            .stepDecodeBatchFn = NoopBatch.decode,
            .releaseSlotFn = NoopBatch.release,
        };
        // Model vocab_size = 16 > tok.vocabSize() = 13 (padded vocab).
        var br = try BatchServeRunner.init(alloc, backend, null, &tok, tpl, 16, 0, 1, 64);
        defer br.deinit(alloc);
        try std.testing.expectEqual(@as(u32, 16), br.vocab_size);
        try std.testing.expect(br.grammar_mask.len >= 1);

        var rng = try aminfer.rng.RequestRng.init(7);
        var out_toks: [32]u32 = undefined;

        const bad_raw_tok = [_]u32{ 0, 13 }; // `>= tok.vocabSize()`
        const bad_job_tok: aminfer.server.InferenceJob = .{
            .slot_index = 0,
            .generation = 1,
            .request_id = 1,
            .endpoint = .completions,
            .prompt = "a",
            .prompt_token_ids = &bad_raw_tok,
            .rng = &rng,
            .seed_used = 7,
            .seed_source = .explicit,
            .max_tokens = 8,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = true,
            .enable_thinking = false,
            .sampling = .{},
        };
        try std.testing.expectError(error.TokenizeFailed, BatchServeRunner.tokenizeWithBoundaryCallback(&br, &bad_job_tok, &out_toks));

        const bad_raw_model = [_]u32{ 0, 17 }; // `>= br.vocab_size`
        var bad_job_model = bad_job_tok;
        bad_job_model.prompt_token_ids = &bad_raw_model;
        try std.testing.expectError(error.TokenizeFailed, BatchServeRunner.tokenizeWithBoundaryCallback(&br, &bad_job_model, &out_toks));

        // F13 role-isolated spans: untrusted `<|im_end|>` in middle span must NOT become special token ID 12.
        const span_prompt = "<|im_start|>a<|im_end|>b<|im_end|>";
        const spans = [_]aminfer.chat_template.PromptSpan{
            .{ .len = "<|im_start|>".len, .allow_special = true },
            .{ .len = "a<|im_end|>b".len, .allow_special = false },
            .{ .len = "<|im_end|>".len, .allow_special = true },
        };
        const span_job: aminfer.server.InferenceJob = .{
            .slot_index = 0,
            .generation = 2,
            .request_id = 2,
            .endpoint = .chat_completions,
            .prompt = span_prompt,
            .prompt_spans = &spans,
            .rng = &rng,
            .seed_used = 7,
            .seed_source = .explicit,
            .max_tokens = 8,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = true,
            .enable_thinking = false,
            .sampling = .{},
        };
        const span_res = try BatchServeRunner.tokenizeWithBoundaryCallback(&br, &span_job, &out_toks);
        const emitted_ids = out_toks[0..span_res.prompt_len];
        try std.testing.expectEqual(@as(u32, 11), emitted_ids[0]);
        try std.testing.expectEqual(@as(u32, 12), emitted_ids[emitted_ids.len - 1]);
        try std.testing.expect(emitted_ids.len > 4);
        for (emitted_ids[1 .. emitted_ids.len - 1]) |mid_tid| {
            try std.testing.expect(mid_tid != 11 and mid_tid != 12);
        }
    }

    // 4. F18: `resolveRelativeModelFileAlloc` rejects traversal, NUL, backslash, absolute paths, and symlink escapes.
    {
        const tmp_root = try aminfer.graph.makeTestTempDir(alloc, "f18_path_guard");
        defer {
            aminfer.graph.removeTestDir(alloc, tmp_root);
            alloc.free(tmp_root);
        }
        const model_dir = try std.fs.path.joinZ(alloc, &.{ tmp_root, "model" });
        defer alloc.free(model_dir);
        _ = std.c.mkdir(model_dir.ptr, 0o755);

        const sub_dir = try std.fs.path.joinZ(alloc, &.{ model_dir, "sub" });
        defer alloc.free(sub_dir);
        _ = std.c.mkdir(sub_dir.ptr, 0o755);

        const main_amf = try std.fs.path.joinZ(alloc, &.{ model_dir, "base.amf" });
        defer alloc.free(main_amf);
        const safe_dspark = try std.fs.path.joinZ(alloc, &.{ model_dir, "dspark.amf" });
        defer alloc.free(safe_dspark);
        const safe_shard = try std.fs.path.joinZ(alloc, &.{ sub_dir, "shard.amf" });
        defer alloc.free(safe_shard);
        const outside_amf = try std.fs.path.joinZ(alloc, &.{ tmp_root, "secret.amf" });
        defer alloc.free(outside_amf);
        for ([_][:0]const u8{ main_amf, safe_dspark, safe_shard, outside_amf }) |p| {
            const fd = std.c.open(p.ptr, .{ .ACCMODE = .RDWR, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            try std.testing.expect(fd >= 0);
            _ = std.c.close(fd);
        }

        const esc_link = try std.fs.path.joinZ(alloc, &.{ model_dir, "escape_rel.amf" });
        defer alloc.free(esc_link);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("../secret.amf", esc_link.ptr));

        const dangling_link = try std.fs.path.joinZ(alloc, &.{ model_dir, "dangling.amf" });
        defer alloc.free(dangling_link);
        try std.testing.expectEqual(@as(c_int, 0), std.c.symlink("/nonexistent_outside_dir_f18/evil.amf", dangling_link.ptr));

        try std.testing.expectError(error.InvalidModelFilePath, resolveRelativeModelFileAlloc(alloc, "", null, main_amf));
        try std.testing.expectError(error.InvalidModelFilePath, resolveRelativeModelFileAlloc(alloc, "../secret.amf", null, main_amf));
        try std.testing.expectError(error.InvalidModelFilePath, resolveRelativeModelFileAlloc(alloc, "sub/../../secret.amf", null, main_amf));
        try std.testing.expectError(error.InvalidModelFilePath, resolveRelativeModelFileAlloc(alloc, "/etc/passwd", null, main_amf));
        try std.testing.expectError(error.InvalidModelFilePath, resolveRelativeModelFileAlloc(alloc, "evil\x00.amf", null, main_amf));
        try std.testing.expectError(error.InvalidModelFilePath, resolveRelativeModelFileAlloc(alloc, "sub\\evil.amf", null, main_amf));
        try std.testing.expectError(error.PathEscapesModelDir, resolveRelativeModelFileAlloc(alloc, "escape_rel.amf", null, main_amf));
        try std.testing.expectError(error.PathEscapesModelDir, resolveRelativeModelFileAlloc(alloc, "dangling.amf", null, main_amf));

        const ok1 = try resolveRelativeModelFileAlloc(alloc, "dspark.amf", null, main_amf);
        defer alloc.free(ok1);
        try std.testing.expectEqualStrings(safe_dspark, ok1);

        const ok2 = try resolveRelativeModelFileAlloc(alloc, "sub/shard.amf", null, main_amf);
        defer alloc.free(ok2);
        try std.testing.expectEqualStrings(safe_shard, ok2);

        // Explicit CLI override `-d /abs/path` remains permitted.
        const min_gcfg_json =
            \\{"vocab_size":256,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":2,"head_dim":32}
        ;
        var min_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, min_gcfg_json);
        defer min_gcfg.deinit(alloc);
        var explicit_spec = try resolveDSparkSpecAlloc(alloc, safe_dspark, null, null, main_amf, &min_gcfg);
        defer explicit_spec.deinit(alloc);
        try std.testing.expectEqualStrings(safe_dspark, explicit_spec.amf_path);
    }

    // 5. L5: `--cluster-psk` CLI parsing on M7ClusterCliFlags & PeerWorkerCliArgs.
    {
        var m7: M7ClusterCliFlags = .{};
        var idx: usize = 0;
        const m7_args = [_][:0]const u8{ "--cluster-psk", "shared-hmac-secret" };
        try std.testing.expect(try m7.tryParseFlag(&m7_args, &idx));
        try std.testing.expectEqualStrings("shared-hmac-secret", (try m7.effectivePsk()).?);

        var idx_empty: usize = 0;
        const m7_empty = [_][:0]const u8{ "--cluster-psk", "" };
        try std.testing.expectError(error.InvalidFlagValue, m7.tryParseFlag(&m7_empty, &idx_empty));

        const pw = try parsePeerWorkerArgs(&.{
            "--listen",      "127.0.0.1:9123",
            "--amf",         "m.amf",
            "--config",      "c.json",
            "--rank",        "1",
            "--world-size",  "2",
            "--cluster-psk", "peer-key-abc",
        });
        try std.testing.expectEqualStrings("peer-key-abc", (try resolveClusterPskSlice(pw.cluster_psk)).?);
        try std.testing.expectError(error.MissingClusterPskEnv, resolveClusterPskSlice("env:AMINFER_NONEXISTENT_PSK_VAR_999"));
    }
}

test "M9.8 C30 CLI parsers (decode, spec-decode, chat, serve) parse LoopCD flags, --max-loops, and help docs" {
    // 1. Help text exposes LoopCD flags, /loopcd, and bench-m98.
    try std.testing.expect(std.mem.indexOf(u8, usage, "--loop-cd") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "--loop-cd-max-alpha") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "--loop-cd-beta") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "--loop-cd-exclude-thinking") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "bench-m98") != null);
    try std.testing.expect(std.mem.indexOf(u8, aminfer.chat_repl.HELP_TEXT, "--loop-cd") != null);
    try std.testing.expect(std.mem.indexOf(u8, aminfer.chat_repl.HELP_TEXT, "/loopcd") != null);

    // 2. decode defaults & overrides.
    const dec_def = try parseDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expect(!dec_def.loop_cd.enabled);
    try std.testing.expectApproxEqAbs(@as(f32, 0.5), dec_def.loop_cd.max_alpha, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1), dec_def.loop_cd.beta, 1e-6);
    try std.testing.expect(dec_def.loop_cd.exclude_thinking);

    const dec = try parseDecodeArgs(&.{
        "--amf",
        "m.amf",
        "--loop-cd",
        "--loop-cd-max-alpha",
        "0.8",
        "--loop-cd-beta=0.2",
        "--loop-cd-exclude-thinking",
        "false",
        "--max-loops",
        "2",
    });
    try std.testing.expect(dec.loop_cd.enabled);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), dec.loop_cd.max_alpha, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), dec.loop_cd.beta, 1e-6);
    try std.testing.expect(!dec.loop_cd.exclude_thinking);
    try std.testing.expectEqual(@as(?u32, 2), dec.m6.max_loops);

    const dec_neg = try parseDecodeArgs(&.{
        "--amf",
        "m.amf",
        "--loop-cd",
        "--no-loop-cd",
        "--loop-cd-exclude-thinking",
        "--no-loop-cd-exclude-thinking",
        "--max-loops=3",
    });
    try std.testing.expect(!dec_neg.loop_cd.enabled);
    try std.testing.expect(!dec_neg.loop_cd.exclude_thinking);
    try std.testing.expectEqual(@as(?u32, 3), dec_neg.m6.max_loops);

    // 3. spec-decode.
    const spec = try parseSpecDecodeArgs(&.{
        "--amf",
        "m.amf",
        "--loop-cd",
        "--loop-cd-max-alpha=1.25",
        "--loop-cd-beta",
        "0.15",
        "--loop-cd-exclude-thinking=true",
        "--max-loops",
        "2",
    });
    try std.testing.expect(spec.loop_cd.enabled);
    try std.testing.expectApproxEqAbs(@as(f32, 1.25), spec.loop_cd.max_alpha, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.15), spec.loop_cd.beta, 1e-6);
    try std.testing.expect(spec.loop_cd.exclude_thinking);
    try std.testing.expectEqual(@as(?u32, 2), spec.m6.max_loops);

    // 4. chat (propagates both m6.max_loops and chat_cfg.max_loops).
    const chat = try parseChatCliArgs(&.{
        "-m",
        "m.amf",
        "--loop-cd",
        "--loop-cd-max-alpha",
        "0.9",
        "--loop-cd-beta",
        "0.25",
        "--no-loop-cd-exclude-thinking",
        "--max-loops",
        "2",
    });
    try std.testing.expect(chat.chat_cfg.loop_cd);
    try std.testing.expectApproxEqAbs(@as(f32, 0.9), chat.chat_cfg.loop_cd_max_alpha, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), chat.chat_cfg.loop_cd_beta, 1e-6);
    try std.testing.expect(!chat.chat_cfg.loop_cd_exclude_thinking);
    try std.testing.expectEqual(@as(?u32, 2), chat.m6.max_loops);
    try std.testing.expectEqual(@as(u32, 2), chat.chat_cfg.max_loops);

    // 5. serve.
    const srv = try parseServeArgs(&.{
        "--amf",
        "m.amf",
        "--loop-cd",
        "--loop-cd-max-alpha",
        "0.65",
        "--loop-cd-beta",
        "0.3",
        "--loop-cd-exclude-thinking=false",
        "--max-loops",
        "2",
    });
    try std.testing.expect(srv.loop_cd.enabled);
    try std.testing.expectApproxEqAbs(@as(f32, 0.65), srv.loop_cd.max_alpha, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.3), srv.loop_cd.beta, 1e-6);
    try std.testing.expect(!srv.loop_cd.exclude_thinking);
    try std.testing.expectEqual(@as(?u32, 2), srv.m6.max_loops);

    // 6. Strict range / syntax validation errors across parsers.
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--loop-cd-max-alpha", "-0.01" }));
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--loop-cd-max-alpha", "4.01" }));
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--loop-cd-max-alpha", "nan" }));
    try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--loop-cd-beta", "0.0" }));
    try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--loop-cd-beta", "1.01" }));
    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--loop-cd-beta", "inf" }));
    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--loop-cd-exclude-thinking", "maybe" }));
    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--max-loops", "0" }));
    try std.testing.expectError(error.MissingFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--loop-cd-max-alpha" }));
    try std.testing.expectError(error.InvalidCliArgument, parseChatCliArgs(&.{ "-m", "m.amf", "--loop-cd-beta", "0" }));

    // 7. bench-m98 parser and LoopCdConfig conversion helpers.
    const bm98_def = try parseBenchM98Args(&.{});
    try std.testing.expect(!bm98_def.json);
    try std.testing.expect(bm98_def.models_dir == null);
    const bm98_args = try parseBenchM98Args(&.{ "--json", "--models-dir", "/tmp/m98_models" });
    try std.testing.expect(bm98_args.json);
    try std.testing.expectEqualStrings("/tmp/m98_models", bm98_args.models_dir.?);

    // 8. bench-m99 and W31 quality-gate CLI parsers + help docs.
    try std.testing.expect(std.mem.indexOf(u8, usage, "bench-m99") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "--multilang-coding") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "--require-zero-q2") != null);
    try std.testing.expect(std.mem.indexOf(u8, usage, "--thinking-eval") != null);

    const bm99_def = try parseBenchM99Args(&.{});
    try std.testing.expect(!bm99_def.json);
    try std.testing.expect(bm99_def.models_dir == null);
    const bm99_args = try parseBenchM99Args(&.{ "--json", "--models-dir", "/tmp/m99_models" });
    try std.testing.expect(bm99_args.json);
    try std.testing.expectEqualStrings("/tmp/m99_models", bm99_args.models_dir.?);
    try std.testing.expectError(error.MissingFlagValue, parseBenchM99Args(&.{"--models-dir"}));
    try std.testing.expectError(error.UnknownFlag, parseBenchM99Args(&.{"--bogus"}));

    const qg_w31 = try parseQualityGateArgs(&.{
        "--multilang-coding",
        "--require-zero-q2",
        "--thinking-eval",
        "--no-synthetic",
        "--ple-dir",
        "ple_shards_dir",
    });
    try std.testing.expect(qg_w31.multilang_coding);
    try std.testing.expect(qg_w31.require_zero_q2);
    try std.testing.expect(qg_w31.thinking_eval);
    try std.testing.expect(!qg_w31.include_synthetic_sweep);
    try std.testing.expectEqualStrings("ple_shards_dir", qg_w31.ple_dir.?);
    const qg_ple_eq = try parseQualityGateArgs(&.{"--ple-dir=ple_eq"});
    try std.testing.expectEqualStrings("ple_eq", qg_ple_eq.ple_dir.?);
    try std.testing.expectError(error.MissingFlagValue, parseQualityGateArgs(&.{"--ple-dir"}));
    try std.testing.expectError(error.InvalidFlagValue, parseQualityGateArgs(&.{ "--ple-dir", "" }));
    try std.testing.expectError(error.InvalidFlagValue, parseQualityGateArgs(&.{"--ple-dir="}));

    const cli_cfg = loopCdConfigFromCli(dec.loop_cd, dec.m6.max_loops);
    try std.testing.expect(cli_cfg.enabled);
    try std.testing.expectApproxEqAbs(@as(f32, 0.8), cli_cfg.max_alpha, 1e-6);
    try std.testing.expectApproxEqAbs(@as(f32, 0.2), cli_cfg.beta, 1e-6);
    try std.testing.expect(!cli_cfg.exclude_thinking);
    try std.testing.expectEqual(@as(u32, 2), cli_cfg.max_loops_override);

    const http_cfg = loopCdConfigFromHttp(.{
        .enabled = true,
        .max_alpha = 0.75,
        .beta = 0.15,
        .exclude_thinking = true,
        .max_loops = 2,
    });
    try std.testing.expect(http_cfg.enabled);
    try std.testing.expectEqual(@as(u32, 2), http_cfg.max_loops_override);
}

fn buildH3TestBpeTokenizerJson(alloc: std.mem.Allocator, include_im_end: bool, ascii_only: bool) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    const w = &aw.writer;
    try w.writeAll("{\"model\":{\"type\":\"BPE\",\"vocab\":{");
    const limit: usize = if (ascii_only) 128 else 256;
    for (0..limit) |b| {
        if (b > 0) try w.writeAll(",");
        var u_buf: [4]u8 = undefined;
        const u_len = try std.unicode.utf8Encode(aminfer.tokenizer.BYTE_TO_UNICODE[b], &u_buf);
        try w.writeAll("\"");
        for (u_buf[0..u_len]) |ch| {
            if (ch == '"' or ch == '\\') try w.writeByte('\\');
            try w.writeByte(ch);
        }
        try w.print("\":{d}", .{b});
    }
    const base = limit;
    const end_name = if (include_im_end) "<|im_end|>" else "<|unused_end|>";
    try w.print(
        ",\"<|im_start|>\":{d},\"{s}\":{d},\"<think>\":{d},\"</think>\":{d}}},\"merges\":[]}},\"added_tokens\":[{{\"id\":{d},\"content\":\"<|im_start|>\",\"special\":true}},{{\"id\":{d},\"content\":\"{s}\",\"special\":true}},{{\"id\":{d},\"content\":\"<think>\",\"special\":true}},{{\"id\":{d},\"content\":\"</think>\",\"special\":true}}]}}",
        .{ base, end_name, base + 1, base + 2, base + 3, base, base + 1, end_name, base + 2, base + 3 },
    );
    return try alloc.dupe(u8, aw.written());
}

test "H3 & M5 ServeRunner wires AllowedMaskCallback with LoopCD and seeds think state without scanning user <think>" {
    const alloc = std.testing.allocator;
    const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
    defer alloc.free(tok_json);
    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(alloc, tok_json);
    defer tok.deinit(alloc);

    var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
        .vocab_size = 264,
        .mode = .native_recurrent,
        .max_loops = 3,
    });
    defer bundle.deinit(alloc);

    var gm = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
    });
    defer gm.deinit(alloc);

    const tpl = aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);
    var runner = try ServeRunner.init(alloc, .{ .graph = &gm }, null, null, &tok, tpl, 264, null, 257, 64);
    defer runner.deinit(alloc);

    const srv = try aminfer.server.Server.init(alloc, .{
        .port = 0,
        .model_id = "h3-m5-serve-runner",
        .max_conns = 2,
        .max_active_requests = 2,
        .apply_qos = false,
    });
    defer srv.deinit(alloc);

    var prog: aminfer.grammar.GrammarProgram = .{};
    try aminfer.grammar.compileGbnf(&prog, "root ::= \"Z\" \"Z\" \"Z\"");

    var req_rng = try aminfer.rng.RequestRng.init(42);
    const trap_prompt = "user literal <think> must not flip assistant";
    const trap_spans = [_]aminfer.chat_template.PromptSpan{.{ .len = trap_prompt.len, .allow_special = false }};

    // 1. Non-spec ServeRunner with untrusted `<think>` inside prompt, `starts_in_think = false`,
    //    `LoopCD` enabled, and constrained `GrammarProgram` ("ZZZ"):
    //    - `in_thinking` stays false (`loopCdActiveSteps` increments, `loopCdSkippedThinkingSteps` stays 0),
    //    - emitted output matches `"ZZZ"` across prefill + decode,
    //    - `loop_cd_allowed_mask_cb` resets to null after return.
    {
        srv.slots[0].generation = 1;
        srv.slots[0].cancelled.store(false, .release);
        var stream = aminfer.server.TokenStream{
            .server = srv,
            .slot = &srv.slots[0],
            .generation = 1,
            .defer_terminal = false,
        };
        const job: aminfer.server.InferenceJob = .{
            .slot_index = 0,
            .generation = 1,
            .request_id = 101,
            .endpoint = .chat_completions,
            .prompt = trap_prompt,
            .prompt_spans = &trap_spans,
            .rng = &req_rng,
            .seed_used = 42,
            .seed_source = .explicit,
            .max_tokens = 3,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = false,
            .enable_thinking = false,
            .grammar_program = &prog,
            .starts_in_think = false,
            .loop_cd = .{ .enabled = true, .max_alpha = 0.5, .beta = 0.1, .exclude_thinking = true, .max_loops = 2 },
        };

        const active_before = gm.loopCdActiveSteps();
        const skip_before = gm.loopCdSkippedThinkingSteps();
        runner.generate(&job, &stream);
        try std.testing.expect(gm.loopCdActiveSteps() > active_before);
        try std.testing.expectEqual(skip_before, gm.loopCdSkippedThinkingSteps());
        try std.testing.expect(!gm.loop_cd_think.inThinking());
        try std.testing.expect(gm.loop_cd_allowed_mask_cb == null);

        var out_buf: [16]u8 = undefined;
        var out_len: usize = 0;
        var saw_finish = false;
        while (srv.slots[0].token_ring.tryPop()) |ev| {
            switch (ev.kind) {
                .token_text => {
                    const piece = ev.textSlice();
                    @memcpy(out_buf[out_len .. out_len + piece.len], piece);
                    out_len += piece.len;
                },
                .finished => saw_finish = true,
                .failed => return error.TestUnexpectedResult,
                else => {},
            }
        }
        try std.testing.expect(saw_finish);
        try std.testing.expectEqualStrings("ZZZ", out_buf[0..out_len]);
    }

    // 2. Explicit `starts_in_think = true` DOES seed `in_thinking = true` and skips LoopCD when `exclude_thinking = true`.
    {
        srv.slots[0].generation = 2;
        srv.slots[0].cancelled.store(false, .release);
        var stream = aminfer.server.TokenStream{
            .server = srv,
            .slot = &srv.slots[0],
            .generation = 2,
            .defer_terminal = false,
        };
        const clean_prompt = "plain prompt";
        const clean_spans = [_]aminfer.chat_template.PromptSpan{.{ .len = clean_prompt.len, .allow_special = false }};
        const job_think: aminfer.server.InferenceJob = .{
            .slot_index = 0,
            .generation = 2,
            .request_id = 102,
            .endpoint = .chat_completions,
            .prompt = clean_prompt,
            .prompt_spans = &clean_spans,
            .rng = &req_rng,
            .seed_used = 42,
            .seed_source = .explicit,
            .max_tokens = 2,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = false,
            .enable_thinking = true,
            .starts_in_think = true,
            .loop_cd = .{ .enabled = true, .max_alpha = 0.5, .beta = 0.1, .exclude_thinking = true, .max_loops = 2 },
        };
        const skip_before = gm.loopCdSkippedThinkingSteps();
        const active_before = gm.loopCdActiveSteps();
        runner.generate(&job_think, &stream);
        try std.testing.expect(gm.loopCdSkippedThinkingSteps() > skip_before);
        try std.testing.expectEqual(active_before, gm.loopCdActiveSteps());
        while (srv.slots[0].token_ring.tryPop()) |_| {}
    }

    // 3. SpecEngine inside ServeRunner also seeds from `starts_in_think = false` (ignoring `<think>` in user prompt)
    //    and wires prefill/decode `AllowedMaskCallback` cleanly under LoopCD + grammar.
    {
        var spec_eng = try aminfer.engine.SpecEngine.initWithGraph(alloc, &gm, null, .{
            .mode = .l1_only,
            .max_tree_nodes = 8,
            .max_draft_depth = 3,
            .temperature = 0.0,
        });
        defer spec_eng.deinit(alloc);

        var spec_runner = try ServeRunner.init(alloc, .{ .graph = &gm }, &spec_eng, null, &tok, tpl, 264, null, 257, 64);
        defer spec_runner.deinit(alloc);

        srv.slots[0].generation = 3;
        srv.slots[0].cancelled.store(false, .release);
        var stream = aminfer.server.TokenStream{
            .server = srv,
            .slot = &srv.slots[0],
            .generation = 3,
            .defer_terminal = false,
        };
        const spec_job: aminfer.server.InferenceJob = .{
            .slot_index = 0,
            .generation = 3,
            .request_id = 103,
            .endpoint = .chat_completions,
            .prompt = trap_prompt,
            .prompt_spans = &trap_spans,
            .rng = &req_rng,
            .seed_used = 42,
            .seed_source = .explicit,
            .max_tokens = 3,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = false,
            .enable_thinking = false,
            .grammar_program = &prog,
            .starts_in_think = false,
            .loop_cd = .{ .enabled = true, .max_alpha = 0.5, .beta = 0.1, .exclude_thinking = true, .max_loops = 2 },
        };
        spec_runner.generate(&spec_job, &stream);
        try std.testing.expect(spec_eng.stats.loop_cd_active_rows > 0);
        try std.testing.expectEqual(@as(u64, 0), spec_eng.stats.loop_cd_skipped_thinking_rows);
        try std.testing.expect(!spec_eng.loop_cd_think.inThinking());
        try std.testing.expect(gm.loop_cd_allowed_mask_cb == null);

        var spec_out: [16]u8 = undefined;
        var spec_len: usize = 0;
        var saw_finish = false;
        while (srv.slots[0].token_ring.tryPop()) |ev| {
            switch (ev.kind) {
                .token_text => {
                    const piece = ev.textSlice();
                    @memcpy(spec_out[spec_len .. spec_len + piece.len], piece);
                    spec_len += piece.len;
                },
                .finished => saw_finish = true,
                .failed => return error.TestUnexpectedResult,
                else => {},
            }
        }
        try std.testing.expect(saw_finish);
        try std.testing.expectEqualStrings("ZZZ", spec_out[0..spec_len]);
    }
}

test "H3 & M5 BatchServeRunner isolates per-slot LoopCD, splits incompatible max_loops_override, seeds safely, and fails constrained-null slots" {
    const alloc = std.testing.allocator;

    // 1. Per-slot LoopCD config & `max_loops_override` isolation + M5 user `<think>` isolation + AllowedMaskCallback.
    {
        const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
        defer alloc.free(tok_json);
        var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(alloc, tok_json);
        defer tok.deinit(alloc);

        var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
            .vocab_size = 264,
            .mode = .native_recurrent,
            .max_loops = 3,
        });
        defer bundle.deinit(alloc);

        var gm = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
        });
        defer gm.deinit(alloc);

        var grt = try aminfer.graph.GraphBatchRuntime.init(alloc, &gm, .{
            .max_slots = 4,
            .prefix_cache_chunks = 8,
        });
        defer grt.deinit(alloc);

        const SpyBackend = struct {
            inner: aminfer.batch_scheduler.BatchBackend,
            grt: *aminfer.graph.GraphBatchRuntime,
            decode_calls: usize = 0,
            call_batch_lens: [8]usize = @splat(0),
            call_slots: [8][4]u16 = @splat(@splat(0)),
            call_eff_loops: [8]u32 = @splat(0),
            call_row_mask: [8]?u64 = @splat(null),
            call_had_mask_cb: [8]bool = @splat(false),
            call_cb_row0_allowed_z: [8]bool = @splat(false),
            call_row_cfg_lens: [8]usize = @splat(0),
            call_row_cfgs: [8][4]aminfer.loop_cd.LoopCdConfig = @splat(@splat(.{})),

            fn lookupPrefix(ctx: *anyopaque, slot_id: u16, prompt_tokens: []const u32) aminfer.batch_scheduler.PrefixLookupResult {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                return self.inner.lookupPrefix(slot_id, prompt_tokens);
            }

            fn prefillSlot(ctx: *anyopaque, chunk: *const aminfer.batch_scheduler.PrefillChunkView) aminfer.batch_scheduler.BackendError!aminfer.batch_scheduler.PrefillResult {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                return self.inner.prefillSlot(chunk);
            }

            fn stepDecodeBatch(ctx: *anyopaque, view: *const aminfer.batch_scheduler.BatchStepView, out_next_tokens: []u32) aminfer.batch_scheduler.BackendError!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                const idx = self.decode_calls;
                self.decode_calls += 1;
                const b = view.batchSize();
                self.call_batch_lens[idx] = b;
                for (0..b) |i| self.call_slots[idx][i] = view.slot_ids[i];
                self.call_eff_loops[idx] = self.grt.model.effective_max_loops;
                self.call_row_mask[idx] = self.grt.model.loop_cd_row_mask_override;
                self.call_had_mask_cb[idx] = (self.grt.model.loop_cd_allowed_mask_cb != null);
                if (self.grt.model.loop_cd_allowed_mask_cb) |cb| {
                    if (cb.getRowMask(0)) |words| {
                        const z_word = 'Z' >> 5;
                        const z_bit = @as(u32, 1) << @intCast('Z' & 31);
                        self.call_cb_row0_allowed_z[idx] = z_word < words.len and (words[z_word] == z_bit);
                    }
                }
                if (self.grt.model.loop_cd_row_configs_override) |cfgs| {
                    self.call_row_cfg_lens[idx] = cfgs.len;
                    for (cfgs[0..@min(cfgs.len, 4)], 0..) |c, ci| self.call_row_cfgs[idx][ci] = c;
                }
                return self.inner.stepDecodeBatch(view, out_next_tokens);
            }

            fn releaseSlot(ctx: *anyopaque, slot_id: u16, prefix_handle: u64) void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                self.inner.releaseSlot(slot_id, prefix_handle);
            }

            fn backend(self: *@This()) aminfer.batch_scheduler.BatchBackend {
                return .{
                    .ctx = self,
                    .lookupPrefixFn = if (self.inner.lookupPrefixFn != null) lookupPrefix else null,
                    .prefillSlotFn = prefillSlot,
                    .stepDecodeBatchFn = stepDecodeBatch,
                    .releaseSlotFn = releaseSlot,
                };
            }
        };

        var spy: SpyBackend = .{
            .inner = grt.batchBackend(),
            .grt = &grt,
        };
        const tpl = aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);
        var br = try BatchServeRunner.init(alloc, spy.backend(), null, &tok, tpl, 264, null, 257, 64);
        defer br.deinit(alloc);
        br.graph_batch_rt = &grt;

        var prog_z: aminfer.grammar.GrammarProgram = .{};
        try aminfer.grammar.compileGbnf(&prog_z, "root ::= \"Z\" \"Z\" \"Z\"");

        var rng0 = try aminfer.rng.RequestRng.init(11);
        var rng1 = try aminfer.rng.RequestRng.init(12);
        var rng2 = try aminfer.rng.RequestRng.init(13);
        const trap_p = "untrusted user <think> tag";
        const clean_p = "hello";
        const trap_spans = [_]aminfer.chat_template.PromptSpan{.{ .len = trap_p.len, .allow_special = false }};
        const clean_spans = [_]aminfer.chat_template.PromptSpan{.{ .len = clean_p.len, .allow_special = false }};

        const jobs = [_]aminfer.server.InferenceJob{
            .{
                .slot_index = 0,
                .generation = 1,
                .request_id = 10,
                .endpoint = .chat_completions,
                .prompt = trap_p,
                .prompt_spans = &trap_spans,
                .rng = &rng0,
                .seed_used = 11,
                .seed_source = .explicit,
                .max_tokens = 4,
                .temperature = 0.0,
                .stream = false,
                .ignore_eos = false,
                .enable_thinking = false,
                .grammar_program = &prog_z,
                .starts_in_think = false,
                .loop_cd = .{ .enabled = true, .max_alpha = 0.8, .beta = 0.2, .exclude_thinking = true, .max_loops = 2 },
            },
            .{
                .slot_index = 1,
                .generation = 1,
                .request_id = 11,
                .endpoint = .chat_completions,
                .prompt = clean_p,
                .prompt_spans = &clean_spans,
                .rng = &rng1,
                .seed_used = 12,
                .seed_source = .explicit,
                .max_tokens = 4,
                .temperature = 0.0,
                .stream = false,
                .ignore_eos = false,
                .enable_thinking = true,
                .starts_in_think = true,
                .loop_cd = .{ .enabled = true, .max_alpha = 0.4, .beta = 0.15, .exclude_thinking = true, .max_loops = 3 },
            },
            .{
                .slot_index = 2,
                .generation = 1,
                .request_id = 12,
                .endpoint = .chat_completions,
                .prompt = clean_p,
                .prompt_spans = &clean_spans,
                .rng = &rng2,
                .seed_used = 13,
                .seed_source = .explicit,
                .max_tokens = 4,
                .temperature = 0.0,
                .stream = false,
                .ignore_eos = false,
                .enable_thinking = false,
                .starts_in_think = false,
                .loop_cd = .{ .enabled = true, .max_alpha = 0.5, .beta = 0.1, .exclude_thinking = true, .max_loops = 2 },
            },
        };

        var bh = br.handler();
        var tok_buf: [64]u32 = undefined;
        var p_lens: [3]u32 = undefined;
        var first_toks: [3]u32 = undefined;
        const rng_ptrs = [_]*aminfer.rng.RequestRng{ &rng0, &rng1, &rng2 };

        for (0..3) |si| {
            const tres = try bh.tokenizeWithBoundaryFn.?(bh.ctx, &jobs[si], &tok_buf);
            p_lens[si] = @intCast(tres.prompt_len);
            const ptoks = tok_buf[0..tres.prompt_len];
            _ = bh.backend.lookupPrefix(@intCast(si), ptoks);
            const pr = try bh.backend.prefillSlot(&.{
                .slot_id = @intCast(si),
                .request_id = jobs[si].request_id,
                .user_tag = si,
                .tokens = ptoks,
                .start_pos = 0,
                .total_prompt_len = p_lens[si],
                .is_final_chunk = true,
                .prefix_handle = 0,
                .temperature = 0.0,
                .rng = rng_ptrs[si],
                .ngram_domain = "",
            });
            first_toks[si] = pr.first_token;
        }
        defer {
            bh.backend.releaseSlot(0, 0);
            bh.backend.releaseSlot(1, 0);
            bh.backend.releaseSlot(2, 0);
        }
        br.slot_loop_cd[0].adaptive_alpha = false;

        // M5: Slot 0's untrusted `<think>` did NOT flip `in_thinking = true`; Slot 1's `starts_in_think = true` DID!
        try std.testing.expect(!grt.slotThinkTracker(0).?.inThinking());
        try std.testing.expect(grt.slotThinkTracker(1).?.inThinking());
        try std.testing.expect(!grt.slotThinkTracker(2).?.inThinking());
        try std.testing.expectEqual(@as(u32, 'Z'), first_toks[0]);
        try std.testing.expect(gm.loop_cd_allowed_mask_cb == null);

        // Step decode all 3 slots together: incompatible `max_loops_override` (`2` vs `3`)
        // must split into `[0, 2]` (`effective_max_loops = 2`) and `[1]` (`effective_max_loops = 3`),
        // with per-row `LoopCdConfig` preserved and `AllowedMaskCallback` attached for Slot 0!
        const slot_ids = [_]u16{ 0, 1, 2 };
        const req_ids = [_]u64{ 10, 11, 12 };
        const tags = [_]u64{ 0, 1, 2 };
        const temps = [_]f32{ 0.0, 0.0, 0.0 };
        const domains = [_][]const u8{ "", "", "" };
        const handles = [_]u64{ 0, 0, 0 };
        var out_toks = [_]u32{ 0, 0, 0 };
        var slot_errs = [_]?aminfer.batch_scheduler.BackendError{ null, null, null };

        try bh.backend.stepDecodeBatch(&.{
            .slot_ids = &slot_ids,
            .request_ids = &req_ids,
            .user_tags = &tags,
            .input_tokens = &first_toks,
            .seq_positions = &p_lens,
            .temperatures = &temps,
            .rngs = &rng_ptrs,
            .ngram_domains = &domains,
            .prefix_handles = &handles,
            .slot_errors = &slot_errs,
        }, &out_toks);

        try std.testing.expectEqual(@as(usize, 2), spy.decode_calls);
        // Group 0: slots `[0, 2]` (`max_loops_override = 2`).
        try std.testing.expectEqual(@as(usize, 2), spy.call_batch_lens[0]);
        try std.testing.expectEqual([2]u16{ 0, 2 }, spy.call_slots[0][0..2].*);
        try std.testing.expectEqual(@as(u32, 2), spy.call_eff_loops[0]);
        try std.testing.expectEqual(@as(?u64, 0b11), spy.call_row_mask[0]);
        try std.testing.expect(spy.call_had_mask_cb[0]);
        try std.testing.expect(spy.call_cb_row0_allowed_z[0]);
        try std.testing.expectEqual(@as(usize, 2), spy.call_row_cfg_lens[0]);
        try std.testing.expect(spy.call_row_cfgs[0][0].enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 0.8), spy.call_row_cfgs[0][0].max_alpha, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.2), spy.call_row_cfgs[0][0].beta, 1e-6);
        try std.testing.expect(!spy.call_row_cfgs[0][0].adaptive_alpha);
        try std.testing.expect(spy.call_row_cfgs[0][1].enabled);
        try std.testing.expectApproxEqAbs(@as(f32, 0.5), spy.call_row_cfgs[0][1].max_alpha, 1e-6);
        try std.testing.expectApproxEqAbs(@as(f32, 0.1), spy.call_row_cfgs[0][1].beta, 1e-6);
        try std.testing.expect(spy.call_row_cfgs[0][1].adaptive_alpha);

        // Group 1: slot `[1]` (`max_loops_override = 3`, `in_thinking = true` -> `enabled = false`).
        try std.testing.expectEqual(@as(usize, 1), spy.call_batch_lens[1]);
        try std.testing.expectEqual(@as(u16, 1), spy.call_slots[1][0]);
        try std.testing.expectEqual(@as(u32, 3), spy.call_eff_loops[1]);
        try std.testing.expectEqual(@as(?u64, 0), spy.call_row_mask[1]);
        try std.testing.expect(!spy.call_had_mask_cb[1]);
        try std.testing.expect(!spy.call_row_cfgs[1][0].enabled);

        try std.testing.expect(slot_errs[0] == null);
        try std.testing.expect(slot_errs[1] == null);
        try std.testing.expect(slot_errs[2] == null);
        try std.testing.expectEqual(@as(u32, 'Z'), out_toks[0]);
        try std.testing.expect(gm.loop_cd_row_configs_override == null);
        try std.testing.expect(gm.loop_cd_row_mask_override == null);
        try std.testing.expect(gm.loop_cd_allowed_mask_cb == null);
    }

    // 2. Constrained-null failure handling (`AllTokensMasked` -> `error.PrefillFailed` in prefill,
    //    `slot_errors[bad] = error.DecodeFailed` in decode without corrupting think_tracker or healthy slots).
    {
        const tok_no_eos_json = try buildH3TestBpeTokenizerJson(alloc, false, true);
        defer alloc.free(tok_no_eos_json);
        var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(alloc, tok_no_eos_json);
        defer tok.deinit(alloc);

        var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
            .vocab_size = 132,
            .mode = .native_recurrent,
            .max_loops = 2,
        });
        defer bundle.deinit(alloc);

        var gm = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
        });
        defer gm.deinit(alloc);

        var grt = try aminfer.graph.GraphBatchRuntime.init(alloc, &gm, .{
            .max_slots = 4,
            .prefix_cache_chunks = 8,
        });
        defer grt.deinit(alloc);

        const tpl = aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);
        var br = try BatchServeRunner.init(alloc, grt.batchBackend(), null, &tok, tpl, 132, null, null, 64);
        defer br.deinit(alloc);
        br.graph_batch_rt = &grt;

        var prog_bad_prefill: aminfer.grammar.GrammarProgram = .{};
        try aminfer.grammar.compileGbnf(&prog_bad_prefill, "root ::= \"ÿ\"");
        var prog_exhaust_decode: aminfer.grammar.GrammarProgram = .{};
        try aminfer.grammar.compileGbnf(&prog_exhaust_decode, "root ::= \"Z\"");
        var prog_ok: aminfer.grammar.GrammarProgram = .{};
        try aminfer.grammar.compileGbnf(&prog_ok, "root ::= \"Z\" \"Z\" \"Z\"");

        var rng_bad_p = try aminfer.rng.RequestRng.init(20);
        var rng_fail = try aminfer.rng.RequestRng.init(21);
        var rng_ok = try aminfer.rng.RequestRng.init(22);
        const prompt_p = "hi";
        const prompt_spans = [_]aminfer.chat_template.PromptSpan{.{ .len = prompt_p.len, .allow_special = false }};

        var bh = br.handler();
        var tok_buf: [64]u32 = undefined;

        // 2a. Prefill constrained-null must return `error.PrefillFailed` without observing greedy token!
        const bad_prefill_job: aminfer.server.InferenceJob = .{
            .slot_index = 2,
            .generation = 1,
            .request_id = 200,
            .endpoint = .chat_completions,
            .prompt = prompt_p,
            .prompt_spans = &prompt_spans,
            .rng = &rng_bad_p,
            .seed_used = 20,
            .seed_source = .explicit,
            .max_tokens = 2,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = false,
            .enable_thinking = false,
            .grammar_program = &prog_bad_prefill,
        };
        const tres_bp = try bh.tokenizeWithBoundaryFn.?(bh.ctx, &bad_prefill_job, &tok_buf);
        try std.testing.expectError(error.PrefillFailed, bh.backend.prefillSlot(&.{
            .slot_id = 2,
            .request_id = bad_prefill_job.request_id,
            .user_tag = 2,
            .tokens = tok_buf[0..tres_bp.prompt_len],
            .start_pos = 0,
            .total_prompt_len = @intCast(tres_bp.prompt_len),
            .is_final_chunk = true,
            .prefix_handle = 0,
            .temperature = 0.0,
            .rng = &rng_bad_p,
            .ngram_domain = "",
        }));
        try std.testing.expectEqual(@as(u32, 0), grt.slotThinkTracker(2).?.historyLen());
        bh.backend.releaseSlot(2, 0);

        // 2b. Decode constrained-null: Slot 0 exhausts "Z" after prefill (so decode allows zero tokens),
        //     co-scheduled with healthy Slot 1 ("ZZZ"). Slot 0 must abort with `error.DecodeFailed` and
        //     NOT advance `gstate` or `think_tracker`, while healthy Slot 1 succeeds!
        const job_fail: aminfer.server.InferenceJob = .{
            .slot_index = 0,
            .generation = 1,
            .request_id = 201,
            .endpoint = .chat_completions,
            .prompt = prompt_p,
            .prompt_spans = &prompt_spans,
            .rng = &rng_fail,
            .seed_used = 21,
            .seed_source = .explicit,
            .max_tokens = 3,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = false,
            .enable_thinking = false,
            .grammar_program = &prog_exhaust_decode,
        };
        const job_ok: aminfer.server.InferenceJob = .{
            .slot_index = 1,
            .generation = 1,
            .request_id = 202,
            .endpoint = .chat_completions,
            .prompt = prompt_p,
            .prompt_spans = &prompt_spans,
            .rng = &rng_ok,
            .seed_used = 22,
            .seed_source = .explicit,
            .max_tokens = 3,
            .temperature = 0.0,
            .stream = false,
            .ignore_eos = false,
            .enable_thinking = false,
            .grammar_program = &prog_ok,
        };

        const tres0 = try bh.tokenizeWithBoundaryFn.?(bh.ctx, &job_fail, &tok_buf);
        const plen0: u32 = @intCast(tres0.prompt_len);
        const pr0 = try bh.backend.prefillSlot(&.{
            .slot_id = 0,
            .request_id = job_fail.request_id,
            .user_tag = 0,
            .tokens = tok_buf[0..plen0],
            .start_pos = 0,
            .total_prompt_len = plen0,
            .is_final_chunk = true,
            .prefix_handle = 0,
            .temperature = 0.0,
            .rng = &rng_fail,
            .ngram_domain = "",
        });
        defer bh.backend.releaseSlot(0, 0);
        try std.testing.expectEqual(@as(u32, 'Z'), pr0.first_token);

        const tres1 = try bh.tokenizeWithBoundaryFn.?(bh.ctx, &job_ok, &tok_buf);
        const plen1: u32 = @intCast(tres1.prompt_len);
        const pr1 = try bh.backend.prefillSlot(&.{
            .slot_id = 1,
            .request_id = job_ok.request_id,
            .user_tag = 1,
            .tokens = tok_buf[0..plen1],
            .start_pos = 0,
            .total_prompt_len = plen1,
            .is_final_chunk = true,
            .prefix_handle = 0,
            .temperature = 0.0,
            .rng = &rng_ok,
            .ngram_domain = "",
        });
        defer bh.backend.releaseSlot(1, 0);
        try std.testing.expectEqual(@as(u32, 'Z'), pr1.first_token);

        const fail_hist_before = grt.slotThinkTracker(0).?.historyLen();
        const ok_hist_before = grt.slotThinkTracker(1).?.historyLen();
        const fail_gstate_before = br.slot_constraints[0].gstate;

        const d_slots = [_]u16{ 0, 1 };
        const d_reqs = [_]u64{ 201, 202 };
        const d_tags = [_]u64{ 0, 1 };
        const d_in = [_]u32{ pr0.first_token, pr1.first_token };
        const d_pos = [_]u32{ plen0, plen1 };
        const d_temps = [_]f32{ 0.0, 0.0 };
        const d_rngs = [_]*aminfer.rng.RequestRng{ &rng_fail, &rng_ok };
        const d_domains = [_][]const u8{ "", "" };
        const d_handles = [_]u64{ 0, 0 };
        var d_out = [_]u32{ 0, 0 };
        var d_errs = [_]?aminfer.batch_scheduler.BackendError{ null, null };

        try bh.backend.stepDecodeBatch(&.{
            .slot_ids = &d_slots,
            .request_ids = &d_reqs,
            .user_tags = &d_tags,
            .input_tokens = &d_in,
            .seq_positions = &d_pos,
            .temperatures = &d_temps,
            .rngs = &d_rngs,
            .ngram_domains = &d_domains,
            .prefix_handles = &d_handles,
            .slot_errors = &d_errs,
        }, &d_out);

        try std.testing.expectEqual(@as(?aminfer.batch_scheduler.BackendError, error.DecodeFailed), d_errs[0]);
        try std.testing.expect(d_errs[1] == null);
        try std.testing.expectEqual(@as(u32, 'Z'), d_out[1]);
        try std.testing.expectEqual(fail_hist_before, grt.slotThinkTracker(0).?.historyLen());
        try std.testing.expectEqual(ok_hist_before + 1, grt.slotThinkTracker(1).?.historyLen());
        try std.testing.expectEqual(fail_gstate_before.stack_count, br.slot_constraints[0].gstate.stack_count);
        try std.testing.expectEqual(fail_gstate_before.can_accept_eof, br.slot_constraints[0].gstate.can_accept_eof);
        try std.testing.expectEqualSlices(u64, &fail_gstate_before.allowed_bytes.words, &br.slot_constraints[0].gstate.allowed_bytes.words);
    }
}

test "H1, H4 & M4 Batch LoopSchedule/LoopCD bit-exact parity, admission guards, DeepSeek ToolCallParser, and fail-closed chat attachments" {
    const alloc = std.testing.allocator;

    // 1. H4: `GraphBatchRuntime` admission guards + bit-exact `Prelude -> Core x R -> Coda` & `LoopCD` parity vs `GraphModel`.
    {
        var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
            .vocab_size = 264,
            .mode = .native_recurrent,
            .max_loops = 3,
        });
        defer bundle.deinit(alloc);

        var gm_ref = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
        });
        defer gm_ref.deinit(alloc);

        var gm_bat = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
        });
        defer gm_bat.deinit(alloc);

        // Admission guards must reject PLE, Engram, and early-exit recurrent models.
        gm_bat.has_qwen4_ple = true;
        try std.testing.expectError(error.UnsupportedArchitecture, aminfer.graph.GraphBatchRuntime.init(alloc, &gm_bat, .{ .max_slots = 2 }));
        gm_bat.has_qwen4_ple = false;

        gm_bat.has_ds_engram = true;
        try std.testing.expectError(error.UnsupportedArchitecture, aminfer.graph.GraphBatchRuntime.init(alloc, &gm_bat, .{ .max_slots = 2 }));
        gm_bat.has_ds_engram = false;

        gm_bat.config.axes.loop_schedule.early_exit_gate = .sigmoid_linear;
        try std.testing.expectError(error.UnsupportedArchitecture, aminfer.graph.GraphBatchRuntime.init(alloc, &gm_bat, .{ .max_slots = 2 }));
        gm_bat.config.axes.loop_schedule.early_exit_gate = .none;

        var grt = try aminfer.graph.GraphBatchRuntime.init(alloc, &gm_bat, .{
            .max_slots = 2,
            .prefix_cache_chunks = 0,
        });
        defer grt.deinit(alloc);

        const lcd_cfg: aminfer.loop_cd.LoopCdConfig = .{
            .enabled = true,
            .max_alpha = 0.75,
            .beta = 0.1,
            .exclude_thinking = false,
        };
        try gm_ref.setLoopCdConfig(lcd_cfg);
        gm_ref.effective_max_loops = 3;
        gm_ref.resetKvCache();

        const prompt = [_]u32{ 65, 66, 67 };
        const ref_t0 = try gm_ref.prefillChunk(&prompt, 0, true);
        const ref_t1 = try gm_ref.stepDecode(ref_t0, @intCast(prompt.len));

        var rng_b = try aminfer.rng.RequestRng.init(42);
        try gm_bat.setLoopCdConfig(lcd_cfg);
        gm_bat.effective_max_loops = 3;
        gm_bat.loop_cd_row_mask_override = 0b1;
        defer {
            gm_bat.loop_cd_row_mask_override = null;
        }
        const pr_bat = try grt.prefillSlot(&.{
            .slot_id = 0,
            .request_id = 1,
            .user_tag = 0,
            .tokens = &prompt,
            .start_pos = 0,
            .total_prompt_len = @intCast(prompt.len),
            .is_final_chunk = true,
            .prefix_handle = 0,
            .temperature = 0.0,
            .rng = &rng_b,
            .ngram_domain = "",
        });
        defer grt.batchBackend().releaseSlot(0, 0);
        try std.testing.expectEqual(ref_t0, pr_bat.first_token);

        const s_ids = [_]u16{0};
        const r_ids = [_]u64{1};
        const u_tags = [_]u64{0};
        const in_toks = [_]u32{pr_bat.first_token};
        const s_pos = [_]u32{@intCast(prompt.len)};
        const temps = [_]f32{0.0};
        const rngs = [_]*aminfer.rng.RequestRng{&rng_b};
        const doms = [_][]const u8{""};
        const phs = [_]u64{0};
        var s_errs = [_]?aminfer.batch_scheduler.BackendError{null};
        var out_toks = [_]u32{0};
        try grt.stepDecodeBatch(&.{
            .slot_ids = &s_ids,
            .request_ids = &r_ids,
            .user_tags = &u_tags,
            .input_tokens = &in_toks,
            .seq_positions = &s_pos,
            .temperatures = &temps,
            .rngs = &rngs,
            .ngram_domains = &doms,
            .prefix_handles = &phs,
            .slot_errors = &s_errs,
        }, &out_toks);
        try std.testing.expect(s_errs[0] == null);
        try std.testing.expectEqual(ref_t1, out_toks[0]);
    }

    // 2. H1: DeepSeek `ToolCallParser` extracts tool name and JSON arguments even when args contain `"name"` / `"input"`.
    {
        const CollectCtx = struct {
            name: [64]u8 = undefined,
            name_len: usize = 0,
            args: [256]u8 = undefined,
            args_len: usize = 0,
            ended: usize = 0,

            fn emit(self: *@This(), ev: aminfer.server.ToolCallStreamEvent) !void {
                switch (ev) {
                    .text => {},
                    .tool_start => |ts| {
                        @memcpy(self.name[0..ts.name.len], ts.name);
                        self.name_len = ts.name.len;
                    },
                    .tool_args_delta => |ad| {
                        @memcpy(self.args[self.args_len..][0..ad.delta.len], ad.delta);
                        self.args_len += ad.delta.len;
                    },
                    .tool_end => self.ended += 1,
                }
            }
        };
        var parser: aminfer.server.ToolCallParser = .{};
        parser.resetForDialect(1, .deepseek);
        var cctx: CollectCtx = .{};
        const ds_payload =
            "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81begin\xef\xbd\x9c>" ++
            "<\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81begin\xef\xbd\x9c>function<\xef\xbd\x9ctool\xe2\x96\x81sep\xef\xbd\x9c>create_user\n```json\n{\"name\":\"Alice\",\"input\":\"hi\"}\n```<\xef\xbd\x9ctool\xe2\x96\x81call\xe2\x96\x81end\xef\xbd\x9c>" ++
            "<\xef\xbd\x9ctool\xe2\x96\x81calls\xe2\x96\x81end\xef\xbd\x9c>";
        try parser.feed(ds_payload, &cctx, CollectCtx.emit);
        try parser.flush(&cctx, CollectCtx.emit);
        try std.testing.expectEqualStrings("create_user", cctx.name[0..cctx.name_len]);
        try std.testing.expectEqualStrings("{\"name\":\"Alice\",\"input\":\"hi\"}", cctx.args[0..cctx.args_len]);
        try std.testing.expectEqual(@as(usize, 1), cctx.ended);
    }

    // 3. M4: `ChatEngineRunner` fails closed on `/image` and `/video` attachments.
    {
        var dummy: u8 = 0;
        try std.testing.expectError(error.BackendFailed, ChatEngineRunner.loadAttachmentCallback(&dummy, .image, "test.png"));
        try std.testing.expectError(error.BackendFailed, ChatEngineRunner.loadAttachmentCallback(&dummy, .video, "test.mp4"));
    }
}

test "P1.2 & P2.3 CLI parsers default --cold-slots=0, parse --io-backend on chat/decode/spec-decode/serve, and estimateExternalDraftReserveBytes" {
    const alloc = std.testing.allocator;

    // 1. Default `--cold-slots` is `0` (`auto`) and `--io-backend` defaults to `.auto` across all subcommands.
    const dec_def = try parseDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 0), dec_def.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.auto, dec_def.io_backend);

    const bdec_def = try parseBenchDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 0), bdec_def.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.auto, bdec_def.io_backend);

    const spec_def = try parseSpecDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 0), spec_def.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.auto, spec_def.io_backend);

    const srv_def = try parseServeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 0), srv_def.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.auto, srv_def.io_backend);

    const chat_def = try parseChatCliArgs(&.{ "--model", "m.amf" });
    try std.testing.expectEqual(@as(u32, 0), chat_def.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.auto, chat_def.io_backend);

    // 2. Explicit `--cold-slots 256` and `--io-backend` overrides work across subcommands including `chat`.
    const dec_exp = try parseDecodeArgs(&.{ "--amf", "m.amf", "--cold-slots", "256", "--io-backend", "aio" });
    try std.testing.expectEqual(@as(u32, 256), dec_exp.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.kqueue_aio, dec_exp.io_backend);

    const bdec_exp = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--cold-slots", "256", "--io-backend", "pread" });
    try std.testing.expectEqual(@as(u32, 256), bdec_exp.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.ecore_pread, bdec_exp.io_backend);

    const spec_exp = try parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--cold-slots", "256", "--io-backend", "pread" });
    try std.testing.expectEqual(@as(u32, 256), spec_exp.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.ecore_pread, spec_exp.io_backend);

    const srv_exp = try parseServeArgs(&.{ "--amf", "m.amf", "--cold-slots", "256", "--io-backend", "aio" });
    try std.testing.expectEqual(@as(u32, 256), srv_exp.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.kqueue_aio, srv_exp.io_backend);

    const chat_aio = try parseChatCliArgs(&.{ "-m", "m.amf", "--cold-slots", "256", "--io-backend", "aio" });
    try std.testing.expectEqual(@as(u32, 256), chat_aio.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.kqueue_aio, chat_aio.io_backend);

    const chat_pread = try parseChatCliArgs(&.{ "-m", "m.amf", "--io-backend", "pread" });
    try std.testing.expectEqual(aminfer.aio.IoBackend.ecore_pread, chat_pread.io_backend);

    const chat_auto = try parseChatCliArgs(&.{ "-m", "m.amf", "--io-backend", "auto" });
    try std.testing.expectEqual(aminfer.aio.IoBackend.auto, chat_auto.io_backend);

    try std.testing.expectError(error.InvalidIoBackend, parseChatCliArgs(&.{ "-m", "m.amf", "--io-backend", "uring" }));
    try std.testing.expectError(error.MissingFlagValue, parseChatCliArgs(&.{ "-m", "m.amf", "--io-backend" }));

    // 3. `estimateExternalDraftReserveBytes` returns `0` when null/empty, `256 MiB + 96 MiB` on stat failure,
    //    and `file_size + 96 MiB` on an existing temp file.
    const ws_overhead: u64 = 96 * 1024 * 1024;
    const fallback_size: u64 = 256 * 1024 * 1024;
    try std.testing.expectEqual(@as(u64, 0), estimateExternalDraftReserveBytes(null));
    try std.testing.expectEqual(@as(u64, 0), estimateExternalDraftReserveBytes(""));

    const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "p23_draft_reserve");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_dir);
        alloc.free(tmp_dir);
    }
    const missing_path = try std.fmt.allocPrintSentinel(alloc, "{s}/missing_draft.amf", .{tmp_dir}, 0);
    defer alloc.free(missing_path);
    try std.testing.expectEqual(fallback_size + ws_overhead, estimateExternalDraftReserveBytes(missing_path));

    const draft_path = try std.fmt.allocPrintSentinel(alloc, "{s}/test_draft.amf", .{tmp_dir}, 0);
    defer {
        aminfer.graph.removeTestFile(draft_path);
        alloc.free(draft_path);
    }
    const payload = "AMINFER_DRAFT_PROBE_PAYLOAD_BYTES_123456";
    {
        const fd = std.c.open(draft_path.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o600));
        try std.testing.expect(fd >= 0);
        defer _ = std.c.close(fd);
        var written: usize = 0;
        while (written < payload.len) {
            const rc = std.c.write(fd, payload.ptr + written, payload.len - written);
            try std.testing.expect(rc > 0);
            written += @intCast(rc);
        }
    }
    try std.testing.expectEqual(@as(u64, payload.len) + ws_overhead, estimateExternalDraftReserveBytes(draft_path));
}

test "power CLI parser and runPower handle -h/--help, clustered short flags, and validation" {
    const p_def = try parsePowerArgs(&.{});
    try std.testing.expect(!p_def.once);
    try std.testing.expect(p_def.json_mode);
    try std.testing.expectEqual(@as(u64, 1000), p_def.interval_ms);
    try std.testing.expectEqual(@as(u64, 0), p_def.count);
    try std.testing.expect(!p_def.show_help);

    const p_tbl = try parsePowerArgs(&.{ "-1", "--table", "-i", "250", "-n", "3" });
    try std.testing.expect(p_tbl.once);
    try std.testing.expect(!p_tbl.json_mode);
    try std.testing.expectEqual(@as(u64, 250), p_tbl.interval_ms);
    try std.testing.expectEqual(@as(u64, 3), p_tbl.count);

    const p_cluster = try parsePowerArgs(&.{"-1j"});
    try std.testing.expect(p_cluster.once);
    try std.testing.expect(p_cluster.json_mode);
    try std.testing.expect(!p_cluster.show_help);

    try std.testing.expect((try parsePowerArgs(&.{"--help"})).show_help);
    try std.testing.expect((try parsePowerArgs(&.{"-h"})).show_help);
    try std.testing.expect((try parsePowerArgs(&.{"-1h"})).show_help);
    try std.testing.expect(hasHelpFlag(&.{"--help"}));
    try std.testing.expect(hasHelpFlag(&.{"-h"}));
    try std.testing.expect(hasHelpFlag(&.{"-1h"}));

    try std.testing.expectError(error.InvalidArgument, parsePowerArgs(&.{ "-i", "0" }));
    try std.testing.expectError(error.InvalidArgument, parsePowerArgs(&.{"-i"}));
    try std.testing.expectError(error.InvalidArgument, parsePowerArgs(&.{"-n"}));
    try std.testing.expectError(error.InvalidArgument, parsePowerArgs(&.{"--bogus"}));

    // Direct runPower invocation with --help and -h writes usage cleanly without opening PowerMonitor.
    for ([_][]const [:0]const u8{ &.{"--help"}, &.{"-h"}, &.{"-1h"} }) |argv| {
        var aw: Io.Writer.Allocating = .init(std.testing.allocator);
        defer aw.deinit();
        try runPower(std.testing.allocator, argv, &aw.writer);
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "aminfer power") != null);
    }

    // Verify predictor flags parse consistently across spec-decode, serve, and bench-decode.
    const spec_pred = try parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--no-ane-predictor", "--xlp", "p.xlp" });
    try std.testing.expect(!spec_pred.enable_ane_predictor);
    try std.testing.expectEqualStrings("p.xlp", spec_pred.xlp_path.?);

    const srv_pred = try parseServeArgs(&.{ "--amf", "m.amf", "-A", "--xlp", "p.xlp" });
    try std.testing.expect(!srv_pred.enable_ane_predictor);
    try std.testing.expectEqualStrings("p.xlp", srv_pred.xlp_path.?);

    const bench_pred = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", "-A", "--xlp", "p.xlp" });
    try std.testing.expect(!bench_pred.enable_ane_predictor);
    try std.testing.expectEqualStrings("p.xlp", bench_pred.xlp_path.?);
}

test "M9.13 --ane-admit-ranks CLI parsers and cold/phase telemetry writers" {
    try std.testing.expectEqual(@as(u32, 1), try parseAneAdmitRanks("1"));
    try std.testing.expectEqual(@as(u32, 2), try parseAneAdmitRanks("2"));
    try std.testing.expectEqual(@as(u32, 3), try parseAneAdmitRanks("3"));
    for ([_][]const u8{ "", "0", "4", "-1", "abc", "2.0" }) |bad| {
        try std.testing.expectError(error.InvalidFlagValue, parseAneAdmitRanks(bad));
    }

    // Defaults across all 4 commands (explicit flag false).
    const def_dec = try parseDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 2), def_dec.ane_admit_ranks);
    try std.testing.expect(!def_dec.ane_admit_ranks_explicit);
    const def_bdec = try parseBenchDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 2), def_bdec.ane_admit_ranks);
    try std.testing.expect(!def_bdec.ane_admit_ranks_explicit);
    try std.testing.expect(def_bdec.cold_media_path == null);
    const def_spec = try parseSpecDecodeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 2), def_spec.ane_admit_ranks);
    try std.testing.expect(!def_spec.ane_admit_ranks_explicit);
    const def_srv = try parseServeArgs(&.{ "--amf", "m.amf" });
    try std.testing.expectEqual(@as(u32, 2), def_srv.ane_admit_ranks);
    try std.testing.expect(!def_srv.ane_admit_ranks_explicit);

    // bench-decode --cold-media parsing and missing value validation.
    const bdec_cm = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--cold-media", "sidecar.cold.amf", "--io-backend", "pread", "--sme2-controllers" });
    try std.testing.expectEqualStrings("sidecar.cold.amf", bdec_cm.cold_media_path.?);
    try std.testing.expectEqual(aminfer.aio.IoBackend.ecore_pread, bdec_cm.io_backend);
    try std.testing.expect(bdec_cm.use_sme2_controllers);
    try std.testing.expectError(error.MissingFlagValue, parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--cold-media" }));

    // Valid values `1..3` with both space and `=` forms across all 4 commands mark explicit=true.
    for ([_]struct { raw: [:0]const u8, eq: [:0]const u8, expected: u32 }{
        .{ .raw = "1", .eq = "--ane-admit-ranks=1", .expected = 1 },
        .{ .raw = "2", .eq = "--ane-admit-ranks=2", .expected = 2 },
        .{ .raw = "3", .eq = "--ane-admit-ranks=3", .expected = 3 },
    }) |case| {
        const d1 = try parseDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", case.raw });
        try std.testing.expectEqual(case.expected, d1.ane_admit_ranks);
        try std.testing.expect(d1.ane_admit_ranks_explicit);
        const d2 = try parseDecodeArgs(&.{ "--amf", "m.amf", case.eq });
        try std.testing.expectEqual(case.expected, d2.ane_admit_ranks);
        try std.testing.expect(d2.ane_admit_ranks_explicit);

        const b1 = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", case.raw });
        try std.testing.expectEqual(case.expected, b1.ane_admit_ranks);
        try std.testing.expect(b1.ane_admit_ranks_explicit);
        const b2 = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", case.eq });
        try std.testing.expectEqual(case.expected, b2.ane_admit_ranks);
        try std.testing.expect(b2.ane_admit_ranks_explicit);

        const s1 = try parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", case.raw });
        try std.testing.expectEqual(case.expected, s1.ane_admit_ranks);
        try std.testing.expect(s1.ane_admit_ranks_explicit);
        const s2 = try parseSpecDecodeArgs(&.{ "--amf", "m.amf", case.eq });
        try std.testing.expectEqual(case.expected, s2.ane_admit_ranks);
        try std.testing.expect(s2.ane_admit_ranks_explicit);

        const v1 = try parseServeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", case.raw });
        try std.testing.expectEqual(case.expected, v1.ane_admit_ranks);
        try std.testing.expect(v1.ane_admit_ranks_explicit);
        const v2 = try parseServeArgs(&.{ "--amf", "m.amf", case.eq });
        try std.testing.expectEqual(case.expected, v2.ane_admit_ranks);
        try std.testing.expect(v2.ane_admit_ranks_explicit);
    }

    // Invalid and missing values fail closed across all 4 commands.
    for ([_][:0]const u8{ "0", "4", "-1", "abc", "" }) |bad| {
        try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", bad }));
        try std.testing.expectError(error.InvalidFlagValue, parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", bad }));
        try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", bad }));
        try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks", bad }));
    }
    for ([_][:0]const u8{ "--ane-admit-ranks=", "--ane-admit-ranks=0", "--ane-admit-ranks=4", "--ane-admit-ranks=xyz" }) |bad_eq| {
        try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", bad_eq }));
        try std.testing.expectError(error.InvalidFlagValue, parseBenchDecodeArgs(&.{ "--amf", "m.amf", bad_eq }));
        try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "--amf", "m.amf", bad_eq }));
        try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "--amf", "m.amf", bad_eq }));
    }
    try std.testing.expectError(error.MissingFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks" }));
    try std.testing.expectError(error.MissingFlagValue, parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks" }));
    try std.testing.expectError(error.MissingFlagValue, parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "--amf", "m.amf", "--ane-admit-ranks" }));

    // Formatting check for writeColdExpertStats and writeDecodePhaseTimings.
    var aw_cold: Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw_cold.deinit();
    try writeColdExpertStats("decode", .{
        .total_cold_experts = 128,
        .slot_count = 64,
        .io_backend = .ecore_pread,
        .ane_predictor_active = true,
        .ane_predictor_uses_ne = true,
        .ane_predictor_compile_ms = 12.5,
        .cache_telemetry = .{
            .unused_prefetched_experts = 7,
            .unused_prefetched_resident = 3,
            .prefetch_wait_ns = 1500,
            .sync_miss_wait_ns = 2500,
            .acquire_wall_ns = 4200,
        },
    }, &aw_cold.writer);
    const cold_txt = aw_cold.written();
    try std.testing.expect(std.mem.indexOf(u8, cold_txt, "decode.cold_unused_prefetched    7\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, cold_txt, "decode.cold_unused_prefetched_resident 3\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, cold_txt, "decode.cold_acquire_wall_us      4.2\n") != null);

    var aw_phase: Io.Writer.Allocating = .init(std.testing.allocator);
    defer aw_phase.deinit();
    try writeDecodePhaseTimings("spec", .{
        .flush_frame_ns = 12_300,
        .flush_frame_count = 4,
        .prepare_ple_ns = 45_600,
        .prepare_ple_count = 5,
        .acquire_cold_ns = 78_900,
        .acquire_cold_count = 6,
        .drain_ane_ns = 2_400,
        .drain_ane_count = 7,
        .early_ple_frame_commits = 2,
    }, &aw_phase.writer);
    const phase_txt = aw_phase.written();
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.flush_frame_us           12.3\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.flush_frame_count        4\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.prepare_ple_us           45.6\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.prepare_ple_count        5\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.acquire_cold_us          78.9\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.acquire_cold_count       6\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.drain_ane_us             2.4\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.drain_ane_count          7\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.drain_ane_overlapped     0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.drain_ane_poll_hits      0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.ane_active_layers        0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.ane_bypass_layers        0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.ane_bypass_transitions   0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, phase_txt, "spec.phase.early_ple_frame_commits  2\n") != null);

    // M9.13.1 `--ane-policy` parsing, `-A` conflict fail-closed, and `--ane-policy=off` sync across all 4 commands.
    for ([_]struct { raw: [:0]const u8, eq: [:0]const u8, expected: aminfer.graph.AnePolicy, enabled: bool }{
        .{ .raw = "auto", .eq = "--ane-policy=auto", .expected = .auto, .enabled = true },
        .{ .raw = "always", .eq = "--ane-policy=always", .expected = .always, .enabled = true },
        .{ .raw = "off", .eq = "--ane-policy=off", .expected = .off, .enabled = false },
    }) |pcase| {
        const d1 = try parseDecodeArgs(&.{ "--amf", "m.amf", "--ane-policy", pcase.raw });
        try std.testing.expectEqual(pcase.expected, d1.ane_policy);
        try std.testing.expectEqual(pcase.enabled, d1.enable_ane_predictor);
        try std.testing.expect(d1.ane_policy_explicit);
        const d2 = try parseDecodeArgs(&.{ "--amf", "m.amf", pcase.eq });
        try std.testing.expectEqual(pcase.expected, d2.ane_policy);
        try std.testing.expectEqual(pcase.enabled, d2.enable_ane_predictor);

        const b1 = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--ane-policy", pcase.raw });
        try std.testing.expectEqual(pcase.expected, b1.ane_policy);
        try std.testing.expectEqual(pcase.enabled, b1.enable_ane_predictor);
        const b2 = try parseBenchDecodeArgs(&.{ "--amf", "m.amf", pcase.eq });
        try std.testing.expectEqual(pcase.expected, b2.ane_policy);

        const s1 = try parseSpecDecodeArgs(&.{ "--amf", "m.amf", "--ane-policy", pcase.raw });
        try std.testing.expectEqual(pcase.expected, s1.ane_policy);
        try std.testing.expectEqual(pcase.enabled, s1.enable_ane_predictor);
        const s2 = try parseSpecDecodeArgs(&.{ "--amf", "m.amf", pcase.eq });
        try std.testing.expectEqual(pcase.expected, s2.ane_policy);

        const v1 = try parseServeArgs(&.{ "--amf", "m.amf", "--ane-policy", pcase.raw });
        try std.testing.expectEqual(pcase.expected, v1.ane_policy);
        try std.testing.expectEqual(pcase.enabled, v1.enable_ane_predictor);
        const v2 = try parseServeArgs(&.{ "--amf", "m.amf", pcase.eq });
        try std.testing.expectEqual(pcase.expected, v2.ane_policy);
    }
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--ane-policy", "bad" }));
    try std.testing.expectError(error.MissingFlagValue, parseDecodeArgs(&.{ "--amf", "m.amf", "--ane-policy" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseDecodeArgs(&.{ "--amf", "m.amf", "-A", "--ane-policy", "always" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseBenchDecodeArgs(&.{ "--amf", "m.amf", "--no-ane-predictor", "--ane-policy=auto" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseSpecDecodeArgs(&.{ "--amf", "m.amf", "-A", "--ane-policy=always" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseServeArgs(&.{ "--amf", "m.amf", "-A", "--ane-policy", "auto" }));
    const off_combo = try parseDecodeArgs(&.{ "--amf", "m.amf", "-A", "--ane-policy", "off" });
    try std.testing.expectEqual(aminfer.graph.AnePolicy.off, off_combo.ane_policy);
    try std.testing.expect(!off_combo.enable_ane_predictor);
}

test "M9.13 non-graph Qwen3Model fails closed on explicit --ane-admit-ranks and graph -n 1 resets phase timings" {
    const alloc = std.testing.allocator;
    const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m913_cli_e2e");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_dir);
        alloc.free(tmp_dir);
    }

    const writeBytes = struct {
        fn call(path_z: [:0]const u8, body: []const u8) !void {
            const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.FileCreateFailed;
            defer _ = std.c.close(fd);
            var off: usize = 0;
            while (off < body.len) {
                const rc = std.c.write(fd, body.ptr + off, body.len - off);
                if (rc <= 0) return error.WriteFailed;
                off += @intCast(rc);
            }
        }
    }.call;

    const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
    defer alloc.free(tok_json);
    const tok_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "tokenizer.json" });
    defer alloc.free(tok_path);
    try writeBytes(tok_path, tok_json);

    // Build a minimal valid AMF file once so AmfFile.open succeeds when testing both
    // non-graph Qwen3 config rejection and GraphModel `-n 1` / bench-decode paths.
    var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
        .vocab_size = 264,
        .mode = .native_recurrent,
        .max_loops = 3,
    });
    defer bundle.deinit(alloc);
    const graph_amf = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "graph.amf" });
    defer alloc.free(graph_amf);
    try writeBytes(graph_amf, bundle.amf_bytes);

    // 1. Non-graph Qwen3 config fails closed with error.UnsupportedAneAdmitRanks when --ane-admit-ranks is explicitly passed.
    const q3_cfg_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "qwen3_config.json" });
    defer alloc.free(q3_cfg_path);
    try writeBytes(q3_cfg_path,
        \\{"architectures":["Qwen3ForCausalLM"],"vocab_size":264,"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"intermediate_size":128,"max_position_embeddings":512,"bos_token_id":1,"eos_token_id":2}
    );

    var sink_aw: Io.Writer.Allocating = .init(alloc);
    defer sink_aw.deinit();

    try std.testing.expectError(error.UnsupportedAneAdmitRanks, runDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "-p", "hi", "--ane-admit-ranks", "1" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAneAdmitRanks, runDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "-p", "hi", "--ane-admit-ranks=2" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAneAdmitRanks, runBenchDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "--ane-admit-ranks", "3" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAneAdmitRanks, runSpecDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "-p", "hi", "--ane-admit-ranks=1" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAneAdmitRanks, runServe(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "--ane-admit-ranks", "2" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAnePolicy, runDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "-p", "hi", "--ane-policy", "always" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAnePolicy, runBenchDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "--ane-policy=auto" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAnePolicy, runSpecDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "-p", "hi", "--ane-policy", "off" }, &sink_aw.writer));
    try std.testing.expectError(error.UnsupportedAnePolicy, runServe(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "--ane-policy=always" }, &sink_aw.writer));
    if (runDecode(alloc, &.{ "-m", graph_amf, "-c", q3_cfg_path, "-k", tok_path, "-p", "hi" }, &sink_aw.writer)) {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expect(err != error.UnsupportedAneAdmitRanks);
    }

    // 2. GraphModel synthetic bundle: `-n 1` on decode & spec-decode resets post-prefill telemetry before checking gen_count < max_tokens,
    //    and bench-decode forwards io-backend / sme2-controllers / ane-admit-ranks through GraphDecodeBenchOptions.
    const graph_cfg = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "graph_config.json" });
    defer alloc.free(graph_cfg);
    try writeBytes(graph_cfg,
        \\{"vocab_size":264,"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"loop_schedule":{"mode":"native_recurrent","start_layer":1,"end_layer":3,"max_loops":3,"inject_x_init":true}}
    );

    var dec_aw: Io.Writer.Allocating = .init(alloc);
    defer dec_aw.deinit();
    try runDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_path, "-p", "hi", "-n", "1", "--ane-admit-ranks", "3" }, &dec_aw.writer);
    const dec_out = dec_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, dec_out, "decode.phase.flush_frame_count        0\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, dec_out, "decode.phase.early_ple_frame_commits  0\n") != null);

    var spec_aw: Io.Writer.Allocating = .init(alloc);
    defer spec_aw.deinit();
    try runSpecDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_path, "-p", "hi", "-n", "1", "--ane-admit-ranks=1" }, &spec_aw.writer);
    const spec_out = spec_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, spec_out, "spec.phase.flush_frame_count        0\n") != null);

    var bench_aw: Io.Writer.Allocating = .init(alloc);
    defer bench_aw.deinit();
    try runBenchDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "--prefill-tokens", "4", "--decode-steps", "2", "--io-backend", "pread", "--sme2-controllers", "--ane-admit-ranks", "3", "--ane-policy", "always" }, &bench_aw.writer);
    const bench_out = bench_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, bench_out, "graph_bench.phase.flush_frame_count") != null);
    try std.testing.expect(std.mem.indexOf(u8, bench_out, "graph_bench.ane_policy                    always\n") != null);
}

test "M9.14 Qwen4 DFlash2 auto-discovery, -M dflash2/-M mtp preference, and embedded config fallback" {
    const alloc = std.testing.allocator;

    // 1. `-M dflash2` / `--draft-mode dflash2` CLI parser wiring across spec-decode, chat, and serve.
    const dflash2_mode = try aminfer.draft.DraftMode.parse("dflash2");
    try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, dflash2_mode);
    const spec_dflash2 = try parseSpecDecodeArgs(&.{ "-m", "qwen4.amf", "-p", "hello", "-M", "dflash2" });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, spec_dflash2.draft_mode.?);
    const chat_dflash2 = try parseChatCliArgs(&.{ "-m", "qwen4.amf", "-M", "dflash2" });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, chat_dflash2.draft_mode.?);
    const serve_dflash2 = try parseServeArgs(&.{ "-m", "qwen4.amf", "--draft-mode", "dflash2" });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, serve_dflash2.draft_mode.?);

    const writeBytes = struct {
        fn call(path_z: [:0]const u8, body: []const u8) !void {
            const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.FileCreateFailed;
            defer _ = std.c.close(fd);
            var off: usize = 0;
            while (off < body.len) {
                const rc = std.c.write(fd, body.ptr + off, body.len - off);
                if (rc <= 0) return error.WriteFailed;
                off += @intCast(rc);
            }
        }
    }.call;

    const q4_cfg_json =
        \\{"model_type":"qwen4_exp","vocab_size":512,"hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":16,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"mtp":{"amf_file":"mtp.amf","config_file":"mtp_config.json"}}
    ;
    var q4_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, q4_cfg_json);
    defer q4_gcfg.deinit(alloc);
    try std.testing.expect(q4_gcfg.is_qwen4_exp);

    const dflash2_cfg_json =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","num_hidden_layers":5,"hidden_size":2048,"intermediate_size":6144,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35],"mask_token_id":248077}}
    ;

    // 2. Sibling `dflash2.amf` + `dflash2_config.json` auto-discovery, `-M dflash2` preference over `mtp.amf`/`dflare.amf`, and `-M mtp` non-regression.
    {
        const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m914_cli_sib");
        defer {
            aminfer.graph.removeTestDir(alloc, tmp_dir);
            alloc.free(tmp_dir);
        }
        const model_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "model.amf" });
        defer alloc.free(model_p);
        const dflash2_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dflash2.amf" });
        defer alloc.free(dflash2_p);
        const dflash2_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dflash2_config.json" });
        defer alloc.free(dflash2_cfg_p);
        const dflare_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dflare.amf" });
        defer alloc.free(dflare_p);
        const mtp_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "mtp.amf" });
        defer alloc.free(mtp_p);
        const mtp_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "mtp_config.json" });
        defer alloc.free(mtp_cfg_p);

        try writeBytes(model_p, "stub");
        try writeBytes(dflash2_p, "stub");
        try writeBytes(dflash2_cfg_p, dflash2_cfg_json);
        try writeBytes(dflare_p, "stub");
        try writeBytes(mtp_p, "stub");
        try writeBytes(mtp_cfg_p,
            \\{"draft_format":"qwen4_exp_mtp","num_hidden_layers":1,"hidden_size":128,"vocab_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"hc_count":4,"hc_lowrank":16,"output_gate_type":"sigmoid","indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64}
        );

        // 2a. Auto-discovery (`explicit_mode == null`) picks `dflash2.amf` + `dflash2_config.json`.
        var auto_res = (try resolveM82DraftSpecAlloc(alloc, null, null, null, null, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer auto_res.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, auto_res.mode);
        try std.testing.expectEqualStrings(dflash2_p, auto_res.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, auto_res.config_bytes.?);
        var auto_taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
        const auto_taps = parseExplicitDFlashTargetLayers(alloc, auto_res.config_bytes, &auto_taps_buf) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u16, &.{ 19, 23, 27, 31, 35 }, auto_taps);

        // 2b. Explicit `-M dflash2` prefers `dflash2.amf` over both `dflare.amf` and `mtp.amf`.
        var exp_res = (try resolveM82DraftSpecAlloc(alloc, dflash2_mode, null, null, null, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer exp_res.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, exp_res.mode);
        try std.testing.expectEqualStrings(dflash2_p, exp_res.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, exp_res.config_bytes.?);

        // 2c. Explicit `-M mtp` skips M8.2/DFlash2 and resolves `mtp.amf` cleanly.
        const m82_for_mtp = try resolveM82DraftSpecAlloc(alloc, .mtp, null, null, null, model_p, &q4_gcfg);
        try std.testing.expect(m82_for_mtp == null);
        var std_mtp = (try resolveStandardDraftSpecAlloc(alloc, .mtp, null, null, null, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer std_mtp.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.mtp, std_mtp.mode);
        try std.testing.expectEqual(aminfer.draft.MtpArch.qwen4_exp, std_mtp.config.mtp_arch);
        try std.testing.expectEqualStrings(mtp_p, std_mtp.amf_path);
    }

    // 3. Embedded `__meta.config_json` fallback when `dflash2_config.json` is absent.
    {
        const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m914_cli_emb");
        defer {
            aminfer.graph.removeTestDir(alloc, tmp_dir);
            alloc.free(tmp_dir);
        }
        const model_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "model.amf" });
        defer alloc.free(model_p);
        const dflash2_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dflash2.amf" });
        defer alloc.free(dflash2_p);

        const meta_copy = try alloc.dupe(u8, dflash2_cfg_json);
        defer alloc.free(meta_copy);
        const dflash2_amf_bytes = try aminfer.graph.buildTestAmf(alloc, "qwen4-dflash2-test", &.{.{
            .name = aminfer.amf.META_CONFIG_JSON,
            .kind = .metadata,
            .dtype = .u32,
            .shape = .{ @intCast(meta_copy.len), 0, 0, 0 },
            .ndim = 1,
            .bytes = meta_copy,
        }});
        defer alloc.free(dflash2_amf_bytes);

        try writeBytes(model_p, "stub");
        try writeBytes(dflash2_p, dflash2_amf_bytes);

        // 3a. Auto mode falls back to embedded `__meta.config_json`.
        var auto_emb = (try resolveM82DraftSpecAlloc(alloc, null, null, null, null, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer auto_emb.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, auto_emb.mode);
        try std.testing.expectEqualStrings(dflash2_p, auto_emb.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, auto_emb.config_bytes.?);

        // 3b. Explicit `-M dflash2` falls back to embedded `__meta.config_json`.
        var exp_emb = (try resolveM82DraftSpecAlloc(alloc, dflash2_mode, null, null, null, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer exp_emb.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, exp_emb.mode);
        try std.testing.expectEqualStrings(dflash2_p, exp_emb.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, exp_emb.config_bytes.?);
        var emb_taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
        const emb_taps = parseExplicitDFlashTargetLayers(alloc, exp_emb.config_bytes, &emb_taps_buf) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u16, &.{ 19, 23, 27, 31, 35 }, emb_taps);
    }
}

test "M9.14 split config/AMF directory DFlash2 auto-discovery, -M dflash2/-M mtp preference, and wired reserve" {
    const alloc = std.testing.allocator;
    const dflash2_mode = try aminfer.draft.DraftMode.parse("dflash2");
    const ws_overhead: u64 = 96 * 1024 * 1024;

    const writeBytes = struct {
        fn call(path_z: [:0]const u8, body: []const u8) !void {
            const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.FileCreateFailed;
            defer _ = std.c.close(fd);
            var off: usize = 0;
            while (off < body.len) {
                const rc = std.c.write(fd, body.ptr + off, body.len - off);
                if (rc <= 0) return error.WriteFailed;
                off += @intCast(rc);
            }
        }
    }.call;

    const makeSubdir = struct {
        fn call(allocator: std.mem.Allocator, base: []const u8, name: []const u8) ![:0]u8 {
            const sub = try std.fs.path.joinZ(allocator, &.{ base, name });
            errdefer allocator.free(sub);
            if (std.c.mkdir(sub.ptr, 0o755) != 0) return error.MkdirFailed;
            return sub;
        }
    }.call;

    const q4_cfg_json =
        \\{"model_type":"qwen4_exp","vocab_size":512,"hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":16,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"mtp":{"amf_file":"mtp.amf","config_file":"mtp_config.json"}}
    ;
    var q4_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, q4_cfg_json);
    defer q4_gcfg.deinit(alloc);

    const dflash2_cfg_json =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","num_hidden_layers":5,"hidden_size":2048,"intermediate_size":6144,"num_attention_heads":16,"num_key_value_heads":2,"head_dim":128,"dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35],"mask_token_id":248077}}
    ;
    const mtp_cfg_json =
        \\{"draft_format":"qwen4_exp_mtp","num_hidden_layers":1,"hidden_size":128,"vocab_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"hc_count":4,"hc_lowrank":16,"output_gate_type":"sigmoid","indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64}
    ;

    // 1. `-c <hf_dir>/config.json` and `-m <amf_dir>/model.amf` in split dirs with sibling DFlash2/DFlare/MTP in `<amf_dir>`.
    {
        const tmp_root = try aminfer.graph.makeTestTempDir(alloc, "m914_cli_split");
        defer {
            aminfer.graph.removeTestDir(alloc, tmp_root);
            alloc.free(tmp_root);
        }
        const hf_dir = try makeSubdir(alloc, tmp_root, "hf");
        defer alloc.free(hf_dir);
        const amf_dir = try makeSubdir(alloc, tmp_root, "amf");
        defer alloc.free(amf_dir);

        const hf_cfg_p = try std.fs.path.joinZ(alloc, &.{ hf_dir, "config.json" });
        defer alloc.free(hf_cfg_p);
        const model_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "model.amf" });
        defer alloc.free(model_p);
        const dflash2_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "dflash2.amf" });
        defer alloc.free(dflash2_p);
        const dflash2_cfg_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "dflash2_config.json" });
        defer alloc.free(dflash2_cfg_p);
        const dflare_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "dflare.amf" });
        defer alloc.free(dflare_p);
        const mtp_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "mtp.amf" });
        defer alloc.free(mtp_p);
        const mtp_cfg_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "mtp_config.json" });
        defer alloc.free(mtp_cfg_p);

        const dflash2_payload = try alloc.alloc(u8, 4096);
        defer alloc.free(dflash2_payload);
        @memset(dflash2_payload, 0x5a);

        try writeBytes(hf_cfg_p, q4_cfg_json);
        try writeBytes(model_p, "stub-model");
        try writeBytes(dflash2_p, dflash2_payload);
        try writeBytes(dflash2_cfg_p, dflash2_cfg_json);
        try writeBytes(dflare_p, "stub-dflare");
        try writeBytes(mtp_p, "stub-mtp");
        try writeBytes(mtp_cfg_p, mtp_cfg_json);

        var auto_res = (try resolveM82DraftSpecAlloc(alloc, null, null, null, hf_cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer auto_res.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, auto_res.mode);
        try std.testing.expectEqualStrings(dflash2_p, auto_res.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, auto_res.config_bytes.?);
        try std.testing.expectEqual(@as(u64, dflash2_payload.len) + ws_overhead, estimateExternalDraftReserveBytes(auto_res.amf_path));
        var auto_taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
        const auto_taps = parseExplicitDFlashTargetLayers(alloc, auto_res.config_bytes, &auto_taps_buf) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u16, &.{ 19, 23, 27, 31, 35 }, auto_taps);

        var exp_res = (try resolveM82DraftSpecAlloc(alloc, dflash2_mode, null, null, hf_cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer exp_res.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, exp_res.mode);
        try std.testing.expectEqualStrings(dflash2_p, exp_res.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, exp_res.config_bytes.?);
        try std.testing.expectEqual(@as(u64, dflash2_payload.len) + ws_overhead, estimateExternalDraftReserveBytes(exp_res.amf_path));

        const m82_for_mtp = try resolveM82DraftSpecAlloc(alloc, .mtp, null, null, hf_cfg_p, model_p, &q4_gcfg);
        try std.testing.expect(m82_for_mtp == null);
        var std_mtp = (try resolveStandardDraftSpecAlloc(alloc, .mtp, null, null, hf_cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer std_mtp.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.mtp, std_mtp.mode);
        try std.testing.expectEqual(aminfer.draft.MtpArch.qwen4_exp, std_mtp.config.mtp_arch);
        try std.testing.expectEqualStrings(mtp_p, std_mtp.amf_path);

        // Explicit `-d mtp.amf` without `-M` must NOT be hijacked by sibling `dflash2.amf`.
        const m82_for_explicit_mtp = try resolveM82DraftSpecAlloc(alloc, null, mtp_p, null, hf_cfg_p, model_p, &q4_gcfg);
        try std.testing.expect(m82_for_explicit_mtp == null);
    }

    // 2. Split dirs with embedded `__meta.config_json` fallback when `dflash2_config.json` is absent.
    {
        const tmp_root = try aminfer.graph.makeTestTempDir(alloc, "m914_cli_split_emb");
        defer {
            aminfer.graph.removeTestDir(alloc, tmp_root);
            alloc.free(tmp_root);
        }
        const hf_dir = try makeSubdir(alloc, tmp_root, "hf");
        defer alloc.free(hf_dir);
        const amf_dir = try makeSubdir(alloc, tmp_root, "amf");
        defer alloc.free(amf_dir);

        const hf_cfg_p = try std.fs.path.joinZ(alloc, &.{ hf_dir, "config.json" });
        defer alloc.free(hf_cfg_p);
        const model_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "model.amf" });
        defer alloc.free(model_p);
        const dflash2_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "dflash2.amf" });
        defer alloc.free(dflash2_p);

        const meta_copy = try alloc.dupe(u8, dflash2_cfg_json);
        defer alloc.free(meta_copy);
        const dflash2_amf_bytes = try aminfer.graph.buildTestAmf(alloc, "qwen4-dflash2-split-emb", &.{.{
            .name = aminfer.amf.META_CONFIG_JSON,
            .kind = .metadata,
            .dtype = .u32,
            .shape = .{ @intCast(meta_copy.len), 0, 0, 0 },
            .ndim = 1,
            .bytes = meta_copy,
        }});
        defer alloc.free(dflash2_amf_bytes);

        try writeBytes(hf_cfg_p, q4_cfg_json);
        try writeBytes(model_p, "stub-model");
        try writeBytes(dflash2_p, dflash2_amf_bytes);

        var auto_emb = (try resolveM82DraftSpecAlloc(alloc, null, null, null, hf_cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer auto_emb.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, auto_emb.mode);
        try std.testing.expectEqualStrings(dflash2_p, auto_emb.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, auto_emb.config_bytes.?);
        try std.testing.expectEqual(@as(u64, dflash2_amf_bytes.len) + ws_overhead, estimateExternalDraftReserveBytes(auto_emb.amf_path));

        var exp_emb = (try resolveM82DraftSpecAlloc(alloc, dflash2_mode, null, null, hf_cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer exp_emb.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, exp_emb.mode);
        try std.testing.expectEqualStrings(dflash2_p, exp_emb.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, exp_emb.config_bytes.?);
        var emb_taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
        const emb_taps = parseExplicitDFlashTargetLayers(alloc, exp_emb.config_bytes, &emb_taps_buf) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u16, &.{ 19, 23, 27, 31, 35 }, emb_taps);
    }

    // 3. Split dirs where `dflash2.amf` lives in `<hf_dir>` (or `dflash2_config.json` lives across dirs).
    {
        const tmp_root = try aminfer.graph.makeTestTempDir(alloc, "m914_cli_split_cfgdir");
        defer {
            aminfer.graph.removeTestDir(alloc, tmp_root);
            alloc.free(tmp_root);
        }
        const hf_dir = try makeSubdir(alloc, tmp_root, "hf");
        defer alloc.free(hf_dir);
        const amf_dir = try makeSubdir(alloc, tmp_root, "amf");
        defer alloc.free(amf_dir);

        const hf_cfg_p = try std.fs.path.joinZ(alloc, &.{ hf_dir, "config.json" });
        defer alloc.free(hf_cfg_p);
        const model_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "model.amf" });
        defer alloc.free(model_p);
        const hf_dflash2_p = try std.fs.path.joinZ(alloc, &.{ hf_dir, "dflash2.amf" });
        defer alloc.free(hf_dflash2_p);
        const hf_dflash2_cfg_p = try std.fs.path.joinZ(alloc, &.{ hf_dir, "dflash2_config.json" });
        defer alloc.free(hf_dflash2_cfg_p);

        try writeBytes(hf_cfg_p, q4_cfg_json);
        try writeBytes(model_p, "stub-model");
        try writeBytes(hf_dflash2_p, "stub-hf-dflash2");
        try writeBytes(hf_dflash2_cfg_p, dflash2_cfg_json);

        var cfg_dir_res = (try resolveM82DraftSpecAlloc(alloc, dflash2_mode, null, null, hf_cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer cfg_dir_res.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, cfg_dir_res.mode);
        try std.testing.expectEqualStrings(hf_dflash2_p, cfg_dir_res.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, cfg_dir_res.config_bytes.?);
    }
}

test "M9.15 --ple-dir CLI parsing, conflict rejection, and fail-closed PLE shard resolution" {
    const alloc = std.testing.allocator;

    // 1. CLI parsers accept `--ple-dir <dir>` and `--ple-dir=<dir>` across all M6 commands.
    {
        const dec = try parseDecodeArgs(&.{ "-m", "qwen4.amf", "-p", "hi", "--ple-dir", "ple_cache" });
        try std.testing.expectEqualStrings("ple_cache", dec.m6.ple_dir.?);
        const dec_eq = try parseDecodeArgs(&.{ "-m", "qwen4.amf", "-p", "hi", "--ple-dir=ple_eq" });
        try std.testing.expectEqualStrings("ple_eq", dec_eq.m6.ple_dir.?);

        const bdec = try parseBenchDecodeArgs(&.{ "-m", "qwen4.amf", "--ple-dir", "ple_bench" });
        try std.testing.expectEqualStrings("ple_bench", bdec.m6.ple_dir.?);

        const spec = try parseSpecDecodeArgs(&.{ "-m", "qwen4.amf", "-p", "hi", "--ple-dir=ple_spec" });
        try std.testing.expectEqualStrings("ple_spec", spec.m6.ple_dir.?);

        const srv = try parseServeArgs(&.{ "-m", "qwen4.amf", "--ple-dir", "ple_srv" });
        try std.testing.expectEqualStrings("ple_srv", srv.m6.ple_dir.?);

        const chat = try parseChatCliArgs(&.{ "-m", "qwen4.amf", "--ple-dir=ple_chat" });
        try std.testing.expectEqualStrings("ple_chat", chat.m6.ple_dir.?);

        try std.testing.expect(shouldUseGraphModel("{}", dec.m6, .{}, null));
    }

    // 2. Missing value, empty value, and conflicting `--ple-dir` + `--ple-amf` fail closed.
    {
        try std.testing.expectError(error.MissingFlagValue, parseDecodeArgs(&.{ "-m", "m.amf", "--ple-dir" }));
        try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "-m", "m.amf", "--ple-dir", "" }));
        try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--ple-dir=" }));

        try std.testing.expectError(error.InvalidFlagCombination, parseDecodeArgs(&.{ "-m", "m.amf", "--ple-dir", "d", "--ple-amf", "p.amf" }));
        try std.testing.expectError(error.InvalidFlagCombination, parseBenchDecodeArgs(&.{ "-m", "m.amf", "--ple-amf", "p.amf", "--ple-dir", "d" }));
        try std.testing.expectError(error.InvalidFlagCombination, parseSpecDecodeArgs(&.{ "-m", "m.amf", "--ple-amf", "p.amf", "--ple-dir=d" }));
        try std.testing.expectError(error.InvalidFlagCombination, parseServeArgs(&.{ "-m", "m.amf", "--ple-dir=d", "--ple-amf", "p.amf" }));
        try std.testing.expectError(error.InvalidFlagCombination, parseChatCliArgs(&.{ "-m", "m.amf", "--ple-dir", "d", "--ple-amf", "p.amf" }));
    }

    const writeBytes = struct {
        fn call(path_z: [:0]const u8, body: []const u8) !void {
            const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.FileCreateFailed;
            defer _ = std.c.close(fd);
            var off: usize = 0;
            while (off < body.len) {
                const rc = std.c.write(fd, body.ptr + off, body.len - off);
                if (rc <= 0) return error.WriteFailed;
                off += @intCast(rc);
            }
        }
    }.call;

    const makeSubdir = struct {
        fn call(allocator: std.mem.Allocator, base: []const u8, name: []const u8) ![:0]u8 {
            const sub = try std.fs.path.joinZ(allocator, &.{ base, name });
            errdefer allocator.free(sub);
            if (std.c.mkdir(sub.ptr, 0o755) != 0) return error.MkdirFailed;
            return sub;
        }
    }.call;

    const q4_cfg_json =
        \\{"model_type":"qwen4_exp","vocab_size":512,"hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":16,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"]}
    ;
    var q4_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, q4_cfg_json);
    defer q4_gcfg.deinit(alloc);

    const ds_cfg_json =
        \\{"model_type":"deepseek_v41","vocab_size":2048,"hidden_size":256,"num_hidden_layers":4,"num_encoder_layers":2,"num_decoder_layers":2,"num_attention_heads":4,"head_dim":64,"kv_lora_rank":64,"q_lora_rank":64,"qk_nope_head_dim":32,"qk_rope_head_dim":32,"v_head_dim":32,"o_lora_rank":64,"o_groups":2,"n_routed_experts":8,"n_shared_experts":1,"num_experts_per_tok":2,"moe_intermediate_size":128,"hc_mult":4,"engram_layer_ids":[1],"engram_n_heads":4}
    ;
    var ds_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, ds_cfg_json);
    defer ds_gcfg.deinit(alloc);

    const tmp_root = try aminfer.graph.makeTestTempDir(alloc, "m915_ple_dir");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_root);
        alloc.free(tmp_root);
    }

    const cfg_dir = try makeSubdir(alloc, tmp_root, "cfg");
    defer alloc.free(cfg_dir);
    const amf_dir = try makeSubdir(alloc, tmp_root, "amf");
    defer alloc.free(amf_dir);
    const ple_dir = try makeSubdir(alloc, tmp_root, "ple_nvme");
    defer alloc.free(ple_dir);
    const empty_ple_dir = try makeSubdir(alloc, tmp_root, "empty_ple");
    defer alloc.free(empty_ple_dir);
    const non_ple_dir = try makeSubdir(alloc, tmp_root, "non_ple");
    defer alloc.free(non_ple_dir);
    const partial_ple_dir = try makeSubdir(alloc, tmp_root, "partial_ple");
    defer alloc.free(partial_ple_dir);
    const engram_dir = try makeSubdir(alloc, tmp_root, "engram_nvme");
    defer alloc.free(engram_dir);
    const single_engram_dir = try makeSubdir(alloc, tmp_root, "single_engram");
    defer alloc.free(single_engram_dir);

    const cfg_p = try std.fs.path.joinZ(alloc, &.{ cfg_dir, "config.json" });
    defer alloc.free(cfg_p);
    const model_p = try std.fs.path.joinZ(alloc, &.{ amf_dir, "model.amf" });
    defer alloc.free(model_p);
    try writeBytes(cfg_p, q4_cfg_json);
    try writeBytes(model_p, "stub-model");

    // Sibling shards in `amf_dir` and `cfg_dir` must be ignored when `--ple-dir` is set,
    // and still discovered when `--ple-dir` is omitted.
    const amf_sib0 = try std.fs.path.joinZ(alloc, &.{ amf_dir, "ple-shard-00-of-02.amf" });
    defer alloc.free(amf_sib0);
    const amf_sib1 = try std.fs.path.joinZ(alloc, &.{ amf_dir, "ple-shard-01-of-02.amf" });
    defer alloc.free(amf_sib1);
    const cfg_sib0 = try std.fs.path.joinZ(alloc, &.{ cfg_dir, "ple-shard-00-of-02.amf" });
    defer alloc.free(cfg_sib0);
    const cfg_sib1 = try std.fs.path.joinZ(alloc, &.{ cfg_dir, "ple-shard-01-of-02.amf" });
    defer alloc.free(cfg_sib1);
    try writeBytes(amf_sib0, "stub");
    try writeBytes(amf_sib1, "stub");
    try writeBytes(cfg_sib0, "stub");
    try writeBytes(cfg_sib1, "stub");

    // Populate `ple_dir` with 3-digit `ple-shard-000-of-002.amf` + `001` plus unrelated/hidden files.
    const override_ple0 = try std.fs.path.joinZ(alloc, &.{ ple_dir, "ple-shard-000-of-002.amf" });
    defer alloc.free(override_ple0);
    const override_ple1 = try std.fs.path.joinZ(alloc, &.{ ple_dir, "ple-shard-001-of-002.amf" });
    defer alloc.free(override_ple1);
    const hidden_appledouble = try std.fs.path.joinZ(alloc, &.{ ple_dir, "._ple-shard-000-of-002.amf" });
    defer alloc.free(hidden_appledouble);
    const unrelated_amf = try std.fs.path.joinZ(alloc, &.{ ple_dir, "model.amf" });
    defer alloc.free(unrelated_amf);
    try writeBytes(override_ple1, "stub-1");
    try writeBytes(override_ple0, "stub-0");
    try writeBytes(hidden_appledouble, "appledouble");
    try writeBytes(unrelated_amf, "unrelated");

    // 3. `--ple-dir` discovers shards strictly inside `ple_dir` (even with trailing slash).
    {
        const ple_dir_slash = try std.fmt.allocPrint(alloc, "{s}/", .{ple_dir});
        defer alloc.free(ple_dir_slash);
        const m6_override: M6GraphCliFlags = .{ .ple_dir = ple_dir_slash };
        const resolved = try resolvePlePathsAlloc(alloc, &m6_override, cfg_p, model_p, &q4_gcfg);
        defer freePlePaths(alloc, resolved);
        try std.testing.expectEqual(@as(usize, 2), resolved.len);
        try std.testing.expectEqualStrings(override_ple0, resolved[0]);
        try std.testing.expectEqualStrings(override_ple1, resolved[1]);
    }

    // 4. Engram shard and single-file `engram.amf` discovery strictly inside `--ple-dir`.
    {
        const eng0 = try std.fs.path.joinZ(alloc, &.{ engram_dir, "engram-shard-00-of-02.amf" });
        defer alloc.free(eng0);
        const eng1 = try std.fs.path.joinZ(alloc, &.{ engram_dir, "engram-shard-01-of-02.amf" });
        defer alloc.free(eng1);
        try writeBytes(eng1, "e1");
        try writeBytes(eng0, "e0");

        const m6_eng: M6GraphCliFlags = .{ .ple_dir = engram_dir };
        const resolved_eng = try resolvePlePathsAlloc(alloc, &m6_eng, cfg_p, model_p, &ds_gcfg);
        defer freePlePaths(alloc, resolved_eng);
        try std.testing.expectEqual(@as(usize, 2), resolved_eng.len);
        try std.testing.expectEqualStrings(eng0, resolved_eng[0]);
        try std.testing.expectEqualStrings(eng1, resolved_eng[1]);

        const single_eng = try std.fs.path.joinZ(alloc, &.{ single_engram_dir, "engram.amf" });
        defer alloc.free(single_eng);
        try writeBytes(single_eng, "single");
        const m6_single: M6GraphCliFlags = .{ .ple_dir = single_engram_dir };
        const resolved_single = try resolvePlePathsAlloc(alloc, &m6_single, cfg_p, model_p, &ds_gcfg);
        defer freePlePaths(alloc, resolved_single);
        try std.testing.expectEqual(@as(usize, 1), resolved_single.len);
        try std.testing.expectEqualStrings(single_eng, resolved_single[0]);
    }

    // 5. Fail-closed errors: missing dir, file instead of dir, empty dir, unrelated-only dir,
    //    incomplete shard set, and direct `--ple-dir` + `--ple-amf` conflict.
    {
        const missing_dir = try std.fs.path.join(alloc, &.{ tmp_root, "does_not_exist" });
        defer alloc.free(missing_dir);
        const m6_missing: M6GraphCliFlags = .{ .ple_dir = missing_dir };
        try std.testing.expectError(error.DirectoryOpenFailed, resolvePlePathsAlloc(alloc, &m6_missing, cfg_p, model_p, &q4_gcfg));

        const m6_not_dir: M6GraphCliFlags = .{ .ple_dir = model_p };
        try std.testing.expectError(error.DirectoryOpenFailed, resolvePlePathsAlloc(alloc, &m6_not_dir, cfg_p, model_p, &q4_gcfg));

        const m6_empty_override: M6GraphCliFlags = .{ .ple_dir = empty_ple_dir };
        try std.testing.expectError(error.NoPleShardsFound, resolvePlePathsAlloc(alloc, &m6_empty_override, cfg_p, model_p, &q4_gcfg));

        const non_ple_model = try std.fs.path.joinZ(alloc, &.{ non_ple_dir, "model.amf" });
        defer alloc.free(non_ple_model);
        try writeBytes(non_ple_model, "not-ple");
        const m6_non_ple: M6GraphCliFlags = .{ .ple_dir = non_ple_dir };
        try std.testing.expectError(error.NoPleShardsFound, resolvePlePathsAlloc(alloc, &m6_non_ple, cfg_p, model_p, &q4_gcfg));

        const part0 = try std.fs.path.joinZ(alloc, &.{ partial_ple_dir, "ple-shard-000-of-002.amf" });
        defer alloc.free(part0);
        try writeBytes(part0, "only-0");
        const m6_partial: M6GraphCliFlags = .{ .ple_dir = partial_ple_dir };
        try std.testing.expectError(error.IncompletePleShards, resolvePlePathsAlloc(alloc, &m6_partial, cfg_p, model_p, &q4_gcfg));

        var m6_conflict: M6GraphCliFlags = .{ .ple_dir = ple_dir };
        m6_conflict.ple_amf_paths[0] = "explicit.amf";
        m6_conflict.ple_amf_count = 1;
        try std.testing.expectError(error.InvalidFlagCombination, resolvePlePathsAlloc(alloc, &m6_conflict, cfg_p, model_p, &q4_gcfg));
    }

    // 6. Unchanged default behavior when `--ple-dir` is omitted.
    {
        const m6_default: M6GraphCliFlags = .{};
        const resolved_def = try resolvePlePathsAlloc(alloc, &m6_default, cfg_p, model_p, &q4_gcfg);
        defer freePlePaths(alloc, resolved_def);
        try std.testing.expectEqual(@as(usize, 2), resolved_def.len);
        try std.testing.expectEqualStrings(cfg_sib0, resolved_def[0]);
        try std.testing.expectEqualStrings(cfg_sib1, resolved_def[1]);

        var m6_explicit: M6GraphCliFlags = .{};
        try m6_explicit.appendPle(override_ple0);
        try m6_explicit.appendPle(override_ple1);
        const resolved_exp = try resolvePlePathsAlloc(alloc, &m6_explicit, cfg_p, model_p, &q4_gcfg);
        defer freePlePaths(alloc, resolved_exp);
        try std.testing.expectEqual(@as(usize, 2), resolved_exp.len);
        try std.testing.expectEqualStrings(override_ple0, resolved_exp[0]);
        try std.testing.expectEqualStrings(override_ple1, resolved_exp[1]);

        const q4_explicit_cfg_json =
            \\{"model_type":"qwen4_exp","vocab_size":512,"hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":16,"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"ple":{"shard_files":["ple-shard-00-of-02.amf","ple-shard-01-of-02.amf"]}}
        ;
        var q4_explicit_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, q4_explicit_cfg_json);
        defer q4_explicit_gcfg.deinit(alloc);

        const m6_override: M6GraphCliFlags = .{ .ple_dir = ple_dir };
        const resolved_over = try resolvePlePathsAlloc(alloc, &m6_override, cfg_p, model_p, &q4_explicit_gcfg);
        defer freePlePaths(alloc, resolved_over);
        try std.testing.expectEqual(@as(usize, 2), resolved_over.len);
        try std.testing.expectEqualStrings(override_ple0, resolved_over[0]);
        try std.testing.expectEqualStrings(override_ple1, resolved_over[1]);

        const m6_empty_explicit: M6GraphCliFlags = .{ .ple_dir = empty_ple_dir };
        try std.testing.expectError(error.NoPleShardsFound, resolvePlePathsAlloc(alloc, &m6_empty_explicit, cfg_p, model_p, &q4_explicit_gcfg));
    }

    // 7. End-to-end CLI fail-closed guard across decode / bench-decode / spec-decode / serve.
    {
        const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
        defer alloc.free(tok_json);
        const tok_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "tokenizer.json" });
        defer alloc.free(tok_p);
        try writeBytes(tok_p, tok_json);

        var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
            .vocab_size = 264,
            .mode = .native_recurrent,
            .max_loops = 2,
        });
        defer bundle.deinit(alloc);
        const graph_amf = try std.fs.path.joinZ(alloc, &.{ amf_dir, "graph.amf" });
        defer alloc.free(graph_amf);
        try writeBytes(graph_amf, bundle.amf_bytes);

        const graph_cfg = try std.fs.path.joinZ(alloc, &.{ cfg_dir, "graph_config.json" });
        defer alloc.free(graph_cfg);
        try writeBytes(graph_cfg,
            \\{"vocab_size":264,"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"loop_schedule":{"mode":"native_recurrent","start_layer":1,"end_layer":3,"max_loops":2,"inject_x_init":true}}
        );

        const missing_ple_z = try std.fs.path.joinZ(alloc, &.{ tmp_root, "missing_ple" });
        defer alloc.free(missing_ple_z);

        var sink_aw: Io.Writer.Allocating = .init(alloc);
        defer sink_aw.deinit();

        try std.testing.expectError(error.NoPleShardsFound, runDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "--ple-dir", empty_ple_dir }, &sink_aw.writer));
        try std.testing.expectError(error.DirectoryOpenFailed, runBenchDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "--ple-dir", missing_ple_z }, &sink_aw.writer));
        try std.testing.expectError(error.NoPleShardsFound, runSpecDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "--ple-dir", empty_ple_dir }, &sink_aw.writer));
        try std.testing.expectError(error.DirectoryOpenFailed, runServe(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_p, "--ple-dir", missing_ple_z }, &sink_aw.writer));
        try std.testing.expectError(error.InvalidFlagCombination, runServe(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_p, "--batch-mode", "continuous", "--ple-dir", ple_dir }, &sink_aw.writer));
    }
}

test "M9.15 --no-two-stage-moe, --no-g18-fusion CLI parsing, wiring, and two-stage MoE phase telemetry" {
    const alloc = std.testing.allocator;

    // 1. Omitted defaults across all 5 commands preserve enabled = true (`no_* == false`).
    {
        const dec = try parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi" });
        try std.testing.expect(!dec.m6.no_two_stage_moe);
        try std.testing.expect(!dec.m6.no_g18_fusion);

        const bdec = try parseBenchDecodeArgs(&.{ "-m", "m.amf" });
        try std.testing.expect(!bdec.m6.no_two_stage_moe);
        try std.testing.expect(!bdec.m6.no_g18_fusion);

        const spec = try parseSpecDecodeArgs(&.{ "-m", "m.amf", "-p", "hi" });
        try std.testing.expect(!spec.m6.no_two_stage_moe);
        try std.testing.expect(!spec.m6.no_g18_fusion);

        const srv = try parseServeArgs(&.{ "-m", "m.amf" });
        try std.testing.expect(!srv.m6.no_two_stage_moe);
        try std.testing.expect(!srv.m6.no_g18_fusion);

        const chat = try parseChatCliArgs(&.{ "-m", "m.amf" });
        try std.testing.expect(!chat.m6.no_two_stage_moe);
        try std.testing.expect(!chat.m6.no_g18_fusion);
    }

    // 2. Explicit `--no-two-stage-moe` and `--no-g18-fusion` parsing across all 5 commands.
    {
        const dec_ts = try parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--no-two-stage-moe" });
        try std.testing.expect(dec_ts.m6.no_two_stage_moe);
        try std.testing.expect(!dec_ts.m6.no_g18_fusion);
        try std.testing.expect(!shouldUseGraphModel("{}", dec_ts.m6, .{}, null));

        const dec_g18 = try parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--no-g18-fusion" });
        try std.testing.expect(!dec_g18.m6.no_two_stage_moe);
        try std.testing.expect(dec_g18.m6.no_g18_fusion);
        try std.testing.expect(!shouldUseGraphModel("{}", dec_g18.m6, .{}, null));

        const bdec = try parseBenchDecodeArgs(&.{ "-m", "m.amf", "--no-two-stage-moe", "--no-g18-fusion" });
        try std.testing.expect(bdec.m6.no_two_stage_moe);
        try std.testing.expect(bdec.m6.no_g18_fusion);

        const spec = try parseSpecDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--no-two-stage-moe", "--no-g18-fusion" });
        try std.testing.expect(spec.m6.no_two_stage_moe);
        try std.testing.expect(spec.m6.no_g18_fusion);

        const srv = try parseServeArgs(&.{ "-m", "m.amf", "--no-two-stage-moe", "--no-g18-fusion" });
        try std.testing.expect(srv.m6.no_two_stage_moe);
        try std.testing.expect(srv.m6.no_g18_fusion);

        const chat = try parseChatCliArgs(&.{ "-m", "m.amf", "--no-two-stage-moe", "--no-g18-fusion" });
        try std.testing.expect(chat.m6.no_two_stage_moe);
        try std.testing.expect(chat.m6.no_g18_fusion);

        try std.testing.expect(std.mem.indexOf(u8, usage, "--no-two-stage-moe") != null);
        try std.testing.expect(std.mem.indexOf(u8, usage, "--no-g18-fusion") != null);
    }

    // 3. `writeDecodePhaseTimings` formats `two_stage_moe_overlaps` and `two_stage_moe_wait_us`.
    {
        var aw_dec: Io.Writer.Allocating = .init(alloc);
        defer aw_dec.deinit();
        try writeDecodePhaseTimings("decode", .{
            .acquire_cold_ns = 15_400,
            .acquire_cold_count = 2,
            .two_stage_moe_overlaps = 7,
            .two_stage_moe_wait_ns = 43_200,
        }, &aw_dec.writer);
        const dec_txt = aw_dec.written();
        try std.testing.expect(std.mem.indexOf(u8, dec_txt, "decode.phase.acquire_cold_us          15.4\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, dec_txt, "decode.phase.two_stage_moe_overlaps   7\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, dec_txt, "decode.phase.two_stage_moe_wait_us    43.2\n") != null);

        var aw_spec: Io.Writer.Allocating = .init(alloc);
        defer aw_spec.deinit();
        try writeDecodePhaseTimings("spec", .{
            .two_stage_moe_overlaps = 5,
            .two_stage_moe_wait_ns = 18_700,
        }, &aw_spec.writer);
        const spec_txt = aw_spec.written();
        try std.testing.expect(std.mem.indexOf(u8, spec_txt, "spec.phase.two_stage_moe_overlaps   5\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, spec_txt, "spec.phase.two_stage_moe_wait_us    18.7\n") != null);
    }

    // 4. End-to-end GraphModel wiring across load, `decode`, `spec-decode`, and `bench-decode`.
    {
        const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m915_cli_telemetry");
        defer {
            aminfer.graph.removeTestDir(alloc, tmp_dir);
            alloc.free(tmp_dir);
        }
        const writeBytes = struct {
            fn call(path_z: [:0]const u8, body: []const u8) !void {
                const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
                if (fd < 0) return error.FileCreateFailed;
                defer _ = std.c.close(fd);
                var off: usize = 0;
                while (off < body.len) {
                    const rc = std.c.write(fd, body.ptr + off, body.len - off);
                    if (rc <= 0) return error.WriteFailed;
                    off += @intCast(rc);
                }
            }
        }.call;

        const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
        defer alloc.free(tok_json);
        const tok_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "tokenizer.json" });
        defer alloc.free(tok_p);
        try writeBytes(tok_p, tok_json);

        var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
            .vocab_size = 264,
            .mode = .native_recurrent,
            .max_loops = 2,
        });
        defer bundle.deinit(alloc);
        const graph_amf = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "graph.amf" });
        defer alloc.free(graph_amf);
        try writeBytes(graph_amf, bundle.amf_bytes);

        const cfg_json =
            \\{"vocab_size":264,"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"loop_schedule":{"mode":"native_recurrent","start_layer":1,"end_layer":3,"max_loops":2,"inject_x_init":true}}
        ;
        const graph_cfg = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "graph_config.json" });
        defer alloc.free(graph_cfg);
        try writeBytes(graph_cfg, cfg_json);

        // Verify `applyM6GraphRuntimeFlags` preserves `true` defaults and applies `serve`/`chat` toggles.
        var gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, cfg_json);
        defer gcfg.deinit(alloc);
        var model = try aminfer.graph.GraphModel.loadFromFile(alloc, graph_amf, gcfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .startup_canary = false,
        });
        defer model.deinit(alloc);

        const srv_def = try parseServeArgs(&.{ "-m", graph_amf });
        applyM6GraphRuntimeFlags(&model, srv_def.m6);
        try std.testing.expect(model.enable_two_stage_moe_overlap);
        try std.testing.expect(model.enable_g18_fusion);

        const srv_off = try parseServeArgs(&.{ "-m", graph_amf, "--no-two-stage-moe", "--no-g18-fusion" });
        applyM6GraphRuntimeFlags(&model, srv_off.m6);
        try std.testing.expect(!model.enable_two_stage_moe_overlap);
        try std.testing.expect(!model.enable_g18_fusion);

        const chat_def = try parseChatCliArgs(&.{ "-m", graph_amf });
        applyM6GraphRuntimeFlags(&model, chat_def.m6);
        try std.testing.expect(model.enable_two_stage_moe_overlap);
        try std.testing.expect(model.enable_g18_fusion);

        const chat_off = try parseChatCliArgs(&.{ "-m", graph_amf, "--no-two-stage-moe", "--no-g18-fusion" });
        applyM6GraphRuntimeFlags(&model, chat_off.m6);
        try std.testing.expect(!model.enable_two_stage_moe_overlap);
        try std.testing.expect(!model.enable_g18_fusion);

        // Verify `runDecode`, `runSpecDecode`, and `runBenchDecode` emit phase timings and honor flags.
        var dec_aw: Io.Writer.Allocating = .init(alloc);
        defer dec_aw.deinit();
        try runDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "-n", "2", "--no-two-stage-moe", "--no-g18-fusion" }, &dec_aw.writer);
        const dec_out = dec_aw.written();
        try std.testing.expect(std.mem.indexOf(u8, dec_out, "decode.phase.two_stage_moe_overlaps   0\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, dec_out, "decode.phase.two_stage_moe_wait_us    0.0\n") != null);

        var spec_aw: Io.Writer.Allocating = .init(alloc);
        defer spec_aw.deinit();
        try runSpecDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "-n", "2", "--no-two-stage-moe", "--no-g18-fusion" }, &spec_aw.writer);
        const spec_out = spec_aw.written();
        try std.testing.expect(std.mem.indexOf(u8, spec_out, "spec.phase.two_stage_moe_overlaps   0\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, spec_out, "spec.phase.two_stage_moe_wait_us    0.0\n") != null);

        var bench_aw: Io.Writer.Allocating = .init(alloc);
        defer bench_aw.deinit();
        try runBenchDecode(alloc, &.{ "-m", graph_amf, "-c", graph_cfg, "--prefill-tokens", "4", "--decode-steps", "2", "--no-two-stage-moe", "--no-g18-fusion" }, &bench_aw.writer);
        const bench_out = bench_aw.written();
        try std.testing.expect(std.mem.indexOf(u8, bench_out, "graph_bench.phase.two_stage_moe_overlaps  0\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, bench_out, "graph_bench.phase.two_stage_moe_wait_us   0.0\n") != null);
    }
}

test "M9.18.1 / M9.22 / M9.25 H2 --disk-prefix-cache wiring across qwen3 and graph paths" {
    const alloc = std.testing.allocator;
    try validateDiskPrefixCacheFlag(null);
    try std.testing.expectError(error.DiskPrefixCacheNotWired, validateDiskPrefixCacheFlag("/tmp/aminfer_dpc"));

    var sink_aw: Io.Writer.Allocating = .init(alloc);
    defer sink_aw.deinit();

    // `M9.25`: serial Graph `serve` / `chat` are now wired, so the blanket
    // fail-closed guard no longer fires upfront there; these calls now fail
    // later (config/model open on nonexistent inputs) instead of returning
    // `DiskPrefixCacheNotWired`. Serial `Qwen3Model` `serve` still fails
    // closed via `validateDiskPrefixCacheFlag` once a real model is resolved.
    const serve_serial_res = runServe(alloc, &.{ "-m", "nonexistent.amf", "--batch-mode", "serial", "--disk-prefix-cache", "/tmp/aminfer_dpc" }, &sink_aw.writer);
    if (serve_serial_res) {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expect(err != error.DiskPrefixCacheNotWired);
    }
    // Qwen3 `chat -D` passes the guard and reaches model open (`OpenFailed` here).
    try std.testing.expectError(
        error.OpenFailed,
        runChat(alloc, &.{ "-m", "nonexistent.amf", "--disk-prefix-cache", "/tmp/aminfer_dpc" }),
    );
    try std.testing.expectError(
        error.OpenFailed,
        runChat(alloc, &.{ "-m", "nonexistent.amf", "-D", "/tmp/aminfer_dpc" }),
    );

    // Direct `runServeGraph` (serial) and `runChatGraph` entrypoints proceed
    // past the removed blanket guard and fail on config/model open instead.
    const srv_cli = try parseServeArgs(&.{ "-m", "nonexistent.amf", "--batch-mode", "serial", "--disk-prefix-cache", "/tmp/aminfer_dpc" });
    const srv_graph_res = runServeGraph(alloc, srv_cli, .{ 127, 0, 0, 1 }, "{}", "{}", &sink_aw.writer);
    if (srv_graph_res) {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expect(err != error.DiskPrefixCacheNotWired);
    }
    const chat_cli = try parseChatCliArgs(&.{ "-m", "nonexistent.amf", "-D", "/tmp/aminfer_dpc" });
    const chat_graph_res = runChatGraph(alloc, chat_cli, "nonexistent.amf", "{}", "{}");
    if (chat_graph_res) {
        return error.TestUnexpectedResult;
    } else |err| {
        try std.testing.expect(err != error.DiskPrefixCacheNotWired);
    }

    // Continuous `serve` accepts `-D` without failing closed (`OpenFailed` on nonexistent `.amf`).
    try std.testing.expectError(
        error.OpenFailed,
        runServe(alloc, &.{ "-m", "nonexistent.amf", "--batch-mode", "continuous", "-D", "/tmp/aminfer_dpc" }, &sink_aw.writer),
    );

    // Explicit Qwen3 fail-closed regressions: serial `Qwen3Model` `serve -D` and
    // `Qwen3 chat -L <lora> -D` must both fail closed with `DiskPrefixCacheNotWired`.
    var tmp_fc = std.testing.tmpDir(.{});
    defer tmp_fc.cleanup();
    const fc_cfg: aminfer.qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 64,
        .hidden_size = 64,
        .num_hidden_layers = 1,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 32,
        .intermediate_size = 128,
        .tie_word_embeddings = false,
    };
    const fc_img = try aminfer.qwen3.buildSyntheticAmfImageWithSpec(alloc, fc_cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x925_FC01);
    defer alloc.free(fc_img);
    const q3_cfg_json =
        \\{"model_type":"qwen3","vocab_size":64,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"max_position_embeddings":1024}
    ;
    try tmp_fc.dir.writeFile(std.testing.io, .{ .sub_path = "qwen3_fc.amf", .data = fc_img });
    try tmp_fc.dir.writeFile(std.testing.io, .{ .sub_path = "config.json", .data = q3_cfg_json });
    try tmp_fc.dir.writeFile(std.testing.io, .{ .sub_path = "tokenizer.json", .data = "{}" });
    var amf_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var cfg_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    var tok_path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const amf_raw = try std.fmt.bufPrint(amf_path_buf[0 .. amf_path_buf.len - 1], ".zig-cache/tmp/{s}/qwen3_fc.amf", .{tmp_fc.sub_path});
    amf_path_buf[amf_raw.len] = 0;
    const amf_path: [:0]const u8 = amf_path_buf[0..amf_raw.len :0];
    const cfg_raw = try std.fmt.bufPrint(cfg_path_buf[0 .. cfg_path_buf.len - 1], ".zig-cache/tmp/{s}/config.json", .{tmp_fc.sub_path});
    cfg_path_buf[cfg_raw.len] = 0;
    const cfg_path: [:0]const u8 = cfg_path_buf[0..cfg_raw.len :0];
    const tok_raw = try std.fmt.bufPrint(tok_path_buf[0 .. tok_path_buf.len - 1], ".zig-cache/tmp/{s}/tokenizer.json", .{tmp_fc.sub_path});
    tok_path_buf[tok_raw.len] = 0;
    const tok_path: [:0]const u8 = tok_path_buf[0..tok_raw.len :0];
    try std.testing.expectError(
        error.DiskPrefixCacheNotWired,
        runServe(alloc, &.{ "-m", amf_path, "-c", cfg_path, "-k", tok_path, "--batch-mode", "serial", "-D", "/tmp/aminfer_dpc" }, &sink_aw.writer),
    );
    try std.testing.expectError(
        error.DiskPrefixCacheNotWired,
        runChat(alloc, &.{ "-m", amf_path, "-c", cfg_path, "-k", tok_path, "-L", "sql=nonexistent.amlora", "-D", "/tmp/aminfer_dpc" }),
    );
}

test "M9.25 Qwen3 chat Qwen3BatchRuntime(max_slots=1, disk_prefix_cache_dir) restart parity + flush before reset" {
    const gpa = std.testing.allocator;

    const cfg: aminfer.qwen3.ModelConfig = .{
        .arch = .qwen3_moe,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 128,
        .hidden_size = 128,
        .num_hidden_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .moe_intermediate_size = 128,
        .num_experts = 4,
        .num_experts_per_tok = 2,
        .norm_topk_prob = true,
        .tie_word_embeddings = false,
    };
    const img = try aminfer.qwen3.buildSyntheticAmfImageWithSpec(gpa, cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x922_2501);
    defer gpa.free(img);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/qwen3_chat_dpc", .{tmp.sub_path});

    var prompt: [520]u32 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast((i * 13 + 7) % cfg.vocab_size);
    }
    const gen_len: usize = 5;

    const Helper = struct {
        fn runGreedy(
            alloc: std.mem.Allocator,
            rt: *aminfer.qwen3.Qwen3BatchRuntime,
            pr: []const u32,
            out_tokens: *[gen_len]u32,
            out_logits_bits: []u16,
        ) !void {
            var sched = try aminfer.batch_scheduler.BatchScheduler.init(alloc, .{
                .max_batch_size = 1,
                .max_prefill_chunk_tokens = 1024,
                .max_prompt_tokens = 1024,
            });
            defer sched.deinit(alloc);

            const Ctx = struct {
                tokens: *[gen_len]u32,
                count: usize = 0,
                fn onToken(ctx_ptr: *anyopaque, _: u16, _: u64, tid: u32, _: u32) bool {
                    const self_c: *@This() = @ptrCast(@alignCast(ctx_ptr));
                    if (self_c.count < gen_len) {
                        self_c.tokens[self_c.count] = tid;
                        self_c.count += 1;
                    }
                    return true;
                }
            };
            var ctx: Ctx = .{ .tokens = out_tokens };
            const obs: aminfer.batch_scheduler.StepObserver = .{
                .ctx = &ctx,
                .onTokenFn = Ctx.onToken,
            };
            _ = try sched.enqueue(pr, .{
                .request_id = 1,
                .user_tag = 0,
                .max_tokens = gen_len,
                .ignore_eos = true,
            });
            while (sched.activeSlotCount() > 0) {
                _ = sched.step(rt.batchBackend(), obs);
            }
            try std.testing.expectEqual(gen_len, ctx.count);
            const row = rt.model.logits_host[0..rt.model.config.vocab_size];
            for (row, 0..) |v, idx| {
                out_logits_bits[idx] = @bitCast(v);
            }
        }
    };

    const load_opts: aminfer.qwen3.LoadOptions = .{
        .max_seq_len = 1024,
        .chunk_tokens = aminfer.prefix_cache.DEFAULT_BLOCK_TOKENS,
        .max_tree_nodes = 16,
    };

    var cold_tokens: [gen_len]u32 = undefined;
    var cold_logits: [cfg.vocab_size]u16 = undefined;
    {
        var cold_m = try aminfer.qwen3.Qwen3Model.loadFromBytes(gpa, img, cfg, load_opts);
        defer cold_m.deinit(gpa);
        var cold_rt = try aminfer.qwen3.Qwen3BatchRuntime.init(gpa, &cold_m, .{
            .max_slots = 1,
            .prefix_cache_chunks = 0,
        });
        defer cold_rt.deinit(gpa);
        try Helper.runGreedy(gpa, &cold_rt, &prompt, &cold_tokens, &cold_logits);
    }

    // Chat-shaped runtime 1: prefill the >=512-token prompt twice so SARIA
    // admits and persists to SSD, then mirror `ChatEngineRunner.onClearCallback`
    // (flush disk before RAM `pc.reset()`) and confirm disk reload parity.
    {
        var m1 = try aminfer.qwen3.Qwen3Model.loadFromBytes(gpa, img, cfg, load_opts);
        defer m1.deinit(gpa);
        var rt1 = try aminfer.qwen3.Qwen3BatchRuntime.init(gpa, &m1, .{
            .max_slots = 1,
            .prefix_cache_chunks = 8,
            .disk_prefix_cache_dir = cache_dir,
        });
        defer rt1.deinit(gpa);
        try std.testing.expect(rt1.disk_prefix_cache != null);

        var t1: [gen_len]u32 = undefined;
        var l1: [cfg.vocab_size]u16 = undefined;
        try Helper.runGreedy(gpa, &rt1, &prompt, &t1, &l1);
        try Helper.runGreedy(gpa, &rt1, &prompt, &t1, &l1);
        try std.testing.expectEqualSlices(u32, &cold_tokens, &t1);
        try std.testing.expect(rt1.stats().disk_prefix_stats.?.spills_completed >= 1);

        rt1.flushDiskPrefixCache();
        if (rt1.prefix_cache) |*pc| {
            pc.reset();
        }
        try Helper.runGreedy(gpa, &rt1, &prompt, &t1, &l1);
        try std.testing.expectEqualSlices(u32, &cold_tokens, &t1);
        try std.testing.expect(rt1.stats().disk_prefix_stats.?.reloads_hit >= 1);
    }

    // Fresh chat-shaped runtime 2 on the same temp dir reloads with bit-exact parity.
    {
        var m2 = try aminfer.qwen3.Qwen3Model.loadFromBytes(gpa, img, cfg, load_opts);
        defer m2.deinit(gpa);
        var rt2 = try aminfer.qwen3.Qwen3BatchRuntime.init(gpa, &m2, .{
            .max_slots = 1,
            .prefix_cache_chunks = 8,
            .disk_prefix_cache_dir = cache_dir,
        });
        defer rt2.deinit(gpa);

        var t2: [gen_len]u32 = undefined;
        var l2: [cfg.vocab_size]u16 = undefined;
        try Helper.runGreedy(gpa, &rt2, &prompt, &t2, &l2);
        try std.testing.expect(rt2.stats().disk_prefix_stats.?.reloads_hit >= 1);
        try std.testing.expectEqualSlices(u32, &cold_tokens, &t2);
        try std.testing.expectEqualSlices(u16, &cold_logits, &l2);
    }
}

test "M9.25 prefillGraphSegmentWithDiskBoundaries spills 512-token boundaries cleanly" {
    const allocator = std.testing.allocator;
    var bundle = try aminfer.graph.buildSynthLoopDenseBundle(allocator, .{
        .hidden_size = 64,
        .vocab_size = 64,
        .num_layers = 2,
        .num_attention_heads = 2,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 64,
        .start_layer = 0,
        .end_layer = 2,
        .mode = .single_pass,
        .max_loops = 1,
    });
    defer bundle.deinit(allocator);

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var dir_buf: [std.fs.max_path_bytes]u8 = undefined;
    const cache_dir = try std.fmt.bufPrint(&dir_buf, ".zig-cache/tmp/{s}/serve_seg_pc", .{tmp.sub_path});

    var model = try aminfer.graph.GraphModel.loadFromBytes(allocator, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 1100,
        .max_tree_nodes = 16,
        .wide_prefill_chunk_tokens = 512,
        .startup_canary = false,
    });
    defer model.deinit(allocator);

    const cache = try aminfer.serial_disk_bindings.createGraphCache(allocator, &model, null, .{
        .cache_dir = cache_dir,
        .namespace_seed = 0x5345_5256_4539_3235,
        .enable_async_worker = false,
        .saria = .{ .enabled = false },
    });
    defer aminfer.serial_disk_bindings.destroyGraphCache(allocator, &model, null, cache);

    var prompt: [1040]u32 = undefined;
    for (&prompt, 0..) |*t, i| {
        t.* = @intCast((i * 37 + 11) % 63 + 1);
    }

    _ = try prefillGraphSegmentWithDiskBoundaries(&model, &prompt, 0, 520, false);
    _ = try prefillGraphSegmentWithDiskBoundaries(&model, &prompt, 520, prompt.len, true);
    try std.testing.expectEqual(@as(u32, 1040), model.seq_len);

    aminfer.graph.disk_prefix.flushSerialDiskCache(&model);
    try std.testing.expectEqual(@as(u64, 2), cache.stats().spills_completed);
}

fn fillCliTestDeterministicBf16(
    alloc: std.mem.Allocator,
    seed: u64,
    count: usize,
    amp: f32,
    center: f32,
) ![]u8 {
    const out = try alloc.alloc(u8, count * 2);
    var s = seed ^ 0x9e3779b97f4a7c15;
    for (0..count) |i| {
        s = s *% 6364136223846793005 +% 1442695040888963407;
        const u = @as(f32, @floatFromInt((s >> 33) & 0x7FFF)) / 32767.0;
        const val = center + (u * 2.0 - 1.0) * amp;
        const bits: u16 = @truncate(@as(u32, @bitCast(val)) >> 16);
        std.mem.writeInt(u16, out[i * 2 ..][0..2], bits, .little);
    }
    return out;
}

fn writeCliTestBytes(path_z: [:0]const u8, body: []const u8) !void {
    const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
    if (fd < 0) return error.FileCreateFailed;
    defer _ = std.c.close(fd);
    var off: usize = 0;
    while (off < body.len) {
        const rc = std.c.write(fd, body.ptr + off, body.len - off);
        if (rc <= 0) return error.WriteFailed;
        off += @intCast(rc);
    }
}

const CliTestDmtpBundle = struct {
    target: aminfer.graph.SynthQwen4Bundle,
    config_json: []u8,
    tokenizer_json: []u8,
    mtp_amf_bytes: []u8,
    mtp_config_json: []u8,
    dmtp_amf_bytes: []u8,
    dmtp_config_json: []u8,
    model_path: [:0]u8,
    config_path: [:0]u8,
    tokenizer_path: [:0]u8,
    mtp_amf_path: [:0]u8,
    mtp_config_path: [:0]u8,
    dmtp_amf_path: [:0]u8,
    dmtp_config_path: [:0]u8,

    fn deinit(self: *CliTestDmtpBundle, alloc: std.mem.Allocator) void {
        self.target.deinit(alloc);
        alloc.free(self.config_json);
        alloc.free(self.tokenizer_json);
        alloc.free(self.mtp_amf_bytes);
        alloc.free(self.mtp_config_json);
        alloc.free(self.dmtp_amf_bytes);
        alloc.free(self.dmtp_config_json);
        alloc.free(self.model_path);
        alloc.free(self.config_path);
        alloc.free(self.tokenizer_path);
        alloc.free(self.mtp_amf_path);
        alloc.free(self.mtp_config_path);
        alloc.free(self.dmtp_amf_path);
        alloc.free(self.dmtp_config_path);
    }
};

fn buildCliTestDmtpBundle(alloc: std.mem.Allocator, tmp_dir: []const u8) !CliTestDmtpBundle {
    const h: u32 = 64;
    const vocab: u32 = 132;
    const hc: u32 = 4;
    const hc_h: u32 = hc * h;
    const hc_lr: u32 = 64;
    const n_heads: u32 = 2;
    const n_kv: u32 = 1;
    const head_dim: u32 = 64;
    const moe_inter: u32 = 64;
    const sh_inter: u32 = 64;
    const n_exp: u32 = 4;
    const top_k: u32 = 2;
    const taps: u32 = 4;
    const dmtp_layers: u32 = 2;
    const dmtp_inter: u32 = 64;
    const dmtp_block: u32 = 8;
    const mask_tok: u32 = 120;
    const conv_k: u32 = 2;
    const conv_g: u32 = 16;
    const sel_rank: u32 = 64;
    const sel_topk: u32 = 16;
    const t1_rank: u32 = 64;

    var target = try aminfer.graph.buildSynthQwen4Bundle(alloc, .{
        .hidden_size = h,
        .vocab_size = vocab,
        .num_attention_heads = n_heads,
        .num_key_value_heads = n_kv,
        .head_dim = head_dim,
        .gdn_kh = 2,
        .gdn_vh = 2,
        .gdn_kd = 32,
        .gdn_vd = 32,
        .moe_inter = moe_inter,
        .shared_inter = sh_inter,
        .num_experts = n_exp,
        .top_k = top_k,
        .use_q4_experts = false,
        .use_qwen4_hc = true,
        .hc_lowrank = hc_lr,
        .tmp_dir = tmp_dir,
    });
    errdefer target.deinit(alloc);

    const config_json = try std.fmt.allocPrint(
        alloc,
        \\{{"model_type":"qwen4_exp","vocab_size":{d},"hidden_size":{d},"num_hidden_layers":4,"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"linear_num_key_heads":2,"linear_num_value_heads":2,"linear_key_head_dim":32,"linear_value_head_dim":32,"linear_conv_kernel_dim":4,"qsa_block_size":32,"qsa_top_k_blocks":4,"qsa_window_size":128,"moe_intermediate_size":{d},"shared_expert_intermediate_size":{d},"num_experts":{d},"num_experts_per_tok":{d},"norm_topk_prob":true,"hc_count":4,"hc_lowrank":{d},"layer_types":["linear_attention","linear_attention","linear_attention","full_attention"],"rope_theta":10000000.0,"rope_scaling":{{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":1024}},"bos_token_id":1,"eos_token_id":129,"mtp":{{"amf_file":"mtp.amf","config_file":"mtp_config.json"}}}}
    ,
        .{ vocab, h, n_heads, n_kv, head_dim, moe_inter, sh_inter, n_exp, top_k, hc_lr },
    );
    errdefer alloc.free(config_json);

    const tokenizer_json = try buildH3TestBpeTokenizerJson(alloc, true, true);
    errdefer alloc.free(tokenizer_json);

    const addBlob = struct {
        fn call(
            a: std.mem.Allocator,
            blobs: *std.ArrayListUnmanaged(aminfer.graph.TestTensorBlob),
            names: *std.ArrayListUnmanaged([]u8),
            nm: []const u8,
            kind: aminfer.amf.TensorKind,
            dt: aminfer.amf.DType,
            layer: u16,
            expert_id: u16,
            shape: [4]u32,
            ndim: u8,
            bytes: []u8,
        ) !void {
            try names.ensureUnusedCapacity(a, 1);
            try blobs.ensureUnusedCapacity(a, 1);
            const dup = try a.dupe(u8, nm);
            names.appendAssumeCapacity(dup);
            blobs.appendAssumeCapacity(.{
                .name = dup,
                .kind = kind,
                .dtype = dt,
                .layout = .row_major,
                .layer = layer,
                .expert = expert_id,
                .shape = shape,
                .ndim = ndim,
                .bytes = bytes,
            });
        }
    }.call;

    const mtp_config_json = try std.fmt.allocPrint(
        alloc,
        \\{{"draft_kind":"qwen4_exp_mtp","mtp_arch":"qwen4_exp","model_type":"qwen4_exp_mtp","vocab_size":{d},"draft_vocab_size":{d},"hidden_size":{d},"target_hidden_size":{d},"num_hidden_layers":1,"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"v_head_dim":{d},"partial_rotary_factor":0.25,"rope_dim":16,"hc_count":4,"hc_lowrank":{d},"output_gate_type":"sigmoid","indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":32,"num_experts":{d},"num_experts_per_tok":{d},"moe_intermediate_size":{d},"shared_expert_intermediate_size":{d},"intermediate_size":{d},"rms_norm_eps":1e-6,"rope_theta":10000000.0,"share_embed_tokens":true,"share_lm_head":true}}
    ,
        .{ vocab, vocab, h, h, n_heads, n_kv, head_dim, head_dim, hc_lr, n_exp, top_k, moe_inter, sh_inter, moe_inter },
    );
    errdefer alloc.free(mtp_config_json);

    var mtp_blobs: std.ArrayListUnmanaged(aminfer.graph.TestTensorBlob) = .empty;
    var mtp_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (mtp_blobs.items) |b| alloc.free(b.bytes);
        mtp_blobs.deinit(alloc);
        for (mtp_names.items) |n| alloc.free(n);
        mtp_names.deinit(alloc);
    }

    var s: u64 = 0x9200_1101;
    const q_dim: u32 = n_heads * head_dim;
    const kv_dim: u32 = n_kv * head_dim;
    const inv_h: f32 = 0.4 / @sqrt(@as(f32, @floatFromInt(h)));
    const inv_hc_h: f32 = 0.4 / @sqrt(@as(f32, @floatFromInt(hc_h)));
    const inv_lr: f32 = 0.4 / @sqrt(@as(f32, @floatFromInt(hc_lr)));
    var nbuf: [96]u8 = undefined;

    try addBlob(alloc, &mtp_blobs, &mtp_names, "pre_fc_norm_embedding.weight", .norm, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 1, h, 0.12, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "pre_fc_norm_hidden.weight", .norm, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 2, hc_h, 0.12, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "fc_embedding.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ h, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 3, h * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "fc_hidden.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ h, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 4, h * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "hc_mixer.hc_norm.weight", .norm, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 5, hc_h, 0.10, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "hc_mixer.in_mix_dn.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ hc_lr, hc_h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 6, hc_lr * hc_h, inv_hc_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "hc_mixer.in_mix_up.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ hc_h, hc_lr, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 7, hc_h * hc_lr, inv_lr, 0.0));
    s += 10;
    inline for (.{ "attn_hc", "mlp_hc" }) |tag| {
        try addBlob(alloc, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.hc_norm.weight", .{tag}), .norm, .bf16, 0, aminfer.amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 1, hc_h, 0.10, 0.0));
        try addBlob(alloc, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.in_mix_dn.weight", .{tag}), .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ hc_lr, hc_h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 2, hc_lr * hc_h, inv_hc_h, 0.0));
        try addBlob(alloc, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.in_mix_up.weight", .{tag}), .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ hc_h, hc_lr, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 3, hc_h * hc_lr, inv_lr, 0.0));
        try addBlob(alloc, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.{s}.blk_inj.weight", .{tag}), .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ hc, hc_h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 4, hc * hc_h, inv_hc_h, 0.0));
        s += 5;
    }
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.attn.idx.qk_proj.weight", .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ 3 * 32, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 1, 96 * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.attn.idx.q_norm.weight", .norm, .bf16, 0, aminfer.amf.NO_EXPERT, .{ 32, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 2, 32, 0.10, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.attn.idx.k_norm.weight", .norm, .bf16, 0, aminfer.amf.NO_EXPERT, .{ 32, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 3, 32, 0.10, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.self_attn.q_proj.weight", .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 4, q_dim * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.self_attn.q_gate_proj.weight", .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 5, q_dim * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.self_attn.k_proj.weight", .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 6, kv_dim * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.self_attn.v_proj.weight", .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 7, kv_dim * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.self_attn.o_proj.weight", .dense, .bf16, 0, aminfer.amf.NO_EXPERT, .{ h, q_dim, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 8, h * q_dim, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.self_attn.q_norm.weight", .norm, .bf16, 0, aminfer.amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 9, head_dim, 0.10, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.self_attn.k_norm.weight", .norm, .bf16, 0, aminfer.amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 10, head_dim, 0.10, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.mlp.gate.weight", .router, .bf16, 0, aminfer.amf.NO_EXPERT, .{ n_exp, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 11, n_exp * h, inv_h, 0.0));
    s += 20;
    for (0..n_exp) |e_idx| {
        try addBlob(alloc, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.mlp.experts.{d}.gate_proj.weight", .{e_idx}), .hot_expert, .bf16, 0, @intCast(e_idx), .{ moe_inter, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 1, moe_inter * h, inv_h, 0.0));
        try addBlob(alloc, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.mlp.experts.{d}.up_proj.weight", .{e_idx}), .hot_expert, .bf16, 0, @intCast(e_idx), .{ moe_inter, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 2, moe_inter * h, inv_h, 0.0));
        try addBlob(alloc, &mtp_blobs, &mtp_names, try std.fmt.bufPrint(&nbuf, "layers.0.mlp.experts.{d}.down_proj.weight", .{e_idx}), .hot_expert, .bf16, 0, @intCast(e_idx), .{ h, moe_inter, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 3, h * moe_inter, inv_h, 0.0));
        s += 4;
    }
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert.gate_proj.weight", .shared_expert, .bf16, 0, aminfer.amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 1, sh_inter * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert.up_proj.weight", .shared_expert, .bf16, 0, aminfer.amf.NO_EXPERT, .{ sh_inter, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 2, sh_inter * h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert.down_proj.weight", .shared_expert, .bf16, 0, aminfer.amf.NO_EXPERT, .{ h, sh_inter, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 3, h * sh_inter, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, "layers.0.mlp.shared_expert_gate.weight", .shared_expert, .bf16, 0, aminfer.amf.NO_EXPERT, .{ 1, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 4, h, inv_h, 0.0));
    try addBlob(alloc, &mtp_blobs, &mtp_names, aminfer.amf.META_CONFIG_JSON, .metadata, .u32, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ @intCast(mtp_config_json.len), 0, 0, 0 }, 1, try alloc.dupe(u8, mtp_config_json));
    const mtp_amf_bytes = try aminfer.graph.buildTestAmf(alloc, "cli-test-mtp", mtp_blobs.items);
    errdefer alloc.free(mtp_amf_bytes);

    const dmtp_config_json = try std.fmt.allocPrint(
        alloc,
        \\{{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","draft_kind":"dflash2","dflare_format":"dflash2","dflash_version":2,"hidden_size":{d},"intermediate_size":{d},"num_hidden_layers":{d},"num_attention_heads":{d},"num_key_value_heads":{d},"head_dim":{d},"v_head_dim":{d},"vocab_size":{d},"block_size":{d},"mask_token_id":{d},"mask_mode":"consecutive","target_layer_ids":[0,1,2,3],"target_hidden_source":"post_next_hc_mix","layer_types":["sliding_attention","full_attention"],"sliding_window":2049,"swa_window_size":2048,"is_causal":false,"attention_causal":false,"rope_theta":10000000.0,"partial_rotary_factor":0.25,"rope_dim":16,"mrope_section":[3,3,2],"mrope_interleaved":true,"rms_norm_eps":1e-6,"use_gemma_norm":true,"rmsnorm_unit_offset":true,"use_hc":true,"hc_count":4,"hc_lowrank":{d},"hc_per_branch_norm":true,"use_final_hc_mixer":true,"has_final_layernorm":false,"use_attn_output_gate":true,"clip_mlp_output":1000.0,"conv_kernel_size":{d},"conv_group_size":{d},"conv_layout":"attn_conv","conv_base_kernel_identity_folded":true,"selector_rank":{d},"selector_top_k":{d},"output_multiplier":1.0,"has_embed_tokens":false,"mtp":true,"mtp_prefix":true,"mtp_t1_residual":true,"mtp_t1_residual_type":"frozen_t1_lowrank_rmsnorm","mtp_t1_residual_rank":{d},"mtp_t1_residual_eps":1e-6,"mtp_t1_residual_norm_zero_centered_gamma":false,"mtp_t1_input_slot":1,"scored_query_slots":[1,2,3,4,5,6],"mtp_proposal_token_count":1,"dflash_proposal_token_count":6,"total_proposal_token_count":{d}}}
    ,
        .{ h, dmtp_inter, dmtp_layers, n_heads, n_kv, head_dim, head_dim, vocab, dmtp_block, mask_tok, hc_lr, conv_k, conv_g, sel_rank, sel_topk, t1_rank, dmtp_block },
    );
    errdefer alloc.free(dmtp_config_json);

    var dmtp_blobs: std.ArrayListUnmanaged(aminfer.graph.TestTensorBlob) = .empty;
    var dmtp_names: std.ArrayListUnmanaged([]u8) = .empty;
    defer {
        for (dmtp_blobs.items) |b| alloc.free(b.bytes);
        dmtp_blobs.deinit(alloc);
        for (dmtp_names.items) |n| alloc.free(n);
        dmtp_names.deinit(alloc);
    }

    s = 0x9200_5501;
    const conv_groups: u32 = h / conv_g;
    const conv_proj_rows: u32 = 2 * conv_k * conv_groups;
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "fc.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ h, taps * h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 1, h * taps * h, 0.08, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "hidden_norm.weight", .norm, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 2, h, 0.10, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "hc_mixer.hc_norm.weight", .norm, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 3, hc_h, 0.10, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "hc_mixer.in_mix_dn.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ hc_lr, hc_h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 4, hc_lr * hc_h, 0.08, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "hc_mixer.in_mix_up.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ hc_h, hc_lr, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 5, hc_h * hc_lr, 0.08, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "mtp_prefix_conditioner.norm.weight", .norm, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 6, h, 0.08, 1.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "mtp_prefix_conditioner.down_proj.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ t1_rank, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 7, t1_rank * h, 0.08, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "mtp_prefix_conditioner.proj.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ h, t1_rank, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 8, h * t1_rank, 0.08, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "candidate_selector.hidden_projection.weight", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ sel_rank, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 9, sel_rank * h, 0.08, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "candidate_selector.predecessor_codebook", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ vocab, sel_rank, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 10, vocab * sel_rank, 0.08, 0.0));
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, "candidate_selector.successor_codebook", .dense, .bf16, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ vocab, sel_rank, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 11, vocab * sel_rank, 0.08, 0.0));
    s += 20;
    for (0..dmtp_layers) |l| {
        const lu16: u16 = @intCast(l);
        inline for (.{ "attn_hc", "mlp_hc" }) |tag| {
            try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.hc_norm.weight", .{ l, tag }), .norm, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ hc_h, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 1, hc_h, 0.10, 0.0));
            try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_dn.weight", .{ l, tag }), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ hc_lr, hc_h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 2, hc_lr * hc_h, 0.08, 0.0));
            try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.in_mix_up.weight", .{ l, tag }), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ hc_h, hc_lr, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 3, hc_h * hc_lr, 0.08, 0.0));
            try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.{s}.blk_inj.weight", .{ l, tag }), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ hc, hc_h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 4, hc * hc_h, 0.08, 0.0));
            s += 5;
        }
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_conv.base_kernel", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ 2, conv_k, h, 0 }, 3, try fillCliTestDeterministicBf16(alloc, s + 1, 2 * conv_k * h, 0.04, 0.5));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.attn_conv.kernel_projection.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ conv_proj_rows, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 2, conv_proj_rows * h, 0.06, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.base_kernel", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ 2, conv_k, h, 0 }, 3, try fillCliTestDeterministicBf16(alloc, s + 3, 2 * conv_k * h, 0.04, 0.5));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp_conv.kernel_projection.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ conv_proj_rows, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 4, conv_proj_rows * h, 0.06, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 5, q_dim * h, 0.08, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 6, kv_dim * h, 0.08, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.v_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ kv_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 7, kv_dim * h, 0.08, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.o_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ h, q_dim, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 8, h * q_dim, 0.08, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.output_gate_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ q_dim, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 9, q_dim * h, 0.08, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.q_norm.weight", .{l}), .norm, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 10, head_dim, 0.10, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.self_attn.k_norm.weight", .{l}), .norm, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ head_dim, 0, 0, 0 }, 1, try fillCliTestDeterministicBf16(alloc, s + 11, head_dim, 0.10, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.gate_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ dmtp_inter, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 12, dmtp_inter * h, 0.08, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.up_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ dmtp_inter, h, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 13, dmtp_inter * h, 0.08, 0.0));
        try addBlob(alloc, &dmtp_blobs, &dmtp_names, try std.fmt.bufPrint(&nbuf, "layers.{d}.mlp.down_proj.weight", .{l}), .dense, .bf16, lu16, aminfer.amf.NO_EXPERT, .{ h, dmtp_inter, 0, 0 }, 2, try fillCliTestDeterministicBf16(alloc, s + 14, h * dmtp_inter, 0.08, 0.0));
        s += 20;
    }
    try addBlob(alloc, &dmtp_blobs, &dmtp_names, aminfer.amf.META_CONFIG_JSON, .metadata, .u32, aminfer.amf.NO_LAYER, aminfer.amf.NO_EXPERT, .{ @intCast(dmtp_config_json.len), 0, 0, 0 }, 1, try alloc.dupe(u8, dmtp_config_json));
    const dmtp_amf_bytes = try aminfer.graph.buildTestAmf(alloc, "cli-test-dmtp", dmtp_blobs.items);
    errdefer alloc.free(dmtp_amf_bytes);

    const model_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "model.amf" });
    errdefer alloc.free(model_path);
    const config_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "config.json" });
    errdefer alloc.free(config_path);
    const tokenizer_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "tokenizer.json" });
    errdefer alloc.free(tokenizer_path);
    const mtp_amf_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "mtp.amf" });
    errdefer alloc.free(mtp_amf_path);
    const mtp_config_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "mtp_config.json" });
    errdefer alloc.free(mtp_config_path);
    const dmtp_amf_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dmtp.amf" });
    errdefer alloc.free(dmtp_amf_path);
    const dmtp_config_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "dmtp_config.json" });
    errdefer alloc.free(dmtp_config_path);

    try writeCliTestBytes(config_path, config_json);
    try writeCliTestBytes(tokenizer_path, tokenizer_json);
    try writeCliTestBytes(mtp_amf_path, mtp_amf_bytes);
    try writeCliTestBytes(mtp_config_path, mtp_config_json);
    try writeCliTestBytes(dmtp_amf_path, dmtp_amf_bytes);
    try writeCliTestBytes(dmtp_config_path, dmtp_config_json);

    return .{
        .target = target,
        .config_json = config_json,
        .tokenizer_json = tokenizer_json,
        .mtp_amf_bytes = mtp_amf_bytes,
        .mtp_config_json = mtp_config_json,
        .dmtp_amf_bytes = dmtp_amf_bytes,
        .dmtp_config_json = dmtp_config_json,
        .model_path = model_path,
        .config_path = config_path,
        .tokenizer_path = tokenizer_path,
        .mtp_amf_path = mtp_amf_path,
        .mtp_config_path = mtp_config_path,
        .dmtp_amf_path = dmtp_amf_path,
        .dmtp_config_path = dmtp_config_path,
    };
}

fn extractCliLineValue(output: []const u8, key: []const u8) ?[]const u8 {
    var lines = std.mem.splitScalar(u8, output, '\n');
    while (lines.next()) |line| {
        if (std.mem.startsWith(u8, line, key)) {
            return std.mem.trim(u8, line[key.len..], " \t\r");
        }
    }
    return null;
}

test "M9.20 -M dmtp CLI parsing (--dmtp-amf, --dmtp-config, missing/empty errors, flag combinations)" {
    const spec = try parseSpecDecodeArgs(&.{
        "-m",             "model.amf",
        "-p",             "hello",
        "-M",             "dmtp",
        "-d",             "a/mtp.amf",
        "--draft-config", "a/mtp_config.json",
        "--dmtp-amf",     "a/dmtp.amf",
        "--dmtp-config",  "a/dmtp_config.json",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dmtp, spec.draft_mode.?);
    try std.testing.expectEqualStrings("a/mtp.amf", spec.draft_amf_path.?);
    try std.testing.expectEqualStrings("a/mtp_config.json", spec.draft_config_path.?);
    try std.testing.expectEqualStrings("a/dmtp.amf", spec.dmtp_amf_path.?);
    try std.testing.expectEqualStrings("a/dmtp_config.json", spec.dmtp_config_path.?);
    try std.testing.expect(shouldUseGraphModel("{}", spec.m6, spec.m7, spec.draft_mode));

    const spec_eq = try parseSpecDecodeArgs(&.{
        "-m",
        "model.amf",
        "--dmtp-amf=b/dmtp.amf",
        "--dmtp-config=b/dmtp_config.json",
    });
    try std.testing.expectEqualStrings("b/dmtp.amf", spec_eq.dmtp_amf_path.?);
    try std.testing.expectEqualStrings("b/dmtp_config.json", spec_eq.dmtp_config_path.?);

    const srv = try parseServeArgs(&.{
        "-m",
        "model.amf",
        "--draft-mode",
        "dmtp",
        "--dmtp-amf",
        "srv/dmtp.amf",
        "--dmtp-config=srv/dmtp_config.json",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dmtp, srv.draft_mode.?);
    try std.testing.expectEqualStrings("srv/dmtp.amf", srv.dmtp_amf_path.?);
    try std.testing.expectEqualStrings("srv/dmtp_config.json", srv.dmtp_config_path.?);

    const chat_cli = try parseChatCliArgs(&.{
        "-m",
        "model.amf",
        "-M",
        "dmtp",
        "--dmtp-amf=chat/dmtp.amf",
        "--dmtp-config",
        "chat/dmtp_config.json",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dmtp, chat_cli.draft_mode.?);
    try std.testing.expectEqualStrings("chat/dmtp.amf", chat_cli.dmtp_amf_path.?);
    try std.testing.expectEqualStrings("chat/dmtp_config.json", chat_cli.dmtp_config_path.?);

    const dec_cli = try parseDecodeArgs(&.{
        "-m",
        "model.amf",
        "-p",
        "hi",
        "-M",
        "dmtp",
        "--dmtp-amf",
        "dec/dmtp.amf",
        "--dmtp-config",
        "dec/dmtp_config.json",
    });
    try std.testing.expectEqual(aminfer.draft.DraftMode.dmtp, dec_cli.draft_mode.?);
    try std.testing.expectEqualStrings("dec/dmtp.amf", dec_cli.dmtp_amf_path.?);
    try std.testing.expectEqualStrings("dec/dmtp_config.json", dec_cli.dmtp_config_path.?);

    // Missing / empty values must fail closed across all parsers.
    try std.testing.expectError(error.MissingFlagValue, parseSpecDecodeArgs(&.{ "-m", "m.amf", "--dmtp-amf" }));
    try std.testing.expectError(error.MissingFlagValue, parseSpecDecodeArgs(&.{ "-m", "m.amf", "--dmtp-config" }));
    try std.testing.expectError(error.MissingFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--dmtp-amf" }));
    try std.testing.expectError(error.MissingFlagValue, parseChatCliArgs(&.{ "-m", "m.amf", "--dmtp-config" }));
    try std.testing.expectError(error.MissingFlagValue, parseDecodeArgs(&.{ "-m", "m.amf", "--dmtp-amf" }));

    try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "-m", "m.amf", "--dmtp-amf", "" }));
    try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "-m", "m.amf", "--dmtp-amf=" }));
    try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "-m", "m.amf", "--dmtp-config", "" }));
    try std.testing.expectError(error.InvalidFlagValue, parseSpecDecodeArgs(&.{ "-m", "m.amf", "--dmtp-config=" }));
    try std.testing.expectError(error.InvalidFlagValue, parseServeArgs(&.{ "-m", "m.amf", "--dmtp-amf=" }));
    try std.testing.expectError(error.InvalidFlagValue, parseChatCliArgs(&.{ "-m", "m.amf", "--dmtp-config", "" }));
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "-m", "m.amf", "--dmtp-config=" }));

    // Incompatible explicit -M mode paired with --dmtp-* fails closed.
    try std.testing.expectError(error.InvalidFlagCombination, parseSpecDecodeArgs(&.{ "-m", "m.amf", "-M", "mtp", "--dmtp-amf", "dmtp.amf" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseServeArgs(&.{ "-m", "m.amf", "--draft-mode", "dflare", "--dmtp-config", "dmtp_config.json" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseChatCliArgs(&.{ "-m", "m.amf", "-M", "l1", "--dmtp-amf=dmtp.amf" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseDecodeArgs(&.{ "-m", "m.amf", "-M", "mtp", "--dmtp-config=dmtp_config.json" }));
}

test "M9.20 DMTP sibling auto-discovery, smart -d single-flag detection, --ple-dir fallback, and combined wired reserve" {
    const alloc = std.testing.allocator;
    const ws_overhead: u64 = 96 * 1024 * 1024;

    const tmp_root = try aminfer.graph.makeTestTempDir(alloc, "m920_cli_dmtp_resolve");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_root);
        alloc.free(tmp_root);
    }

    const base_dir_z = try std.fs.path.joinZ(alloc, &.{ tmp_root, "base" });
    defer alloc.free(base_dir_z);
    const base_dir: []const u8 = base_dir_z[0..base_dir_z.len];
    if (std.c.mkdir(base_dir_z.ptr, 0o755) != 0) return error.MkdirFailed;

    var bundle = try buildCliTestDmtpBundle(alloc, base_dir);
    defer bundle.deinit(alloc);

    var gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, bundle.config_json);
    defer gcfg.deinit(alloc);

    // 1. Sibling auto-discovery for `-M dmtp` resolves both `mtp.amf` + `dmtp.amf`,
    //    sums BOTH file reserves in `estimateCombinedDraftReserveBytes`, and parses `target_layer_ids`.
    {
        var res = (try resolveDmtpDraftSpecAlloc(alloc, .dmtp, null, null, null, null, null, bundle.config_path, bundle.model_path, &gcfg)) orelse return error.TestUnexpectedResult;
        defer res.deinit(alloc);
        try std.testing.expectEqualStrings(bundle.mtp_amf_path, res.mtp_amf_path);
        try std.testing.expectEqualStrings(bundle.dmtp_amf_path, res.dmtp_amf_path);
        try std.testing.expectEqual(aminfer.draft.DraftMode.mtp, res.mtp_config.format);
        try std.testing.expectEqual(aminfer.draft.MtpArch.qwen4_exp, res.mtp_config.mtp_arch);
        try std.testing.expectEqual(
            (@as(u64, bundle.mtp_amf_bytes.len) + ws_overhead) + (@as(u64, bundle.dmtp_amf_bytes.len) + ws_overhead),
            estimateCombinedDraftReserveBytes(res.mtp_amf_path, res.dmtp_amf_path),
        );
        var taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
        const taps = parseExplicitDFlashTargetLayers(alloc, res.dmtp_config_bytes, &taps_buf) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u16, &.{ 0, 1, 2, 3 }, taps);
    }

    // 2. Smart single-flag UX: `-M dmtp -d <dmtp>` without `--dmtp-amf` detects DMTP and finds `mtp.amf`;
    //    `-M dmtp -d <mtp>` without `--dmtp-amf` detects MTP and finds `dmtp.amf`;
    //    even when the `-d` file has an arbitrary custom filename and no external JSON sidecar!
    {
        const custom_dmtp = try std.fs.path.joinZ(alloc, &.{ base_dir, "custom_stage2_bundle.amf" });
        defer alloc.free(custom_dmtp);
        try writeCliTestBytes(custom_dmtp, bundle.dmtp_amf_bytes);

        const custom_mtp = try std.fs.path.joinZ(alloc, &.{ base_dir, "custom_stage1_bundle.amf" });
        defer alloc.free(custom_mtp);
        try writeCliTestBytes(custom_mtp, bundle.mtp_amf_bytes);

        try std.testing.expect(detectExplicitDraftIsDmtp(alloc, custom_dmtp, null));
        try std.testing.expect(!detectExplicitDraftIsDmtp(alloc, custom_mtp, null));
        // Without `-M`, `-d <dmtp>` must NOT be hijacked by `resolveM82DraftSpecAlloc`.
        try std.testing.expect((try resolveM82DraftSpecAlloc(alloc, null, custom_dmtp, null, bundle.config_path, bundle.model_path, &gcfg)) == null);

        var r_from_dmtp = (try resolveDmtpDraftSpecAlloc(alloc, .dmtp, custom_dmtp, null, null, null, null, bundle.config_path, bundle.model_path, &gcfg)) orelse return error.TestUnexpectedResult;
        defer r_from_dmtp.deinit(alloc);
        try std.testing.expectEqualStrings(custom_dmtp, r_from_dmtp.dmtp_amf_path);
        try std.testing.expectEqualStrings(bundle.mtp_amf_path, r_from_dmtp.mtp_amf_path);

        var r_from_mtp = (try resolveDmtpDraftSpecAlloc(alloc, .dmtp, custom_mtp, null, null, null, null, bundle.config_path, bundle.model_path, &gcfg)) orelse return error.TestUnexpectedResult;
        defer r_from_mtp.deinit(alloc);
        try std.testing.expectEqualStrings(custom_mtp, r_from_mtp.mtp_amf_path);
        try std.testing.expectEqualStrings(bundle.dmtp_amf_path, r_from_mtp.dmtp_amf_path);
    }

    // 3. Separate quantization subdir (`mixed3bit/model.amf`) + `--ple-dir <base_dir>` fallback
    //    and explicit `-d <mtp> --dmtp-amf <dmtp>` support.
    {
        const sub_dir_z = try std.fs.path.joinZ(alloc, &.{ tmp_root, "mixed3bit" });
        defer alloc.free(sub_dir_z);
        const sub_dir: []const u8 = sub_dir_z[0..sub_dir_z.len];
        if (std.c.mkdir(sub_dir_z.ptr, 0o755) != 0) return error.MkdirFailed;
        const sub_model = try std.fs.path.joinZ(alloc, &.{ sub_dir, "model.amf" });
        defer alloc.free(sub_model);
        const sub_cfg = try std.fs.path.joinZ(alloc, &.{ sub_dir, "config.json" });
        defer alloc.free(sub_cfg);
        try writeCliTestBytes(sub_model, "stub-mixed-3bit");
        try writeCliTestBytes(sub_cfg, bundle.config_json);

        // Without `--ple-dir`, sibling discovery in `mixed3bit/` finds nothing -> `MissingRequiredFlag`.
        try std.testing.expectError(
            error.MissingRequiredFlag,
            resolveDmtpDraftSpecAlloc(alloc, .dmtp, null, null, null, null, null, sub_cfg, sub_model, &gcfg),
        );

        // With `--ple-dir base_dir`, fallback discovery finds shared `mtp.amf` + `dmtp.amf`.
        var r_ple = (try resolveDmtpDraftSpecAlloc(alloc, .dmtp, null, null, null, null, base_dir, sub_cfg, sub_model, &gcfg)) orelse return error.TestUnexpectedResult;
        defer r_ple.deinit(alloc);
        try std.testing.expectEqualStrings(bundle.mtp_amf_path, r_ple.mtp_amf_path);
        try std.testing.expectEqualStrings(bundle.dmtp_amf_path, r_ple.dmtp_amf_path);

        // Explicit `-d` + `--dmtp-amf` paired with `--ple-dir` resolves cleanly as well.
        var r_exp = (try resolveDmtpDraftSpecAlloc(alloc, .dmtp, bundle.mtp_amf_path, bundle.mtp_config_path, bundle.dmtp_amf_path, bundle.dmtp_config_path, base_dir, sub_cfg, sub_model, &gcfg)) orelse return error.TestUnexpectedResult;
        defer r_exp.deinit(alloc);
        try std.testing.expectEqualStrings(bundle.mtp_amf_path, r_exp.mtp_amf_path);
        try std.testing.expectEqualStrings(bundle.dmtp_amf_path, r_exp.dmtp_amf_path);
    }

    // 4. Embedded `__meta.config_json` fallback when `dmtp_config.json` & `mtp_config.json` are absent.
    {
        _ = std.c.unlink(bundle.dmtp_config_path.ptr);
        _ = std.c.unlink(bundle.mtp_config_path.ptr);
        var r_emb = (try resolveDmtpDraftSpecAlloc(alloc, .dmtp, null, null, null, null, null, bundle.config_path, bundle.model_path, &gcfg)) orelse return error.TestUnexpectedResult;
        defer r_emb.deinit(alloc);
        try std.testing.expect(r_emb.dmtp_config_bytes != null);
        var taps_buf: [aminfer.dflare_dfly.MAX_TARGET_TAPS]u16 = undefined;
        const taps = parseExplicitDFlashTargetLayers(alloc, r_emb.dmtp_config_bytes, &taps_buf) orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualSlices(u16, &.{ 0, 1, 2, 3 }, taps);
    }
}

test "M9.20 end-to-end runSpecDecode -M dmtp parity vs runDecode with synthetic DMTP bundle" {
    const alloc = std.testing.allocator;
    const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m920_cli_e2e");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_dir);
        alloc.free(tmp_dir);
    }

    var bundle = try buildCliTestDmtpBundle(alloc, tmp_dir);
    defer bundle.deinit(alloc);

    var dec_aw: Io.Writer.Allocating = .init(alloc);
    defer dec_aw.deinit();
    try runDecode(alloc, &.{
        "-m",           bundle.model_path,
        "-c",           bundle.config_path,
        "-k",           bundle.tokenizer_path,
        "-p",           "hello world",
        "-n",           "12",
        "--ignore-eos",
    }, &dec_aw.writer);
    const dec_out = dec_aw.written();
    const dec_tokens = extractCliLineValue(dec_out, "decode.token_ids") orelse return error.TestUnexpectedResult;
    const dec_text = extractCliLineValue(dec_out, "decode.text") orelse return error.TestUnexpectedResult;

    // Auto-discovery `-M dmtp` + explicit `-d`/`--dmtp-amf`/`--dmtp-config` + smart single-flag `-d <dmtp>`
    const cli_cases = [_][]const [:0]const u8{
        &.{
            "-m",   bundle.model_path, "-c", bundle.config_path, "-k",           bundle.tokenizer_path,
            "-p",   "hello world",     "-n", "12",               "--ignore-eos", "-M",
            "dmtp",
        },
        &.{
            "-m",                 bundle.model_path, "-c",                    bundle.config_path, "-k",                   bundle.tokenizer_path,
            "-p",                 "hello world",     "-n",                    "12",               "--ignore-eos",         "-M",
            "dmtp",               "-d",              bundle.mtp_amf_path,     "--draft-config",   bundle.mtp_config_path, "--dmtp-amf",
            bundle.dmtp_amf_path, "--dmtp-config",   bundle.dmtp_config_path,
        },
        &.{
            "-m",   bundle.model_path, "-c",                 bundle.config_path, "-k",           bundle.tokenizer_path,
            "-p",   "hello world",     "-n",                 "12",               "--ignore-eos", "-M",
            "dmtp", "-d",              bundle.dmtp_amf_path,
        },
    };
    for (cli_cases) |argv| {
        var spec_aw: Io.Writer.Allocating = .init(alloc);
        defer spec_aw.deinit();
        try runSpecDecode(alloc, argv, &spec_aw.writer);
        const spec_out = spec_aw.written();
        try std.testing.expectEqualStrings("dmtp", extractCliLineValue(spec_out, "spec.mode") orelse return error.TestUnexpectedResult);
        try std.testing.expectEqualStrings("0", extractCliLineValue(spec_out, "spec.swapouts_delta") orelse return error.TestUnexpectedResult);
        const dmtp_rounds_str = extractCliLineValue(spec_out, "spec.dmtp_rounds") orelse return error.TestUnexpectedResult;
        const dmtp_rounds = try std.fmt.parseInt(u64, dmtp_rounds_str, 10);
        try std.testing.expect(dmtp_rounds >= 1);
        try std.testing.expect(extractCliLineValue(spec_out, "spec.dmtp_t1_accepts") != null);
        const spec_tokens = extractCliLineValue(spec_out, "spec.token_ids") orelse return error.TestUnexpectedResult;
        const spec_text = extractCliLineValue(spec_out, "spec.text") orelse return error.TestUnexpectedResult;
        try std.testing.expectEqualStrings(dec_tokens, spec_tokens);
        try std.testing.expectEqualStrings(dec_text, spec_text);
    }
}

test "M9.20 regression: standalone DFlash2 auto-detection avoids DMTP hijack and MTP/DFlare stem config precedence" {
    const alloc = std.testing.allocator;
    const tmp_root = try aminfer.graph.makeTestTempDir(alloc, "m920_cli_reg");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_root);
        alloc.free(tmp_root);
    }

    const q4_cfg_json =
        \\{"model_type":"qwen4_exp","vocab_size":512,"hidden_size":128,"num_hidden_layers":4,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"linear_num_key_heads":2,"linear_num_value_heads":4,"linear_key_head_dim":32,"linear_value_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64,"hc_count":4,"hc_lowrank":16,"mtp":{"amf_file":"mtp.amf","config_file":"mtp_config.json"}}
    ;
    var q4_gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, q4_cfg_json);
    defer q4_gcfg.deinit(alloc);

    const dflash2_cfg_json =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","draft_kind":"dflash2","dflare_format":"dflash2","dflash_version":2,"num_hidden_layers":5,"hidden_size":128,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"dflash_config":{"block_size":8,"target_layer_ids":[0,1,2,3],"mask_token_id":120}}
    ;
    const dmtp_cfg_json =
        \\{"architectures":["DFlash2DraftModel"],"model_type":"qwen3","draft_kind":"dflash2","dflare_format":"dflash2","dflash_version":2,"num_hidden_layers":5,"hidden_size":128,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"block_size":8,"target_layer_ids":[0,1,2,3],"mask_token_id":120,"mtp":true,"mtp_prefix":true,"mtp_t1_residual":true}
    ;
    const mtp_cfg_generic_json =
        \\{"draft_format":"qwen4_exp_mtp","num_hidden_layers":1,"hidden_size":128,"intermediate_size":256,"vocab_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32,"hc_count":4,"hc_lowrank":16,"output_gate_type":"sigmoid","indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64}
    ;
    const mtp_cfg_variant_json =
        \\{"draft_format":"qwen4_exp_mtp","num_hidden_layers":1,"hidden_size":256,"intermediate_size":512,"vocab_size":512,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":64,"hc_count":4,"hc_lowrank":16,"output_gate_type":"sigmoid","indexer_n_heads":2,"indexer_kv_heads":1,"indexer_head_dim":32,"num_experts":8,"num_experts_per_tok":2,"moe_intermediate_size":64,"shared_expert_intermediate_size":64}
    ;
    const eagle3_cfg_json =
        \\{"architectures":["Eagle3DraftModel"],"vocab_size":512,"hidden_size":128,"intermediate_size":256,"num_attention_heads":4,"num_key_value_heads":2,"head_dim":32}
    ;

    const dummy_f16 = try alloc.alloc(u8, 64);
    defer alloc.free(dummy_f16);
    @memset(dummy_f16, 0x3c);

    // Standalone DFlash2 AMF with all DFlash2 markers (`fc.weight`, `hidden_norm.weight`,
    // `layers.0.attn_conv.base_kernel`, `candidate_selector.hidden_projection.weight`), NO DMTP tensors.
    const dflash2_amf_bytes = try aminfer.graph.buildTestAmf(alloc, "cli-standalone-dflash2", &.{
        .{ .name = "fc.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 4, 8, 0, 0 }, .ndim = 2, .bytes = dummy_f16 },
        .{ .name = "hidden_norm.weight", .kind = .norm, .dtype = .bf16, .shape = .{ 4, 0, 0, 0 }, .ndim = 1, .bytes = dummy_f16[0..8] },
        .{ .name = "layers.0.attn_conv.base_kernel", .kind = .dense, .dtype = .bf16, .layer = 0, .shape = .{ 2, 2, 4, 0 }, .ndim = 3, .bytes = dummy_f16[0..32] },
        .{ .name = "candidate_selector.hidden_projection.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 4, 4, 0, 0 }, .ndim = 2, .bytes = dummy_f16[0..32] },
    });
    defer alloc.free(dflash2_amf_bytes);

    const dflash2_emb_bytes = try aminfer.amf.embedMetadataIntoAmfBytes(alloc, dflash2_amf_bytes, &.{
        .{ .name = aminfer.amf.META_CONFIG_JSON, .payload = dflash2_cfg_json },
    });
    defer alloc.free(dflash2_emb_bytes);

    // DMTP AMFs (by `mtp_prefix_conditioner.*`, and by `hc_mixer.* + layers.0.attn_hc.* + fc.weight`).
    const dmtp_cond_bytes = try aminfer.graph.buildTestAmf(alloc, "cli-dmtp-cond", &.{
        .{ .name = "mtp_prefix_conditioner.norm.weight", .kind = .norm, .dtype = .bf16, .shape = .{ 4, 0, 0, 0 }, .ndim = 1, .bytes = dummy_f16[0..8] },
    });
    defer alloc.free(dmtp_cond_bytes);

    const dmtp_hc_bytes = try aminfer.graph.buildTestAmf(alloc, "cli-dmtp-hc", &.{
        .{ .name = "fc.weight", .kind = .dense, .dtype = .bf16, .shape = .{ 4, 8, 0, 0 }, .ndim = 2, .bytes = dummy_f16 },
        .{ .name = "hc_mixer.hc_norm.weight", .kind = .norm, .dtype = .bf16, .shape = .{ 4, 0, 0, 0 }, .ndim = 1, .bytes = dummy_f16[0..8] },
        .{ .name = "layers.0.attn_hc.hc_norm.weight", .kind = .norm, .dtype = .bf16, .layer = 0, .shape = .{ 4, 0, 0, 0 }, .ndim = 1, .bytes = dummy_f16[0..8] },
    });
    defer alloc.free(dmtp_hc_bytes);

    const model_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "model.amf" });
    defer alloc.free(model_p);
    const cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "config.json" });
    defer alloc.free(cfg_p);
    const dflash2_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "dflash2.amf" });
    defer alloc.free(dflash2_p);
    const dflash2_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "dflash2_config.json" });
    defer alloc.free(dflash2_cfg_p);
    const dflash_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "dflash.amf" });
    defer alloc.free(dflash_p);
    const dflash2_emb_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "standalone_emb.amf" });
    defer alloc.free(dflash2_emb_p);
    const eagle3_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "eagle3.amf" });
    defer alloc.free(eagle3_p);
    const eagle3_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "eagle3_config.json" });
    defer alloc.free(eagle3_cfg_p);
    const dmtp_cond_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "custom_stage2_cond.amf" });
    defer alloc.free(dmtp_cond_p);
    const dmtp_hc_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "custom_stage2_hc.amf" });
    defer alloc.free(dmtp_hc_p);
    const dmtp_q4_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "dmtp-q4.amf" });
    defer alloc.free(dmtp_q4_p);
    const dmtp_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "dmtp.amf" });
    defer alloc.free(dmtp_p);
    const dmtp_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "dmtp_config.json" });
    defer alloc.free(dmtp_cfg_p);
    const mtp_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "mtp.amf" });
    defer alloc.free(mtp_p);
    const mtp_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "mtp_config.json" });
    defer alloc.free(mtp_cfg_p);
    const mtp_var_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "mtp-variant.amf" });
    defer alloc.free(mtp_var_p);
    const mtp_var_cfg_p = try std.fs.path.joinZ(alloc, &.{ tmp_root, "mtp-variant_config.json" });
    defer alloc.free(mtp_var_cfg_p);

    try writeCliTestBytes(model_p, "stub-model");
    try writeCliTestBytes(cfg_p, q4_cfg_json);
    try writeCliTestBytes(dflash2_p, dflash2_amf_bytes);
    try writeCliTestBytes(dflash2_cfg_p, dflash2_cfg_json);
    try writeCliTestBytes(dflash_p, dflash2_amf_bytes);
    try writeCliTestBytes(dflash2_emb_p, dflash2_emb_bytes);
    try writeCliTestBytes(eagle3_p, "stub-eagle3");
    try writeCliTestBytes(eagle3_cfg_p, eagle3_cfg_json);
    try writeCliTestBytes(dmtp_cond_p, dmtp_cond_bytes);
    try writeCliTestBytes(dmtp_hc_p, dmtp_hc_bytes);
    try writeCliTestBytes(dmtp_q4_p, "stub-dmtp-q4");

    // 1. Auto-mode (`explicit_mode = null`) without sibling `mtp.amf`:
    //    `dflash2.amf`, `dflash.amf`, embedded `standalone_emb.amf`, and `eagle3.amf` must NOT be DMTP.
    try std.testing.expect(!detectExplicitDraftIsDmtp(alloc, dflash2_p, null));
    try std.testing.expect(!detectExplicitDraftIsDmtp(alloc, dflash2_p, dflash2_cfg_p));
    try std.testing.expect(!detectExplicitDraftIsDmtp(alloc, dflash_p, null));
    try std.testing.expect(!detectExplicitDraftIsDmtp(alloc, dflash2_emb_p, null));
    try std.testing.expect(!detectExplicitDraftIsDmtp(alloc, eagle3_p, eagle3_cfg_p));
    {
        var res = (try resolveM82DraftSpecAlloc(alloc, null, dflash2_p, null, cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer res.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, res.mode);
        try std.testing.expectEqualStrings(dflash2_p, res.amf_path.?);
        try std.testing.expectEqualStrings(dflash2_cfg_json, res.config_bytes.?);

        try std.testing.expect((try resolveDmtpDraftSpecAlloc(alloc, null, dflash2_p, null, null, null, null, cfg_p, model_p, &q4_gcfg)) == null);

        var res_nojson = (try resolveM82DraftSpecAlloc(alloc, null, dflash_p, null, cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer res_nojson.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, res_nojson.mode);
        try std.testing.expectEqualStrings(dflash_p, res_nojson.amf_path.?);
    }

    // 2. Real-shaped DMTP artifacts (`mtp_prefix_conditioner.*`, `hc_mixer + attn_hc + fc.weight`,
    //    `dmtp-q4.amf`, or `dmtp_config.json`) ARE detected as DMTP.
    try writeCliTestBytes(dmtp_p, dmtp_cond_bytes);
    try writeCliTestBytes(dmtp_cfg_p, dmtp_cfg_json);
    try std.testing.expect(detectExplicitDraftIsDmtp(alloc, dmtp_cond_p, null));
    try std.testing.expect(detectExplicitDraftIsDmtp(alloc, dmtp_hc_p, null));
    try std.testing.expect(detectExplicitDraftIsDmtp(alloc, dmtp_q4_p, null));
    try std.testing.expect(detectExplicitDraftIsDmtp(alloc, dflash2_emb_p, dmtp_cfg_p));

    // 3. Auto-mode (`explicit_mode = null`) WITH sibling `mtp.amf` + `dmtp.amf`:
    //    standalone `dflash2.amf` still resolves as `.dflare`, never `.dmtp`.
    try writeCliTestBytes(mtp_p, "stub-mtp");
    try writeCliTestBytes(mtp_cfg_p, mtp_cfg_generic_json);
    try std.testing.expect(!detectExplicitDraftIsDmtp(alloc, dflash2_p, null));
    {
        var res_with_mtp = (try resolveM82DraftSpecAlloc(alloc, null, dflash2_p, null, cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer res_with_mtp.deinit(alloc);
        try std.testing.expectEqual(aminfer.draft.DraftMode.dflare, res_with_mtp.mode);
        try std.testing.expectEqualStrings(dflash2_p, res_with_mtp.amf_path.?);
        try std.testing.expect((try resolveDmtpDraftSpecAlloc(alloc, null, dflash2_p, null, null, null, null, cfg_p, model_p, &q4_gcfg)) == null);
    }

    // 4. Stem-matched `{dstem}_config.json` beats `gcfg.mtp_config_file` / generic `mtp_config.json`.
    try writeCliTestBytes(mtp_var_p, "stub-mtp-variant");
    try writeCliTestBytes(mtp_var_cfg_p, mtp_cfg_variant_json);
    {
        const raw_cfg = (try readMtpConfigBytesAlloc(alloc, mtp_var_p, null, &.{tmp_root}, cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer alloc.free(raw_cfg);
        try std.testing.expectEqualStrings(mtp_cfg_variant_json, raw_cfg);

        var dmtp_res = (try resolveDmtpDraftSpecAlloc(alloc, .dmtp, mtp_var_p, null, null, null, null, cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer dmtp_res.deinit(alloc);
        try std.testing.expectEqualStrings(mtp_var_p, dmtp_res.mtp_amf_path);
        try std.testing.expectEqual(@as(u32, 256), dmtp_res.mtp_config.hidden_size);

        var std_res = (try resolveStandardDraftSpecAlloc(alloc, .mtp, mtp_var_p, null, cfg_p, model_p, &q4_gcfg)) orelse return error.TestUnexpectedResult;
        defer std_res.deinit(alloc);
        try std.testing.expectEqualStrings(mtp_var_p, std_res.amf_path);
        try std.testing.expectEqual(@as(u32, 256), std_res.config.hidden_size);
    }
}

test "M9.20.1 B5 GraphModel -V/--no-verify-crc plumbing, load phase timings, and parallel coalesced F_NOCACHE parity" {
    const alloc = std.testing.allocator;

    // 1. CLI flag parsing defaults (`verify_crcs = true`) and `-V` / `--no-verify-crc` overrides.
    {
        const dec_def = try parseDecodeArgs(&.{ "-m", "m.amf", "-c", "c.json", "-k", "t.json" });
        try std.testing.expect(dec_def.verify_crcs);
        const dec_v = try parseDecodeArgs(&.{ "-m", "m.amf", "-c", "c.json", "-k", "t.json", "-V" });
        try std.testing.expect(!dec_v.verify_crcs);
        const dec_long = try parseDecodeArgs(&.{ "-m", "m.amf", "-c", "c.json", "-k", "t.json", "--no-verify-crc" });
        try std.testing.expect(!dec_long.verify_crcs);

        const spec_def = try parseSpecDecodeArgs(&.{ "-m", "m.amf", "-c", "c.json", "-k", "t.json" });
        try std.testing.expect(spec_def.verify_crcs);
        const spec_v = try parseSpecDecodeArgs(&.{ "-m", "m.amf", "-c", "c.json", "-k", "t.json", "-V" });
        try std.testing.expect(!spec_v.verify_crcs);

        const srv_def = try parseServeArgs(&.{ "-m", "m.amf" });
        try std.testing.expect(srv_def.verify_crcs);
        const srv_v = try parseServeArgs(&.{ "-m", "m.amf", "-V" });
        try std.testing.expect(!srv_v.verify_crcs);

        const chat_def = try parseChatCliArgs(&.{ "-m", "m.amf" });
        try std.testing.expect(chat_def.verify_crcs);
        const chat_v = try parseChatCliArgs(&.{ "-m", "m.amf", "-V" });
        try std.testing.expect(!chat_v.verify_crcs);
    }

    // 2. `writeLoadPhaseTimings` formats all phase keys cleanly.
    {
        var aw: Io.Writer.Allocating = .init(alloc);
        defer aw.deinit();
        try writeLoadPhaseTimings("decode", .{
            .open_ns = 1_500_000,
            .mlock_ns = 12_250_000,
            .pread_ns = 45_000_000,
            .crc_ns = 3_750_000,
            .setup_ns = 8_500_000,
            .total_ns = 71_000_000,
            .bytes_read = 16_777_216,
            .blob_count = 64,
            .coalesced_reads = 8,
            .worker_threads = 4,
            .verify_crcs = true,
        }, &aw.writer);
        const txt = aw.written();
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.total_ms                71.000\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.open_ms                 1.500\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.mlock_ms                12.250\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.pread_ms                45.000\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.crc_ms                  3.750\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.setup_ms                8.500\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.bytes_read              16777216\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.coalesced_reads         8\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.workers                 4\n") != null);
        try std.testing.expect(std.mem.indexOf(u8, txt, "decode.load.verify_crcs             on\n") != null);
    }

    // 3. End-to-end GraphModel load: timings, parallel vs serial parity, CRC fail-closed, and CLI `-V`.
    const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m9201_b5_load");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_dir);
        alloc.free(tmp_dir);
    }

    const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
    defer alloc.free(tok_json);
    const tok_p = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "tokenizer.json" });
    defer alloc.free(tok_p);
    try writeCliTestBytes(tok_p, tok_json);

    var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
        .vocab_size = 264,
        .mode = .native_recurrent,
        .max_loops = 2,
    });
    defer bundle.deinit(alloc);

    const cfg_json =
        \\{"vocab_size":264,"hidden_size":64,"num_hidden_layers":4,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"loop_schedule":{"mode":"native_recurrent","start_layer":1,"end_layer":3,"max_loops":2,"inject_x_init":true}}
    ;
    const graph_cfg = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "graph_config.json" });
    defer alloc.free(graph_cfg);
    try writeCliTestBytes(graph_cfg, cfg_json);

    const good_amf = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "good.amf" });
    defer alloc.free(good_amf);
    try writeCliTestBytes(good_amf, bundle.amf_bytes);

    // Corrupt a payload byte inside the last tensor blob (leaving header & directory CRCs valid).
    const bad_blob_bytes = try alloc.dupe(u8, bundle.amf_bytes);
    defer alloc.free(bad_blob_bytes);
    bad_blob_bytes[bad_blob_bytes.len - 17] ^= 0x01;
    const bad_blob_amf = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "bad_blob.amf" });
    defer alloc.free(bad_blob_amf);
    try writeCliTestBytes(bad_blob_amf, bad_blob_bytes);

    // Corrupt a header byte -> MUST fail closed even with `.verify_crcs = false`.
    const bad_hdr_bytes = try alloc.dupe(u8, bundle.amf_bytes);
    defer alloc.free(bad_hdr_bytes);
    bad_hdr_bytes[48] ^= 0x80;
    const bad_hdr_amf = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "bad_hdr.amf" });
    defer alloc.free(bad_hdr_amf);
    try writeCliTestBytes(bad_hdr_amf, bad_hdr_bytes);

    var gcfg = try aminfer.graph.GraphConfig.fromJson(alloc, cfg_json);
    defer gcfg.deinit(alloc);

    // Serial uncoalesced vs parallel coalesced verified loads must match bit-for-bit.
    var m_serial = try aminfer.graph.GraphModel.loadFromFile(alloc, good_amf, gcfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
        .verify_crcs = true,
        .load_workers = 1,
        .load_coalesce_bytes = 1,
    });
    defer m_serial.deinit(alloc);

    var m_parallel = try aminfer.graph.GraphModel.loadFromFile(alloc, good_amf, gcfg, .{
        .max_seq_len = 64,
        .max_tree_nodes = 16,
        .startup_canary = false,
        .verify_crcs = true,
        .load_workers = 4,
        .load_coalesce_bytes = 64 * 1024,
    });
    defer m_parallel.deinit(alloc);

    const lt_ser = m_serial.loadTimings();
    const lt_par = m_parallel.loadTimings();
    try std.testing.expect(lt_ser.total_ns > 0);
    try std.testing.expect(lt_ser.bytes_read > 0);
    try std.testing.expect(lt_ser.blob_count > 1);
    try std.testing.expectEqual(lt_ser.blob_count, lt_ser.coalesced_reads);
    try std.testing.expectEqual(@as(u32, 1), lt_ser.worker_threads);
    try std.testing.expect(lt_par.coalesced_reads < lt_par.blob_count);
    try std.testing.expectEqual(lt_ser.bytes_read, lt_par.bytes_read);
    try std.testing.expect(lt_par.verify_crcs);
    try std.testing.expectEqual(m_serial.weight_shards.len, m_parallel.weight_shards.len);
    for (m_serial.weight_shards, m_parallel.weight_shards) |s_a, s_b| {
        try std.testing.expectEqualSlices(u8, s_a.arena.bytes(), s_b.arena.bytes());
    }

    // Corrupted blob fails closed by default (`verify_crcs = true`), succeeds with `verify_crcs = false`.
    try std.testing.expectError(
        error.BlobChecksumMismatch,
        aminfer.graph.GraphModel.loadFromFile(alloc, bad_blob_amf, gcfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .startup_canary = false,
            .load_workers = 4,
            .load_coalesce_bytes = 64 * 1024,
        }),
    );
    {
        var m_nocrc = try aminfer.graph.GraphModel.loadFromFile(alloc, bad_blob_amf, gcfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .startup_canary = false,
            .verify_crcs = false,
            .load_workers = 4,
            .load_coalesce_bytes = 64 * 1024,
        });
        defer m_nocrc.deinit(alloc);
        const lt_nc = m_nocrc.loadTimings();
        try std.testing.expect(!lt_nc.verify_crcs);
        try std.testing.expectEqual(@as(u64, 0), lt_nc.crc_ns);
    }

    // Corrupted header fails closed even with `verify_crcs = false`.
    try std.testing.expectError(
        error.HeaderChecksumMismatch,
        aminfer.graph.GraphModel.loadFromFile(alloc, bad_hdr_amf, gcfg, .{
            .max_seq_len = 64,
            .max_tree_nodes = 16,
            .startup_canary = false,
            .verify_crcs = false,
        }),
    );

    // End-to-end CLI `runDecode` & `runSpecDecode` fail without `-V` on `bad_blob.amf`, succeed with `-V`.
    var sink_aw: Io.Writer.Allocating = .init(alloc);
    defer sink_aw.deinit();
    try std.testing.expectError(
        error.BlobChecksumMismatch,
        runDecode(alloc, &.{ "-m", bad_blob_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "-n", "1" }, &sink_aw.writer),
    );
    try std.testing.expectError(
        error.BlobChecksumMismatch,
        runSpecDecode(alloc, &.{ "-m", bad_blob_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "-n", "1" }, &sink_aw.writer),
    );

    var dec_v_aw: Io.Writer.Allocating = .init(alloc);
    defer dec_v_aw.deinit();
    try runDecode(alloc, &.{ "-m", bad_blob_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "-n", "1", "-V" }, &dec_v_aw.writer);
    const dec_v_out = dec_v_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, dec_v_out, "decode.load.verify_crcs             off\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, dec_v_out, "decode.load.crc_ms                  0.000\n") != null);

    var spec_v_aw: Io.Writer.Allocating = .init(alloc);
    defer spec_v_aw.deinit();
    try runSpecDecode(alloc, &.{ "-m", bad_blob_amf, "-c", graph_cfg, "-k", tok_p, "-p", "hi", "-n", "1", "--no-verify-crc" }, &spec_v_aw.writer);
    const spec_v_out = spec_v_aw.written();
    try std.testing.expect(std.mem.indexOf(u8, spec_v_out, "spec.load.verify_crcs             off\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, spec_v_out, "spec.load.crc_ms                  0.000\n") != null);
}

test "M9.20.2 B3 CLI parsers enable spec gate by default and support --no-spec-gate across spec-decode, chat, serve, and decode" {
    const spec_def = try parseSpecDecodeArgs(&.{ "-m", "m.amf", "-p", "hi" });
    try std.testing.expect(spec_def.enable_spec_gate);
    const spec_off = try parseSpecDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--no-spec-gate" });
    try std.testing.expect(!spec_off.enable_spec_gate);

    const srv_def = try parseServeArgs(&.{ "-m", "m.amf" });
    try std.testing.expect(srv_def.enable_spec_gate);
    const srv_off = try parseServeArgs(&.{ "-m", "m.amf", "--no-spec-gate" });
    try std.testing.expect(!srv_off.enable_spec_gate);

    const chat_def = try parseChatCliArgs(&.{ "-m", "m.amf" });
    try std.testing.expect(chat_def.enable_spec_gate);
    const chat_off = try parseChatCliArgs(&.{ "-m", "m.amf", "--no-spec-gate" });
    try std.testing.expect(!chat_off.enable_spec_gate);

    const dec_def = try parseDecodeArgs(&.{ "-m", "m.amf", "-M", "dmtp" });
    try std.testing.expect(dec_def.enable_spec_gate);
    const dec_off = try parseDecodeArgs(&.{ "-m", "m.amf", "-M", "dmtp", "--no-spec-gate" });
    try std.testing.expect(!dec_off.enable_spec_gate);
}

test "M9.24 ServeRunner classifies context overflow and invalid prompt token IDs before prefill" {
    const alloc = std.testing.allocator;
    const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
    defer alloc.free(tok_json);
    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(alloc, tok_json);
    defer tok.deinit(alloc);

    var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
        .vocab_size = 264,
        .mode = .native_recurrent,
        .max_loops = 1,
    });
    defer bundle.deinit(alloc);
    var gm = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 8,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer gm.deinit(alloc);

    const tpl = aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);
    var runner = try ServeRunner.init(alloc, .{ .graph = &gm }, null, null, &tok, tpl, 264, null, 257, 8);
    defer runner.deinit(alloc);
    const srv = try aminfer.server.Server.init(alloc, .{
        .port = 0,
        .model_id = "m924-overflow",
        .max_conns = 1,
        .max_active_requests = 1,
        .apply_qos = false,
    });
    defer srv.deinit(alloc);

    const runFailure = struct {
        fn call(
            r: *ServeRunner,
            s: *aminfer.server.Server,
            t: *const aminfer.tokenizer.Tokenizer,
            ids: []const u32,
            generation: u64,
        ) !aminfer.server.FailureKind {
            var rng = try aminfer.rng.RequestRng.init(7);
            s.slots[0].generation = generation;
            s.slots[0].cancelled.store(false, .release);
            var stream = aminfer.server.TokenStream{
                .server = s,
                .slot = &s.slots[0],
                .generation = generation,
                .defer_terminal = false,
            };
            const job: aminfer.server.InferenceJob = .{
                .slot_index = 0,
                .generation = generation,
                .request_id = generation,
                .endpoint = .completions,
                .prompt = "",
                .prompt_token_ids = ids,
                .prompt_spans = &.{},
                .rng = &rng,
                .seed_used = 7,
                .seed_source = .explicit,
                .max_tokens = 1,
                .temperature = 0.0,
                .stream = false,
                .ignore_eos = true,
                .enable_thinking = false,
            };
            _ = t;
            r.generate(&job, &stream);
            const ev = s.slots[0].token_ring.tryPop() orelse return error.TestUnexpectedResult;
            try std.testing.expectEqual(aminfer.server.TokenEventKind.failed, ev.kind);
            return ev.failure_kind;
        }
    }.call;

    const too_long = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    try std.testing.expectEqual(
        aminfer.server.FailureKind.context_length_exceeded,
        try runFailure(&runner, srv, &tok, &too_long, 1),
    );
    const invalid_id = [_]u32{300};
    try std.testing.expectEqual(
        aminfer.server.FailureKind.invalid_request,
        try runFailure(&runner, srv, &tok, &invalid_id, 2),
    );
}

test "M9.23 R11 serial ServeRunner and GraphChatEngineRunner multi-turn prefix reuse, /retry, and /edit snapshot rollback" {
    const alloc = std.testing.allocator;
    const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
    defer alloc.free(tok_json);
    var tok = try aminfer.tokenizer.Tokenizer.fromHuggingFaceJson(alloc, tok_json);
    defer tok.deinit(alloc);

    var bundle = try aminfer.graph.buildSynthLoopDenseBundle(alloc, .{
        .vocab_size = 264,
        .mode = .native_recurrent,
        .max_loops = 1,
    });
    defer bundle.deinit(alloc);

    var gm = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer gm.deinit(alloc);

    var oracle = try aminfer.graph.GraphModel.loadFromBytes(alloc, bundle.amf_bytes, bundle.cfg, .{
        .max_seq_len = 128,
        .max_tree_nodes = 16,
        .gpu_prefill_mode = .tree64,
        .startup_canary = false,
    });
    defer oracle.deinit(alloc);

    const tpl = aminfer.chat_template.ChatTemplate.fromTokenizer(&tok);

    // Part A: Serial `ServeRunner` multi-turn Tier 1 LCP + shared-system Tier 2 snapshot restore.
    {
        var runner = try ServeRunner.init(alloc, .{ .graph = &gm }, null, null, &tok, tpl, 264, null, 257, 128);
        defer runner.deinit(alloc);
        var oracle_runner = try ServeRunner.init(alloc, .{ .graph = &oracle }, null, null, &tok, tpl, 264, null, 257, 128);
        defer oracle_runner.deinit(alloc);

        const srv = try aminfer.server.Server.init(alloc, .{
            .port = 0,
            .model_id = "m923-serial-serve",
            .max_conns = 2,
            .max_active_requests = 2,
            .apply_qos = false,
        });
        defer srv.deinit(alloc);

        const runOne = struct {
            fn call(
                r: *ServeRunner,
                s: *aminfer.server.Server,
                gen: u64,
                prompt: []const u8,
                bndry_off: ?usize,
                out_buf: []u8,
                cached_out: *u32,
            ) ![]const u8 {
                cached_out.* = 0;
                var rng = try aminfer.rng.RequestRng.init(7);
                const spans = [_]aminfer.chat_template.PromptSpan{.{ .len = @intCast(prompt.len), .allow_special = false }};
                s.slots[0].generation = gen;
                s.slots[0].cancelled.store(false, .release);
                var stream = aminfer.server.TokenStream{
                    .server = s,
                    .slot = &s.slots[0],
                    .generation = gen,
                    .defer_terminal = false,
                };
                const job: aminfer.server.InferenceJob = .{
                    .slot_index = 0,
                    .generation = gen,
                    .request_id = gen,
                    .endpoint = .chat_completions,
                    .prompt = prompt,
                    .prompt_spans = &spans,
                    .last_user_msg_byte_offset = bndry_off,
                    .rng = &rng,
                    .seed_used = 7,
                    .seed_source = .explicit,
                    .max_tokens = 3,
                    .temperature = 0.0,
                    .stream = false,
                    .ignore_eos = true,
                    .enable_thinking = false,
                };
                r.generate(&job, &stream);
                var len: usize = 0;
                var saw_finish = false;
                while (s.slots[0].token_ring.tryPop()) |ev| {
                    switch (ev.kind) {
                        .token_text => {
                            const piece = ev.textSlice();
                            if (len + piece.len > out_buf.len) return error.TestUnexpectedResult;
                            @memcpy(out_buf[len .. len + piece.len], piece);
                            len += piece.len;
                        },
                        .finished => saw_finish = true,
                        .failed => return error.TestUnexpectedResult,
                        .prefill_done => cached_out.* = ev.cached_tokens,
                    }
                }
                if (!saw_finish) return error.TestUnexpectedResult;
                return out_buf[0..len];
            }
        }.call;

        const sys_prefix = "SYSTEM: concise helper.\n";
        const req1 = "SYSTEM: concise helper.\nUSER: hello";
        var out1_buf: [64]u8 = undefined;
        var cached1: u32 = undefined;
        const out1 = try runOne(&runner, srv, 1, req1, sys_prefix.len, &out1_buf, &cached1);
        try std.testing.expectEqual(@as(u32, 0), cached1);
        try std.testing.expectEqual(@as(u64, 1), gm.serialPrefixStats().misses);
        try std.testing.expect(gm.serialPrefixStats().snapshot_saves >= 2);

        // Request 2: exact monotonic continuation extending `req1` + emitted tokens from Request 1.
        // Build `req2` directly from `gm.token_history[0..gm.seq_len]` decoded text + new user suffix.
        var req2_buf: [128]u8 = undefined;
        var req2_len: usize = 0;
        for (gm.token_history[0..gm.seq_len]) |tid| {
            const tb = try tok.tokenBytes(tid);
            @memcpy(req2_buf[req2_len .. req2_len + tb.len], tb);
            req2_len += tb.len;
        }
        const follow_suffix = "\nUSER: follow up";
        @memcpy(req2_buf[req2_len .. req2_len + follow_suffix.len], follow_suffix);
        const req2 = req2_buf[0 .. req2_len + follow_suffix.len];
        const expected_reused = gm.seq_len;

        var out2_buf: [64]u8 = undefined;
        var ref2_buf: [64]u8 = undefined;
        var cached2: u32 = undefined;
        var ref_cached2: u32 = undefined;
        const out2 = try runOne(&runner, srv, 2, req2, req2_len, &out2_buf, &cached2);
        oracle.resetKvCache();
        const ref2 = try runOne(&oracle_runner, srv, 3, req2, null, &ref2_buf, &ref_cached2);
        try std.testing.expectEqualStrings(ref2, out2);
        try std.testing.expectEqual(expected_reused, cached2);
        try std.testing.expectEqual(@as(u32, 0), ref_cached2);
        try std.testing.expect(gm.serialPrefixStats().hits >= 1);
        try std.testing.expect(gm.serialPrefixStats().reused_tokens >= expected_reused);
        _ = out1;

        // Request 3: interleaved session sharing only `sys_prefix` -> Tier 2 snapshot restore (slot 0)!
        // First re-establish slot 0 at `sys_prefix` with req1, then send req3 sharing `sys_prefix`.
        gm.resetKvCache();
        var cached4: u32 = undefined;
        _ = try runOne(&runner, srv, 4, req1, sys_prefix.len, &out1_buf, &cached4);
        const req3 = "SYSTEM: concise helper.\nUSER: different branch";
        var out3_buf: [64]u8 = undefined;
        var ref3_buf: [64]u8 = undefined;
        var cached5: u32 = undefined;
        var ref_cached5: u32 = undefined;
        const restores_before = gm.serialPrefixStats().snapshot_restores;
        const out3 = try runOne(&runner, srv, 5, req3, sys_prefix.len, &out3_buf, &cached5);
        oracle.resetKvCache();
        const ref3 = try runOne(&oracle_runner, srv, 6, req3, null, &ref3_buf, &ref_cached5);
        try std.testing.expectEqualStrings(ref3, out3);
        try std.testing.expect(cached5 > 0);
        try std.testing.expectEqual(@as(u32, 0), ref_cached5);
        try std.testing.expectEqual(restores_before + 1, gm.serialPrefixStats().snapshot_restores);
    }

    // Part B: `GraphChatEngineRunner` end-to-end via `ChatSession` (Turn 0 -> /retry -> /edit -> /clear).
    {
        gm.resetKvCache();
        gm.resetSerialPrefixStats();
        var chat_runner = try GraphChatEngineRunner.init(alloc, &gm, null, &tok, tpl, 128);
        defer chat_runner.deinit(alloc);

        var chat_cfg = try aminfer.chat_repl.ChatConfig.parseArgs(&.{
            "--system",
            "Be brief.",
            "--max-tokens",
            "3",
            "--temperature",
            "0.0",
        });
        chat_cfg.chat_template = tpl;
        var session = try aminfer.chat_repl.ChatSession.init(alloc, chat_cfg);
        defer session.deinit(alloc);

        const CapSink = struct {
            buf: [4096]u8 = undefined,
            len: usize = 0,
            fn writeFn(ctx: *anyopaque, bytes: []const u8) error{WriteFailed}!void {
                const self: *@This() = @ptrCast(@alignCast(ctx));
                const take = @min(bytes.len, self.buf.len - self.len);
                @memcpy(self.buf[self.len .. self.len + take], bytes[0..take]);
                self.len += take;
            }
            fn sink(self: *@This()) aminfer.chat_repl.ByteSink {
                return .{ .ctx = self, .writeFn = writeFn };
            }
            fn reset(self: *@This()) void {
                self.len = 0;
            }
            fn written(self: *const @This()) []const u8 {
                return self.buf[0..self.len];
            }
        };

        var out_cap: CapSink = .{};
        var info_cap: CapSink = .{};
        const tr = chat_runner.turnRunner();

        // Turn 0: saves system-boundary snapshot slot 0 and pre-last snapshot slot 1.
        _ = try session.handleInteractiveLine("hello world", tr, out_cap.sink(), info_cap.sink());
        const st_t0 = gm.serialPrefixStats();
        try std.testing.expectEqual(@as(u64, 1), st_t0.misses);
        try std.testing.expect(st_t0.snapshot_saves >= 2);
        const t0_out = try alloc.dupe(u8, out_cap.written());
        defer alloc.free(t0_out);

        // `/retry`: restores slot 1 (pre-last boundary) with 1-token recompute and identical output!
        out_cap.reset();
        info_cap.reset();
        _ = try session.handleInteractiveLine("/retry", tr, out_cap.sink(), info_cap.sink());
        const st_retry = gm.serialPrefixStats();
        try std.testing.expectEqual(@as(u64, 1), st_retry.snapshot_restores);
        try std.testing.expectEqual(@as(u64, 1), st_retry.hits);
        try std.testing.expectEqualStrings(t0_out, out_cap.written());

        // `/edit`: restores slot 0 (system prompt boundary) without recomputing the system prompt!
        out_cap.reset();
        info_cap.reset();
        _ = try session.handleInteractiveLine("/edit changed prompt", tr, out_cap.sink(), info_cap.sink());
        const st_edit = gm.serialPrefixStats();
        try std.testing.expectEqual(@as(u64, 2), st_edit.snapshot_restores);
        try std.testing.expectEqual(@as(u64, 2), st_edit.hits);

        // `/clear`: clears KV cache and invalidates all serial prefix snapshots.
        out_cap.reset();
        info_cap.reset();
        _ = try session.handleInteractiveLine("/clear", tr, out_cap.sink(), info_cap.sink());
        try std.testing.expectEqual(@as(u32, 0), gm.seq_len);
        try std.testing.expect(!gm.serial_prefix_snapshots[0].valid);
        try std.testing.expect(!gm.serial_prefix_snapshots[1].valid);
    }
}

test "M9.26 W35 collect-imatrix and decode --dump-imatrix CLI parsing and synthetic E2E" {
    const alloc = std.testing.allocator;

    // --- `parseCollectImatrixArgs`: valid flags, corpus, PLE, chunk, shrinkage.
    const ok = try parseCollectImatrixArgs(&.{
        "-m",                "m.amf",
        "-o",                "out.dat",
        "--corpus-jsonl",    "calib.jsonl",
        "--chunk-size",      "8",
        "--shrinkage-prior", "2.5",
        "--ple-dir",         "/tmp/ple",
        "-V",                "-W",
        "8192",
    });
    try std.testing.expectEqualStrings("m.amf", ok.amf_path);
    try std.testing.expectEqualStrings("out.dat", ok.output_path);
    try std.testing.expectEqualStrings("calib.jsonl", ok.corpus_jsonl_path.?);
    try std.testing.expectEqual(@as(u32, 8), ok.chunk_size);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), ok.shrinkage_prior, 1e-12);
    try std.testing.expectEqualStrings("/tmp/ple", ok.m6.ple_dir.?);
    try std.testing.expectEqual(@as(u32, 128), ok.cold_slots);
    try std.testing.expectEqual(@as(u32, 512), ok.max_tokens_per_prompt);
    try std.testing.expectEqual(@as(u32, 1024), ok.max_seq_len);
    try std.testing.expect(ok.collect_per_expert_ffn_in);
    try std.testing.expect(!ok.verify_crcs);
    try std.testing.expectEqual(@as(?u64, 8192), ok.wired_cap_mib);
    try std.testing.expect(ok.dump_hessian_path == null);
    try std.testing.expectEqual(@as(u32, aminfer.imatrix.DEFAULT_HESSIAN_MAX_DIM), ok.hessian_max_dim);

    const ok2 = try parseCollectImatrixArgs(&.{
        "--amf",                   "m.amf",
        "--output",                "o.dat",
        "-p",                      "hello",
        "--raw-prompt",            "--no-per-expert-ffn-in",
        "--cold-slots",            "0",
        "--io-backend",            "ecore-pread",
        "--cold-media",            "c.cold.amf",
        "--dump-hessian",          "h.ahes",
        "--hessian-max-dim",       "2048",
        "--summary-json",          "s.json",
        "--max-prompts",           "3",
        "--max-tokens-per-prompt", "64",
        "--max-seq-len",           "256",
    });
    try std.testing.expectEqualStrings("hello", ok2.prompt.?);
    try std.testing.expect(ok2.raw_prompt);
    try std.testing.expect(!ok2.collect_per_expert_ffn_in);
    try std.testing.expectEqual(@as(u32, 0), ok2.cold_slots);
    try std.testing.expectEqual(aminfer.aio.IoBackend.ecore_pread, ok2.io_backend);
    try std.testing.expectEqualStrings("c.cold.amf", ok2.cold_media_path.?);
    try std.testing.expectEqualStrings("h.ahes", ok2.dump_hessian_path.?);
    try std.testing.expectEqual(@as(u32, 2048), ok2.hessian_max_dim);
    try std.testing.expectEqualStrings("s.json", ok2.summary_json_path.?);
    try std.testing.expectEqual(@as(u32, 3), ok2.max_prompts);
    try std.testing.expectEqual(@as(u32, 64), ok2.max_tokens_per_prompt);
    try std.testing.expectEqual(@as(u32, 256), ok2.max_seq_len);
    try std.testing.expectEqual(@as(f64, 4.0), ok2.shrinkage_prior);
    try std.testing.expect(ok2.verify_crcs);

    const ok3 = try parseCollectImatrixArgs(&.{
        "--model",               "m.amf",
        "--output=o.dat",        "--prompt=hi",
        "--dump-hessian=h.ahes", "--hessian-max-dim=4096",
        "--ple-amf",             "p0.amf",
        "--io-backend",          "aio-kqueue",
        "-h",
    });
    try std.testing.expectEqual(@as(usize, 1), ok3.m6.ple_amf_count);
    try std.testing.expectEqual(aminfer.aio.IoBackend.kqueue_aio, ok3.io_backend);
    try std.testing.expectEqualStrings("h.ahes", ok3.dump_hessian_path.?);
    try std.testing.expectEqual(@as(u32, 4096), ok3.hessian_max_dim);

    // Help flags are tolerated by the parser (dispatched to usage in `main`).
    _ = try parseCollectImatrixArgs(&.{ "--amf", "m.amf", "--output", "o.dat", "-p", "x", "--help" });
    try std.testing.expectError(
        error.MissingRequiredFlag,
        parseCollectImatrixArgs(&.{"--help"}),
    );

    // Missing / invalid flag errors.
    try std.testing.expectError(error.MissingRequiredFlag, parseCollectImatrixArgs(&.{ "-o", "o.dat", "-p", "x" }));
    try std.testing.expectError(error.MissingRequiredFlag, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-p", "x" }));
    try std.testing.expectError(error.MissingRequiredFlag, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat" }));
    try std.testing.expectError(error.MissingFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o" }));
    try std.testing.expectError(error.UnknownFlag, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--bogus" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--chunk-size", "0" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--chunk-size", "65" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--chunk-size", "abc" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--shrinkage-prior", "-1" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--shrinkage-prior", "nan" }));
    try std.testing.expectError(error.MissingFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--dump-hessian" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--dump-hessian=" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--dump-hessian", "" }));
    try std.testing.expectError(error.MissingFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--hessian-max-dim" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--hessian-max-dim", "0" }));
    try std.testing.expectError(error.InvalidFlagValue, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--hessian-max-dim", "abc" }));
    try std.testing.expectError(error.InvalidIoBackend, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--io-backend", "uring" }));
    try std.testing.expectError(error.InvalidFlagCombination, parseCollectImatrixArgs(&.{ "-m", "m.amf", "-o", "o.dat", "-p", "x", "--ple-dir", "/tmp/ple", "--ple-amf", "p0.amf" }));

    // --- `parseDecodeArgs`: `--dump-imatrix` (space and `=` forms, errors).
    const dec = try parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--dump-imatrix", "/tmp/im.dat" });
    try std.testing.expectEqualStrings("/tmp/im.dat", dec.dump_imatrix_path.?);
    const dec_eq = try parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--dump-imatrix=/tmp/im.dat" });
    try std.testing.expectEqualStrings("/tmp/im.dat", dec_eq.dump_imatrix_path.?);
    const dec_none = try parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi" });
    try std.testing.expect(dec_none.dump_imatrix_path == null);
    try std.testing.expectError(error.MissingFlagValue, parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--dump-imatrix" }));
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--dump-imatrix=" }));
    try std.testing.expectError(error.InvalidFlagValue, parseDecodeArgs(&.{ "-m", "m.amf", "-p", "hi", "--dump-imatrix", "" }));

    // --- Synthetic Qwen3 E2E: `runCollectImatrix` over a tiny JSONL corpus.
    const tmp_dir = try aminfer.graph.makeTestTempDir(alloc, "m926w35cli");
    defer {
        aminfer.graph.removeTestDir(alloc, tmp_dir);
        alloc.free(tmp_dir);
    }
    const writeBytes = struct {
        fn call(path_z: [:0]const u8, body: []const u8) !void {
            const fd = std.c.open(path_z.ptr, .{ .ACCMODE = .WRONLY, .CREAT = true, .TRUNC = true }, @as(std.c.mode_t, 0o644));
            if (fd < 0) return error.FileCreateFailed;
            defer _ = std.c.close(fd);
            var off: usize = 0;
            while (off < body.len) {
                const rc = std.c.write(fd, body.ptr + off, body.len - off);
                if (rc <= 0) return error.WriteFailed;
                off += @intCast(rc);
            }
        }
    }.call;

    const tok_json = try buildH3TestBpeTokenizerJson(alloc, true, false);
    defer alloc.free(tok_json);
    const tok_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "tokenizer.json" });
    defer alloc.free(tok_path);
    try writeBytes(tok_path, tok_json);

    const q3_cfg: aminfer.qwen3.ModelConfig = .{
        .arch = .qwen3_dense,
        .quant_bits = .q4,
        .group_size = 64,
        .vocab_size = 260,
        .hidden_size = 64,
        .num_hidden_layers = 2,
        .num_attention_heads = 1,
        .num_key_value_heads = 1,
        .head_dim = 64,
        .intermediate_size = 128,
        .max_position_embeddings = 1024,
        .tie_word_embeddings = false,
    };
    const img = try aminfer.qwen3.buildSyntheticAmfImageWithSpec(alloc, q3_cfg, .{
        .linear_dtype = .q4_affine,
        .embed_dtype = .f16,
        .norm_dtype = .f16,
    }, 0x926_3501);
    defer alloc.free(img);
    const amf_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "model.amf" });
    defer alloc.free(amf_path);
    try writeBytes(amf_path, img);

    const cfg_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "config.json" });
    defer alloc.free(cfg_path);
    try writeBytes(cfg_path,
        \\{"model_type":"qwen3","vocab_size":260,"hidden_size":64,"intermediate_size":128,"num_hidden_layers":2,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":64,"max_position_embeddings":1024}
    );

    const corpus_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "calib.jsonl" });
    defer alloc.free(corpus_path);
    try writeBytes(corpus_path,
        \\{"prompt":"hello world from zig","mode":"direct"}
        \\
        \\{"prompt":"explain recursion briefly","mode":"think"}
        \\
    );

    const dat_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "imatrix.dat" });
    defer alloc.free(dat_path);
    const ahes_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "hessian.ahes" });
    defer alloc.free(ahes_path);
    const summary_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "imatrix.meta.json" });
    defer alloc.free(summary_path);

    var aw: Io.Writer.Allocating = .init(alloc);
    defer aw.deinit();
    try runCollectImatrix(alloc, &.{
        "-m",                      amf_path,
        "-o",                      dat_path,
        "-c",                      cfg_path,
        "-k",                      tok_path,
        "--corpus-jsonl",          corpus_path,
        "--dump-hessian",          ahes_path,
        "--hessian-max-dim",       "256",
        "--summary-json",          summary_path,
        "--chunk-size",            "4",
        "--max-tokens-per-prompt", "64",
        "--max-seq-len",           "256",
    }, &aw.writer);
    const out_text = aw.written();
    try std.testing.expect(std.mem.indexOf(u8, out_text, "collect_imatrix.entries") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_text, "collect_imatrix.prompts") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_text, "collect_imatrix.crc32") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_text, "collect_imatrix.hessian_output") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_text, "collect_imatrix.hessian_entries") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_text, "collect_imatrix.hessian_bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_text, "collect_imatrix.hessian_crc32") != null);

    const parsed = try aminfer.imatrix.parseDatFile(alloc, dat_path);
    defer aminfer.imatrix.freeParsedDatEntries(alloc, parsed);
    try std.testing.expect(parsed.len > 0);
    var any_positive = false;
    for (parsed) |e| {
        try std.testing.expect(e.values.len > 0);
        for (e.values) |v| {
            try std.testing.expect(std.math.isFinite(v));
            try std.testing.expect(v >= 0.0);
            if (v > 0.0) any_positive = true;
        }
    }
    try std.testing.expect(any_positive);

    // Verify AMHES001 Hessian file written alongside `.dat`: 2 dense layers x 4 + lm_head = 9 entries,
    // and every diagonal `H[j, j]` matches `.dat` `E[x_j^2] = values[j] / ncall`.
    const parsed_hes = try aminfer.imatrix.parseHessianFile(alloc, ahes_path);
    defer aminfer.imatrix.freeParsedHessianEntries(alloc, parsed_hes);
    try std.testing.expectEqual(@as(usize, 9), parsed_hes.len);
    for (parsed_hes) |he| {
        var matched = false;
        for (parsed) |de| {
            if (std.mem.eql(u8, de.name, he.name)) {
                matched = true;
                try std.testing.expectEqual(@as(u64, @intCast(de.ncall)), he.ncall);
                try std.testing.expectEqual(@as(usize, he.dim), de.values.len);
                const inv_n: f32 = 1.0 / @as(f32, @floatFromInt(de.ncall));
                for (0..he.dim) |j| {
                    try std.testing.expectApproxEqAbs(de.values[j] * inv_n, he.at(j, j), 1e-4);
                }
                break;
            }
        }
        try std.testing.expect(matched);
    }

    const summary_json = try readFileAllocPosix(alloc, summary_path, 1024 * 1024);
    defer alloc.free(summary_json);
    try std.testing.expect(std.mem.indexOf(u8, summary_json, "\"entries_written\"") != null);

    // `decode --dump-imatrix` E2E on the same synthetic Qwen3 bundle: prompt
    // activations (via `collectImatrixPrompt`) plus decode-step activations.
    const dec_dat_path = try std.fs.path.joinZ(alloc, &.{ tmp_dir, "decode_imatrix.dat" });
    defer alloc.free(dec_dat_path);
    var dec_aw: Io.Writer.Allocating = .init(alloc);
    defer dec_aw.deinit();
    try runDecode(alloc, &.{
        "-m",             amf_path,
        "-c",             cfg_path,
        "-k",             tok_path,
        "-p",             "hi",
        "-n",             "2",
        "--dump-imatrix", dec_dat_path,
    }, &dec_aw.writer);
    try std.testing.expect(std.mem.indexOf(u8, dec_aw.written(), "decode.imatrix_entries") != null);
    const dec_parsed = try aminfer.imatrix.parseDatFile(alloc, dec_dat_path);
    defer aminfer.imatrix.freeParsedDatEntries(alloc, dec_parsed);
    try std.testing.expect(dec_parsed.len > 0);
}
