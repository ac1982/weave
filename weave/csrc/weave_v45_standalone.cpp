// Universal Standalone Zero-Dependency Pure C++17 + OpenMP + ARM64 NEON / x86 Engine
// (`weave/csrc/weave_v45_standalone.cpp`) — Dimension 6 Deliverable!
//
// Directly loads ANY exported `WeaveResonant-*` HuggingFace directory (`v3` 147M/135KB,
// `v4.2/v4.5/v4.6` 291M/335.5KB 12-Timescale, or `v5.0` 522M/655.5KB 24-Timescale!)
// with ZERO Python, ZERO PyTorch, ZERO external libraries:
//
//   g++ -std=c++17 -O3 -march=armv8.2-a+dotprod+fp16 -fopenmp weave/csrc/weave_v45_standalone.cpp -o /tmp/weave_v45_cpp
//   /tmp/weave_v45_cpp <hf_model_dir> --prompt "Why does ice float on liquid water?"
//
// Features:
//   1. Built-in zero-dependency `.safetensors` header parser + ByteLevel BPE `tokenizer.json` encoder/decoder!
//   2. Dynamic topology & living-memory dimensions (`P = 1024/2048/4096`, `K_endo = 4/12/24`, `D_hub = 128`, `M_hub = 70`).
//   3. Full Multi-Tick Intrinsic Dominance-Gap Halting (`v_(1) - v_(2) >= Theta`, `max_ticks = 1..6`)!
//   4. Hardware ARM64 NEON `vdotq_s32` INT8 + FP32 SIMD execution with OpenMP multi-core parallelism!

#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <omp.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000)) << 16;
    uint32_t exp = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x03FF;
    uint32_t u;
    if (exp == 0) {
        if (mant == 0) u = sign;
        else {
            exp = 1;
            while ((mant & 0x0400) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FF;
            u = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        u = sign | 0x7F800000 | (mant << 13);
    } else {
        u = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
static inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

static inline float dot_f32_simd(const float* __restrict__ a, const float* __restrict__ b, int N) {
#if defined(__aarch64__)
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 8 <= N; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    float acc = vaddvq_f32(vaddq_f32(s0, s1));
    for (; i < N; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (int i = 0; i < N; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

static inline void quantize_f32_to_i8(const float* __restrict__ x, int8_t* __restrict__ xq, float& sc, int N) {
    float mx = 1e-6f;
    for (int i = 0; i < N; ++i) mx = std::max(mx, std::fabs(x[i]));
    sc = mx / 127.0f;
    float inv = 127.0f / mx;
    for (int i = 0; i < N; ++i) {
        int v = int(std::nearbyintf(x[i] * inv));
        xq[i] = int8_t(std::max(-127, std::min(127, v)));
    }
}

static inline int32_t dot_i8_simd(const int8_t* __restrict__ w, const int8_t* __restrict__ x, int N) {
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
    int32x4_t a0 = vdupq_n_s32(0), a1 = vdupq_n_s32(0);
    int i = 0;
    for (; i + 32 <= N; i += 32) {
        a0 = vdotq_s32(a0, vld1q_s8(w + i), vld1q_s8(x + i));
        a1 = vdotq_s32(a1, vld1q_s8(w + i + 16), vld1q_s8(x + i + 16));
    }
    if (i + 16 <= N) { a0 = vdotq_s32(a0, vld1q_s8(w + i), vld1q_s8(x + i)); i += 16; }
    int32_t s = vaddvq_s32(vaddq_s32(a0, a1));
    for (; i < N; ++i) s += int32_t(w[i]) * int32_t(x[i]);
    return s;
#else
    int32_t s = 0;
    for (int i = 0; i < N; ++i) s += int32_t(w[i]) * int32_t(x[i]);
    return s;
#endif
}

struct QuantMat {
    int rows = 0, cols = 0;
    std::vector<int8_t> q;
    std::vector<float> sc;

    void init_from_f32(const std::vector<float>& w, int R, int C) {
        rows = R; cols = C;
        q.resize((size_t)R * C);
        sc.resize(R);
        #pragma omp parallel for schedule(static)
        for (int r = 0; r < R; ++r) {
            quantize_f32_to_i8(w.data() + (size_t)r * C, q.data() + (size_t)r * C, sc[r], C);
        }
    }
};

// Zero-Dependency Direct `.safetensors` Header Parser
struct SafetensorReader {
    std::string path;
    uint64_t data_base = 0;
    struct Meta { std::string dtype; std::vector<int64_t> shape; uint64_t off0, off1; };
    std::unordered_map<std::string, Meta> tensors;

    void open(const std::string& st_path) {
        path = st_path;
        FILE* fp = std::fopen(path.c_str(), "rb");
        if (!fp) { std::cerr << "Cannot open " << path << "\n"; std::exit(1); }
        uint64_t hlen = 0;
        if (std::fread(&hlen, 8, 1, fp) != 1) { std::cerr << "Bad safetensors header\n"; std::exit(1); }
        std::string hdr(hlen, '\0');
        if (std::fread(&hdr[0], 1, hlen, fp) != hlen) { std::cerr << "Short header\n"; std::exit(1); }
        std::fclose(fp);
        data_base = 8 + hlen;

        // Parse top-level JSON entries `"key": {"dtype":"...", "shape":[...], "data_offsets":[o0,o1]}`
        size_t pos = 0;
        while (pos < hdr.size()) {
            size_t q1 = hdr.find('"', pos);
            if (q1 == std::string::npos) break;
            size_t q2 = hdr.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            std::string key = hdr.substr(q1 + 1, q2 - q1 - 1);
            size_t b1 = hdr.find('{', q2);
            if (b1 == std::string::npos) break;
            int depth = 1;
            size_t b2 = b1 + 1;
            while (b2 < hdr.size() && depth > 0) {
                if (hdr[b2] == '{') depth++;
                else if (hdr[b2] == '}') depth--;
                b2++;
            }
            std::string body = hdr.substr(b1, b2 - b1);
            pos = b2;
            if (key == "__metadata__") continue;

            Meta m;
            size_t dp = body.find("\"dtype\"");
            if (dp != std::string::npos) {
                size_t dq1 = body.find('"', dp + 7);
                size_t dq2 = body.find('"', dq1 + 1);
                m.dtype = body.substr(dq1 + 1, dq2 - dq1 - 1);
            }
            size_t sp = body.find("\"shape\"");
            if (sp != std::string::npos) {
                size_t sb1 = body.find('[', sp), sb2 = body.find(']', sb1);
                std::stringstream ss(body.substr(sb1 + 1, sb2 - sb1 - 1));
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) m.shape.push_back(std::stoll(tok));
                }
            }
            size_t op = body.find("\"data_offsets\"");
            if (op != std::string::npos) {
                size_t ob1 = body.find('[', op), cm = body.find(',', ob1), ob2 = body.find(']', cm);
                m.off0 = std::stoull(body.substr(ob1 + 1, cm - ob1 - 1));
                m.off1 = std::stoull(body.substr(cm + 1, ob2 - cm - 1));
            }
            tensors[key] = m;
        }
    }

    bool has(const std::string& k) const { return tensors.find(k) != tensors.end(); }

    const std::vector<int64_t>& shape_of(const std::string& k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { std::cerr << "Missing shape: " << k << "\n"; std::exit(1); }
        return it->second.shape;
    }

    std::vector<float> read_f32(const std::string& k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { std::cerr << "Missing tensor: " << k << "\n"; std::exit(1); }
        const auto& m = it->second;
        uint64_t nb = m.off1 - m.off0;
        FILE* fp = std::fopen(path.c_str(), "rb");
        std::fseek(fp, long(data_base + m.off0), SEEK_SET);
        if (m.dtype == "F32") {
            size_t n = nb / 4;
            std::vector<float> out(n);
            if (std::fread(out.data(), 4, n, fp) != n) std::exit(1);
            std::fclose(fp);
            return out;
        } else {
            size_t n = nb / 2;
            std::vector<uint16_t> raw(n);
            if (std::fread(raw.data(), 2, n, fp) != n) std::exit(1);
            std::fclose(fp);
            std::vector<float> out(n);
            bool is_bf16 = (m.dtype == "BF16");
            for (size_t i = 0; i < n; ++i) out[i] = is_bf16 ? bf16_to_f32(raw[i]) : fp16_to_f32(raw[i]);
            return out;
        }
    }

    std::vector<int64_t> read_i64(const std::string& k) const {
        auto it = tensors.find(k);
        if (it == tensors.end()) { std::cerr << "Missing i64: " << k << "\n"; std::exit(1); }
        size_t n = (it->second.off1 - it->second.off0) / 8;
        std::vector<int64_t> out(n);
        FILE* fp = std::fopen(path.c_str(), "rb");
        std::fseek(fp, long(data_base + it->second.off0), SEEK_SET);
        if (std::fread(out.data(), 8, n, fp) != n) std::exit(1);
        std::fclose(fp);
        return out;
    }
};

// Minimal ByteLevel BPE Tokenizer (`tokenizer.json`) for standalone C++ prompt chat!
struct MinimalBPETokenizer {
    std::unordered_map<std::string, int> vocab;
    std::vector<std::string> id_to_tok;
    std::unordered_map<std::string, int> merge_rank;
    std::string byte_to_unicode[256];
    std::unordered_map<std::string, uint8_t> unicode_to_byte;
    bool digit_split = false;

    static std::string codepoint_to_utf8(int cp) {
        std::string s;
        if (cp < 0x80) s.push_back(char(cp));
        else if (cp < 0x800) {
            s.push_back(char(0xC0 | (cp >> 6)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
        return s;
    }

    static std::string unescape_json_str(const std::string& raw) {
        std::string out;
        for (size_t i = 0; i < raw.size(); ++i) {
            if (raw[i] == '\\' && i + 1 < raw.size()) {
                char c = raw[++i];
                if (c == 'n') out.push_back('\n');
                else if (c == 'r') out.push_back('\r');
                else if (c == 't') out.push_back('\t');
                else if (c == '"' || c == '\\' || c == '/') out.push_back(c);
                else if (c == 'u' && i + 4 < raw.size()) {
                    int cp = std::stoi(raw.substr(i + 1, 4), nullptr, 16);
                    out += codepoint_to_utf8(cp);
                    i += 4;
                }
            } else out.push_back(raw[i]);
        }
        return out;
    }

    static size_t find_closing_quote(const std::string& s, size_t open_q) {
        size_t i = open_q + 1;
        while (i < s.size()) {
            if (s[i] == '\\') { i += 2; continue; }
            if (s[i] == '"') return i;
            i++;
        }
        return s.size();
    }

    void load(const std::string& tok_json_path) {
        // GPT-2 ByteLevel byte_to_unicode table
        std::vector<int> bs;
        for (int b = 33; b <= 126; ++b) bs.push_back(b);
        for (int b = 161; b <= 172; ++b) bs.push_back(b);
        for (int b = 174; b <= 255; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n++);
            }
        }
        for (size_t i = 0; i < 256; ++i) {
            byte_to_unicode[bs[i]] = codepoint_to_utf8(cs[i]);
            unicode_to_byte[byte_to_unicode[bs[i]]] = uint8_t(bs[i]);
        }

        std::ifstream f(tok_json_path);
        std::stringstream buf;
        buf << f.rdbuf();
        std::string js = buf.str();
        digit_split = (js.find("\"Digits\"") != std::string::npos);

        size_t mod_p = js.find("\"model\"");
        size_t vp = js.find("\"vocab\"", (mod_p != std::string::npos) ? mod_p : 0);
        size_t vb1 = js.find('{', vp);
        int depth = 1;
        size_t vb2 = vb1 + 1;
        while (vb2 < js.size() && depth > 0) {
            if (js[vb2] == '"') { vb2 = find_closing_quote(js, vb2) + 1; continue; }
            if (js[vb2] == '{') depth++;
            else if (js[vb2] == '}') depth--;
            vb2++;
        }
        std::string vbody = js.substr(vb1 + 1, vb2 - vb1 - 2);
        int max_id = 0;
        std::vector<std::pair<std::string, int>> entries;
        size_t p = 0;
        while (p < vbody.size()) {
            size_t q1 = vbody.find('"', p);
            if (q1 == std::string::npos) break;
            size_t q2 = find_closing_quote(vbody, q1);
            std::string k = unescape_json_str(vbody.substr(q1 + 1, q2 - q1 - 1));
            size_t col = vbody.find(':', q2 + 1);
            size_t cm = vbody.find(',', col + 1);
            if (cm == std::string::npos) cm = vbody.size();
            int id = std::stoi(vbody.substr(col + 1, cm - col - 1));
            max_id = std::max(max_id, id);
            entries.push_back({k, id});
            p = cm + 1;
        }
        id_to_tok.assign(max_id + 1, "");
        for (auto& e : entries) {
            vocab[e.first] = e.second;
            id_to_tok[e.second] = e.first;
        }

        size_t mp = js.find("\"merges\"", vb2);
        size_t mb1 = js.find('[', mp);
        int mdepth = 1;
        size_t mb2 = mb1 + 1;
        while (mb2 < js.size() && mdepth > 0) {
            if (js[mb2] == '"') { mb2 = find_closing_quote(js, mb2) + 1; continue; }
            if (js[mb2] == '[') mdepth++;
            else if (js[mb2] == ']') mdepth--;
            mb2++;
        }
        std::string mbody = js.substr(mb1 + 1, mb2 - mb1 - 2);
        int rank = 0;
        p = 0;
        while (p < mbody.size()) {
            size_t q1 = mbody.find('"', p);
            if (q1 == std::string::npos) break;
            size_t q2 = find_closing_quote(mbody, q1);
            std::string m1 = unescape_json_str(mbody.substr(q1 + 1, q2 - q1 - 1));
            size_t prev_non_ws = q1;
            while (prev_non_ws > 0 && std::isspace((unsigned char)mbody[prev_non_ws - 1])) prev_non_ws--;
            if (prev_non_ws > 0 && mbody[prev_non_ws - 1] == '[') {
                size_t q3 = mbody.find('"', q2 + 1);
                size_t q4 = find_closing_quote(mbody, q3);
                std::string m2 = unescape_json_str(mbody.substr(q3 + 1, q4 - q3 - 1));
                merge_rank[m1 + "\t" + m2] = rank++;
                p = mbody.find(']', q4 + 1) + 1;
            } else {
                size_t sp = m1.find(' ');
                if (sp != std::string::npos) merge_rank[m1.substr(0, sp) + "\t" + m1.substr(sp + 1)] = rank++;
                p = q2 + 1;
            }
        }
    }

    std::vector<int> encode_bpe_word(const std::string& raw_bytes) const {
        std::vector<std::string> syms;
        for (unsigned char b : raw_bytes) syms.push_back(byte_to_unicode[b]);
        while (syms.size() >= 2) {
            int best_r = 1e9, best_i = -1;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = merge_rank.find(syms[i] + "\t" + syms[i + 1]);
                if (it != merge_rank.end() && it->second < best_r) {
                    best_r = it->second;
                    best_i = int(i);
                }
            }
            if (best_i < 0) break;
            syms[best_i] = syms[best_i] + syms[best_i + 1];
            syms.erase(syms.begin() + best_i + 1);
        }
        std::vector<int> out;
        for (auto& s : syms) {
            auto it = vocab.find(s);
            if (it != vocab.end()) out.push_back(it->second);
        }
        return out;
    }

    static int decode_utf8_cp(const std::string& s, size_t pos, size_t& adv) {
        unsigned char c = s[pos];
        if (c < 0x80) { adv = 1; return c; }
        if ((c & 0xE0) == 0xC0 && pos + 1 < s.size()) { adv = 2; return ((c & 0x1F) << 6) | (s[pos + 1] & 0x3F); }
        if ((c & 0xF0) == 0xE0 && pos + 2 < s.size()) { adv = 3; return ((c & 0x0F) << 12) | ((s[pos + 1] & 0x3F) << 6) | (s[pos + 2] & 0x3F); }
        if ((c & 0xF8) == 0xF0 && pos + 3 < s.size()) { adv = 4; return ((c & 0x07) << 18) | ((s[pos + 1] & 0x3F) << 12) | ((s[pos + 2] & 0x3F) << 6) | (s[pos + 3] & 0x3F); }
        adv = 1; return c;
    }

    static bool is_unicode_letter_cp(int cp) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
        if (cp >= 0x00C0 && cp <= 0x02AF && cp != 0x00D7 && cp != 0x00F7) return true;
        if (cp >= 0x4E00 && cp <= 0x9FFF) return true; // CJK Unified Ideographs (excludes CJK/fullwidth punctuation U+3000..303F & U+FF00..FFEF!)
        if (cp >= 0x3400 && cp <= 0x4DBF) return true;
        return false;
    }

    std::vector<int> encode(const std::string& text) const {
        // GPT-2 ByteLevel regex + `Digits(individual_digits=True)` pre-tokenizer!
        std::vector<int> ids;
        size_t i = 0;
        while (i < text.size()) {
            size_t j = i;
            // English contractions: 's, 't, 'm, 'd, 're, 've, 'll
            if (text[j] == '\'' && j + 1 < text.size()) {
                char c1 = char(std::tolower((unsigned char)text[j + 1]));
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    auto sub = encode_bpe_word(text.substr(i, 2));
                    ids.insert(ids.end(), sub.begin(), sub.end());
                    i += 2; continue;
                }
                if (j + 2 < text.size()) {
                    char c2 = char(std::tolower((unsigned char)text[j + 2]));
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        auto sub = encode_bpe_word(text.substr(i, 3));
                        ids.insert(ids.end(), sub.begin(), sub.end());
                        i += 3; continue;
                    }
                }
            }
            if (digit_split && std::isdigit((unsigned char)text[j])) {
                j = i + 1;
            } else if (digit_split && text[j] == ' ' && j + 1 < text.size() && std::isdigit((unsigned char)text[j + 1])) {
                j = i + 1;
            } else {
                if (text[j] == ' ' && j + 1 < text.size() && text[j + 1] != ' ' && text[j + 1] != '\n') j++;
                size_t adv = 1;
                int cp = decode_utf8_cp(text, j, adv);
                if (is_unicode_letter_cp(cp)) {
                    j += adv;
                    while (j < text.size()) {
                        size_t a2 = 1;
                        int cp2 = decode_utf8_cp(text, j, a2);
                        if (!is_unicode_letter_cp(cp2)) break;
                        j += a2;
                    }
                } else if (cp < 128 && std::isdigit(cp)) {
                    if (digit_split) j++;
                    else while (j < text.size() && std::isdigit((unsigned char)text[j])) j++;
                } else {
                    j += adv;
                }
            }
            auto sub = encode_bpe_word(text.substr(i, j - i));
            ids.insert(ids.end(), sub.begin(), sub.end());
            i = j;
        }
        return ids;
    }

    std::string decode_token(int tid) const {
        if (tid < 0 || tid >= (int)id_to_tok.size()) return "";
        if (id_to_tok.size() > 20000) {
            if (tid == 5) return "<|walk_away|>";
            if (tid < 6) return "";
        } else {
            if (tid < 4) return "";
        }
        const std::string& s = id_to_tok[tid];
        std::string out;
        for (size_t i = 0; i < s.size();) {
            unsigned char c = s[i];
            size_t len = (c < 0x80) ? 1 : ((c < 0xE0) ? 2 : 3);
            std::string ch = s.substr(i, len);
            auto it = unicode_to_byte.find(ch);
            if (it != unicode_to_byte.end()) out.push_back(char(it->second));
            i += len;
        }
        return out;
    }
};

static void matvec_f32(const std::vector<float>& W, const float* b, const float* x, float* y, int R, int C) {
    #pragma omp parallel for schedule(static) if(R >= 512)
    for (int r = 0; r < R; ++r) {
        y[r] = dot_f32_simd(W.data() + (size_t)r * C, x, C) + (b ? b[r] : 0.0f);
    }
}

static void normalize_l2(float* x, int N, float eps = 1e-6f) {
    float sq = dot_f32_simd(x, x, N);
    float inv = 1.0f / std::sqrt(std::max(sq, eps * eps));
    for (int i = 0; i < N; ++i) x[i] *= inv;
}

static void rms_norm(const float* x, const float* w, float* y, int N, float eps = 1.1920929e-7f) {
    float sq = dot_f32_simd(x, x, N);
    float inv = 1.0f / std::sqrt(sq / float(N) + eps);
    for (int i = 0; i < N; ++i) y[i] = x[i] * inv * w[i];
}

struct DynamicLivingState {
    std::vector<float> h_hub;   // [M_hub * (2*D_hub + D_sym)]
    std::vector<float> c_int;   // [D_int]
    std::vector<float> B_endo;  // [K_endo * 64 * 64]
    std::vector<float> e_endo;  // [K_endo * 64]
    std::vector<float> u_prev;  // [D_emb]
    std::vector<float> u_prev2; // [D_emb]

    void init(int M_hub, int D_hub, int D_sym, int D_int, int K_endo, int D_emb) {
        h_hub.assign(M_hub * (2 * D_hub + D_sym), 0.0f);
        c_int.assign(D_int, 0.0f);
        B_endo.assign(K_endo * 4096, 0.0f);
        e_endo.assign(D_sym, 0.0f);
        u_prev.assign(D_emb, 0.0f);
        u_prev2.assign(D_emb, 0.0f);
    }
};

struct WeaveUniversalEngine {
    int V = 16384, D_emb = 352, K_endo = 12, D_sub = 64, D_sym = 768, D_int = 128;
    int M_hub = 70, D_hub = 128, H_hub = 4, P = 2048, W = 128, D_dist = 32, K_act = 8;
    int d = 96, d2 = 192, d_ff = 256, D_field = 512, max_ticks = 6;
    float p_scale = 4.0f, f_scale = 16.0f, theta = 3.2f, beta = 1.6f;

    std::vector<float> tok_emb, in_norm_w, kin_w;
    std::vector<float> hrq, hwq, hwg, hwgb, ahq, ifw, ifb, iiw, iib, iuw;
    std::vector<float> emb_norm, rec_norm, sym_ref_w, hub_w_kv, sk_norm, hub_ctx_w;
    std::vector<float> egw, egb, ebw, ebb, ahw, ahb, adq, amw, amb, ge_vec, dec_vec;
    std::vector<float> bgl_w, l0_w, l0_b, bg_high_t, ca_t, al_ctrl_w;
    std::vector<float> hag_w, hag_b, pr_w, cs0_w, cs0_b, cs2_w, cs2_b, dr_w, dr_b, ch_halt_w, ch_halt_b;
    std::vector<float> ptr_l0_w, ptr_l0_b, d2f_w, fnorm_w;
    std::vector<float> norm_w, mlp_norm_w, edge_w_t, edge_b, gru_b, w_scaled, rbias, vocab_comb;
    std::vector<int64_t> in_nbrs, ter_id0, ter_id1, ter_id2;

    QuantMat bg_high_q, gru_q, mgu_q, mdn_q, vocab_q;

    double state_kb() const {
        double hub_b = double(M_hub) * (2 * D_hub + D_sym) * 2.0;
        double int_b = double(D_int) * 4.0;
        double endo_b = double(K_endo) * (4096 + 64) * 4.0;
        return (hub_b + int_b + endo_b) / 1024.0;
    }

    void load(const SafetensorReader& sr) {
        auto sym_sh = sr.shape_of("weave.sym_embryo");
        V = int(sym_sh[0]);
        D_sym = int(sym_sh[1]);
        K_endo = int(sr.shape_of("weave.endo_g_key.weight")[0]);
        D_sub = D_sym / K_endo;
        D_emb = int(sr.shape_of("weave.tok_emb.weight")[1]);
        M_hub = int(sr.shape_of("weave.hub_slot_keys")[0]);
        D_hub = int(sr.shape_of("weave.hub_k_proj.weight")[0]);
        P = int(sr.shape_of("weave.norm_w")[0]);
        d = int(sr.shape_of("weave.norm_w")[1]);
        d2 = 2 * d;
        d_ff = int(sr.shape_of("weave.mlp_down")[1]);
        D_dist = int(sr.shape_of("weave.district_router.weight")[0]);
        K_act = D_dist / 4;
        W = int(sr.shape_of("weave.l0_in.weight")[0]) / d;
        D_field = int(sr.shape_of("weave.receptor_coords")[1]);

        tok_emb = sr.read_f32("weave.tok_emb.weight");
        in_norm_w = sr.read_f32("weave.in_norm.weight");
        kin_w = sr.read_f32("weave.local_kinematics.weight");
        hrq = sr.read_f32("weave.hub_read_q.weight");
        hwq = sr.read_f32("weave.hub_write_q.weight");
        hwg = sr.read_f32("weave.hub_write_gate.weight");
        hwgb = sr.read_f32("weave.hub_write_gate.bias");
        ahq = sr.read_f32("weave.anchor_hub_q.weight");
        ifw = sr.read_f32("weave.int_forget.weight");
        ifb = sr.read_f32("weave.int_forget.bias");
        iiw = sr.read_f32("weave.int_input_g.weight");
        iib = sr.read_f32("weave.int_input_g.bias");
        iuw = sr.read_f32("weave.int_u.weight");

        emb_norm = sr.read_f32("weave.sym_embryo");
        float inv_sqrt_k = 1.0f / std::sqrt(float(K_endo));
        for (int v = 0; v < V; ++v) {
            for (int k = 0; k < K_endo; ++k) {
                float* sub = emb_norm.data() + (size_t)v * D_sym + k * D_sub;
                normalize_l2(sub, D_sub, 1e-6f);
                for (int j = 0; j < D_sub; ++j) sub[j] *= inv_sqrt_k;
            }
        }
        rec_norm = sr.read_f32("weave.receptor_coords");
        for (int v = 0; v < V; ++v) normalize_l2(rec_norm.data() + (size_t)v * D_field, D_field, 1e-6f);
        sym_ref_w = sr.read_f32("weave.sym_refine.weight");

        int wv_in = D_emb + D_sym;
        auto hkp = sr.read_f32("weave.hub_k_proj.weight");
        auto hvp = sr.read_f32("weave.hub_v_proj.weight");
        auto hwv = sr.read_f32("weave.hub_write_v.weight"); // [D_hub, D_emb + D_sym]
        std::vector<float> kv_cat(2 * D_hub * D_hub);
        std::copy(hkp.begin(), hkp.end(), kv_cat.begin());
        std::copy(hvp.begin(), hvp.end(), kv_cat.begin() + D_hub * D_hub);
        hub_w_kv.assign(2 * D_hub * wv_in, 0.0f);
        for (int r = 0; r < 2 * D_hub; ++r)
            for (int c = 0; c < wv_in; ++c) {
                float s = 0.0f;
                for (int k = 0; k < D_hub; ++k) s += kv_cat[r * D_hub + k] * hwv[k * wv_in + c];
                hub_w_kv[r * wv_in + c] = s;
            }
        sk_norm = sr.read_f32("weave.hub_slot_keys");
        for (int m = 0; m < M_hub; ++m) normalize_l2(sk_norm.data() + m * D_emb, D_emb, 1e-6f);
        hub_ctx_w = sr.read_f32("weave.hub_to_ctx.weight");

        egw = sr.read_f32("weave.endo_g_key.weight"); egb = sr.read_f32("weave.endo_g_key.bias");
        ebw = sr.read_f32("weave.endo_beta.weight");  ebb = sr.read_f32("weave.endo_beta.bias");
        ahw = sr.read_f32("weave.anchor_head_w.weight"); ahb = sr.read_f32("weave.anchor_head_w.bias");
        adq = sr.read_f32("weave.anchor_direct_q.weight");
        amw = sr.read_f32("weave.anchor_mix.weight"); amb = sr.read_f32("weave.anchor_mix.bias");

        auto ge_l = sr.read_f32("weave.endo_gamma_e_logits");
        ge_vec.resize(D_sym);
        for (int i = 0; i < D_sym; ++i) ge_vec[i] = sigmoid_f(ge_l[i]);
        auto dec_l = sr.read_f32("weave.endo_decay_k_logits");
        dec_vec.resize(K_endo);
        for (int i = 0; i < K_endo; ++i) dec_vec[i] = 0.03f * sigmoid_f(dec_l[i]);

        bgl_w = sr.read_f32("weave.bg_low.weight");
        l0_w = sr.read_f32("weave.l0_in.weight");
        l0_b = sr.has("weave.l0_in.bias") ? sr.read_f32("weave.l0_in.bias") : std::vector<float>(W * d, 0.0f);

        auto bgh = sr.read_f32("weave.bg_high"); // [64, P*d]
        bg_high_t.resize((size_t)P * d * 64);
        for (int r = 0; r < 64; ++r)
            for (int c = 0; c < P * d; ++c) bg_high_t[(size_t)c * 64 + r] = bgh[(size_t)r * (P * d) + c];

        auto ca_raw = sr.read_f32("weave.col_align"); // [P, 96, 16]
        ca_t.resize((size_t)P * 16 * d);
        for (int p = 0; p < P; ++p)
            for (int j = 0; j < d; ++j)
                for (int c = 0; c < 16; ++c) ca_t[((size_t)p * 16 + c) * d + j] = ca_raw[((size_t)p * d + j) * 16 + c];

        al_ctrl_w = sr.read_f32("weave.aligned_ctrl_proj.weight");
        hag_w = sr.read_f32("weave.hop_advance_gate.weight"); hag_b = sr.read_f32("weave.hop_advance_gate.bias");
        pr_w = sr.read_f32("weave.ptr_residual.weight");
        cs0_w = sr.read_f32("weave.charge_step.0.weight"); cs0_b = sr.read_f32("weave.charge_step.0.bias");
        cs2_w = sr.read_f32("weave.charge_step.2.weight"); cs2_b = sr.read_f32("weave.charge_step.2.bias");
        dr_w = sr.read_f32("weave.district_router.weight"); dr_b = sr.read_f32("weave.district_router.bias");
        ch_halt_w = sr.read_f32("weave.charge_halt_proj.weight"); ch_halt_b = sr.read_f32("weave.charge_halt_proj.bias");
        ptr_l0_w = sr.read_f32("weave.ptr_to_l0.weight");
        ptr_l0_b = sr.has("weave.ptr_to_l0.bias") ? sr.read_f32("weave.ptr_to_l0.bias") : std::vector<float>(W * d, 0.0f);
        d2f_w = sr.read_f32("weave.dist_to_field.weight");
        fnorm_w = sr.read_f32("weave.field_norm.weight");

        p_scale = std::max(0.5f, std::min(16.0f, sr.read_f32("weave.endo_ptr_scale")[0]));
        float f_max = std::max(24.0f, 24.0f * std::sqrt(float(D_field) / 128.0f));
        f_scale = std::max(1.0f, std::min(f_max, sr.read_f32("weave.field_scale")[0]));
        float v_gain = std::max(0.5f, std::min(15.0f, sr.read_f32("weave.voltage_gain")[0]));
        theta = std::max(0.15f, std::min(6.0f, sr.read_f32("weave.fire_theta")[0]));
        beta = std::max(0.4f, std::min(8.0f, sr.read_f32("weave.fire_beta")[0]));

        in_nbrs = sr.read_i64("weave.in_nbrs");
        norm_w = sr.read_f32("weave.norm_w");
        mlp_norm_w = sr.read_f32("weave.mlp_norm_w");
        auto ew_raw = sr.read_f32("weave.edge_router_w");
        edge_w_t.resize((size_t)P * 3 * d);
        for (int p = 0; p < P; ++p)
            for (int j = 0; j < d; ++j)
                for (int e = 0; e < 3; ++e) edge_w_t[((size_t)p * 3 + e) * d + j] = ew_raw[((size_t)p * d + j) * 3 + e];
        edge_b = sr.read_f32("weave.edge_router_b");
        gru_b = sr.read_f32("weave.gru_b");

        auto gw_raw = sr.read_f32("weave.gru_w");
        std::vector<float> gru_w_t(gw_raw.size());
        for (int p = 0; p < P; ++p)
            for (int i = 0; i < d2; ++i)
                for (int o = 0; o < d2; ++o) gru_w_t[(size_t)p * d2 * d2 + o * d2 + i] = gw_raw[(size_t)p * d2 * d2 + i * d2 + o];

        auto gu_raw = sr.read_f32("weave.mlp_gu");
        std::vector<float> mgu_t(gu_raw.size());
        for (int p = 0; p < P; ++p)
            for (int i = 0; i < d; ++i)
                for (int o = 0; o < 2 * d_ff; ++o) mgu_t[(size_t)p * 2 * d_ff * d + o * d + i] = gu_raw[(size_t)p * d * 2 * d_ff + i * 2 * d_ff + o];

        auto dn_raw = sr.read_f32("weave.mlp_down");
        std::vector<float> mdn_t(dn_raw.size());
        for (int p = 0; p < P; ++p)
            for (int i = 0; i < d_ff; ++i)
                for (int o = 0; o < d; ++o) mdn_t[(size_t)p * d * d_ff + o * d_ff + i] = dn_raw[(size_t)p * d_ff * d + i * d + o];

        auto load_flat_ter = [&](const std::string& tname) {
            auto sh = sr.shape_of(tname);
            auto raw = sr.read_i64(tname);
            if (sh.size() == 2 && sh[1] == 2) {
                std::vector<int64_t> fl(V);
                for (int v = 0; v < V; ++v) fl[v] = raw[2 * v] * d + raw[2 * v + 1];
                return fl;
            }
            return raw;
        };
        ter_id0 = load_flat_ter("weave.ter_id0");
        ter_id1 = load_flat_ter("weave.ter_id1");
        ter_id2 = load_flat_ter("weave.ter_id2");
        w_scaled = sr.read_f32("weave.territory_syn_w");
        for (float& x : w_scaled) x *= v_gain;
        rbias = sr.read_f32("weave.resting_bias");

        int v_dim = D_field + D_sym;
        vocab_comb.resize((size_t)V * v_dim);
        for (int v = 0; v < V; ++v) {
            std::memcpy(vocab_comb.data() + (size_t)v * v_dim, rec_norm.data() + (size_t)v * D_field, D_field * sizeof(float));
            std::memcpy(vocab_comb.data() + (size_t)v * v_dim + D_field, emb_norm.data() + (size_t)v * D_sym, D_sym * sizeof(float));
        }

        bg_high_q.init_from_f32(bg_high_t, P * d, 64);
        gru_q.init_from_f32(gru_w_t, P * d2, d2);
        mgu_q.init_from_f32(mgu_t, P * 2 * d_ff, d);
        mdn_q.init_from_f32(mdn_t, P * d, d_ff);
        vocab_q.init_from_f32(vocab_comb, V, v_dim);
    }

    int step_token(int tid, DynamicLivingState& st, float& out_exp_ticks, int& out_phys_steps, std::vector<float>* logits_out = nullptr) const {
        const float* xr = tok_emb.data() + (size_t)tid * D_emb;
        std::vector<float> uc(D_emb), kin_in(3 * D_emb), xi(D_emb);
        rms_norm(xr, in_norm_w.data(), uc.data(), D_emb);
        for (int i = 0; i < D_emb; ++i) {
            kin_in[i] = uc[i];
            kin_in[D_emb + i] = uc[i] - st.u_prev[i];
            kin_in[2 * D_emb + i] = st.u_prev[i] - st.u_prev2[i];
        }
        for (int r = 0; r < D_emb; ++r)
            xi[r] = xr[r] + 0.35f * dot_f32_simd(kin_w.data() + (size_t)r * 3 * D_emb, kin_in.data(), 3 * D_emb);

        int Dh = D_hub / H_hub;
        float h_scale = 1.0f / std::sqrt(float(Dh));
        int hub_stride = 2 * D_hub + D_sym;

        std::vector<float> qr(D_hub), wq(D_emb), qa(D_hub);
        matvec_f32(hrq, nullptr, xi.data(), qr.data(), D_hub, D_emb);
        matvec_f32(hwq, nullptr, xi.data(), wq.data(), D_emb, D_emb);
        normalize_l2(wq.data(), D_emb, 1e-6f);
        float wg = sigmoid_f(dot_f32_simd(hwg.data(), xi.data(), D_emb) + hwgb[0]);
        matvec_f32(ahq, nullptr, xi.data(), qa.data(), D_hub, D_emb);

        for (int i = 0; i < D_int; ++i) {
            float fg = sigmoid_f(dot_f32_simd(ifw.data() + i * D_emb, xi.data(), D_emb) + ifb[i]);
            float ig = sigmoid_f(dot_f32_simd(iiw.data() + i * D_emb, xi.data(), D_emb) + iib[i]);
            float ug = std::tanh(dot_f32_simd(iuw.data() + i * D_emb, xi.data(), D_emb));
            st.c_int[i] = fg * st.c_int[i] + ig * ug;
        }

        std::vector<float> ss(D_sym), st_sym(D_sym);
        float inv_sqrt_k = 1.0f / std::sqrt(float(K_endo));
        for (int r = 0; r < D_sym; ++r)
            ss[r] = emb_norm[(size_t)tid * D_sym + r] + 0.20f * dot_f32_simd(sym_ref_w.data() + (size_t)r * D_emb, xr, D_emb);
        for (int k = 0; k < K_endo; ++k) {
            normalize_l2(ss.data() + k * D_sub, D_sub, 1e-6f);
            for (int j = 0; j < D_sub; ++j) st_sym[k * D_sub + j] = ss[k * D_sub + j] * inv_sqrt_k;
        }

        // Strict `< t` hub readout
        std::vector<float> hr(D_hub, 0.0f);
        for (int h = 0; h < H_hub; ++h) {
            std::vector<float> att(M_hub);
            float mx = -1e30f;
            for (int m = 0; m < M_hub; ++m) {
                att[m] = dot_f32_simd(qr.data() + h * Dh, st.h_hub.data() + m * hub_stride + h * Dh, Dh) * h_scale;
                mx = std::max(mx, att[m]);
            }
            float sm = 0.0f;
            for (int m = 0; m < M_hub; ++m) { att[m] = std::exp(att[m] - mx); sm += att[m]; }
            for (int m = 0; m < M_hub; ++m) {
                float a = att[m] / sm;
                const float* vp = st.h_hub.data() + m * hub_stride + D_hub + h * Dh;
                for (int j = 0; j < Dh; ++j) hr[h * Dh + j] += a * vp[j];
            }
        }

        // Convex hub slot write
        std::vector<float> wslot(M_hub);
        float wmx = -1e30f;
        for (int m = 0; m < M_hub; ++m) {
            wslot[m] = dot_f32_simd(wq.data(), sk_norm.data() + m * D_emb, D_emb) * 6.0f;
            wmx = std::max(wmx, wslot[m]);
        }
        float wsm = 0.0f;
        for (int m = 0; m < M_hub; ++m) { wslot[m] = std::exp(wslot[m] - wmx); wsm += wslot[m]; }
        std::vector<float> kv_in(D_emb + D_sym), kv_new(2 * D_hub);
        std::memcpy(kv_in.data(), xr, D_emb * sizeof(float));
        std::memcpy(kv_in.data() + D_emb, st_sym.data(), D_sym * sizeof(float));
        matvec_f32(hub_w_kv, nullptr, kv_in.data(), kv_new.data(), 2 * D_hub, D_emb + D_sym);

        for (int m = 0; m < M_hub; ++m) {
            float al = std::min(1.0f - 1e-6f, std::max(0.0f, wg * wslot[m] / wsm));
            float oma = 1.0f - al;
            float* row = st.h_hub.data() + m * hub_stride;
            for (int j = 0; j < 2 * D_hub; ++j) row[j] = oma * row[j] + al * kv_new[j];
            for (int j = 0; j < D_sym; ++j) row[2 * D_hub + j] = oma * row[2 * D_hub + j] + al * st_sym[j];
        }

        // Inclusive `<= t` symbol anchor
        std::vector<float> sh(H_hub * D_sym, 0.0f);
        for (int h = 0; h < H_hub; ++h) {
            std::vector<float> att(M_hub);
            float mx = -1e30f;
            for (int m = 0; m < M_hub; ++m) {
                att[m] = dot_f32_simd(qa.data() + h * Dh, st.h_hub.data() + m * hub_stride + h * Dh, Dh) * h_scale;
                mx = std::max(mx, att[m]);
            }
            float sm = 0.0f;
            for (int m = 0; m < M_hub; ++m) { att[m] = std::exp(att[m] - mx); sm += att[m]; }
            for (int m = 0; m < M_hub; ++m) {
                float a = att[m] / sm;
                const float* sp = st.h_hub.data() + m * hub_stride + 2 * D_hub;
                for (int j = 0; j < D_sym; ++j) sh[h * D_sym + j] += a * sp[j];
            }
        }

        std::vector<float> xc(D_emb);
        for (int r = 0; r < D_emb; ++r) xc[r] = xi[r] + 0.5f * dot_f32_simd(hub_ctx_w.data() + r * D_hub, hr.data(), D_hub);

        // `K_endo x 64 x 64` Multi-Timescale Endomorphic Delta Update
        #pragma omp parallel for schedule(static) if(K_endo >= 8)
        for (int k = 0; k < K_endo; ++k) {
            float gk = sigmoid_f(dot_f32_simd(egw.data() + k * D_emb, xc.data(), D_emb) + egb[k]);
            float bt = 1.15f * sigmoid_f(dot_f32_simd(ebw.data() + k * D_emb, xc.data(), D_emb) + ebb[k]);
            float* ek = st.e_endo.data() + k * D_sub;
            float* Bk = st.B_endo.data() + k * 4096;
            const float* sk = ss.data() + k * D_sub;
            float el = std::sqrt(dot_f32_simd(ek, ek, D_sub));
            float bt_eff = (el > 1e-4f) ? bt : 0.0f;
            float inv_el = 1.0f / std::max(el, 1e-5f);
            float en[64];
            for (int j = 0; j < D_sub; ++j) en[j] = ek[j] * inv_el;
            float gb = std::max(0.92f, std::min(1.0f, 1.0f - dec_vec[k] * bt));
            for (int r = 0; r < D_sub; ++r) {
                float* row = Bk + r * D_sub;
                float ps = 0.0f;
                for (int c = 0; c < D_sub; ++c) { row[c] *= gb; ps += row[c] * en[c]; }
                float err = (sk[r] - ps) * bt_eff;
                for (int c = 0; c < D_sub; ++c) row[c] += err * en[c];
            }
            for (int j = 0; j < D_sub; ++j) ek[j] = (1.0f - gk) * (ge_vec[k * D_sub + j] * ek[j]) + gk * sk[j];
        }

        std::vector<float> ef = st.e_endo;
        normalize_l2(ef.data(), D_sym, 1e-5f);

        float hw[4], hw_mx = -1e30f, hw_sm = 0.0f;
        for (int h = 0; h < H_hub; ++h) { hw[h] = dot_f32_simd(ahw.data() + h * D_emb, xc.data(), D_emb) + ahb[h]; hw_mx = std::max(hw_mx, hw[h]); }
        for (int h = 0; h < H_hub; ++h) { hw[h] = std::exp(hw[h] - hw_mx); hw_sm += hw[h]; }
        for (int h = 0; h < H_hub; ++h) hw[h] /= hw_sm;

        std::vector<float> sdir(D_sym);
        matvec_f32(adq, nullptr, xc.data(), sdir.data(), D_sym, D_emb);
        normalize_l2(sdir.data(), D_sym, 1e-5f);

        float am[3], am_mx = -1e30f, am_sm = 0.0f;
        for (int i = 0; i < 3; ++i) { am[i] = dot_f32_simd(amw.data() + i * D_emb, xc.data(), D_emb) + amb[i]; am_mx = std::max(am_mx, am[i]); }
        for (int i = 0; i < 3; ++i) { am[i] = std::exp(am[i] - am_mx); am_sm += am[i]; }
        for (int i = 0; i < 3; ++i) am[i] /= am_sm;

        std::vector<float> p_sub(D_sym);
        for (int j = 0; j < D_sym; ++j) {
            float sfh = 0.0f;
            for (int h = 0; h < H_hub; ++h) sfh += hw[h] * sh[h * D_sym + j];
            p_sub[j] = am[0] * sfh + am[1] * ef[j] + am[2] * sdir[j];
        }
        normalize_l2(p_sub.data(), D_sym, 1e-5f);

        // Cortical Priming + Multi-Tick Intrinsic Dominance-Gap Reverberation!
        int ctx_dim = D_emb + D_int;
        std::vector<float> ctx(ctx_dim), z_bg(64), h_l0(W * d), h_buf(P * d), hn_buf(P * d), dist_feat(D_dist * 16);
        std::memcpy(ctx.data(), xc.data(), D_emb * sizeof(float));
        std::memcpy(ctx.data() + D_emb, st.c_int.data(), D_int * sizeof(float));
        matvec_f32(bgl_w, nullptr, ctx.data(), z_bg.data(), 64, ctx_dim);
        matvec_f32(l0_w, l0_b.data(), ctx.data(), h_l0.data(), W * d, ctx_dim);

        int8_t zq[64]; float z_sc = 1.0f;
        quantize_f32_to_i8(z_bg.data(), zq, z_sc, 64);

        #pragma omp parallel for schedule(static)
        for (int p = 0; p < P; ++p) {
            float* hp = h_buf.data() + p * d;
            float* hnp = hn_buf.data() + p * d;
            float sq = 0.0f;
            for (int j = 0; j < d; ++j) {
                int r = p * d + j;
                float v = float(dot_i8_simd(bg_high_q.q.data() + (size_t)r * 64, zq, 64)) * (z_sc * bg_high_q.sc[r]);
                if (p < W) v += h_l0[r];
                hp[j] = v;
                sq += v * v;
            }
            float inv_r = 1.0f / std::sqrt(sq / float(d) + 0.05f);
            for (int j = 0; j < d; ++j) hnp[j] = hp[j] * inv_r * norm_w[p * d + j];
        }

        int P_d = P / D_dist;
        int P_act = K_act * P_d;
        std::vector<float> z_sub = st.c_int;
        std::vector<float> volt_acc(V, 0.0f), v_tick(V, 0.0f);
        float rem_p = 1.0f, exp_ticks = 0.0f;
        int phys_steps = 0;
        int ctrl_dim = d + ctx_dim + D_sym + D_int;
        int v_dim = D_field + D_sym;

        for (int tick = 0; tick < max_ticks; ++tick) {
            phys_steps++;
            #pragma omp parallel for schedule(static)
            for (int di = 0; di < D_dist; ++di) {
                float acc16[16] = {0.0f};
                for (int s = 0; s < P_d; ++s) {
                    int p = di * P_d + s;
                    const float* hp = h_buf.data() + p * d;
                    const float* cap = ca_t.data() + (size_t)p * 16 * d;
                    for (int c = 0; c < 16; ++c) acc16[c] += dot_f32_simd(cap + c * d, hp, d);
                }
                for (int c = 0; c < 16; ++c) dist_feat[di * 16 + c] = acc16[c] / float(P_d);
            }

            std::vector<float> h_ctrl(d), ctrl(ctrl_dim);
            matvec_f32(al_ctrl_w, nullptr, dist_feat.data(), h_ctrl.data(), d, D_dist * 16);
            std::memcpy(ctrl.data(), h_ctrl.data(), d * sizeof(float));
            std::memcpy(ctrl.data() + d, ctx.data(), ctx_dim * sizeof(float));
            std::memcpy(ctrl.data() + d + ctx_dim, p_sub.data(), D_sym * sizeof(float));
            std::memcpy(ctrl.data() + d + ctx_dim + D_sym, z_sub.data(), D_int * sizeof(float));

            std::vector<float> rh(D_sym), p_res(D_sym), r_scores(D_dist);
            for (int k = 0; k < K_endo; ++k)
                for (int r = 0; r < D_sub; ++r)
                    rh[k * D_sub + r] = dot_f32_simd(st.B_endo.data() + k * 4096 + r * D_sub, p_sub.data() + k * D_sub, D_sub);
            float rhn = std::sqrt(dot_f32_simd(rh.data(), rh.data(), D_sym));
            float g_adv = sigmoid_f(dot_f32_simd(hag_w.data(), ctrl.data(), ctrl_dim) + hag_b[0]);
            matvec_f32(pr_w, nullptr, ctrl.data(), p_res.data(), D_sym, ctrl_dim);
            for (int j = 0; j < D_sym; ++j) {
                float ph = (rhn > 1e-4f) ? (rh[j] / std::max(rhn, 1e-5f)) : p_sub[j];
                p_sub[j] = (1.0f - g_adv) * p_sub[j] + g_adv * ph + 0.15f * p_res[j];
            }
            normalize_l2(p_sub.data(), D_sym, 1e-5f);

            float cs_mid[128];
            for (int i = 0; i < D_int; ++i) cs_mid[i] = silu_f(dot_f32_simd(cs0_w.data() + i * ctrl_dim, ctrl.data(), ctrl_dim) + cs0_b[i]);
            for (int i = 0; i < D_int; ++i) z_sub[i] -= (dot_f32_simd(cs2_w.data() + i * D_int, cs_mid, D_int) + cs2_b[i]);
            matvec_f32(dr_w, dr_b.data(), ctrl.data(), r_scores.data(), D_dist, ctrl_dim);

            std::vector<float> pz(D_sym + D_int), l0_re(W * d);
            std::memcpy(pz.data(), p_sub.data(), D_sym * sizeof(float));
            std::memcpy(pz.data() + D_sym, z_sub.data(), D_int * sizeof(float));
            matvec_f32(ptr_l0_w, ptr_l0_b.data(), pz.data(), l0_re.data(), W * d, D_sym + D_int);
            for (int r = 0; r < W * d; ++r) h_buf[r] += l0_re[r];
            #pragma omp parallel for schedule(static)
            for (int p = 0; p < W; ++p) {
                float sq = dot_f32_simd(h_buf.data() + p * d, h_buf.data() + p * d, d);
                float inv_r = 1.0f / std::sqrt(sq / float(d) + 0.05f);
                for (int j = 0; j < d; ++j) hn_buf[p * d + j] = h_buf[p * d + j] * inv_r * norm_w[p * d + j];
            }

            std::vector<int> idx_d(D_dist);
            for (int i = 0; i < D_dist; ++i) idx_d[i] = i;
            std::partial_sort(idx_d.begin(), idx_d.begin() + K_act, idx_d.end(), [&](int a, int b) {
                return (r_scores[a] != r_scores[b]) ? (r_scores[a] > r_scores[b]) : (a < b);
            });
            std::vector<int> act_cols(P_act);
            std::vector<float> act_gates(P_act);
            for (int k = 0; k < K_act; ++k) {
                int di = idx_d[k];
                float g = sigmoid_f(r_scores[di]);
                for (int s = 0; s < P_d; ++s) { act_cols[k * P_d + s] = di * P_d + s; act_gates[k * P_d + s] = g; }
            }

            #pragma omp parallel for schedule(static)
            for (int idx = 0; idx < P_act; ++idx) {
                int p = act_cols[idx];
                float gate = act_gates[idx];
                float* hp = h_buf.data() + p * d;
                const float* hnp = hn_buf.data() + p * d;
                const float* ewp = edge_w_t.data() + (size_t)p * 3 * d;
                float r0 = dot_f32_simd(ewp, hnp, d) + edge_b[p * 3];
                float r1 = dot_f32_simd(ewp + d, hnp, d) + edge_b[p * 3 + 1];
                float r2 = dot_f32_simd(ewp + 2 * d, hnp, d) + edge_b[p * 3 + 2];
                float rmx = std::max({r0, r1, r2});
                float e0 = std::exp(r0 - rmx), e1 = std::exp(r1 - rmx), e2 = std::exp(r2 - rmx);
                float inv_e = 1.0f / (e0 + e1 + e2);
                e0 *= inv_e; e1 *= inv_e; e2 *= inv_e;

                const float* nb0 = hn_buf.data() + in_nbrs[p * 3] * d;
                const float* nb1 = hn_buf.data() + in_nbrs[p * 3 + 1] * d;
                const float* nb2 = hn_buf.data() + in_nbrs[p * 3 + 2] * d;
                float cat_f[512];
                for (int j = 0; j < d; ++j) {
                    cat_f[j] = hnp[j];
                    cat_f[d + j] = e0 * nb0[j] + e1 * nb1[j] + e2 * nb2[j];
                }
                int8_t cat_q[512]; float cat_sc = 1.0f;
                quantize_f32_to_i8(cat_f, cat_q, cat_sc, d2);
                const int8_t* gwp = gru_q.q.data() + (size_t)p * d2 * d2;
                const float* gsp = gru_q.sc.data() + (size_t)p * d2;
                const float* gbp = gru_b.data() + (size_t)p * d2;
                float hsq = 0.0f;
                for (int o = 0; o < d; ++o) {
                    float zg = sigmoid_f(float(dot_i8_simd(gwp + o * d2, cat_q, d2)) * (cat_sc * gsp[o]) + gbp[o]);
                    float cg = std::tanh(float(dot_i8_simd(gwp + (d + o) * d2, cat_q, d2)) * (cat_sc * gsp[d + o]) + gbp[d + o]);
                    hp[o] += gate * (zg * (cg - hp[o]));
                    hsq += hp[o] * hp[o];
                }
                float inv_m = 1.0f / std::sqrt(hsq / float(d) + 0.05f);
                float hmn_f[256];
                for (int j = 0; j < d; ++j) hmn_f[j] = hp[j] * inv_m * mlp_norm_w[p * d + j];
                int8_t hmn_q[256]; float hmn_sc = 1.0f;
                quantize_f32_to_i8(hmn_f, hmn_q, hmn_sc, d);

                const int8_t* gup = mgu_q.q.data() + (size_t)p * 2 * d_ff * d;
                const float* gusp = mgu_q.sc.data() + (size_t)p * 2 * d_ff;
                std::vector<float> act_f(d_ff);
                for (int j = 0; j < d_ff; ++j) {
                    float gv = float(dot_i8_simd(gup + j * d, hmn_q, d)) * (hmn_sc * gusp[j]);
                    float uv = float(dot_i8_simd(gup + (d_ff + j) * d, hmn_q, d)) * (hmn_sc * gusp[d_ff + j]);
                    act_f[j] = silu_f(gv) * uv;
                }
                std::vector<int8_t> act_q(d_ff); float act_sc = 1.0f;
                quantize_f32_to_i8(act_f.data(), act_q.data(), act_sc, d_ff);
                const int8_t* dnp = mdn_q.q.data() + (size_t)p * d * d_ff;
                const float* dnsp = mdn_q.sc.data() + (size_t)p * d;
                for (int o = 0; o < d; ++o)
                    hp[o] += gate * (float(dot_i8_simd(dnp + o * d_ff, act_q.data(), d_ff)) * (act_sc * dnsp[o]));
            }

            #pragma omp parallel for schedule(static)
            for (int idx = 0; idx < P_act; ++idx) {
                int p = act_cols[idx];
                float sq = dot_f32_simd(h_buf.data() + p * d, h_buf.data() + p * d, d);
                float inv_r = 1.0f / std::sqrt(sq / float(d) + 0.05f);
                for (int j = 0; j < d; ++j) hn_buf[p * d + j] = h_buf[p * d + j] * inv_r * norm_w[p * d + j];
            }

            #pragma omp parallel for schedule(static)
            for (int di = 0; di < D_dist; ++di) {
                float acc16[16] = {0.0f};
                for (int s = 0; s < P_d; ++s) {
                    int p = di * P_d + s;
                    const float* hnp = hn_buf.data() + p * d;
                    const float* cap = ca_t.data() + (size_t)p * 16 * d;
                    for (int c = 0; c < 16; ++c) acc16[c] += dot_f32_simd(cap + c * d, hnp, d);
                }
                for (int c = 0; c < 16; ++c) dist_feat[di * 16 + c] = acc16[c] / float(P_d);
            }

            int fld_in_dim = D_dist * 16 + D_emb + D_hub;
            std::vector<float> fld_in(fld_in_dim), fld_raw(D_field), s_field(D_field);
            std::memcpy(fld_in.data(), dist_feat.data(), D_dist * 16 * sizeof(float));
            std::memcpy(fld_in.data() + D_dist * 16, xc.data(), D_emb * sizeof(float));
            std::memcpy(fld_in.data() + D_dist * 16 + D_emb, hr.data(), D_hub * sizeof(float));
            matvec_f32(d2f_w, nullptr, fld_in.data(), fld_raw.data(), D_field, fld_in_dim);
            rms_norm(fld_raw.data(), fnorm_w.data(), s_field.data(), D_field);
            normalize_l2(s_field.data(), D_field, 1e-6f);

            std::vector<float> q_comb(v_dim);
            for (int i = 0; i < D_field; ++i) q_comb[i] = s_field[i] * f_scale;
            for (int i = 0; i < D_sym; ++i) q_comb[D_field + i] = p_sub[i] * p_scale;

            #pragma omp parallel for schedule(static)
            for (int v = 0; v < V; ++v) {
                float v_ter = hn_buf[ter_id0[v]] * w_scaled[v * 3] +
                              hn_buf[ter_id1[v]] * w_scaled[v * 3 + 1] +
                              hn_buf[ter_id2[v]] * w_scaled[v * 3 + 2];
                float v_rf = dot_f32_simd(vocab_comb.data() + (size_t)v * v_dim, q_comb.data(), v_dim);
                v_tick[v] = v_ter + v_rf + rbias[v];
            }

            float top1 = -1e30f, top2 = -1e30f;
            for (int v = 0; v < V; ++v) {
                if (v_tick[v] > top1) { top2 = top1; top1 = v_tick[v]; }
                else if (v_tick[v] > top2) { top2 = v_tick[v]; }
            }
            float gap = top1 - top2;
            float ch_mod = dot_f32_simd(ch_halt_w.data(), z_sub.data(), D_int) + ch_halt_b[0];
            float halt_logit = beta * (gap - theta) + ch_mod;
            bool can_exit = (K_endo > 1) && (halt_logit > 3.8f);
            float p_halt = (tick == max_ticks - 1 || can_exit) ? 1.0f : sigmoid_f(halt_logit);
            float w_t = rem_p * p_halt;
            exp_ticks += rem_p;
            for (int v = 0; v < V; ++v) volt_acc[v] += w_t * v_tick[v];
            rem_p *= (1.0f - p_halt);
            if (can_exit) break;
            if (K_endo == 1 && rem_p < 0.05f) {
                for (int v = 0; v < V; ++v) volt_acc[v] += rem_p * v_tick[v];
                break;
            }
        }

        st.u_prev2 = st.u_prev;
        st.u_prev = uc;
        out_exp_ticks = exp_ticks;
        out_phys_steps = phys_steps;
        if (logits_out) *logits_out = volt_acc;

        int best_v = 0;
        float best_val = volt_acc[0];
        for (int v = 1; v < V; ++v) if (volt_acc[v] > best_val) { best_val = volt_acc[v]; best_v = v; }
        return best_v;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <hf_model_dir> [--prompt \"...\"] [--max-tokens 64]\n";
        return 1;
    }
    std::string dir = argv[1];
    std::string prompt = "Why does ice float on liquid water instead of sinking?";
    int max_tokens = 112;
    std::string bench_json;
    bool interactive_chat = false;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--chat") interactive_chat = true;
        else if (a == "--prompt" && i + 1 < argc) {
            std::string raw_p = argv[++i];
            prompt.clear();
            for (size_t k = 0; k < raw_p.size(); ++k) {
                if (raw_p[k] == '\\' && k + 1 < raw_p.size() && raw_p[k + 1] == 'n') { prompt.push_back('\n'); ++k; }
                else prompt.push_back(raw_p[k]);
            }
        }
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stoi(argv[++i]);
        else if (a == "--benchmark-json" && i + 1 < argc) bench_json = argv[++i];
    }

    auto t0 = std::chrono::high_resolution_clock::now();
    SafetensorReader sr;
    sr.open(dir + "/model.safetensors");
    WeaveUniversalEngine eng;
    eng.load(sr);
    MinimalBPETokenizer tok;
    tok.load(dir + "/tokenizer.json");
    double load_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - t0).count();

    std::printf(
        "=== Weave Universal Standalone C++17 Engine ===\n"
        "  Model Dir : %s (loaded in %.2fs, ZERO Python/PyTorch/GPU!)\n"
        "  Topology  : P=%d cols, d=%d (%d active/step = 25%%) | K_endo=%d heads (D_sym=%d) | V=%d\n"
        "  O(1) State: %.2f KB Constant Working Memory (0.00 KB KV Cache!)\n",
        dir.c_str(), load_s, eng.P, eng.d, (eng.K_act * eng.P) / eng.D_dist, eng.K_endo, eng.D_sym, eng.V, eng.state_kb()
    );

    DynamicLivingState st;
    st.init(eng.M_hub, eng.D_hub, eng.D_sym, eng.D_int, eng.K_endo, eng.D_emb);
    auto nl = tok.encode("\n");

    if (interactive_chat) {
        std::printf("\n[Interactive 60s Continuous Bilingual Mode — commands: /reset, /quit]\n\n");
        int turn_idx = 0;
        int total_sess_toks = 0;
        double cum_s = 0.0;
        std::string line;
        while (true) {
            std::printf("\033[96m\033[1mYou [%d] > \033[0m", turn_idx + 1);
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            if (line.empty()) continue;
            if (line == "/quit" || line == "/exit" || line == "quit" || line == "exit") break;
            if (line == "/reset") {
                st.init(eng.M_hub, eng.D_hub, eng.D_sym, eng.D_int, eng.K_endo, eng.D_emb);
                turn_idx = 0; total_sess_toks = 0; cum_s = 0.0;
                std::printf("\033[2m[Living O(1) memory cleared to 0 resting potential.]\033[0m\n\n");
                continue;
            }
            turn_idx++;
            auto u_ids = tok.encode(line + "\n");
            std::vector<int> p_ids = {2};
            p_ids.insert(p_ids.end(), nl.begin(), nl.end());
            p_ids.insert(p_ids.end(), u_ids.begin(), u_ids.end());
            p_ids.push_back(3);
            p_ids.insert(p_ids.end(), nl.begin(), nl.end());

            auto tt0 = std::chrono::high_resolution_clock::now();
            float exp_t = 1.0f; int phys_s = 1;
            int nxt = 0;
            for (int id : p_ids) nxt = eng.step_token(id, st, exp_t, phys_s);
            total_sess_toks += (int)p_ids.size();

            std::printf("\033[1mWeave   > \033[0m");
            std::fflush(stdout);
            int g_cnt = 0;
            double t_sum = 0.0;
            bool hit_eot = false;
            for (int s_i = 0; s_i < max_tokens; ++s_i) {
                if (nxt == 0) {
                    eng.step_token(0, st, exp_t, phys_s);
                    total_sess_toks++;
                    hit_eot = true;
                    break;
                }
                std::string pc = tok.decode_token(nxt);
                if (nxt == 5) std::printf("\033[91m\033[1m%s\033[0m", pc.c_str());
                else if (exp_t >= 2.6f) std::printf("\033[93m%s\033[0m", pc.c_str());
                else if (exp_t <= 1.35f) std::printf("\033[92m%s\033[0m", pc.c_str());
                else std::printf("%s", pc.c_str());
                std::fflush(stdout);
                g_cnt++;
                t_sum += exp_t;
                nxt = eng.step_token(nxt, st, exp_t, phys_s);
                total_sess_toks++;
                if (nxt == 5) {
                    std::printf("\033[91m\033[1m<|walk_away|>\033[0m");
                    eng.step_token(5, st, exp_t, phys_s);
                    eng.step_token(0, st, exp_t, phys_s);
                    total_sess_toks += 2;
                    hit_eot = true;
                    break;
                }
            }
            if (!hit_eot) {
                eng.step_token(0, st, exp_t, phys_s);
                total_sess_toks++;
            }
            double dt = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tt0).count();
            cum_s += dt;
            double kv_eq = std::max(1, total_sess_toks) * 64.0;
            std::printf(
                "\n\033[2m          [%.0f ms | %.1f tok/s | ticks=%.2f | cum=%.2fs | O(1)=%.2f KB vs KV=%.0f KB (%.1fx smaller)]\033[0m\n\n",
                dt * 1000.0, (p_ids.size() + g_cnt) / std::max(1e-4, dt), g_cnt ? (t_sum / g_cnt) : 1.0,
                cum_s, eng.state_kb(), kv_eq, kv_eq / std::max(1.0, eng.state_kb())
            );
        }
        return 0;
    }

    auto u_ids = tok.encode(prompt + "\n");
    std::vector<int> p_ids = {2};
    p_ids.insert(p_ids.end(), nl.begin(), nl.end());
    p_ids.insert(p_ids.end(), u_ids.begin(), u_ids.end());
    p_ids.push_back(3);
    p_ids.insert(p_ids.end(), nl.begin(), nl.end());

    auto tg0 = std::chrono::high_resolution_clock::now();
    float exp_t = 1.0f; int phys_s = 1;
    int nxt = 0;
    for (int id : p_ids) nxt = eng.step_token(id, st, exp_t, phys_s);

    std::printf("\nPrompt: %s\nWeave (C++ Bare Greedy): ", prompt.c_str());
    std::fflush(stdout);
    std::string reply;
    int gen_cnt = 0;
    double tick_sum = 0.0;
    for (int step = 0; step < max_tokens; ++step) {
        if (nxt == 0) break;
        std::string piece = tok.decode_token(nxt);
        reply += piece;
        std::printf("%s", piece.c_str());
        std::fflush(stdout);
        gen_cnt++;
        tick_sum += exp_t;
        nxt = eng.step_token(nxt, st, exp_t, phys_s);
    }
    double gen_s = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - tg0).count();
    double tok_s = (p_ids.size() + gen_cnt) / std::max(1e-4, gen_s);
    std::printf("\n[Done: %d gen tokens | %.2f tok/s on CPU | mean_ticks=%.2f | state=%.2f KB]\n",
                gen_cnt, tok_s, gen_cnt ? (tick_sum / gen_cnt) : 1.0, eng.state_kb());

    if (!bench_json.empty()) {
        std::ofstream jf(bench_json);
        jf << "{\n"
           << "  \"engine\": \"Pure C++17 + ARM64 NEON vdotq_s32 + OpenMP (Zero Python/PyTorch)\",\n"
           << "  \"model_dir\": \"" << dir << "\",\n"
           << "  \"num_columns\": " << eng.P << ",\n"
           << "  \"n_endo_heads\": " << eng.K_endo << ",\n"
           << "  \"constant_o1_state_kb\": " << eng.state_kb() << ",\n"
           << "  \"prompt\": \"" << prompt << "\",\n"
           << "  \"generated_tokens\": " << gen_cnt << ",\n"
           << "  \"cpu_tok_per_sec\": " << tok_s << ",\n"
           << "  \"mean_ticks\": " << (gen_cnt ? (tick_sum / gen_cnt) : 1.0) << "\n"
           << "}\n";
    }
    return 0;
}
