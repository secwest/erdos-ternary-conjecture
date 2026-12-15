// CUDA kernels for an exact search using trailing ternary digits.
using Word = unsigned long long;
#ifndef LOW_DIGITS
#define LOW_DIGITS 39
#endif
#ifndef ROOT_DEPTH
#define ROOT_DEPTH 24
#endif
constexpr Word power3(int n) { return n ? 3 * power3(n - 1) : 1; }
constexpr Word RADIX = power3(LOW_DIGITS);
constexpr Word ROOT_PERIOD = 2 * power3(ROOT_DEPTH - 1);
constexpr Word LOW_PERIOD = 2 * power3(LOW_DIGITS - 1);
constexpr int WINDOW_SIZE = 65536;

struct Pair {
    Word lo;
    Word hi;
};
struct Level {
    Word power;       // 3^depth
    Word reciprocal;  // floor(2^64 / power)
    Word period;      // 2 * 3^(depth-1)
    Word jump1;       // 2^period in Montgomery form (mod RADIX)
    Word jump2;
};

__device__ __constant__ Level levels[LOW_DIGITS + 1];
__device__ __constant__ Word modulus_lo, modulus_hi;
__device__ __constant__ Word inv_low, neg_inv_low, neg_inv_modulus;
__device__ __constant__ Word period_increment;

__device__ __forceinline__ Word add_low(Word a, Word b) {
    Word sum = a + b;
#if LOW_DIGITS <= 39
    return sum >= RADIX ? sum - RADIX : sum;
#else
    return (sum < a || sum >= RADIX) ? sum - RADIX : sum;
#endif
}

__device__ __forceinline__ Word mont39(Word a, Word b) {
    Word lo = a * b;
    Word hi = __umul64hi(a, b);
    Word m = lo * neg_inv_low;
    Word lower = __umul64hi(m, RADIX) + (lo != 0);
    Word reduced = hi + lower;
#if LOW_DIGITS <= 39
    return reduced >= RADIX ? reduced - RADIX : reduced;
#else
    return (reduced < hi || reduced >= RADIX) ? reduced - RADIX : reduced;
#endif
}

__device__ __forceinline__ Word add_carry(Word &dst, Word src) {
    Word carry;
    asm("add.cc.u64 %0, %0, %2;\n\t"
        "addc.u64 %1, 0, 0;"
        : "+l"(dst), "=l"(carry) : "l"(src));
    return carry;
}

__device__ __forceinline__ Pair mont78(Pair a, Pair b) {
    Word t0 = a.lo * b.lo;
    Word t1 = __umul64hi(a.lo, b.lo);
    Word t2 = a.hi * b.hi;
    Word t3 = __umul64hi(a.hi, b.hi);

    Word carry = add_carry(t1, a.lo * b.hi);
    t3 += add_carry(t2, __umul64hi(a.lo, b.hi));
    t3 += add_carry(t2, carry);
    carry = add_carry(t1, a.hi * b.lo);
    t3 += add_carry(t2, __umul64hi(a.hi, b.lo));
    t3 += add_carry(t2, carry);

    // Cancel the low words with multiples of RADIX^2, which is below 2^127.
    Word m = t0 * neg_inv_modulus;
    carry = add_carry(t1, __umul64hi(m, modulus_lo));
    t3 += add_carry(t2, carry);
    carry = add_carry(t1, m * modulus_hi);
    t3 += add_carry(t2, __umul64hi(m, modulus_hi));
    t3 += add_carry(t2, carry);
    if (t0 != 0) {
        t3 += add_carry(t2, add_carry(t1, 1));
    }

    m = t1 * neg_inv_modulus;
    t3 += add_carry(t2, __umul64hi(m, modulus_lo));
    t3 += add_carry(t2, m * modulus_hi);
    t3 += __umul64hi(m, modulus_hi);
    if (t1 != 0) {
        t3 += add_carry(t2, 1);
    }

    if (t3 > modulus_hi || (t3 == modulus_hi && t2 >= modulus_lo)) {
        t3 -= modulus_hi + (t2 < modulus_lo);
        t2 -= modulus_lo;
    }
    return {t2, t3};
}

__device__ __forceinline__ Pair power78(Word n, const Pair *windows) {
    Pair result = windows[n & 65535];
    unsigned index = (n >> 16) & 65535;
    if (index) result = mont78(result, windows[WINDOW_SIZE + index]);
    index = (n >> 32) & 65535;
    if (index) result = mont78(result, windows[2 * WINDOW_SIZE + index]);
    index = n >> 48;
    if (index) result = mont78(result, windows[3 * WINDOW_SIZE + index]);
    return result;
}

__device__ __forceinline__ Word div_power(Word n, Level level) {
    Word q = __umul64hi(n, level.reciprocal);
    return q + (n - q * level.power >= level.power);
}

__device__ __forceinline__ int bad_child(Word residue, int depth) {
    // The lift adds j periods for j=0,1,2. A period multiplies the residue
    // by 1 + 3^depth (mod 3^(depth+1)). All survivors are 1 mod 3, so
    // the next trit advances by j and exactly one child has next trit 2.
    if (depth == LOW_DIGITS - 1) {
        return (residue < RADIX / 3) + (residue < 2 * (RADIX / 3));
    }
    Level upper = levels[depth + 1];
    Word remainder = residue - div_power(residue, upper) * upper.power;
    Word power = levels[depth].power;
    return remainder < power ? 2 : (remainder < 2 * power ? 1 : 0);
}

__device__ __forceinline__ bool contains_two(Word value) {
    while (value != 0) {
        Word q = value / 27;
        unsigned remainder = value - q * 27;
        // Bits 0,1,3,4,9,10,12,13 mark trit triples using only 0 and 1.
        if (!(0x361bU & (1U << remainder))) return true;
        value = q;
    }
    return false;
}

__device__ __forceinline__ Pair child(Pair node, int depth, int index) {
    if (!index) return node;
    Level level = levels[depth];
    return {node.lo + index * level.period,
            mont39(node.hi, index == 1 ? level.jump1 : level.jump2)};
}

extern "C" __global__ void expand(const Pair *source, Pair *target, int size, int depth) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    Pair node = source[i];
    int bad = bad_child(node.hi, depth);
    target[2 * i] = child(node, depth, bad == 0 ? 1 : 0);
    target[2 * i + 1] = child(node, depth, bad == 2 ? 1 : 2);
}

extern "C" __global__ void check_powers(const Word *exponents, Pair *result, int count,
                                         const Pair *windows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) result[i] = power78(exponents[i], windows);
}

extern "C" __global__ void make_suffix(Pair *result, int count, const Pair *windows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) result[i] = power78(i, windows);
}

__device__ __forceinline__ void check_repeats(
        Word exponent, Word high, Word increment, const unsigned *valid,
        Word *results, unsigned *result_count, unsigned capacity) {
    // A 64-bit interval spans six or seven repeats. Screen their
    // first ten higher trits in parallel before doing full checks.
    constexpr unsigned divisor = 59049;  // 3^10 divides 3^39 exactly.
    unsigned residue = high % divisor;
    unsigned delta = increment % divisor;
    unsigned matches = 0;
    #pragma unroll
    for (unsigned j = 0; j < 7; ++j) {
        unsigned bits = valid[residue >> 5];
        matches |= ((bits >> (residue & 31)) & 1U) << j;
        residue += delta;
        if (residue >= divisor) residue -= divisor;
    }
    if (~Word(0) - exponent < 6 * LOW_PERIOD) matches &= 63;
    // Reconstruct only the surviving high blocks with modular addition.
    while (matches) {
        unsigned j = __ffs(matches) - 1;
        matches &= matches - 1;
        Word twice = add_low(increment, increment);
        Word four = add_low(twice, twice);
        Word candidate = add_low(high, (j & 1) ? increment : 0);
        candidate = add_low(candidate, (j & 2) ? twice : 0);
        candidate = add_low(candidate, (j & 4) ? four : 0);
        if (!contains_two(candidate / divisor)) {
            unsigned slot = atomicAdd(result_count, 1U);
            if (slot < capacity) results[slot] = exponent + j * LOW_PERIOD;
        }
    }
}

// At level 39, all exponents in this class are offset + j * LOW_PERIOD.
// Their high limbs are high + j * increment modulo 3^39. The next eight
// tree levels are tabulated as masks of j for each possible low suffix.
__device__ __constant__ unsigned row_index[6561];
__device__ __constant__ Word factors[729];
__device__ __constant__ unsigned tree_words, last_repeat;
__device__ __constant__ Word last_offset;

__device__ __forceinline__ void visit_tree(Word offset, Word low, Word high, Word increment,
        const unsigned *tree, Word *results, unsigned *count, unsigned capacity) {
    unsigned row = row_index[low % 6561] + high % 6561;
    for (unsigned group = 0; group < tree_words; ++group) {
        unsigned matches = tree[group * 128 * 6561 + row];
        while (matches) {
            unsigned j = group * 32 + __ffs(matches) - 1;
            matches &= matches - 1;
            if (j == last_repeat && offset > last_offset) continue;
            Word upper = add_low(high, mont39(increment, factors[j]));
            if (contains_two(upper / 6561)) continue;
            unsigned slot = atomicAdd(count, 1U);
            if (slot < capacity) {
                results[2 * slot] = offset;
                results[2 * slot + 1] = j;
            }
        }
    }
}

// Offsets are relative to a possibly 128-bit starting exponent. The host folds
// that start into the seed and the power windows. Each descendant offset is
// root + index * ROOT_PERIOD, so one suffix multiplication recovers its higher
// digits after computing the root's shifted modular power once.
template <bool FULL_PERIOD, bool CROSS = false>
__device__ __forceinline__ void search_nodes(const Pair *jobs, int offset, int count,
                                               Word limit, const Pair *windows, Word *results,
                                               unsigned *result_count, unsigned capacity,
                                               bool trace, const Pair *suffix, const unsigned *valid) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    Pair current = jobs[offset + i];
    if (current.lo > limit) return;
    Word root = current.lo;
    Pair root_value = {0, 0};
    // Each lift has at most two children. Keep only the deferred child.
    Pair stack[LOW_DIGITS - ROOT_DEPTH + 1];
    int depths[LOW_DIGITS - ROOT_DEPTH + 1];
    int size = 0;
    int depth = ROOT_DEPTH;
    for (;;) {
        Word left = limit - current.lo;
        Level level = levels[depth];
        // A full period has exactly two children at every level before the low sieve is exhausted.
        if (FULL_PERIOD ? depth == LOW_DIGITS - (LOW_DIGITS == 39 ? 1 : 0) : left < level.period) {
            if (FULL_PERIOD || !contains_two(div_power(current.hi, level))) {
                if (root_value.lo == 0 && root_value.hi == 0) {
                    root_value = power78(root, windows);
                }
                // Expand the final levels without a per-thread stack.
                constexpr int tail = FULL_PERIOD && LOW_DIGITS == 39 ? 1 : 0;
                Pair parent = current;
                #pragma unroll
                for (int path = 0; path < (1 << tail); ++path) {
                    current = parent;
                    #pragma unroll
                    for (int k = 0; k < tail; ++k) {
                        int d = LOW_DIGITS - tail + k;
                        int bad = bad_child(current.hi, d);
                        int index = (path >> (tail - k - 1)) & 1;
                        current = child(current, d, index + (index >= bad));
                    }
                    Word index = (current.lo - root) / ROOT_PERIOD;
                    Pair value = index ? mont78(root_value, suffix[index]) : root_value;
                    // From value = low + RADIX * high, recover high modulo 2^64.
                    // Since 0 <= high < RADIX, this gives high exactly.
                    Word high = (value.lo - current.hi) * inv_low;
                    Word exponent = current.lo;
                    Word increment = 0;
                    if (FULL_PERIOD && limit - exponent >= LOW_PERIOD) {
                        // 2^LOW_PERIOD = 1 + RADIX*k (mod RADIX^2).
                        // Each repeat adds low*k to the high block, modulo RADIX.
                        increment = mont39(current.hi, period_increment);
                    }
                    if (CROSS) {
                        visit_tree(exponent, current.hi, high, increment, valid, results, result_count, capacity);
                    } else if (FULL_PERIOD && LOW_DIGITS == 39 && limit == ~Word(0) && !trace) {
                        check_repeats(exponent, high, increment, valid, results, result_count, capacity);
                    } else {
                        for (;;) {
                            if (trace || !contains_two(high)) {
                                unsigned slot = atomicAdd(result_count, 1U);
                                if (slot < capacity) results[slot] = exponent;
                            }
                            // The low digits repeat. Advance only the higher-digit check.
                            if (!FULL_PERIOD || limit - exponent < LOW_PERIOD) break;
                            exponent += LOW_PERIOD;
                            high = add_low(high, increment);
                        }
                    }
                }
            }
        } else {
            int bad = bad_child(current.hi, depth);
            if (FULL_PERIOD || left >= 2 * level.period || bad == 2) {
                Pair deferred = child(current, depth, bad == 2 ? 1 : 2);
                stack[size] = deferred;
                depths[size++] = depth + 1;
                current = child(current, depth, bad == 0 ? 1 : 0);
                ++depth;
                continue;
            }
            // Only children 0 and 1 fit, and one is rejected.
            current = child(current, depth, bad == 0 ? 1 : 0);
            ++depth;
            continue;
        }
        if (size == 0) return;
        current = stack[--size];
        depth = depths[size];
    }
}

extern "C" __global__ void search(const Pair *jobs, int offset, int count, Word limit,
                                    const Pair *windows, Word *results, unsigned *result_count,
                                    unsigned capacity, int trace, const Pair *suffix, const unsigned *valid) {
    search_nodes<false>(jobs, offset, count, limit, windows, results, result_count,
                        capacity, trace, suffix, valid);
}

extern "C" __global__ void search_full(const Pair *jobs, int offset, int count, Word limit,
                                         const Pair *windows, Word *results, unsigned *result_count,
                                         unsigned capacity, int trace, const Pair *suffix, const unsigned *valid) {
    search_nodes<true>(jobs, offset, count, limit, windows, results, result_count,
                       capacity, trace, suffix, valid);
}

extern "C" __global__ void search_tree(const Pair *jobs, int offset, int count,
        const Pair *windows, Word *results, unsigned *result_count,
        unsigned capacity, const Pair *suffix, const unsigned *tree) {
    search_nodes<true, true>(jobs, offset, count, ~Word(0), windows, results,
                             result_count, capacity, false, suffix, tree);
}

// Six base-3^19 limbs represent 114 digits. Even a sum of six products
// plus the preceding carry fits in an unsigned 64-bit word.
extern "C" __global__ void filter_114(const Pair *offsets, int count,
                                      const unsigned *windows, unsigned char *keep) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    constexpr Word radix = 1162261467;
    Pair offset = offsets[index];
    unsigned value[6];
    const unsigned *initial = windows + (offset.lo & 255) * 6;
    #pragma unroll
    for (int i = 0; i < 6; ++i) value[i] = initial[i];
    for (int byte = 1; byte < 16; ++byte) {
        Word part = byte < 8 ? offset.lo : offset.hi;
        unsigned digit = (part >> ((byte & 7) * 8)) & 255;
        if (!digit) continue;
        const unsigned *factor = windows + (byte * 256 + digit) * 6;
        unsigned next[6];
        Word carry = 0;
        #pragma unroll
        for (int column = 0; column < 6; ++column) {
            Word total = carry;
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                if (k <= column) total += Word(value[k]) * factor[column - k];
            }
            carry = total / radix;
            next[column] = total - carry * radix;

        }
        #pragma unroll
        for (int i = 0; i < 6; ++i) value[i] = next[i];
    }
    keep[index] = !contains_two(value[4] / 9) && !contains_two(value[5]);
}

