// Inner loop for marin_reference.py. The caller supplies cleaned UTF-8 and PCG coefficients.
#include <stdint.h>
#include <stddef.h>
#include <string.h>

extern uint64_t XXH3_64bits(const void *, size_t);

void buckets(const unsigned char *s, size_t n, const __uint128_t *coeff, uint64_t *out) {
    uint64_t sig[286];
    memset(sig, 0xff, sizeof sig);
    size_t start = 0, end = 0;
    for (int i = 0; i < 5 && end < n; i++) {
        do { end++; } while (end < n && (s[end] & 192) == 128);
    }
    for (;;) {
        uint64_t hash = XXH3_64bits(s + start, end - start);
        for (int j = 0; j < 286; j++) {
            uint64_t p = (hash * coeff[j]) >> 64;
            if (p < sig[j]) sig[j] = p;
        }
        if (end == n) break;
        do { start++; } while ((s[start] & 192) == 128);
        do { end++; } while (end < n && (s[end] & 192) == 128);
    }
    for (int j = 0; j < 26; j++) out[j] = XXH3_64bits(sig + 11*j, 88);
}
