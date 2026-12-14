// Offline grid search on verified representative pairs. The word input is
// already cleaned and space-normalized by the Python reference.
#include <stdint.h>
#include <stddef.h>
#include <string.h>
extern uint64_t XXH3_64bits(const void *, size_t);
enum { K=286 };
void word_sig(const unsigned char *s, size_t n, const __uint128_t *coeff, uint64_t *sig) {
    memset(sig, 0xff, K*sizeof(*sig));
    size_t start=0, end=0;
    for (int i=0; i<5 && end<n; ++i) {
        if (end) ++end;
        while (end<n && s[end]!=' ') ++end;
    }
    for (;;) {
        uint64_t x=XXH3_64bits(s+start,end-start);
        for (int j=0;j<K;++j) {
            uint64_t v=(x*coeff[j])>>64;
            if (v<sig[j]) sig[j]=v;
        }
        if (end==n) break;
        while (s[start]!=' ') ++start;
        ++start;
        ++end;
        while (end<n && s[end]!=' ') ++end;
    }
}

// Minimum prefix containing a shared block for each row width. Include
// cross-band matches as Marin uses one namespace. Ignore 64-bit hash collisions.
void first_match(const uint64_t *a,const uint64_t *b,uint16_t *first) {
    for (int r=1;r<=K;++r) {
        for (int i=0;i+r<=K;i+=r) {
            for (int j=0;j<=i;j+=r) {
                if (!memcmp(a+i,b+j,8*r) || !memcmp(b+i,a+j,8*r)) {
                    first[r-1]=i/r+1;
                    goto next;
                }
            }
        }
        next:;
    }
}
