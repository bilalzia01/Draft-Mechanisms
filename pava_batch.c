/* Batched equal-weight PAVA. No model logic beyond isotonic regression. */
#include <stdlib.h>
#include <stddef.h>
int mmu_batch(const double *w, const double *v, double kappa,
              size_t rows, size_t n, double *out) {
    double *sum = malloc(n * sizeof(double));
    size_t *count = malloc(n * sizeof(size_t));
    if (!sum || !count) {free(sum);free(count);return 1;}
    for (size_t row=0;row<rows;row++) {
        size_t blocks=0;
        for (size_t j=0;j<n;j++) {
            sum[blocks]=kappa*w[row*n+j]+v[j];count[blocks]=1;blocks++;
            while (blocks>1 && sum[blocks-2]*count[blocks-1] > sum[blocks-1]*count[blocks-2]) {
                sum[blocks-2]+=sum[blocks-1];count[blocks-2]+=count[blocks-1];blocks--;
            }
        }
        size_t position=0;
        for (size_t block=0;block<blocks;block++) {
            double level=sum[block]/count[block];
            for (size_t j=0;j<count[block];j++,position++)
                out[row*n+position]=level-kappa*w[row*n+position];
        }
    }
    free(sum);free(count);return 0;
}
