/* stream.c - minimal STREAM-style memory bandwidth probe (copy/scale/add/triad).
 * Used only to put parser GB/s numbers in context.  Threads: OMP_NUM_THREADS. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>
#ifndef N
#define N (1 << 25)   /* 32M doubles per array = 256 MB each */
#endif
#define NTIMES 10
static double *a, *b, *c;
int main(void) {
    a = malloc(N * sizeof(double)); b = malloc(N * sizeof(double)); c = malloc(N * sizeof(double));
    if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); return 1; }
    #pragma omp parallel for
    for (long i = 0; i < N; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
    double best[4] = {1e9, 1e9, 1e9, 1e9};
    const double bytes[4] = {2.0 * N * 8, 2.0 * N * 8, 3.0 * N * 8, 3.0 * N * 8};
    const double scalar = 3.0;
    for (int k = 0; k < NTIMES; k++) {
        double t0 = omp_get_wtime();
        #pragma omp parallel for
        for (long i = 0; i < N; i++) c[i] = a[i];
        double t1 = omp_get_wtime();
        #pragma omp parallel for
        for (long i = 0; i < N; i++) b[i] = scalar * c[i];
        double t2 = omp_get_wtime();
        #pragma omp parallel for
        for (long i = 0; i < N; i++) c[i] = a[i] + b[i];
        double t3 = omp_get_wtime();
        #pragma omp parallel for
        for (long i = 0; i < N; i++) a[i] = b[i] + scalar * c[i];
        double t4 = omp_get_wtime();
        double t[4] = {t1 - t0, t2 - t1, t3 - t2, t4 - t3};
        for (int j = 0; j < 4; j++) if (t[j] < best[j]) best[j] = t[j];
    }
    const char* names[4] = {"copy", "scale", "add", "triad"};
    printf("threads=%d\n", omp_get_max_threads());
    for (int j = 0; j < 4; j++) printf("%-6s %8.2f GB/s\n", names[j], bytes[j] / best[j] / 1e9);
    printf("checksum %g\n", a[N / 2] + b[N / 3] + c[N / 5]);
    return 0;
}
