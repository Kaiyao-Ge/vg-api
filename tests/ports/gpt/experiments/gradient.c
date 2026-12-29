// The loops of gradient.vg in C, to compare with the native target: gradient I O
//   checked  is `rows` with the checks of VG: an index outside the array is reported, and the loop goes on
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static int N = 1024, I, O;
static void __attribute__((noinline)) report(int a, int b) { fprintf(stderr, "%d %d\n", a, b); }

static void __attribute__((noinline)) elements(const float* dy, const float* x, float* dw) {
    for (int o = 0; o < O; o++) for (int i = 0; i < I; i++) {
        float s = 0;
        for (int n = 0; n < N; n++) s += dy[n*O+o]*x[n*I+i];
        dw[o*I+i] += s;
    }
}
static void __attribute__((noinline)) rows(int N, int I, int O, const float* dy, const float* x, float* dw) {
    for (int o = 0; o < O; o++) for (int n = 0; n < N; n++)
        for (int i = 0; i < I; i++) dw[o*I+i] += dy[n*O+o]*x[n*I+i];
}
static void __attribute__((noinline)) checked(int N, int I, int O, const float* dy, const float* x, float* dw) {
    for (int o = 0; o < O; o++) for (int n = 0; n < N; n++) for (int i = 0; i < I; i++) {
        if ((unsigned)o >= (unsigned)O || (unsigned)i >= (unsigned)I) { report(o, i); continue; }
        if ((unsigned)n >= (unsigned)N) { report(n, o); continue; }
        dw[o*I+i] += dy[n*O+o]*x[n*I+i];
    }
}

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1e6+t.tv_nsec/1e3;
}

int main(int count, char** arguments) {
    I = atoi(arguments[1]);
    O = atoi(arguments[2]);
    float* x = malloc(4*N*I);
    float* dy = malloc(4*N*O);
    float* dw = calloc(I*O, 4);
    for (int i = 0; i < N*I; i++) x[i] = i*7%17-8;
    for (int i = 0; i < N*O; i++) dy[i] = i*5%17-8;
    double t[4] = {now()};
    for (int k = 0; k < 10; k++) elements(dy, x, dw);
    t[1] = now();
    for (int k = 0; k < 10; k++) rows(N, I, O, dy, x, dw);
    t[2] = now();
    for (int k = 0; k < 10; k++) checked(N, I, O, dy, x, dw);
    t[3] = now();
    printf("elements %.0f us, rows %.0f us, checked %.0f us (%g)\n", (t[1]-t[0])/10, (t[2]-t[1])/10, (t[3]-t[2])/10, dw[1]);
}
