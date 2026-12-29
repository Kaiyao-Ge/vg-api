// Drives the CPU version of llm.c without changes to it. The commands are the same as in reference.py.
// Compile with -DTESTING, which leaves out the original main.
#ifdef _WIN32
// MinGW has no glob, and its mkdir takes one argument. Only the unused data loader and file helpers need them.
#include <winsock2.h>
#include <direct.h>
#include <dirent.h>
#include <sys/stat.h>
typedef struct { size_t gl_pathc; char** gl_pathv; } glob_t;
static int glob(const char* p, int f, void* e, glob_t* g) { (void)p; (void)f; (void)e; (void)g; return 1; }
static void globfree(glob_t* g) { (void)g; }
#define mkdir(path, mode) _mkdir(path)
#endif
#include "train_gpt2.c"

static GPT2 model;
static int updates, B, T;

static void* readAll(const char* path, size_t* count) {
    FILE* f = fopenCheck(path, "rb");
    fseek(f, 0, SEEK_END);
    *count = ftell(f)/4;
    rewind(f);
    void* data = mallocCheck(*count*4);
    freadCheck(data, 4, *count, f);
    fcloseCheck(f);
    return data;
}

static FILE* create(const char* folder, const char* name) {
    char path[1024];
    snprintf(path, sizeof path, "%s/%s.f32", folder, name);
    return fopenCheck(path, "wb");
}

static void save(const char* folder, const char* name, const float* data, size_t count) {
    FILE* f = create(folder, name);
    fwrite(data, 4, count, f);
    fcloseCheck(f);
}

static void saveState(const char* folder, const char* name) {
    GPT2Config c = model.config;
    size_t P = model.num_parameters;
    float head[12] = {27001, 1, B, T, c.channels, c.num_heads, c.num_layers, c.vocab_size, c.padded_vocab_size, P, updates, updates};
    FILE* f = create(folder, name);
    fwrite(head, 4, 12, f);
    fwrite(model.params_memory, 4, P, f);
    fwrite(model.m_memory, 4, P, f);
    fwrite(model.v_memory, 4, P, f);
    fcloseCheck(f);
}

static void loadState(const char* path) {
    size_t n, P = model.num_parameters;
    float* a = readAll(path, &n);
    if (n != 12+3*P || a[0] != 27001 || a[9] != P) exit(1);
    updates = (int)a[10];
    model.m_memory = mallocCheck(P*4);
    model.v_memory = mallocCheck(P*4);
    memcpy(model.params_memory, a+12, P*4);
    memcpy(model.m_memory, a+12+P, P*4);
    memcpy(model.v_memory, a+12+2*P, P*4);
    free(a);
}

static void update() {
    gpt2_update(&model, 0.001f, 0.9f, 0.999f, 1e-8f, 0.01f, ++updates);
}

// One training step. With out, every array is written there.
static float step(int* batch, const char* out) {
    static const char* names[] = {"encoded", "ln1", "ln1_mean", "ln1_rstd", "qkv", "atty", "preatt", "att", "attproj",
        "residual2", "ln2", "ln2_mean", "ln2_rstd", "fch", "fch_gelu", "fcproj", "residual3", "lnf", "lnf_mean",
        "lnf_rstd", "logits", "probs", "losses"};
    static const int backward[] = {20, 17, 16, 9, 13, 6, 4, 0};
    gpt2_forward(&model, batch, batch+B*T, B, T);
    if (out) {
        // The forward pass leaves the scores of future positions unset.
        for (size_t i = 0; i < model.act_sizes[6]; i++) if ((int)(i % T) > (int)(i/T % T)) model.acts.preatt[i] = 0;
        float* at = model.acts_memory;
        for (int i = 0; i < 23; at += model.act_sizes[i++]) save(out, names[i], at, model.act_sizes[i]);
        save(out, "mean_loss", &model.mean_loss, 1);
    }
    gpt2_zero_grad(&model);
    gpt2_backward(&model);
    if (out) {
        save(out, "grads", model.grads_memory, model.num_parameters);
        for (int i = 0; i < 8; i++) {
            char name[32] = "d";
            strcat(name, names[backward[i]]);
            size_t offset = 0;
            for (int j = 0; j < backward[i]; j++) offset += model.act_sizes[j];
            save(out, name, model.grads_acts_memory+offset, model.act_sizes[backward[i]]);
        }
    }
    update();
    if (out) saveState(out, "state");
    return model.mean_loss;
}

// The first element of each of the 16 parameter arrays, with its m and v
static float sample() {
    float s = 0;
    size_t at = 0;
    for (int i = 0; i < 16; at += model.param_sizes[i++]) s += model.params_memory[at]+model.m_memory[at]+model.v_memory[at];
    return s;
}

static double now() {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec*1e6 + t.tv_nsec/1e3;
}

// main MODE FOLDER B ... The folder holds init.bin and the batches. Output folders must exist.
int main(int argc, char** argv) {
    char path[1024];
    const char* mode = argv[1];
    B = atoi(argv[3]);
    snprintf(path, sizeof path, "%s/init.bin", argv[2]);
    gpt2_build_from_checkpoint(&model, path);
    T = model.config.max_seq_len;
    size_t count;
    snprintf(path, sizeof path, "%s/train.i32", argv[2]);
    int* data = readAll(path, &count);
    int batches = count/(2*B*T);
    if (!strcmp(mode, "train")) {
        int steps = atoi(argv[4]);
        const char* out = argv[5];
        int* val = NULL;
        size_t vals = 0;
        snprintf(path, sizeof path, "%s/val.i32", argv[2]);
        if (!access(path, 0)) val = readAll(path, &vals);
        vals /= 2*B*T;
        float* losses = mallocCheck(steps*4);
        float points[10];
        int n = 0;
        for (int u = 0; u <= steps; u++) {
            if (u) {
                snprintf(path, sizeof path, "%s/%d", out, u);
                losses[u-1] = step(data+(u-1)%batches*2*B*T, u == 1 || u == 10 ? path : NULL);
                snprintf(path, sizeof path, "state%d", u);
                if (u <= 10 || u == steps) saveState(out, path);
            }
            if (vals && (u == 0 || u == 10 || u == 100 || u == 500 || u == 1000)) {
                float sum = 0;
                for (size_t k = 0; k < vals; k++) {
                    gpt2_forward(&model, val+k*2*B*T, val+k*2*B*T+B*T, B, T);
                    sum += model.mean_loss;
                }
                points[n++] = u;
                points[n++] = sum/vals;
                printf("validation %d %.6f\n", u, points[n-1]);
            }
        }
        save(out, "losses", losses, steps);
        save(out, "val", points, n);
        gpt2_forward(&model, data, data+B*T, B, T);
        int correct = 0;
        for (int i = 0; i < B*T; i++) {
            int best = 0;
            for (int j = 0; j < 256; j++) if (model.acts.logits[i*256+j] > model.acts.logits[i*256+best]) best = j;
            correct += best == data[B*T+i];
        }
        printf("loss %.6f %.6f first batch after training %.6f correct %d\n", losses[0], losses[steps-1], model.mean_loss, correct);
    } else if (!strcmp(mode, "step")) {
        loadState(argv[4]);
        step(argc > 6 ? readAll(argv[6], &count) : data+updates%batches*2*B*T, argv[5]);
    } else if (!strcmp(mode, "gelu")) {
        float x[] = {0, .001f, -.001f, 1, -1, 5, -5, 10, -10}, one[9], y[18] = {0};
        for (int i = 0; i < 9; i++) one[i] = 1;
        gelu_forward(y, x, 9);
        gelu_backward(y+9, x, one, 9);
        save(argv[4], "gelu", y, 18);
    } else if (!strcmp(mode, "update")) {
        loadState(argv[4]);
        model.grads_memory = readAll(argv[5], &count);
        update();
        saveState(argv[6], "state");
    } else if (!strcmp(mode, "generate")) {
        loadState(argv[4]);
        int text[1024], length = strlen(argv[5]), start = length;
        for (int i = 0; i < length; i++) text[i] = (unsigned char)argv[5][i];
        FILE* f = create(argv[6], "logits");
        for (; length < start+32; length++) {
            int valid = length < T ? length : T;
            int* x = calloc(B*T, 4);
            memcpy(x, text+length-valid, valid*4);
            gpt2_forward(&model, x, NULL, B, T);
            float* row = model.acts.logits+(valid-1)*256;
            fwrite(row, 4, 256, f);
            text[length] = 0;
            for (int j = 0; j < 256; j++) if (row[j] > row[text[length]]) text[length] = j;
            free(x);
        }
        fcloseCheck(f);
        float bytes[32];
        for (int i = 0; i < 32; i++) bytes[i] = text[start+i];
        save(argv[6], "bytes", bytes, 32);
    } else if (!strcmp(mode, "time")) {
        for (int round = 0; round < atoi(argv[4]); round++) {
            snprintf(path, sizeof path, "%s/init.f32", argv[2]);
            float* start = readAll(path, &count);
            memcpy(model.params_memory, start, count*4);
            free(start);
            if (model.m_memory) memset(model.m_memory, 0, count*4), memset(model.v_memory, 0, count*4);
            updates = 0;
            double t = 0;
            for (int u = 0; u < 60; u++) {
                if (u == 10) t = now();
                step(data, NULL);
            }
            t = now()-t;
            printf("%.0f %.6f %.6g\n", t, model.mean_loss, sample());
        }
    }
    gpt2_free(&model);
}
